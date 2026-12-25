"""Entry point of the LLM_Ventures Metaculus bot (CommitteeBot).

    python main.py --mode tournament        # main seasonal tournament + MiniBench (what the schedule runs)
    python main.py --mode test_questions    # the bot-testing-area (smoke test; safe to repeat)
    python main.py --mode metaculus_cup
    python main.py ... --dry-run            # compute forecasts but DO NOT submit them

Needs METACULUS_TOKEN (the bot account's token) and OPENROUTER_API_KEY (the sponsored key) in the environment
(GitHub Actions secrets, or a local .env that is never committed). AskNews credentials are optional.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os

import dotenv

dotenv.load_dotenv()

from bot_helpers import (check_environment, print_run_summary_banner, print_startup_banner,  # noqa: E402
                         silence_noisy_dependencies)

silence_noisy_dependencies()

from forecasting_tools import GeneralLlm, MetaculusClient  # noqa: E402

import config as C  # noqa: E402
import forecast_log  # noqa: E402
from budget import CreditGuard  # noqa: E402
from committee_bot import CommitteeBot, available_openrouter_models, build_committee  # noqa: E402

logger = logging.getLogger(__name__)
URLS = {"tournament": f"https://www.metaculus.com/tournament/{C.MAIN_TOURNAMENT if C.MAIN_SEASON else 'minibench'}/",
        "metaculus_cup": "https://www.metaculus.com/tournament/metaculus-cup-fall-2026/",
        "test_questions": "https://www.metaculus.com/tournament/bot-testing-area/"}


def make_bot(tier: str, publish: bool, available: set[str] | None) -> CommitteeBot:
    committee = build_committee(tier, available)
    parser = GeneralLlm(model=C.PARSER, timeout=C.LLM_TIMEOUT_S, allowed_tries=3)
    logger.info(f"tier '{tier}': committee {[(m.model, m.weight) for m in committee]}")
    return CommitteeBot(
        committee=committee,
        news_researcher=C.NEWS_RESEARCHER[tier],
        outside_researcher=C.OUTSIDE_VIEW_RESEARCHER[tier],
        aggregator=C.AGGREGATOR,
        binary_shift=C.BINARY_SHIFT,
        binary_slope=C.BINARY_SLOPE,
        clip=(C.CLIP_LOW, C.CLIP_HIGH),
        numeric_flat_weight=C.NUMERIC_FLAT_WEIGHT,
        numeric_tail=C.NUMERIC_TAIL,
        market_prior=C.MARKET_PRIOR,
        market_weight_rule=C.MARKET_PRIOR_WEIGHT_RULE,
        market_weight_llm=C.MARKET_PRIOR_WEIGHT_LLM,
        market_llm=C.MARKET_PRIOR_LLM,
        research_followup=C.RESEARCH_FOLLOWUP,
        read_sources=C.SOURCE_PAGES,
        reviewer=C.REVIEWER.get(tier),
        review_spread=C.REVIEW_SPREAD,
        review_weight=C.REVIEW_WEIGHT,
        publish_reports_to_metaculus=publish,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=True,
        extra_metadata_in_explanation=True,
        llms={"default": committee[0].llm, "summarizer": parser,
              "researcher": GeneralLlm(model=C.NEWS_RESEARCHER[tier]["model"]), "parser": parser},
    )


def pick_test_questions(questions: list, n: int) -> list:
    """At most n questions, of as many different types as possible (a test run costs money)."""
    first, rest, seen = [], [], set()
    for q in questions:
        (rest if type(q) in seen else first).append(q)
        seen.add(type(q))
    return (first + rest)[:n]


def tournaments() -> list[tuple[int | str, str]]:
    """What the schedule forecasts: MiniBench, and the main season only once BOT_MAIN_SEASON is true."""
    main_season = [(C.MAIN_TOURNAMENT, C.TIER_MAIN)] if C.MAIN_SEASON else []
    return main_season + ([(MetaculusClient.CURRENT_MINIBENCH_ID, C.TIER_MINIBENCH)] if C.MINIBENCH else [])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    ap = argparse.ArgumentParser(description="LLM_Ventures CommitteeBot")
    ap.add_argument("--mode", choices=["tournament", "metaculus_cup", "test_questions"], default="tournament")
    ap.add_argument("--dry-run", action="store_true", help="compute forecasts but do not submit them")
    a = ap.parse_args()

    missing = [k for k in ("METACULUS_TOKEN", "OPENROUTER_API_KEY") if not os.getenv(k, "").strip()]
    if missing and a.mode == "tournament":
        # The 20-minute schedule starts as soon as the repository exists, usually before the keys do (the OpenRouter
        # key arrives with the sponsored credits). Skip cleanly instead of failing (and e-mailing) ~70 times a day; the
        # ::warning:: line shows up in the GitHub Actions run summary. Manual test runs keep the strict check below.
        print(f"::warning::Bot not configured yet - missing secret(s): {', '.join(missing)}. Skipping this run.")
        return
    if a.mode == "tournament" and os.getenv("BOT_LIVE", "").strip().lower() != "true":
        # Deliberate go-live switch (repository variable BOT_LIVE=true), set by the operator after a successful
        # test run — adding the keys alone must not start live forecasting with an untested setup.
        print("::warning::Live forecasting is switched off (repository variable BOT_LIVE is not 'true'). Skipping.")
        return
    check_environment(strict=True)
    publish = not a.dry_run
    print_startup_banner(a.mode, will_publish=publish)
    client = MetaculusClient()
    plan = {"tournament": tournaments(),
            "metaculus_cup": [(client.CURRENT_METACULUS_CUP_ID, C.TIER_MINIBENCH)],
            "test_questions": [("bot-testing-area", C.TIER_MINIBENCH)]}[a.mode]
    guard = CreditGuard(os.getenv("OPENROUTER_API_KEY"), C.SOFT_FLOOR_USD, C.HARD_FLOOR_USD)
    available = available_openrouter_models()
    reports = []
    for tournament_id, tier in plan:
        if C.SPREAD_BUDGET and a.mode == "tournament" and not C.MAIN_SEASON:
            tier_used, why = guard.decide_spread(C.TIER_COST_USD, C.BUDGET_QUESTIONS, C.BUDGET_START, C.BUDGET_DAYS)
        else:
            tier_used, why = guard.decide(tier, C.CHEAPEST_TIER) if a.mode == "tournament" else (tier, "test run")
        logger.info(f"{tournament_id}: {why}")
        if tier_used is None:
            continue
        bot = make_bot(tier_used, publish, available)
        if a.mode != "tournament":
            bot.skip_previously_forecasted_questions = False
        before = guard.remaining_usd()
        if a.mode == "test_questions":
            questions = pick_test_questions(client.get_all_open_questions_from_tournament(tournament_id), C.TEST_MAX_QUESTIONS)
            new = asyncio.run(bot.forecast_questions(questions, return_exceptions=True))
        else:
            new = asyncio.run(bot.forecast_on_tournament(tournament_id, return_exceptions=True))
        reports += new
        after = guard.remaining_usd()
        if new and before is not None and after is not None:
            logger.info(f"{tournament_id}: tier '{tier_used}' cost about ${before - after:.2f} for {len(new)} question(s) = "
                        f"${(before - after) / len(new):.2f} each (estimate {C.TIER_COST_USD[tier_used]:.2f}); ${after:.2f} left")
        forecast_log.write(bot.run_log, C.FORECAST_LOG_DIR, a.mode, tier_used, publish)
        n, mean = bot.binary_summary()
        if n:
            # Calibration check that needs no resolutions: about 32% of tournament questions resolve Yes, so the mean
            # yes/no forecast over many questions should sit near that (a higher mean = shift BOT_BINARY_SHIFT lower).
            logger.info(f"{tournament_id}: {n} yes/no forecast(s), mean {mean:.1%} "
                        f"(tournament base rate ~{C.TARGET_YES_RATE:.0%}; shift {C.BINARY_SHIFT:+.2f})")
    if reports:
        CommitteeBot.log_report_summary(reports)
    print_run_summary_banner(reports, will_publish=publish, tournament_url=URLS.get(a.mode))


if __name__ == "__main__":
    main()
