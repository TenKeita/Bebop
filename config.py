"""Bot configuration: committees, research, aggregation, calibration and budget settings (env vars override).

Evidence used:
  * Metaculus FutureEval model leaderboard (data 2026-09-04, same scaffold for every model): Claude Opus 5 High 15.41,
    Claude Fable 5 High 13.77, Claude Opus 4.8 High 12.97, Gemini 3.6 Flash 12.70, GPT-5.5 Instant 12.66, GPT-5.6 Sol
    High 12.45, o3 11.73, Claude Sonnet 5 11.18, Grok 4.5 High 10.24 (peer score vs GPT-4o = 0).
  * "AI Forecasting in 2026: What 11 Analyses Say": frontier models dominate; 3-7 diverse models; capping helps;
    explicit base rates; agentic search beats one-shot; template numeric handling weak; winners ~$1.40/question.
  * Metaculus's public Q1-2025 tournament file, tested out of sample on 2026-11-12 (see aggregation.py):
      - companions matter: the same anchor scored 1,738 with four good companions and 1,125 with four weak ones,
        and the "best" model of one half-season was rank 35 in the next -> strong, DIFFERENT companions, and only a
        mild extra weight (2) for the anchor; Grok (weakest on the leaderboard) and the duplicate Gemini Flash are out;
      - every bot over-predicted Yes -> BINARY_SHIFT; number ranges were too narrow -> NUMERIC_FLAT_WEIGHT.
  * market_prior.py backtest (2026-11-12): on price questions the market-data baseline beat the average bot on 10 of
    11 yes/no questions (+25 peer points each) and was well calibrated on 77 number questions -> MARKET_PRIOR_*.
  * Metaculus's Summer 2026 results + bot-maker survey and the current leaderboard (read 2026-12-25): Claude Opus 5 High
    15.92 is the best AI (Fable 5 High 15.63 at twice the price, GPT-5.6 Sol High 11.79, Gemini 3.1 Pro High 11.78), so
    its successor of the same price, Claude Opus 5.6 High, is the anchor. Good scores went with frontier models in the
    supporting roles (r 0.54), cost per question (0.51), reading web pages directly (0.43), 2-5 research sources (0.42)
    and answering every question (0.40); Perplexity (-0.11), Exa (-0.22) and extremising (-0.26) did not help. Hence:
    source_pages.py, the search engines of OpenAI and Google instead of Perplexity, a second look on disagreement,
    and a budget that is spread over the whole round so that no question is missed.
Model IDs and prices are OpenRouter's (checked 2026-12-25; the bot re-checks the IDs at start-up and replaces missing
models with cheaper-tier ones). TIER_COST_USD are estimates; main.py logs the real cost per question of every run.
"""
from __future__ import annotations

import os

OR = "openrouter/"


def M(model: str, weight: float = 1.0, effort: str | None = None) -> dict:
    """A committee member: OpenRouter model, aggregation weight, reasoning effort (None = model default)."""
    return {"model": OR + model, "weight": float(weight), "reasoning_effort": effort}


OPUS, SOL = "anthropic/claude-opus-5.6", "openai/gpt-6.2-sol"
TIERS: dict[str, list[dict]] = {
    "premium": [M(OPUS, 2, "high"), M(OPUS, 1, "high"), M(SOL, 1, "high"), M("google/gemini-4-argon", 1, "high")],
    "standard": [M(OPUS, 2, "high"), M(SOL, 1, "high"), M("google/gemini-4-argon", 1, "high")],
    "balanced": [M(OPUS, 2, "high"), M(SOL, 1, "high"), M("google/gemini-4-hydrogen", 1, "high")],
    "lean": [M(OPUS, 2, "medium"), M(SOL, 1, "medium"), M("google/gemini-3.8-flash", 1)],
    "minimal": [M(SOL, 1, "medium"), M("google/gemini-3.8-flash", 1), M("openai/gpt-6.1-terra", 1)],
}
TIER_COST_USD = {"premium": 1.10, "standard": 0.70, "balanced": 0.47, "lean": 0.25, "minimal": 0.10}
CHEAPEST_TIER = "minimal"


def R(model: str, effort: str | None = None) -> dict:
    """A research model that uses its provider's OWN web search (OpenRouter plugin, engine "native")."""
    return {"model": OR + model, "reasoning_effort": effort, "web": "native"}


# Research: the pages named in the question (source_pages.py) + AskNews when its credentials exist + two researchers with
# two different search engines (OpenAI: current status and news; Google: base rates) + a follow-up on what is missing.
NEWS_RESEARCHER = {"premium": R(OPUS, "medium"), "standard": R(SOL, "medium"), "balanced": R(SOL, "low"),
                   "lean": R("openai/gpt-6.1-terra", "low"), "minimal": R("openai/gpt-6.1-terra", "low")}
OUTSIDE_VIEW_RESEARCHER = {"premium": R("google/gemini-4-argon"), "standard": R("google/gemini-4-hydrogen"),
                           "balanced": R("google/gemini-4-hydrogen"), "lean": R("google/gemini-3.8-flash"),
                           "minimal": R("google/gemini-3.8-flash")}
FOLLOWUP_PLANNER = OR + "google/gemini-3.8-flash"   # names the 1-2 facts that would most change the forecast
FOLLOWUP_SEARCHER = R("openai/gpt-6.1-terra", "low")
PARSER = OR + "openai/gpt-6.1-terra"               # turns free-text answers into structured forecasts (cheap, reliable)
REVIEWER = {t: M(OPUS, 1, "high") | {"web": "native"} for t in ("premium", "standard", "balanced")}  # second look (below)


def env_str(name: str, default: str) -> str:
    v = os.getenv(name)
    return v if v not in (None, "") else default


def env_float(name: str, default: float) -> float:
    try:
        v = os.getenv(name)
        return float(v) if v not in (None, "") else default
    except (TypeError, ValueError):
        return default


def env_bool(name: str, default: bool) -> bool:
    return env_str(name, "true" if default else "false").strip().lower() in ("true", "1", "yes", "on")


TIER_MAIN = env_str("BOT_TIER_MAIN", "balanced")           # main seasonal tournament
TIER_MINIBENCH = env_str("BOT_TIER_MINIBENCH", "balanced")  # MiniBench (decides credit top-ups) + test questions

# --- yes/no questions
AGGREGATOR = env_str("BOT_AGGREGATOR", "logodds_mean")      # or "weighted_median"
BINARY_SHIFT = env_float("BOT_BINARY_SHIFT", -0.30)         # log-odds; < 0 lowers every Yes forecast (see aggregation.py)
BINARY_SLOPE = env_float("BOT_BINARY_SLOPE", 1.0)           # > 1 extremises; 1.0 = off
CLIP_LOW, CLIP_HIGH = env_float("BOT_CLIP_LOW", 0.02), env_float("BOT_CLIP_HIGH", 0.98)
TARGET_YES_RATE = 0.32                                      # 30% (Q1 2025) and 33% (Spring 2026) resolved Yes; the
                                                            # run summary prints our mean forecast next to it
# --- number and date questions
NUMERIC_FLAT_WEIGHT = env_float("BOT_NUMERIC_FLAT_WEIGHT", 0.15)
NUMERIC_TAIL = env_float("BOT_NUMERIC_TAIL", 0.05)          # mass the flat part leaves outside each OPEN bound

# --- market-data prior for price questions (market_prior.py, market_question.py)
MARKET_PRIOR = env_bool("BOT_MARKET_PRIOR", True)
MARKET_PRIOR_WEIGHT_RULE = env_float("BOT_MARKET_PRIOR_WEIGHT_RULE", 0.80)   # recognised recurring families
MARKET_PRIOR_WEIGHT_LLM = env_float("BOT_MARKET_PRIOR_WEIGHT_LLM", 0.50)     # parsed by the language model
MARKET_PRIOR_LLM = env_bool("BOT_MARKET_PRIOR_LLM", True)                    # allow the model-based parser

RESEARCH_FOLLOWUP = env_bool("BOT_RESEARCH_FOLLOWUP", True)
SOURCE_PAGES = env_bool("BOT_SOURCE_PAGES", True)           # open the links in the resolution criteria
REVIEW_SPREAD = env_float("BOT_REVIEW_SPREAD", 0.25)        # yes/no runs further apart than this get a second look
REVIEW_WEIGHT = env_float("BOT_REVIEW_WEIGHT", 0.50)        # weight of that second look in the final log-odds

# --- which tournaments, and money
MAIN_SEASON = env_bool("BOT_MAIN_SEASON", False)            # the $50k season; OFF until the sponsored credits exist
MAIN_TOURNAMENT = env_str("BOT_MAIN_TOURNAMENT", "spring-futureeval-2027")
MINIBENCH = env_bool("BOT_MINIBENCH", True)
TEST_MAX_QUESTIONS = int(env_float("BOT_TEST_MAX_QUESTIONS", 3))   # a test run costs money too
SPREAD_BUDGET = env_bool("BOT_SPREAD_BUDGET", True)         # own money: spread what is left over the round's questions
BUDGET_START = env_str("BOT_BUDGET_START", "2027-01-11")    # first day of the MiniBench round
BUDGET_DAYS = env_float("BOT_BUDGET_DAYS", 12)              # days over which its questions appear
BUDGET_QUESTIONS = env_float("BOT_BUDGET_QUESTIONS", 60)
SOFT_FLOOR_USD = env_float("BOT_SOFT_FLOOR_USD", 15.0)      # without SPREAD_BUDGET: below this, the cheapest tier
HARD_FLOOR_USD = env_float("BOT_HARD_FLOOR_USD", 0.6)       # below: forecast nothing (a call needs ~$0.40 of cover)
MAX_TOKENS = int(env_float("BOT_MAX_TOKENS", 20000))        # thinking + answer; too low = empty answers
LLM_TIMEOUT_S = env_float("BOT_LLM_TIMEOUT_S", 420.0)
FORECAST_LOG_DIR = env_str("BOT_FORECAST_LOG_DIR", "forecast_log")   # one JSON line per question (uploaded as an artifact)
