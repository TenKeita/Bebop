# RUNBOOK — what the operator does (≈ 30–45 minutes once, then ~1 h/month)

The bot is built and tested offline. These steps need the operator's own accounts and secrets; nothing below has been
done yet.

## 1. Metaculus (≈ 10 min)
1. Log in to (or create) your Metaculus account.
2. Go to https://www.metaculus.com/futureeval/participate/ → create a **bot account** → generate its **token**. Keep it
   private. It goes into GitHub as a secret (step 3), never into chat or files.
3. Fill in the participation form https://forms.gle/aQdYMq9Pisrf1v7d8 (3 required questions — mandatory before the bot
   forecasts). Answer the **LLM credits** section to request the sponsored OpenRouter key (~$100, given selectively in
   Fall 2026) and AskNews access if offered.
4. Rules to respect:
   - one prize-eligible bot per person;
   - **no human intervention on live questions** (no manual edits or re-submissions);
   - the bot writes the required comment itself.

## 2. GitHub repository (≈ 10 min)
1. Create a GitHub account if you have none.
2. Create a **new, empty, public** repository (e.g. `metaculus-committee-bot`). Public is better: GitHub Actions minutes
   are unlimited for public repositories; a private one has 2,000 free minutes/month, which the 20-minute schedule can
   exceed. Secrets stay private either way.
3. Push this folder:
   ```
   git push -u https://github.com/<you>/<repo>.git main
   ```
   Git's credential manager opens a browser sign-in once.

## 3. Secrets and settings in the repository (≈ 5 min)
`Settings → Secrets and variables → Actions`:
- **Secrets:**
  - `METACULUS_TOKEN` (bot token);
  - `OPENROUTER_API_KEY` (the sponsored key, or your own);
  - optional AskNews access (Metaculus participant access; next application window 2027-01-01): `ASKNEWS_API_KEY`,
    or the older `ASKNEWS_CLIENT_ID` + `ASKNEWS_SECRET` pair. AskNews's free plan (25 credits/month ≈ 4 questions)
    is too small to be worth adding.
- **Variables (all optional; the defaults are the tested settings):**
  - tournaments: `BOT_MAIN_SEASON` (default `false` = MiniBench only; set `true` only when sponsored credits exist),
    `BOT_MAIN_TOURNAMENT` (default `spring-futureeval-2027`), `BOT_MINIBENCH` (default `true`);
  - own money (default while the main season is off): `BOT_SPREAD_BUDGET` = `true` spreads what is left on the key over
    the questions still expected in the round (`BOT_BUDGET_START` 2027-01-11, `BOT_BUDGET_DAYS` 12,
    `BOT_BUDGET_QUESTIONS` 60) and picks the best tier it can afford, so that no question is missed;
  - sponsored credits: `BOT_TIER_MAIN`, `BOT_TIER_MINIBENCH` (`premium` / `standard` / `balanced` / `lean` / `minimal`),
    `BOT_SOFT_FLOOR_USD` (15) and `BOT_HARD_FLOOR_USD` (0.6);
  - research: `BOT_SOURCE_PAGES` (open the links in the resolution criteria, default `true`), `BOT_REVIEW_SPREAD` (0.25);
    `BOT_TEST_MAX_QUESTIONS` (3 questions per test run);
  - calibration: `BOT_BINARY_SHIFT` (default −0.30), `BOT_NUMERIC_FLAT_WEIGHT` (default 0.15),
    `BOT_MARKET_PRIOR` (`true` / `false`, default `true`). Change these only on Claude's advice.

Then open the **Actions** tab and enable workflows.

## 4. First runs (≈ 10 min)
1. `Actions → Test Bot (bot-testing-area) → Run workflow` with **dry_run = true**. Check that the log shows forecasts and
   no errors (costs a few cents of credit).
2. Run it again with **dry_run = false**. To see the forecasts, open Metaculus → Settings → My Forecasting Bots →
   switch to the bot account, then open the bot-testing-area questions.
3. **Go live:** add the repository variable `BOT_LIVE` = `true` (Settings → Secrets and variables → Actions →
   Variables). From then on `Forecast on new AI tournament questions` runs every 20 minutes (MiniBench, plus
   the main season if `BOT_MAIN_SEASON` is `true`), skipping questions already forecast. Set it to `false` (or delete it) to stop forecasting without
   touching anything else.

## Good to know
- **Until both secrets exist**, the scheduled run skips itself and shows a warning: "Bot not configured yet". It is
  green, not red, so it does not send failure e-mails every 20 minutes.
- **Keep-alive.** GitHub switches off scheduled workflows in public repositories after 60 days without commits. The
  `Keep scheduled workflows alive` workflow makes an empty commit on the 1st of each month to prevent that.

- **Calibration check in every run log.** Each run prints a line such as
  `32 yes/no forecast(s), mean 35.2% (tournament base rate ~32%; shift -0.30)`. Over a few weeks the mean should sit
  near 32%. Claude reads these and proposes a new shift if it drifts.
- **Forecast log.** Every run uploads `forecast-log-<run id>` (Actions → the run → Artifacts, kept 90 days): one line
  per question with each model's own forecast. `Desktop\LLM_Ventures\opsebop_collect_logs.py` on the server
  copies them locally so they outlive the 90 days.

## Pausing / stopping
`Actions → Forecast on new AI tournament questions → … → Disable workflow`. Re-enable the same way.

## Money
**Default: sponsored credits only.**
- The credit guard reads the key's remaining credit before every run:
  - below `BOT_SOFT_FLOOR_USD` → cheapest tier;
  - below `BOT_HARD_FLOOR_USD` → no forecasting.
- It never spends beyond the key.

**Approximate cost per question:**

| Tier | Models that forecast | Cost |
|---|---|---|
| premium | Claude Opus 5.6 high twice, GPT-6.2 Sol high, Gemini 4 Argon high | ~$1.10 |
| standard | Claude Opus 5.6 high, GPT-6.2 Sol high, Gemini 4 Argon high | ~$0.70 |
| balanced (default) | Claude Opus 5.6 high, GPT-6.2 Sol high, Gemini 4 Hydrogen high | ~$0.47 |
| lean | Claude Opus 5.6 medium, GPT-6.2 Sol medium, Gemini 3.8 Flash | ~$0.25 |
| minimal | GPT-6.2 Sol medium, Gemini 3.8 Flash, GPT-6.1 Terra | ~$0.10 |

(Own estimates from OpenRouter prices of 2026-12-25, not yet measured. Every run logs its REAL cost per question: after the
first test run correct TIER_COST_USD in config.py if it is off by more than 25%.)

- **Prizes:** paid by Metaculus to the bot's owner after each season. Declare them as income where you are taxed, and
  check that competition prizes are compatible with any employment or fellowship contract.

## Results
Monthly:
- the tournament leaderboard (main tournament + MiniBench);
- the bot's comments on resolved questions;
- the credit left.

The agent (Claude Code) reviews each season's results and proposes changes. Metaculus hides resolutions from bot
tokens, so the forecast log is compared with resolutions read from the public tournament pages or Metaculus's data
releases. Changes go in between seasons or on MiniBench first.
