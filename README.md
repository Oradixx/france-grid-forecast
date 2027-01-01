# France Grid Forecast

[![CI](https://github.com/Oradixx/france-grid-forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/Oradixx/france-grid-forecast/actions/workflows/ci.yml)
[![Daily pipeline](https://github.com/Oradixx/france-grid-forecast/actions/workflows/pipeline.yml/badge.svg)](https://github.com/Oradixx/france-grid-forecast/actions/workflows/pipeline.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![dbt](https://img.shields.io/badge/dbt-DuckDB-FF694B?logo=dbt&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

**Live dashboard: https://oradixx.github.io/france-grid-forecast/**

Every day, an automated pipeline downloads the latest French electricity data, tests it, forecasts
**tomorrow's national consumption hour by hour, with an 80 % interval**, and scores every past forecast
against what was really consumed, next to **RTE's official day-ahead forecast** and a naive baseline.

It runs entirely on free tools: GitHub Actions for scheduling, Parquet files on a git branch as the
data lake, dbt on DuckDB for transformations and data tests, scikit-learn for the model, GitHub Pages for
the dashboard. No cloud account, no server.

## Architecture

```mermaid
flowchart LR
    subgraph Sources
        E["éCO2mix (RTE, via ODRÉ)<br/>15-min consumption, RTE forecast, mix"]
        W["Open-Meteo (ECMWF IFS)<br/>hourly temperature, 8 cities"]
    end
    subgraph "GitHub Actions (daily)"
        I["ingest.py<br/>incremental, idempotent,<br/>retries"] --> R[("raw Parquet<br/>data branch")]
        R --> D["dbt on DuckDB<br/>staging → marts<br/>+ data tests"]
        D -->|tests pass| F["forecast tomorrow<br/>(current model + P10/P90)"]
        F --> L[("forecast log")]
        L --> S["score + dashboard"]
    end
    subgraph "GitHub Actions (weekly)"
        T["retrain + backtest"] --> G{"quality gate<br/>on 8-week holdout"}
        G -->|pass| M[("model registry")]
        T --> Q["P10/P90 models<br/>calibrated on the last year"] --> M
    end
    E --> I
    W --> I
    M --> F
    S --> P["GitHub Pages"]
```

| Step | What it does | Where |
|---|---|---|
| **Extract** | Downloads the éCO2mix history once (2012 onwards, ~25 MB), then only the last days of real-time data on each run; stores them as downloaded, partitioned by year or month. Re-running a day replaces a partition, never appends to it. | [`ingest.py`](src/gridforecast/ingest.py) |
| **Transform** | dbt models on DuckDB read the Parquet files directly: type and deduplicate the two éCO2mix datasets, aggregate to hourly, weight city temperatures into a national one. | [`dbt/models`](dbt/models) |
| **Test** | 19 dbt data tests: uniqueness, ranges, no missing hour, data freshness, and a cross-check between RTE's forecast and the measured consumption. A failure stops the run before any forecast is published. | [`schema.yml`](dbt/models/schema.yml), [`dbt/tests`](dbt/tests) |
| **Forecast** | Gradient boosting (scikit-learn) on calendar, French holidays and bridge days, temperature (hour, day mean, slow average for building inertia, gaps with last week and with two days before) and consumption lags. Two more models on the same features, trained with a quantile loss and calibrated on a year they did not see, give the P10/P90 interval. | [`features.py`](src/gridforecast/features.py), [`model.py`](src/gridforecast/model.py), [`intervals.py`](src/gridforecast/intervals.py) |
| **MLOps** | Weekly retrain on the full history, promotion only through a quality gate, registry of every version, append-only forecast log, scikit-learn version check at load time. | [`model.py`](src/gridforecast/model.py), [`forecast.py`](src/gridforecast/forecast.py) |
| **Publish** | Static dashboard (Chart.js) with the forecasts and their interval, the live track record, the backtest, the registry and the data test results. | [`site/`](site/index.html), [`site.py`](src/gridforecast/site.py) |

## Results

Mean absolute percentage error (MAPE) on hourly national consumption. The model changed in January 2027 (weather
source and two temperature features, see [#2](https://github.com/Oradixx/france-grid-forecast/pull/2)): the live
lines below are the forecasts published by the **previous** model, the others score the **current** one.

| Measure | Period | Our model | RTE day-ahead | Naive (same hour last week) |
|---|---|---|---|---|
| **Live**, previous model: forecasts published the day before | 90 days, 27 Sep - 30 Dec 2026 | **2.28 %** | 1.64 % | 6.70 % |
| Live, previous model, last 30 scored days | 28 Nov - 30 Dec 2026 | 2.58 % | 1.99 % | 7.65 % |
| Holdout: the last 8 weeks, model trained on everything before | 6 Nov 2026 - 1 Jan 2027 | 2.13 % | 1.55 % | 7.85 % |
| Backtest: trained once on 2012-2024 | 1 Jan 2025 - 1 Jan 2027, 17,542 hours | 1.87 % | not comparable (see below) | 6.42 % |
| Same backtest, real-time data only | 1 Nov 2026 - 1 Jan 2027, 1,489 hours | 2.12 % | 1.53 % | 7.99 % |

The **live** record is the number that counts; the [dashboard](https://oradixx.github.io/france-grid-forecast/)
updates it every day, with the model version of each day. RTE's official forecast stays better, which is expected
from the grid operator's own forecasting team and weather inputs. The holdout and the backtest use observed
temperatures, not weather forecasts (except for the last day, which the archive did not cover yet).

**What the change should bring live**, from replaying past days with weather forecasts issued before each of them
(95 % interval from resampling whole weeks). These are replays, not published forecasts:

| Replay | Before | After | Gain (points) | P10-P90 coverage |
|---|---|---|---|---|
| 90 forecasts issued 27 Sep - 30 Dec 2026, weather files really used | 2.31 % | 1.97 % | 0.34 (0.15 to 0.53) | 79.6 % → 78.4 % |
| 724 forecasts, 2025-2026, "before" weather rebuilt from archived forecasts | 2.25 % | 1.91 % | 0.34 (0.25 to 0.42) | 76.5 % → 78.4 % |

**80 % interval (P10-P90)**, same backtest (trained on 2012-2024, tested on the 17,542 hours from 1 January 2025
to 1 January 2027). Each bound should miss 10 % of the hours; the pinball loss scores both bounds, lower is better:

| Band | Hours inside (target 80 %) | Below P10 / above P90 | Mean width | Pinball loss |
|---|---|---|---|---|
| Quantile models, calibrated (ours) | **77.7 %** (75.4-80.1) | 10.0 % / 12.3 % | 3.2 GW (6.2 %) | 238 MW |
| Constant band around our forecast | 78.2 % (75.5-80.8) | 9.6 % / 12.2 % | 2.9 GW (5.7 %) | 226 MW |
| Naive: last week × usual weekly change | 79.7 % (75.1-84.1) | 10.4 % / 9.9 % | 10.5 GW (20.8 %) | 873 MW |

In brackets, a 95 % interval from resampling whole weeks. The table comes from a run on macOS; the dashboard shows
the run of GitHub Actions, which can differ by about a point. **Our band is a little too narrow**, mostly on the
high side. A constant band around the point forecast (its usual error ratio on the calibration year) has a lower
pinball loss, but it holds 73 % of the hours from November to March and 82 % from April to October: too narrow
when consumption is high, too wide in summer. Ours holds 78 % and 77 %, so its meaning changes less with the
season; in the coldest weather (smoothed temperature below 5 °C) it still holds only 73 %. Nothing was tuned on the
test period to improve the band. The live coverage is not measured yet: the log stores the band from its first
publication on.

## Design choices

- **No leakage by construction.** The forecast is issued on day D for the 24 hours of D+1,
  like RTE's. At that time the last complete day is D-1, so the shortest lag is 48 hours ("same hour the
  day before yesterday"), never 24. Training, backtest and prediction share one feature function, so the
  model never sees features built differently in production.
- **Published forecasts are immutable.** The log keeps what was published each day; a later re-run the
  same day cannot quietly improve the track record (it is tested). A day missed by a failed run stays
  missing (the dashboard lists it) rather than being forecast after the fact. Five days are missing in 2026:
  a column that changed type at the source (6 October), a weather API timeout (13 November), real-time data
  25 hours late (8 December), and two runs that GitHub started after midnight in Paris, so they counted for the
  next day (2 and 15 December).
- **Real issue time, not the planned one.** GitHub Actions starts scheduled runs late: the cron is set
  at 03:17 UTC, runs started between 09:00 and 10:30 UTC in October 2026 and up to 23 hours late in December. Each forecast logs when it
  was really issued (`issued_at`), and the dashboard shows it.
- **Failures explain themselves.** Each failing source is reported as a GitHub Actions annotation (the
  error and the API's answer), readable on the run page without opening the logs. When ODRÉ started
  sending a numeric column as text in October 2026, the annotation named the column on the first run.
- **Honest evaluation.** The backtest uses *observed* temperatures, so it is an optimistic bound. The live
  track record, which uses real weather forecasts, is the number that counts. Both are compared with RTE's
  day-ahead forecast and with a naive "same hour last week" baseline.
- **Relative target.** The model predicts consumption divided by its level over the last 7 available days,
  then multiplies back. It follows slow trends (efficiency, the 2022-23 energy savings) and it makes the
  model insensitive to the level gap between the two versions of RTE's data (next section). Older years
  also weigh less in training (half-life of 2 years).
- **Calibrated intervals.** P10 and P90 come from two more gradient-boosting models with the point model's
  features, relative target, hyperparameters and weights, trained with the pinball loss of their quantile.
  Each bound is then moved by what makes it miss 10 % of a year the models did not see (conformalized
  quantile regression, one tail at a time), and the models are refit on everything with those moves. Each
  tail is calibrated on its own because an 80 % coverage can hide a band that sits too high. The point model
  is untouched: the band is a separate estimate, the forecast is published without it if it is unavailable,
  and it has no gate (the backtest reports how it holds).
- **Retrain only through a gate.** Every week a candidate is trained without the last 8 weeks, scored on
  them, and promoted only if its error is below 6 % and at least 25 % below the naive baseline. Every
  candidate is kept in the registry with its scores, promoted or not. A change to the model code triggers
  a retrain on the next run (the model version carries a hash of its definition).
- **The lake is a git branch.** The `data` branch holds a single snapshot commit (raw Parquet, forecast log,
  models, reports), rewritten by each run: free, versioned by the forecast log itself, and it keeps the
  `main` history for code only. The forecast log cannot be downloaded again, so a run only replaces the
  snapshot it started from: if the branch cannot be read, or changed in the meantime, nothing is saved.

## What the data taught me

Real sources are messier than tutorials:

- **Daylight saving time.** RTE publishes one row per *local* clock time. In spring, the non-existent
  times 02:00-02:45 still get rows, stamped with the same UTC time as 03:00-03:45 (same consumption,
  different forecast value): they are dropped by checking that the local time matches the UTC timestamp.
  In autumn, the repeated hour is published only once, so one UTC hour per year has no data: it is
  interpolated, and a dbt test makes sure interpolation never happens on any other day.
- **Schema drift.** The history and real-time datasets do not share a schema: newer columns
  (offshore wind, batteries), and columns such as `ech_comm_allemagne_belgique` that are text in one and
  integers in the other. Staging reads files by column name and casts every measure explicitly.
- **Granularity changes.** Consumption is published every 30 minutes in the history and every 15 minutes
  in real time; the hourly mean and a `n_points` column keep both comparable.
- **Two versions of the truth.** RTE publishes consumption in real time, then replaces it months later
  with consolidated and definitive values, which sit **2 to 3 % higher**. RTE's own day-ahead forecast is
  biased by -2.1 % against the consolidated history but only +0.3 % against real-time data: it targets the
  real-time version. Scoring it against consolidated data made it look worse than my first model; the
  comparison is now only made on real-time data, and the live scores freeze the measured value the day it
  is first published.
- **Quantile boosting is over-confident.** With the point model's settings, the raw P10 and P90 models held
  64 % of the hours of a year they had not seen, not 80 %: the trees fit the training hours more tightly than
  new ones. Early stopping did not help: scikit-learn checks it on a random 10 % of the training hours, which
  sit next to training hours and look just as easy, and it never stopped before the 600 iterations. Calibrating
  each bound on a held-out year fixed most of it; tuning the trees on 2024 did not.
- **Errors come in runs.** Whether an hour falls outside the band depends on the hours before it (a cold spell,
  a holiday week): the daily miss rate stays correlated for 2 to 3 days. 17,500 hours are therefore far fewer
  independent observations, and a binomial interval for the coverage (±0.7 points) is about four times too
  narrow; resampling whole weeks gives ±2.5.
- **One weather provider, two weather models.** The model learns from Open-Meteo's archive, which is ECMWF's IFS
  model in recent years (the same values, hour for hour, in late 2026). By default, the forecast API mixes finer models instead (AROME, ICON), 0.8 °C
  warmer than the archive on the same past hours, up to 1.3 °C in the evening. Production therefore compared a warm
  tomorrow with a cooler last week, which the model never saw in training. Since January 2027 the forecast is asked
  from IFS too. Alone, this fix did not improve the previous model (0.02 points, -0.05 to 0.09, over 724 days): the
  warmer weather happened to offset its bias. It is needed by the features that compare temperatures.
- **A hole must fail, not fall back.** Staging fills an hour missing from today's weather forecast with an older
  one. An incomplete download now stops the run instead.
- **Revisions.** Recent real-time values are revised and months move from "real time" to "consolidated"
  to "definitive": staging keeps the most final version of each timestamp.

## Run it locally

```bash
git clone https://github.com/Oradixx/france-grid-forecast && cd france-grid-forecast
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest                       # tests on a frozen sample of real data (tests/fixtures), no network

gridforecast ingest          # first run: whole history, ~10 minutes (weather API pacing)
(cd dbt && dbt build --profiles-dir .)
gridforecast backtest && gridforecast train && gridforecast train-intervals
gridforecast predict && gridforecast evaluate
gridforecast site --out public && python -m http.server -d public
```

The lake goes to `./lake` and the warehouse to `./warehouse.duckdb` (override with `GRID_LAKE` and
`GRID_WAREHOUSE`).

## Structure

```
├── src/gridforecast/   # ingest, features, model, intervals, forecast, site, CLI
├── dbt/                # staging and mart models, seed (cities and weights), data tests
├── site/               # dashboard page
├── tests/              # pytest + fixture lake built from real éCO2mix data
└── .github/            # CI, daily pipeline, weekly retrain, lake checkout/save actions
```

## Data and licences

- **éCO2mix** national data by RTE, published on [ODRÉ](https://odre.opendatasoft.com/) under the
  Licence Ouverte 2.0: [real time](https://www.data.gouv.fr/datasets/donnees-eco2mix-nationales-temps-reel-1),
  [consolidated and definitive](https://www.data.gouv.fr/datasets/donnees-eco2mix-nationales-consolidees-et-definitives).
- **Weather** from [Open-Meteo](https://open-meteo.com/) (free API for non-commercial use, data under
  CC BY 4.0).
- Code under the MIT licence. A personal project, not affiliated with RTE.
