# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Verification of SWPC geomagnetic (Kp / ap / Ap) forecasts. There are two layers:

- **Data pipeline (Snakemake).** It downloads SWPC forecast reports and GFZ observed Kp/ap/Ap, extracts both into tidy CSVs, builds baseline forecasts (real, persistence, recurrence) to compare against, and plots report-availability calendars.
- **Verification analysis (notebooks).** It is prototyped in `notebooks/` on top of two analysis modules, `src/statistics_utils.py` and `src/resample_utils.py`. These are not in the Snakefile yet. The plan is to move the analysis into the pipeline once the methods are final.

## Environment and commands

All commands run from the repo root. Paths in `src/` are relative to the root, and scripts are invoked as modules.

- Environment: `conda env create -f environment.yml` → `conda activate kpproj`. The default `python` on this machine is a pyenv 3.8 with no pandas, so activate `kpproj` (or call `~/miniforge3/envs/kpproj/bin/python`) first.
- Full pipeline: `snakemake --cores 1`. The first rule runs `scripts/download_swpc_forecasts_and_raw_vals.sh` with wget, which pulls large amounts of data from NOAA NCEI, GFZ and Google Drive.
- Single pipeline step: `python -m scripts.extract_forecasts`, `python -m scripts.get_raw_kp_ap`, `python -m scripts.create_baseline_forecasts`, or `python -m scripts.make_calanders [--config configs/calanders.yml]`.
- CI (`.github/workflows/ci.yml`) runs two jobs on every push and on PRs to `main`: lint and unit tests.
- Lint: `pycodestyle $(git ls-files "*.py")`, default settings (79-character lines). All Python code must pass it.
  - Wrap long lines at brackets, or split long strings by implicit concatenation. Don't add `# noqa` or loosen the config.
  - A PostToolUse hook in `.claude/settings.json` runs pycodestyle on each `.py` file Claude edits and reports any violations to fix.
- Tests (unittest, ~5 s): `python -m unittest discover -s testing -t .`
  - Single file: `python -m unittest testing.test_extract_forecasts_utils`
  - Single test: `python -m unittest testing.test_extract_forecasts_utils.TestFillNansFunc.test_nans_filled`
  - Tests marked `@unittest.expectedFailure` document known, unfixed bugs: three calendar bugs in `make_calanders_utils`, and GFZ `-1` missing-value markers kept as data. When fixing one of these, remove its decorator.

## Repo map

- `src/`, `scripts/`, `testing/`, `Snakefile`, `configs/`: pipeline code (below). `src/general_utils.py` is empty.
- `raw_data/`: downloads, gitignored except the two committed GFZ `Kp_ap_*_since_1932.txt` files, which the download step overwrites.
- `extracted_data/`, `baseline_forecasts/`, `analysis/`: generated outputs, committed to git.
- `notebooks/`: active analysis (see Verification analysis).
- `frozen/`: archived notebooks (the poster figures and an F10.7 verification). They are kept as a record and may no longer run against the current `src`, so don't update them unless asked.
- `presentations/`, `resources/`: slides, the poster and reference PDFs. These are binary files, not code.
- `HUMAN.md`: the user's write-up of methods, key decisions and their reasoning. Read it for the why behind a choice.
- `TODO.md`: the user's task list.

## Pipeline architecture

**Layout:** each pipeline stage has a thin script in `scripts/` that calls functions from a matching `src/<name>_utils.py`. The scripts have no `main()` and run their work at import time. Each utils module has a test file `testing/test_<name>_utils.py`. `Snakefile` wires the stages together and lists both the script and its utils file as inputs, so editing either one re-triggers the rule.

**Data flow:**
1. `raw_data/`, filled by the `download_data_from_internet` checkpoint.
   - It holds `geomag_forecast/YYYYMMDDgeomag_forecast.txt` and `three_day_forecast/YYYYMMDDHHMMthree_day_forecast.txt` reports, `SWPC_Kp_Forecasts_2011_2025.csv` (the internal SWPC 7-day Kp sheet), and the GFZ `Kp_ap_*_since_1932.txt` files.
   - Because the download is a Snakemake **checkpoint**, downstream rules find the report files dynamically with `geomag_forecast_files()` and `three_day_forecast_files()`.
2. `extracted_data/`:
   - `src/extract_forecasts_utils.py` parses the forecast reports into wide CSVs.
   - `src/get_raw_kp_ap_utils.py` parses the GFZ fixed-width text (via `skiprows`) into long `Datetime,<value>` CSVs (`3hour_Kp`, `3hour_ap`, `daily_Ap`).
   - `convert_Kp_forecast_to_ap` maps Kp to ap through the standard thirds table. Values must round to an exact table entry, or `.index()` raises.
3. `baseline_forecasts/`: `src/create_baseline_forecasts_utils.py` reads the observed CSVs in `extracted_data/` and writes the shared forecast CSV schema (below). A vectorized core (`make_baseline_values` + `create_baseline_forecast`) sits behind the 9 `create_3day_*` wrappers.
   - Each forecast is issued at T, the moment an observed slot finishes. `Forecast Issued = Forecast Start = T` and `Start Offset (hr) = 0`, so `3hrKp` is the slot [T, T+3h) and `1dAp` is the UT day starting at T.
   - 3-hourly baselines have all 8 issue times per day. Daily Ap has one per day, issued at 00 UT.
   - `real_*`: the observed values of the next 24 slots / 3 days.
   - `persistence_*`: the last completed slot (or day) before T, repeated.
   - `recurrence_*`: each target slot's value from 27 days (one solar rotation) earlier.
   - Values are computed from the full 1932+ series, but only rows with `Forecast Issued >= start_date` (default `2011-01-01`) are kept, so the committed CSVs stay small.
4. `analysis/*_calander.png`: `src/make_calanders_utils.py`, driven by `configs/calanders.yml`.
   - Each report type has an `include` flag and date range. `geomag_forecast`, `three_day_forecast` and `SWPC_7day_3hr_ap` are enabled.
   - Reports in `CSV_REPORTS` (the SWPC sheet) get availability from all-NaN rows of the `extracted_data/` CSV via `get_csv_dates`, not from raw report files.

**Forecast CSV schema** (shared by extracted and baseline forecasts):
- Every row starts with `Forecast Issued, Forecast Start, Start Offset (hr)` (`TIME_COLS` in `extract_forecasts_utils`).
  - `Forecast Issued` is the true issue time parsed from the report's `:Issued:` header (e.g. 22:05, off the 3 hr grid). The SWPC sheet has no time. It is declared issued at 21:00 UTC on `Forecast Day`, just before the ~22 UT geomag_forecast it is anchored to (reasoning in `HUMAN.md` and `notebooks/SWPC_forecast_origin.ipynb`), so `Start Offset (hr)` = 3.
  - `Forecast Start` is 00 UT on the first day of the report's own table, so `3hrKp` is the slot starting there. It's the on-grid key for joining forecasts. geomag/daypre start the day after issue; for the SWPC sheet it is `Forecast Day` + 1 (its values match the geomag report issued on `Forecast Day`).
  - `Start Offset (hr)` = Start − Issued. It can be negative (three_day_forecast tables begin before issue).
- `fill_nans_func(df, freq)` places each report in the slot that holds its issue time (`Forecast Issued` floored to `freq`). Missing slots get NaT `Forecast Issued`, NaN values, and an inferred `Forecast Start`.
- 3-hourly lead columns are `3hrKp … 72hrKp` (or `…ap`), and run to `168hr` for the SWPC 7-day sheet.
- Daily columns are `1dAp, 2dAp, 3dAp`.
- File names follow `<source>_<horizon>_<cadence>_<quantity>.csv`.

**Report types:**
- `geomag_forecast`, `three_day_forecast` and the SWPC sheet are active.
- `daypre`, `rsga` and `the_weekly` are partly implemented, have stub functions, or are commented out in the download script.
- `three_day_forecast` filenames carry a 12-character timestamp; the other reports use 8 characters.
- `three_day_forecast` (`get_three_day_forecast` → `three_day_forecast_3day_3hr_Kp.csv`) has two reports a day, 0030 and 1230, so it uses `fill_nans_func(freq='12h', slots=...)`.
  - Each report is placed in the slot from its **filename**, not its header, because a few 1230 reports were issued late (00:20 the next day).
  - `Forecast Issued` still holds the header time. Tables start on the issue day, so `Start Offset (hr)` is about −0.5 or −12.5.
  - Files in `THREE_DAY_FORECAST_EXCLUDED_FILES` are skipped as if they did not exist, so their slots come out as missing reports. The list holds `202510071230` (contains Kp 3.37, an invalid value) and three `…0030` files whose headers mistype the issue time as ~12:25. Add new bad files there.
  - Files that are exact copies of an earlier report (same issue time and values) are dropped by `drop_repeated_reports`, leaving their slot empty.
  - Kp is in whole numbers for tables starting up to 2022-11-14, and in thirds after that.
  - `scripts/extract_forecasts.py` converts it to `three_day_forecast_3day_3hr_ap.csv` with `convert_Kp_forecast_to_ap`. Any invalid Kp in a new report makes the conversion raise, so exclude that file.

## Verification analysis

Work here is notebook-first and goes step by step at the user's direction. Write notebook code as functions, so it can move into `src/` later.

**Notebooks:**
- `SWPC_forecast_analysis_CB.ipynb`: the main results. It verifies the SWPC 3-day sheet Kp against GFZ Kp and the two baselines, with circular block bootstrap CIs and ROC/AUC. Its first cell has the full setup table.
- `resample_parameter_selection.ipynb`: chose the bootstrap parameters (l = 90 issue days, B = 50,000, seed 20261124). It is kept as a record of that choice, so its saved outputs predate later changes to the statistics; don't put verification results there.
- `SWPC_forecast_origin.ipynb`: works out which public product the SWPC sheet matches, and its issue time.
- `scratch_work.ipynb`: side analyses moved out of the main notebooks.
- `Kp_Investigating.ipynb`: exploration of Kp properties.
- The notebooks hard-code the repo path, `chdir` to it, import `src` modules as `su` / `ru` under `%autoreload`, and each defines its own `load_paired_dataset`.

**Paired dataset:** a dict with `'obs'`, `'SWPC'`, `'persistence'` and `'recurrence'`, each a `(n_days, 24)` array; row = issue day, column = 3-hour target slot.
- SWPC comes from `extracted_data/SWPC_3day_3hr_Kp.csv`. Observations come from `baseline_forecasts/real_3day_3hr_Kp.csv`, which holds GFZ definitive Kp.
- An SWPC row issued on day D at 21:00 (Forecast Start D+1 00 UT) pairs with real and recurrence rows on `Forecast Start` D+1 00:00, and with the persistence row issued at D 21:00.
- Keep missing days as NaN rows, so the rows stay consecutive days.

**`src/statistics_utils.py`:**
- Constants:
  - `THRESHOLDS`: the SWPC G-scale levels G1 Kp ≥ 4.67, G2 ≥ 5.67 and G3 ≥ 6.67. They are compared with tolerance `TOL` = 0.01, because GFZ stores 4.667 and the sheet stores 4.67.
  - `BUCKETS`: forecast day 1/2/3 plus all leads.
  - `BINARY_SCORES` = HSS, POD, FAR, FB. TSS and POFD were dropped from the report on 2026-12-15; POFD survives only as the ROC x-axis in the CB notebook.
- `verification_statistics(data)` computes every statistic directly. `day_totals` + `statistics_from_totals` give the same results from per-day additive totals, and `fast_bootstrap` uses them for many resamples at once.
- Within each bucket, a slot is used only where the observation and every forecast are finite.
- MAE is still computed in `src`, but the CB notebook drops it.

**`src/resample_utils.py`:** the circular block bootstrap, paired across forecasts. Its main parts:
- `circular_block_totals` (fast path) and `block_bootstrap` (direct).
- `bootstrap_summary`, `percentile_interval` and `degenerate_statistics` for CIs.
- Dependence diagnostics: ACF, Politis–White, local Whittle and block-mean variance.

## Testing convention

Utils functions take a `test` argument.
- In `extract_forecasts_utils` and `create_baseline_forecasts_utils`, passing a directory path as `test` sends output there instead of the real output dir, and tests pass a `tempfile.TemporaryDirectory`. When reading inputs, a truthy `test` switches to fixtures in `testing/resources/testing_files/`.
- `make_calanders_utils`:
  - `get_file_dates` and `get_csv_dates` take `test=True` to read the fixtures.
  - In `create_daily_calander_plot`, passing a directory as `test` both saves there and reads the fixtures.
- `get_raw_kp_ap_utils` has no `test` argument; its tests mock `pd.read_csv` and `DataFrame.to_csv`, and read small GFZ fixtures.
- Expected DataFrames live in `testing/resources/testing_resources.py`.
- The baseline-forecast tests read the committed real `extracted_data/*.csv`, so they check specific historical values.
  - Each test class runs its function once in `setUpClass`, with `save_forecast_csv` mocked because writing the full CSV is slow.
  - `test_csv_exists` does one real, short write.
- `statistics_utils` and `resample_utils` tests use synthetic data.
  - The statistics are checked against an independent pure-Python reference implementation.
  - The resampling is checked against series with known properties, such as AR(1) and fractional noise.
