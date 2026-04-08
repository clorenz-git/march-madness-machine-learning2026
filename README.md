# March Madness ML

A small end-to-end project for building NCAA men's tournament matchup features, training a prediction model, and generating a bracket that is optimized for winning a pool instead of just maximizing expected points.

The project does three main things:

1. Builds season-level team features from regular season and tournament data.
2. Trains a matchup model from historical NCAA tournament results.
3. Simulates a bracket pool and recommends a bracket strategy based on pool size.

## Why this project is fun

The bracket optimizer is not just trying to predict the "best" teams. It is trying to answer a better pool question:

"What bracket gives me the best chance to finish first against a room full of human opponents?"

That means it balances team strength with leverage, chalk bias, and a little controlled chaos for larger pools.

## Repo layout

```text
src/
  march_madness_ml/
    data.py
    features.py
    modeling.py
    bracket.py
    pipeline.py
  run_bracket_pipeline.py
  benchmark_models.py
  inspect_candidate_brackets.py
  debug_bracket_pipeline.py
scripts/
notebooks/
data/
  raw/         # local only, not tracked
  processed/   # generated outputs
models/        # generated model artifacts
reports/       # generated bracket outputs
```

## Data

This project expects Kaggle March Machine Learning Mania style CSVs under `data/raw/`.

Core required men's files:

- `MTeams.csv`
- `MRegularSeasonCompactResults.csv`
- `MNCAATourneyCompactResults.csv`
- `MNCAATourneySeeds.csv`
- `MNCAATourneySlots.csv`
- `MSeasons.csv`

Optional files such as detailed box scores, Massey ordinals, conference assignments, and conference tournament results will improve the feature set when available.

The raw data is intentionally ignored by Git so the public repo stays lightweight and avoids redistributing dataset files.

## Quick start

### 1. Create an environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### 2. Add raw data

Put the required Kaggle CSVs in:

```text
data/raw/
```

### 3. Run the full pipeline

```bash
python3 src/run_bracket_pipeline.py --season 2026 --pool-size 16 --simulations 5000
```

Generated outputs will land in:

- `data/processed/`
- `models/`
- `reports/`

## Example commands

Run the full pipeline:

```bash
python3 src/run_bracket_pipeline.py --season 2026 --pool-size 16 --simulations 5000
```

Inspect candidate bracket profiles:

```bash
python3 src/inspect_candidate_brackets.py --season 2026 --pool-size 16
```

Debug the pipeline step by step:

```bash
python3 src/debug_bracket_pipeline.py --season 2026 --pool-size 16 --simulations 100
```

Benchmark model options:

```bash
python3 src/benchmark_models.py
```

## Modeling notes

- The training set is built from historical NCAA tournament matchups.
- Cross-validation is grouped by season to avoid leaking information across years.
- The optimizer evaluates candidate bracket styles by simulated pool win rate, not just average score.
- Optional LightGBM support is included, with CPU fallback if GPU execution is unavailable.

## Public repo checklist

This repo is set up so you can safely publish the code, but a couple things are still personal decisions:

- Choose a license before publishing if you want others to reuse the code.
- Keep `data/raw/`, `data/processed/`, `models/`, and `reports/` out of the public repo.
- If you want a cleaner first commit, initialize a new Git repo and commit only the source, notebooks, scripts, README, packaging files, and dependency files.

