# bertsheep

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository state

This began as a 2023 research project (transferred from GitLab) and has been rewritten into `src/bertsheep/`, which is now the whole codebase — the legacy root-level `model.py`, `run_ddp.py` and `modules/` were deleted in the "rm old code" commit, along with the committed W&B key and the legacy outputs (`model_preds/`, `data/target_counts.csv`). Read them in history (`git show 2952342^:model.py`) if you need prior art for a port; don't restore them.

`README.md` is deliberately short (description, report link, Running, Setup). The experimental design, data, methods and results live in the hand-written report `docs/index.html`, served by GitHub Pages from `docs/`. Its numbers and tables are transcribed from `out/experiments/` and `out/tuning/`, so update them by hand after a rerun — don't treat a mismatch with a fresh run as a bug to fix in the code.

## Commands

The project uses `uv` (Python 3.14, `uv_build` backend, src layout).

```bash
uv sync                      # create/refresh .venv from uv.lock
uv run bertsheep EGFR --train             # full run: tune, then the arm x distribution x seed grid (resumable)
uv run bertsheep EGFR --train --arms pretrained --seeds 3   # smoke run; its rows count towards the grid
uv run bertsheep EGFR --results           # arm comparisons + Question 1/2 figures from the results CSV
uv run bertsheep EGFR --mutation L858R --train --results   # both, training first
uv run python -c "..."       # run anything against the project env
uv add <pkg>                 # add a dependency (updates pyproject.toml + uv.lock)
```

Tests live in `tests/` (`uv run pytest`); the model tests need ChemBERTa in the local Hugging Face cache and skip otherwise. `.github/workflows/tests.yml` runs the whole suite on every push, downloading ChemBERTa first so the model tests run too (on CPU). There is no linter config. `bertsheep` (`cli.main`) is the one entry point, for training (`--train`) and figures (`--results`) alike; the `__main__` blocks in `eda.py`, `model.py` and `benchmark.py` are legacy and slated for removal. `ipykernel` is a dependency: exploratory work is expected to happen in a notebook/REPL against the installed package.

Typical interactive use for exploration:

```python
from bertsheep.data import Data
from bertsheep.eda import Eda
d = Data("data/BindingDB_All_202609_tsv/BindingDB_All.tsv", "EGFR")
df = d._preprocess()
Eda(df, "EGFR").label_histogram()
```

## Data

`data/` is gitignored and is **not** reproducible from the repo — the raw BindingDB dump (`data/BindingDB_All_202609_tsv/BindingDB_All.tsv`, ~8.4 GB, 640 columns) is rsynced from a Windows path given by `DATA_PATH` in `.env`, via WSL (`wslpath` + `rsync`) by `Data._fetch_data`. README's Setup tells a fresh clone to download and unzip the dump from BindingDB by hand instead, since that path is specific to this machine.

`data/` is strictly for raw data only, never anything processed. All outputs (caches, parquet files, figures, predictions, anything derived) must go to `out/`, not `data/`.

Because the source is large, `Data._load` reads it in chunks (`CHUNK_SIZE`) with `usecols=list(COLUMNS)` and `dtype=str`, filtering each chunk down to the target before concatenating. Any change to the load path must preserve that — never read the TSV whole.

## Architecture (`src/bertsheep/`)

- **`data.py`** — `Data` owns the raw-dump → training-frame pipeline: `_load_cached` → `_filter` → `_extract_mutations` → `_select_mutation` → `_canonicalise` → `_drop_acyclic` → `_deduplicate` → `_transform_labels`, orchestrated by `_preprocess`. Each stage is a small method taking and returning a dataframe, so stages can be run and inspected individually. Module-level constants (`LABEL`, `MAX_SMILES_LENGTH`, `CHUNK_SIZE`, `COLUMNS`, `TARGET`, `DUMP_PATH`, `CACHE_DIR`, `WILD_TYPE`) hold everything configurable; `TARGET` maps a short name to `(UniProt entry name, primary ID)` and registers EGFR, JAK2, BRAF and LRRK2.
- **`eda.py`** — `Eda` wraps a preprocessed `(smiles, labels)` frame and writes figures to `out/eda/<target>_<name>.png`. Plots are thin wrappers over pandas/matplotlib built-ins; see "Use the library" below.
- **`chemistry.py`** — `Chemist` turns SMILES into structure: Morgan fingerprints, pairwise Tanimoto distances (with an `out/.cache/` round trip via `cached_tanimoto`), and the two ways of grouping molecules — `scaffold_clusters` (Bemis-Murcko) and `butina_clusters`. Both groupings return a cluster ID per molecule, so a split or figure takes either without knowing which.
- **`splitters.py`** — `Splitters` builds the train/valid/test splits that are the experiment: method (`scaffold` or `butina`) and distribution (`in` or `out`) are fixed at construction, and `split()` returns positional indices. The structural work is done once per splitter and reused, so a sweep hands the same instance to every fit.
- **`model.py`** — `Model` fine-tunes ChemBERTa as a regressor over a frame and a splitter, with hyperparameters as constructor arguments so a sweep builds one per trial without mutating shared state. Writes `init.pt`, `best.pt`, `config.json`, `splits.parquet` and `history.csv` per run under `out/models/`; `EPOCH_CHECKPOINT` is only written on the trajectory runs the Question 2 video needs. Module-level `embeddings()` and `split_frames()` are the helpers the figures reach for.
- **`tuning.py`** — `Tuner` searches one arm's hyperparameters with Optuna's TPE sampler, scoring on valid and never reading test. Its product is a set of parameters, not a model: `out/tuning/` holds the persisted study DB and the best-params JSON that the experiment matrix refits with.
- **`experiment.py`** — `Experiment` runs the arm × distribution × seed matrix (`ARMS`, `DISTRIBUTIONS`, `N_REPEATS`) and appends one row per run to `out/experiments/<target>-<mutation>.csv`; `grid()` skips combinations already in the CSV, so an interrupted matrix resumes. `results_path()` lives here.
- **`baseline.py`** — the XGBoost fingerprint arm's fixed settings; early stopping on valid picks the number of trees, so `n_estimators` is only a ceiling.
- **`benchmark.py`** — `Benchmark` times one fit on this machine (`epoch_time()`) and checks bf16 autocast for speed against accuracy (`autocast()`), so the matrix is sized from timings rather than guesses.
- **`results.py`** — `Results` wraps an experiment's results CSV (`out/experiments/<target>-<mutation>.csv`) and writes figures to the tracked `docs/figures/`, since they are embedded in the Pages report and `out/` is gitignored. Per-run histories are found via the CSV's `run_dir` column, never by globbing `out/models/` (which also holds tuning-trial runs). Use: `uv run bertsheep EGFR --results`, or `Results(results_path("EGFR", "wildtype")).q1()` from `experiment.results_path`. `q1()`'s middle column plots each seed's test RMSE against its split's median test-to-train nearest-neighbour Tanimoto (`Results.similarity`). `q2()` draws the Question 2 aligned-UMAP MP4s (via the `imageio-ffmpeg` binary) from `VIDEO_SEED`'s fine-tuned runs (the only ones with a checkpoint per epoch), over a seeded fifth of each split; the coordinates take ~12 min and cache to `out/latent/<run>.npy`, which must be deleted after changing `VIDEO_LAYERS`, `SUBSAMPLE` or the UMAP constants.
- **`cli.py`** — `main`, the `bertsheep` entry point: the target plus `--mutation`, `--train`, `--results` and the narrowing flags `--arms`, `--distributions` and `--seeds`. It is a module of its own because `results.py` imports from `experiment.py`, so neither can import the other to run both stages.

Label semantics are the thing most likely to trip you up: the label column is selected by the `LABEL` constant and is currently **IC50** (nM) transformed with `-np.log`, i.e. natural log, not standard pKi (`-log10` of molar). Every RMSE in the figures, report and console output is in those units. `MAX_KI_NM` still exists but the affinity cutoff is deliberately not applied. Don't silently change any of this — it affects every number downstream.

Training runs on a single local GPU (RTX 4060) or paid cloud: device-agnostic code, no `torchrun` or multi-GPU requirement. The old project's DDP entry point depended on a machine that is gone, so don't reintroduce `mp.spawn`/DDP. `wandb` and `hdbscan` are **not** dependencies and the rewrite does not use them; run records are the per-run `config.json`/`history.csv` under `out/models/` instead.

## Use the library, don't reimplement it

Always reach for what the installed packages already do before writing your own version of it. Prefer the shortest call that gets there.

- Plotting: `pandas` `.hist()` / `.plot()`, or `matplotlib` `ax.hist()`. Don't hand-roll binning, styling helpers, or save wrappers.
- Binning: `bins="auto"` — numpy already picks a sensible rule. Don't implement Freedman-Diaconis or Sturges by hand.
- Stats and summaries: `df.describe()`, `.value_counts()`, `.groupby()`.
- Chemistry: `rdkit`. Splits and metrics: `scikit-learn`.

If a task looks like it needs 100 lines, check whether a package already does it in 5. It usually does.

## Conventions

- British spellings in identifiers, matching the existing code and the author: `canonicalise`, `optimisers`, `visualisation`, `colour`.
- In `src/`, pipeline stages are single-underscore methods on a class, each with a short docstring explaining *why* the step is shaped that way (e.g. why chunked, why median-collapsed), not just what it does. Comments in this codebase carry non-obvious reasoning — keep that density.
- Tunables go in module-level `UPPER_CASE` constants, not inline literals or `__main__` blocks (the legacy code did the latter; the surviving `__main__` blocks are the last of it).
- Keep methods short and obvious; no defensive branching for cases that haven't come up.
- Docstrings say why, not what — the code already says what.
