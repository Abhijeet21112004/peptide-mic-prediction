# Antimicrobial peptide activity prediction

Predicting the minimum inhibitory concentration (MIC) of an antimicrobial
peptide from its amino-acid sequence alone, as a regression problem scored by
R2 on the raw label. 1,540 training peptides, 386 test peptides, sequence and
label only.

| result | value |
|---|---|
| Cross-validated R2 (20-fold) | 0.5036 |
| Held-out leaderboard R2 | 0.536 |
| Best single model, for reference | 0.4786 |

The final model was chosen by cross-validated R2 rather than by the leaderboard
score, because the leaderboard is computed on a different split of the test data
than the final standings.

The more informative result is in section 5: on peptide families with no close
relative in the training set, R2 falls to 0.086. The model interpolates within
known families rather than generalising to new ones, and the documentation says
so rather than reporting the headline number alone.

## Data provenance

The pipeline reads `data/train.csv` and `data/test.csv` and nothing else. No
external activity measurements, no peptide databases, no leaderboard feedback.
ESM-2 is used only as a frozen pretrained sequence encoder: it is trained on
UniRef protein sequences, has never seen an MIC value, and supplies
representations rather than labels.

Every fitted component, the SVD projections, the neighbourhood target encoder
and the models themselves, is fitted inside the cross-validation fold on
training rows alone. Test rows are transformed and predicted, never fitted on,
and a test peptide's neighbourhood features are built from that fold's
training rows only.

## Dependencies

```bash
pip install -r requirements.txt
```

Python 3.11, CPU only, no GPU needed. Core: `numpy`, `pandas`, `scipy`,
`scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `rapidfuzz`. Optional:
`torch` + `fair-esm` (only to rebuild the ESM embedding caches, `train.py`
runs from the bundled caches, or with `--no-esm`), `optuna` (only `tune.py`).

## How to run

```bash
python train.py --data data --output submission.csv --report cv_report.json
```

Writes `submission.csv` (386 rows, `id,label`) and a JSON report of every
cross-validation score. About 1 hour on 14 CPU threads; per-configuration
results are cached in `oof/`, so re-runs only recompute what changed. `python
train.py --quick` is a ~2 minute smoke test.

### Command-line options

| option | effect |
|---|---|
| `--data DIR` / `--output PATH` / `--report PATH` | input directory, submission CSV, JSON score report |
| `--folds N` / `--repeats N` / `--seed N` | CV folds (default 20), repeats, random seed |
| `--models NAME ...` / `--list-models` | restrict the run to named configurations / print them all |
| `--blend RULE` | `mean`, `nnls`, `ridge`, `caruana`, `convex`, `convex_cal` |
| `--no-calibrate` | skip the monotone cubic recalibration |
| `--no-esm` / `--no-esm2` | drop the 35M / 650M embedding feature blocks |
| `--oof-cache DIR` / `--no-cache` | out-of-fold cache directory / ignore the cache |
| `--quick` / `--quiet` | fast smoke test / suppress progress output |

`python train.py --help` prints the full list. Rebuilding the embedding caches
is optional: `python esm_embeddings.py --data data --out cache --model
esm2_t12_35M_UR50D`.

## Files

`train.py` is the pipeline. Features come from `peptide_features.py` and
`similarity_features.py`; `esm_embeddings.py` builds the frozen ESM-2 caches;
`esm_finetune.py` holds the fine-tuning experiment; `tune.py` is the Optuna
search behind `tuned_params.json`. Inputs are `data/` and `cache/`, outputs
`submission.csv` and `cv_report.json`.

`TECHNICAL_REPORT.md` is the full documentation: method, every experiment, and
the approaches that were rejected with the measurements that killed them.

## Method in brief

Four feature views are built from sequence alone: physicochemical descriptors,
amino-acid composition, homology features against the training set, and
mean-pooled ESM-2 embeddings (35M and 650M).

49 configurations span six model families (ExtraTrees, RandomForest, LightGBM,
XGBoost, CatBoost, and SVR/Ridge/KNN/MLP) across those views and three target
transforms (raw, sqrt, power-0.8), chosen so their *errors* differ rather than
their accuracy. Out-of-fold predictions from all 49 are combined by a simple
mean, which beat every fitted blending rule tested, then passed through a
monotone cubic recalibration fitted out-of-fold.

Validation is 20-fold random K-fold, chosen by measuring that it reproduces
the test set's similarity relationship to the training set (0.818 against
0.811) where clustered CV does not.