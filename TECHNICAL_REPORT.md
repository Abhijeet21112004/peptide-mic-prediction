# Technical Report: Peptide Activity Regression

Supplementary to `README.md`. Method, results, and the experiments that were
tried and rejected.

Final model: 49 configurations, mean blend, monotone cubic calibration.
Cross-validated R2 0.5036 at 20 folds; held-out leaderboard score 0.536.

## 1. The data

1540 training peptides and 386 test peptides, sequence and MIC label only.
Sequences are short: mean 18.4 residues, median 17, maximum 39.

Two properties drive every later decision.

The label is right-censored at 1000. Those rows mean "inactive at the highest
concentration tested", not a measured value of 1000. 34 rows sit at the cap.

The dataset is strongly homologous. It is made of mutational series, so most
test peptides have a near-identical relative in the training set. Mean top-1
edit similarity from test to train is 0.811, and 45.1% of test peptides are
above 0.9. The practical consequence is that this task rewards recognising
which family a peptide belongs to far more than it rewards learning
transferable chemistry.

## 2. Features

Four views are built from sequence alone.

Physicochemical descriptors (~186 columns, `peptide_features.py`): length,
molecular weight, net charge at pH 7 from Henderson-Hasselbalch, isoelectric
point, hydrophobicity and hydrophobic moment over several scales and window
sizes, amphipathicity, aliphatic index, Boman index, amino-acid composition
and dipeptide counts for the common pairs.

Sequence neighbourhood (~30 columns, `similarity_features.py`): normalised
Levenshtein similarity and k-mer cosine similarity to every training peptide,
reduced to top-k similarities, similarity-weighted neighbour labels, and a
target encoding over the nearest neighbours. Anything with parameters is
fitted on the fold's training rows only, so a validation row never sees its
own fold.

ESM-2 embeddings (`esm_embeddings.py`): mean-pooled final-layer
representations from `esm2_t12_35M_UR50D` (480 dimensions) and
`esm2_t33_650M_UR50D` (1280 dimensions), cached as `.npy` arrays so training
needs neither `torch` nor `fair-esm`.

Embeddings are weak alone and useful combined. Every embedding-only model
lands between 0.30 and 0.40, below descriptors at 0.44, but adding them helps:
`lgbm_desc_esmsvd_nnk` scores 0.4356 against `lgbm_desc_nnk` at 0.4225. The
larger checkpoint is uniformly better, and by the largest margin exactly where
the embedding is the only input (ridge +0.075, SVR +0.048, k-NN +0.029), while
for a full-feature CatBoost the two checkpoints are a dead heat.

## 3. Why the model trains on the raw label

MIC spans three orders of magnitude, so a log-space model fits better in log
space. The competition scores R2 on the raw label, and exponentiating a
log-space fit inflates errors on the large values that dominate raw-scale R2.

The pipeline therefore fits compressed targets (sqrt, power-0.8) where they
help and inverts them before scoring, but every reported number is raw-scale
R2 on the original label. Predictions are clipped to the observed label range.

## 4. Validation design

This is the part that decided the project. The question is which CV scheme
reproduces the relationship the test set actually has to the training set.

| scheme | mean top-1 similarity to available pool | >= 0.9 | ExtraTrees R2 |
|---|---|---|---|
| test to train | 0.811 | 45.1% | n/a |
| validation to random fold | 0.818 | 42.4% | 0.421 |
| validation to clustered fold | 0.478 | 0.0% | 0.086 |

Random K-fold reproduces the test set's situation almost exactly. Clustered CV
describes a different and much harder problem, one where the peptide family
has never been seen, and would be pessimistically biased here. Random repeated
K-fold is therefore the calibrated scheme, and `train.py` uses it.

### Fold count

Raising the fold count was the single largest leaderboard move in the project.

| scheme | train rows per fold | CV | leaderboard |
|---|---|---|---|
| 5 folds x 3 repeats | 1232 (80%) | 0.4986 | 0.528 |
| 20 folds x 1 repeat | 1463 (95%) | 0.5026 | 0.534 |
| 20 folds + weighting (shipped) | 1463 (95%) | 0.5036 | 0.536 |
| 50 folds + weighting | 1509 (98%) | 0.5015 | not submitted |

Two mechanisms are at work. Each fold model trains on 15 percentage points
more data. The second effect is larger. A validation peptide's neighbourhood
features are computed against the fit rows only: at 5 folds it sees 80% of its
potential neighbours, at 20 folds 95%, and a real test peptide sees 100%.
Higher k makes the validation row's information state more faithful to the
test row's.

It also saturates. At 50 folds the score fell to 0.5015, against an outer-fold
standard deviation of 0.0011, and the predictions correlated with the 20-fold
submission at Pearson 0.9997. Either the remaining difference is noise, or
raising k widens the variance mismatch between a test column averaged over k
fold models and an out-of-fold column that has one model per row. Either way k
= 20 is where this pipeline belongs.

### The honest caveat

On genuinely novel peptide families the same model scores R2 = 0.086. Nearly
all measurable performance comes from recognising family membership, not from
learning transferable chemistry. This is a property of the dataset rather than
of the pipeline, but it should be stated plainly: this model is an
interpolator within known peptide families, not a general predictor of
antimicrobial activity.

## 5. Models

49 configurations span four feature views, six model families (ExtraTrees,
RandomForest, LightGBM, XGBoost, CatBoost, and SVR/Ridge/KNN/MLP) and three
target transforms. They are chosen so their errors differ, not so each is
individually strong. The best single configuration, `cat_all650_p08`, scores
0.4786; the blend reaches 0.5036.

Hyper-parameter search (`tune.py`) runs on fold seed 7 while all reported
numbers use seed 42, so a search cannot launder its own fold luck into the
result, and a gain under 0.003 is refused as fold noise.

The largest single gain in the project was a specification bug rather than a
tuning result. scikit-learn's `gamma="scale"` sets the RBF width to
1/(n_features * var(X)), which on a 1280-dimensional embedding is far too
large, so the kernel saw almost no structure. Correcting it was worth +0.071
on `svr_esm650` and +0.108 on `svr_esm`, more than any feature-engineering
step produced. Tuning the tree families was worth nothing: the only candidate
to clear the noise threshold on seed 7 (+0.0038) came out at -0.0002 on seed
42 and was dropped.

## 6. Experiments tried and rejected

Most ideas in this project did not survive measurement. They are listed
because what failed is as informative as what shipped.

| experiment | result | adopted |
|---|---|---|
| Target-aware sample weighting | +0.0010 blend | yes |
| Threshold classifiers as pool columns | +0.0021 blend | yes |
| Monotone cubic calibration | +0.0102 over ridge blend | yes |
| Pairwise delta model | best single column, +0.0005 blend | no |
| Tuning the tree families | +0.0038 on seed 7, -0.0002 on seed 42 | no |
| Transductive pseudo-labelling | -0.0036 mean | no |
| 50-fold cross-validation | -0.0021 | no |
| End-to-end ESM-2 fine-tuning | +0.0000 | no |
| Seed-averaged fine-tuning | optimal weight 0.000 | no |
| Fitted second stage on threshold probabilities | -0.0004 to -0.0022 | no |
| Quantile regression columns | -0.0016 | no |

Three of these need more detail.

Sample weighting. A model fitted on a compressed target t = f(y) minimises
squared error in t-space but is scored in y-space. The weight that reconciles
the two objectives is (dy/dt)^2, which is proportional to y for a sqrt
transform. Applying it with alpha = 0.5 lifted `svr_esm650_sqrt` from 0.3437
to 0.4219. It also made six of nine configurations worse: Ridge always loses,
having no local capacity to spend on the trade, and tuned SVRs lose because
their hyper-parameters were searched against the unweighted objective. It is
therefore enabled on three configurations only.

The pairwise delta model. Given the homology structure, instead of predicting
MIC, predict the change in MIC from a measured near-identical neighbour. This
turns a worthless baseline (copying the nearest neighbour's label scores
-0.065) into the project's strongest single column at 0.4747. It adds +0.0005
to the blend, because its residuals are more correlated with the pool than
average rather than less.

Fine-tuning ESM-2. Mean-pooling a frozen encoder fixes the representation
before the task is seen, so fine-tuning end to end is the obvious remaining
lever. It produced the only genuinely decorrelated column in the project, mean
residual correlation 0.844 against the pool's own internal 0.887, and it added
exactly nothing, because a blend needs a column to be decorrelated and
accurate, and at 0.3336 this one is weak. Seed-averaging was then tried on the
hypothesis that the weakness was variance. The first seed scored 0.2765, below
the original, and a mixing-weight sweep allowed to choose its best value on
the same rows it is scored on returned a weight of 0.000.

## 7. Blending and calibration

Six combination rules were compared under an outer 5-fold over the out-of-fold
rows across 25 seeds, so no rule is evaluated on the rows its weights were
fitted on. Fitted rules (ridge, NNLS) initially beat the simple mean, and the
reason turned out to be informative.

An ensemble average regresses toward the mean, so a convex blend under-reaches
on the extreme values that dominate raw-scale R2. Ridge and NNLS let their
weights sum above one (1.11 measured) and spend that extra mass correcting
exactly this. Their advantage was a scale correction, not a better fit.

Correcting the scale directly makes those weights unnecessary. A
non-decreasing cubic with four parameters (`fit_monotone_cubic`) applied to
the plain mean beats every fitted rule:

| arm | R2 | fitted parameters |
|---|---|---|
| mean of all | 0.4724 | 0 |
| ridge | 0.4857 | 41 |
| ridge + calibration | 0.4941 | 45 |
| mean + calibration | 0.4958 | 4 |

The calibrator must be monotone (an unconstrained cubic bends downward across
the sparsest band, where 59% of the squared error lives) and must be
regularised (unconstrained isotonic regression scores 0.5163 in-sample and
-0.0043 honest). `--blend mean` is the default for this reason: four fitted
parameters instead of forty-one, better accuracy, and less exposure on a small
private split.

### The ceiling

R2 under any linear rescaling is capped at the squared Pearson correlation
between prediction and label. For the shipped blend, Pearson is 0.7131, so the
cap is 0.5085, and the achieved R2 is 0.5085. The gap is 0.0000 to four
decimals, and Spearman (0.7148) sits only 0.0017 above Pearson.

This rules things out rather than suggesting them. No blending rule, no
recalibration, no rescaling and no second stage can add anything further,
because all of them preserve Pearson and Pearson is now fully converted. Every
remaining gain has to come from ranking the peptides better, which means
better features or better models and nothing else. The experiments in section
6 that targeted ranking were chosen for that reason, and their failure is what
this project concludes.

## 8. Guarding against overfitting

The test set is split roughly 67% public and 33% private, so the private score
rests on about 128 rows. Bootstrapping the blend's predictions at that sample
size gives a standard deviation of 0.098: a model of fixed true quality can
score anywhere from 0.27 to 0.65 on 128 rows. Every design decision assumed
that.

- Cross-validation on 1540 rows is the decision criterion, never the public
  leaderboard. No model, feature or weight was selected by observing a
  submission score.
- The submitted file was chosen by cross-validated R2. It is not the highest
  public score ever obtained by this pipeline.
- Blend weights are fitted under an outer K-fold, so a reported blend score is
  never the score its weights were optimised on.
- Hyper-parameter search uses a different fold seed from evaluation, and
  refuses gains under 0.003.
- The result cache is keyed on everything that changes the numbers. Two latent
  bugs were found and fixed here: the key ignored which ESM checkpoint was
  loaded, and ignored the estimator's own hyper-parameters.
- Predictions are clipped to the observed label range.

## 9. Limitations

- The model identifies peptide families rather than learning chemistry. On
  unseen families it scores R2 of about 0.09.
- Censoring at 1000 is handled only by clipping and one Huber model. A proper
  censored-regression likelihood (Tobit) would model it correctly and was not
  attempted.
- No external data was used. Many of these peptides are published and their
  measured activities appear in public databases. Retrieving those values
  would inflate the score without constituting a model, and is excluded by the
  competition's ethics clause and by Kaggle Foundational Rule 4(b).

## 10. Reproducing

```bash
pip install -r requirements.txt
python train.py --data data --output submission.csv --report cv_report.json
```

The bundled `cache/` holds the precomputed ESM embeddings, so neither `torch`
nor `fair-esm` is needed. To rebuild them:

```bash
python esm_embeddings.py --data data --out cache --model esm2_t12_35M_UR50D
python esm_embeddings.py --data data --out cache --model esm2_t33_650M_UR50D --batch-size 8
```

All randomness is seeded: fold assignment via `--seed`, and every model with a
fixed `random_state`.