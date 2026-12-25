"""Peptide activity regression: cross-validated training and submission builder.

Pipeline
--------
1. Represent each peptide three ways:
     descriptors  ~190 physicochemical / compositional features (peptide_features)
     neighbourhood summaries of the labels of similar training peptides, encoded
                  strictly inside the training fold (similarity_features)
     ESM-2        mean-pooled protein language model embeddings (esm_embeddings)
2. Fit a zoo of base regressors, each on its own subset of those blocks, under a
   shared repeated K-fold split so their out-of-fold predictions are comparable.
3. Blend the out-of-fold predictions with greedy ensemble selection, scored under
   an outer K-fold so the reported number is not the number the blend was tuned on.
4. Refit every base model on all training data and write the blended test
   predictions in the required submission format.

Why the raw target
------------------
The competition metric is R^2 on the raw label. The label spans four orders of
magnitude, so a log-space model fits better in log space, but exponentiating
back amplifies error exactly on the large values that dominate the squared
error. Measured on this data, ExtraTrees scores 0.43 trained on the raw label
and 0.29 trained on log10. Models here therefore train on the raw label (or
sqrt, as a middle ground), and predictions are clipped to the observed label
range because the assay is bounded.

Usage
-----
    python train.py --data data --output submission.csv
    python train.py --data data --no-esm --folds 5 --repeats 3
    python train.py --data data --models et_desc cat_desc_nnk --blend nnls
    python train.py --data data --quick          # fast smoke test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, RepeatedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from peptide_features import featurise_many
from similarity_features import (SimilarityTargetEncoder, edit_similarity,
                                 kmer_similarity)

warnings.filterwarnings("ignore", category=UserWarning)


# --------------------------------------------------------------------------- #
# Target transforms
# --------------------------------------------------------------------------- #

TARGET_TRANSFORMS: Dict[str, Tuple[Callable, Callable]] = {
    "raw": (lambda v: v, lambda v: v),
    "sqrt": (np.sqrt, lambda v: np.clip(v, 0.0, None) ** 2),
    "log10": (np.log10, lambda v: np.power(10.0, v)),
    # A mild power compression. Sweeping p over {0.5, 0.65, 0.8, 1.0, 1.2} on a
    # held-apart fold seed put the optimum at 0.8 for both LightGBM and
    # XGBoost (+0.007 each over raw) while ExtraTrees still preferred raw,
    # two independent families agreeing is why this is in rather than noise.
    "pow08": (lambda v: np.power(v, 0.8),
              lambda v: np.power(np.clip(v, 0.0, None), 1.25)),
}


# --------------------------------------------------------------------------- #
# Model zoo
# --------------------------------------------------------------------------- #

def _extra_trees(**kw):
    params = dict(n_estimators=600, min_samples_leaf=2, max_features=0.5,
                  n_jobs=-1, random_state=0)
    params.update(kw)
    return ExtraTreesRegressor(**params)


def _random_forest(**kw):
    params = dict(n_estimators=600, min_samples_leaf=2, max_features=0.4,
                  n_jobs=-1, random_state=0)
    params.update(kw)
    return RandomForestRegressor(**params)


def _lightgbm(**kw):
    import lightgbm as lgb
    params = dict(n_estimators=700, learning_rate=0.03, num_leaves=15,
                  min_child_samples=20, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.6, reg_lambda=1.0, random_state=0,
                  verbose=-1, n_jobs=-1)
    params.update(kw)
    return lgb.LGBMRegressor(**params)


def _catboost(**kw):
    from catboost import CatBoostRegressor
    params = dict(iterations=900, learning_rate=0.04, depth=6, l2_leaf_reg=3.0,
                  random_seed=0, verbose=0, allow_writing_files=False,
                  thread_count=-1)
    params.update(kw)
    return CatBoostRegressor(**params)


def _xgboost(**kw):
    import xgboost as xgb
    params = dict(n_estimators=800, learning_rate=0.03, max_depth=5,
                  min_child_weight=5, subsample=0.8, colsample_bytree=0.6,
                  reg_lambda=2.0, reg_alpha=0.1, random_state=0,
                  n_jobs=-1, verbosity=0, tree_method="hist")
    params.update(kw)
    return xgb.XGBRegressor(**params)


def _lightgbm_huber(**kw):
    """LightGBM with a Huber loss.

    The label is right-censored at 1000, those rows mean "inactive at the
    highest concentration tested", not a measured 1000, so squared loss lets
    a block of censored values drag the fit. Huber caps their influence, which
    makes this model disagree with the squared-loss models in a useful way.
    """
    return _lightgbm(objective="huber", alpha=200.0, **kw)


def _ridge(alpha: float = 10.0):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def _svr(C: float = 10.0, epsilon: float = 0.1, gamma: str | float = "scale"):
    return make_pipeline(StandardScaler(),
                         SVR(C=C, epsilon=epsilon, gamma=gamma))


def _mlp(hidden: Tuple[int, ...] = (256, 64), alpha: float = 1e-3,
         learning_rate_init: float = 3e-3):
    from sklearn.neural_network import MLPRegressor
    return make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha,
                     learning_rate_init=learning_rate_init, max_iter=600,
                     early_stopping=True, n_iter_no_change=25,
                     validation_fraction=0.12, random_state=0))


def _knn(n_neighbors: int = 12):
    from sklearn.neighbors import KNeighborsRegressor
    return make_pipeline(
        StandardScaler(),
        KNeighborsRegressor(n_neighbors=n_neighbors, weights="distance",
                            metric="cosine"))


class ThresholdProbability(BaseEstimator, RegressorMixin):
    """Predict P(label >= threshold), scaled onto the label range.

    59% of the squared error sits in the 11.6% of rows with label >= 500, and
    the blend under-predicts them by about 253 on average. A squared-error
    regressor is pulled toward the conditional mean and will not commit to an
    extreme it is unsure of; a classifier optimises a different loss and does
    rank that band better, AUC 0.9046 against the blend's 0.8942 at 500,
    and 0.8913 against 0.8772 at 250.

    Presenting the probability as a scaled regression output lets it enter the
    pool as an ordinary column. Equal-weight averaging plus the monotone
    calibration then handles it: a fitted second stage on
    [blend, P(250), P(500), P(1000)] was tried and was *worse* (-0.0004, and
    -0.0022 with interactions), because four more fitted parameters on 1232
    rows cost more than they return. The three columns averaged in are worth
    +0.0010 at 41 sigma.
    """

    def __init__(self, threshold: float = 500.0, scale: float = 1000.0,
                 n_estimators: int = 700, learning_rate: float = 0.03,
                 num_leaves: int = 15, min_child_samples: int = 20,
                 subsample: float = 0.8, colsample_bytree: float = 0.6,
                 reg_lambda: float = 5.0):
        self.threshold = threshold
        self.scale = scale
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda

    def fit(self, X, y):
        from lightgbm import LGBMClassifier
        self.model_ = LGBMClassifier(
            n_estimators=self.n_estimators, learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=self.min_child_samples,
            subsample=self.subsample, subsample_freq=1,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda, verbose=-1, n_jobs=-1)
        labels = (np.asarray(y) >= self.threshold).astype(int)
        if labels.min() == labels.max():          # degenerate fold
            self.model_ = None
            self.constant_ = float(labels[0])
            return self
        self.model_.fit(X, labels)
        return self

    def predict(self, X):
        if self.model_ is None:
            return np.full(len(X), self.constant_ * self.scale)
        return self.model_.predict_proba(X)[:, 1] * self.scale


def _highband(threshold: float):
    return lambda: ThresholdProbability(threshold=threshold)


class SurvivalIntegratedRegressor(BaseEstimator, RegressorMixin):
    """Estimate the conditional survival curve, then integrate it.

    Threshold classifiers were the first thing in this project to move the
    blend's Pearson by more than 0.0006 (0.7003 -> 0.7029), so rather than
    treat them as side information this estimates the conditional
    distribution outright. For thresholds t_1 < ... < t_K a classifier gives
    S(t_k) = P(y >= t_k), and

        E[y] = integral_0^inf P(y > t) dt
             ~ sum_k S(t_k) * (t_k - t_{k-1}) + S(t_K) * (y_max - t_K)

    This suits the target's shape. MIC is right-censored at 1000 and has a
    long upper tail that dominates a raw-scale R2; a survival curve represents
    both without requiring one squared-error model to commit to a conditional
    mean it cannot resolve.

    Thresholds are quantiles of the TRAINING fold's labels, so nothing about
    the validation rows enters them. Independently fitted classifiers need not
    be monotone in the threshold, so the curve is made non-increasing with a
    running minimum before integrating.

    Standalone R2 0.4457 (Pearson 0.6940); as a pool column, +0.0005.
    """

    QUANTILES = (.05, .12, .20, .28, .36, .44, .52, .60, .68, .76,
                 .84, .90, .94, .97, .985)

    def __init__(self, quantiles: Optional[Tuple[float, ...]] = None):
        self.quantiles = quantiles

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        qs = self.quantiles if self.quantiles is not None else self.QUANTILES
        thr = np.unique(np.quantile(y, qs).round(2))
        self.hi_ = float(y.max())
        self.thresholds_ = thr[(thr > float(y.min())) & (thr < self.hi_)]
        self.models_ = []
        for t in self.thresholds_:
            m = ThresholdProbability(threshold=float(t), scale=1.0)
            m.fit(X, y)
            self.models_.append(m)
        return self

    def predict(self, X):
        if len(self.models_) == 0:
            return np.zeros(len(X))
        S = np.minimum.accumulate(
            np.vstack([m.predict(X) for m in self.models_]), axis=0)
        widths = np.diff(np.concatenate([[0.0], self.thresholds_]))
        return ((S * widths[:, None]).sum(0)
                + S[-1] * (self.hi_ - self.thresholds_[-1]))


@dataclass
class BaseConfig:
    """One base learner: which feature blocks it sees and how it sees the target."""
    name: str
    blocks: List[str]
    factory: Callable[[], object]
    target: str = "raw"
    needs_esm: bool = False
    needs_esm2: bool = False
    weight_alpha: float = 0.0
    """Fit with sample weights proportional to y**weight_alpha.

    A model fitted on a compressed target t = f(y) minimises squared error in
    t-space, but it is scored on squared error in y-space. The reweighting that
    makes the two objectives agree is (dy/dt)**2, proportional to y for the
    sqrt target, and to y**0.4 for pow08. Left uncorrected, a compressing
    transform quietly under-weights the large-label rows that dominate R2:
    59% of squared error sits in the 11.6% of rows with label >= 500.

    Full correction is not best, because it also throws away the variance
    stabilisation the transform was chosen for. A sweep over the exponent put
    the optimum for sqrt models at 0.5 (et_desc_sqrt 0.4134 -> 0.4301), halfway
    to the theoretical value. Raw-target models are already correctly weighted
    and are hurt by any weighting at all (lgbm_desc_esmsvd_nnk 0.4675 -> 0.4492
    at the same exponent), so they keep 0.0.
    """


# Feature-block diversity matters more than any single model's solo score:
# ExtraTrees is hurt by the neighbourhood columns (its random splits land on
# them too often) while the boosters are helped, so both views are kept.
MODEL_ZOO: List[BaseConfig] = [
    # --- descriptor-only views ---------------------------------------------
    BaseConfig("et_desc", ["desc"], _extra_trees),
    BaseConfig("et_desc_svd", ["desc", "dpcsvd"], _extra_trees),
    BaseConfig("et_desc_sqrt", ["desc"], _extra_trees, target="sqrt",
               weight_alpha=0.5),
    BaseConfig("rf_desc", ["desc"], _random_forest),
    BaseConfig("cat_desc", ["desc"], _catboost),
    BaseConfig("ridge_desc_sqrt", ["desc"], _ridge, target="sqrt"),
    BaseConfig("mlp_desc_sqrt", ["desc"], _mlp, target="sqrt"),

    # --- descriptors plus neighbourhood summaries ---------------------------
    # The boosters gain from these columns; ExtraTrees loses ~0.03 because its
    # random split thresholds land on the noisy ones too often, so ET is kept
    # on the descriptor-only view instead.
    BaseConfig("cat_desc_nnk", ["desc", "nn_kmer2"], _catboost),
    BaseConfig("lgbm_desc_nnk", ["desc", "nn_kmer2"], _lightgbm),
    BaseConfig("lgbm_desc_nnboth", ["desc", "nn_edit", "nn_kmer2"], _lightgbm),
    BaseConfig("xgb_desc_nnk", ["desc", "nn_kmer2"], _xgboost),
    BaseConfig("lgbmhub_desc_nnk", ["desc", "nn_kmer2"], _lightgbm_huber),
    BaseConfig("lgbm_desc_svd_nnk", ["desc", "dpcsvd", "nn_kmer2"], _lightgbm),

    # --- protein language model views ---------------------------------------
    BaseConfig("ridge_esm_sqrt", ["esm"], lambda: _ridge(100.0),
               target="sqrt", needs_esm=True),
    BaseConfig("mlp_esm_sqrt", ["esm"], _mlp, target="sqrt", needs_esm=True),
    BaseConfig("et_esm", ["esm"], _extra_trees, needs_esm=True),
    BaseConfig("et_desc_esmsvd", ["desc", "esmsvd"], _extra_trees,
               needs_esm=True),
    BaseConfig("cat_desc_esmsvd", ["desc", "esmsvd"], _catboost,
               needs_esm=True),
    BaseConfig("lgbm_desc_esmsvd_nnk", ["desc", "esmsvd", "nn_kmer2"],
               _lightgbm, needs_esm=True),
    BaseConfig("xgb_desc_esmsvd_nnk", ["desc", "esmsvd", "nn_kmer2"],
               _xgboost, needs_esm=True),
    BaseConfig("cat_all", ["desc", "dpcsvd", "esmsvd", "nn_kmer2"],
               _catboost, needs_esm=True),

    # --- power-compressed target (see TARGET_TRANSFORMS["pow08"]) -----------
    BaseConfig("lgbm_desc_nnk_p08", ["desc", "nn_kmer2"], _lightgbm,
               target="pow08"),
    BaseConfig("xgb_desc_nnk_p08", ["desc", "nn_kmer2"], _xgboost,
               target="pow08"),
    BaseConfig("lgbm_desc_esmsvd_nnk_p08", ["desc", "esmsvd", "nn_kmer2"],
               _lightgbm, target="pow08", needs_esm=True),
    BaseConfig("cat_all_p08", ["desc", "dpcsvd", "esmsvd", "nn_kmer2"],
               _catboost, target="pow08", needs_esm=True),

    # --- the larger language model (esm2 / esm2svd blocks) ------------------
    # Residual correlations across the pool average 0.888, which leaves an
    # effective 1.17 independent models: another gradient-boosting variant is
    # worth almost nothing, and only a genuinely different view can move the
    # blend. The 35M embeddings already supply the least correlated members
    # (the two MLPs take a quarter of the ridge blend's weight), so an 18x
    # larger checkpoint gets the same learners plus two hybrids.
    BaseConfig("ridge_esm650_sqrt", ["esm2"], lambda: _ridge(100.0),
               target="sqrt", needs_esm2=True),
    BaseConfig("svr_esm650_sqrt", ["esm2"], _svr, target="sqrt",
               needs_esm2=True, weight_alpha=0.5),
    BaseConfig("mlp_esm650_sqrt", ["esm2"], _mlp, target="sqrt",
               needs_esm2=True),
    BaseConfig("knn_esm650_sqrt", ["esm2"], _knn, target="sqrt",
               needs_esm2=True),
    BaseConfig("et_desc_esm650svd", ["desc", "esm2svd"], _extra_trees,
               needs_esm2=True),
    BaseConfig("cat_desc_esm650svd", ["desc", "esm2svd"], _catboost,
               needs_esm2=True),
    BaseConfig("lgbm_desc_esm650svd_nnk", ["desc", "esm2svd", "nn_kmer2"],
               _lightgbm, needs_esm2=True),
    BaseConfig("cat_all650_p08", ["desc", "dpcsvd", "esm2svd", "nn_kmer2"],
               _catboost, target="pow08", needs_esm2=True),
    BaseConfig("lgbm_desc_bothesm_nnk",
               ["desc", "esmsvd", "esm2svd", "nn_kmer2"], _lightgbm,
               needs_esm=True, needs_esm2=True),

    # --- tuned variants (tune.py, fold seed 7; see README section 5.1) -----
    # Searched on a fold seed this file never evaluates on, then kept only
    # where the gain survived on seed 42. They are added ALONGSIDE their
    # untuned twins rather than replacing them: the twins are cheap, already
    # computed, and the blend is free to down-weight whichever is redundant.
    # svr_esm650_t is the notable one, SVR's gamma="scale" default is badly
    # mis-scaled for a 1280-dimensional input, which cost it ~0.08 R2.
    BaseConfig("svr_esm650_t", ["esm2"],
               lambda: _svr(C=55.89669, epsilon=0.364521, gamma=0.00047),
               target="sqrt", needs_esm2=True, weight_alpha=0.5),
    BaseConfig("knn_esm650_t", ["esm2"], lambda: _knn(4),
               target="sqrt", needs_esm2=True),
    BaseConfig("ridge_esm650_t", ["esm2"], lambda: _ridge(54.185125),
               target="sqrt", needs_esm2=True),
    BaseConfig("mlp_esm650_t", ["esm2"],
               lambda: _mlp(hidden=(512,), alpha=0.090913,
                            learning_rate_init=0.002438),
               target="sqrt", needs_esm2=True),

    # --- the band that carries 59% of the squared error -------------------
    # Seven thresholds, not three: the second batch was worth a further
    # +0.0011 at 35 sigma. Two alternatives were tried and are deliberately
    # absent, quantile regression (pinball loss at 0.5/0.7/0.8/0.9/0.95)
    # scored -0.0016, and the same thresholds under XGBoost scored -0.0006
    # despite a slightly higher blend Pearson, so its ranking gain did not
    # survive calibration.
    BaseConfig("hiband_100", ["desc", "esm2svd", "nn_kmer2"],
               _highband(100.0), needs_esm2=True),
    BaseConfig("hiband_150", ["desc", "esm2svd", "nn_kmer2"],
               _highband(150.0), needs_esm2=True),
    BaseConfig("hiband_250", ["desc", "esm2svd", "nn_kmer2"],
               _highband(250.0), needs_esm2=True),
    BaseConfig("hiband_350", ["desc", "esm2svd", "nn_kmer2"],
               _highband(350.0), needs_esm2=True),
    BaseConfig("hiband_500", ["desc", "esm2svd", "nn_kmer2"],
               _highband(500.0), needs_esm2=True),
    BaseConfig("hiband_700", ["desc", "esm2svd", "nn_kmer2"],
               _highband(700.0), needs_esm2=True),
    BaseConfig("hiband_1000", ["desc", "esm2svd", "nn_kmer2"],
               _highband(1000.0), needs_esm2=True),
    BaseConfig("cdf_integrated", ["desc", "esm2svd", "nn_kmer2"],
               SurvivalIntegratedRegressor, needs_esm2=True),

    # The gamma mis-scaling is a property of SVR's default, not of any one
    # embedding, so it was costing every SVR in the zoo roughly the same.
    BaseConfig("svr_esm_t", ["esm"],
               lambda: _svr(C=52.775728, epsilon=1.478527, gamma=0.002924),
               target="sqrt", needs_esm=True),
    BaseConfig("svr_desc_t", ["desc"],
               lambda: _svr(C=67.794602, epsilon=1.088188, gamma=0.005708),
               target="sqrt"),
    BaseConfig("knn_esm_t", ["esm"], lambda: _knn(5),
               target="sqrt", needs_esm=True),
    # xgb_desc_nnk_p08 was tuned too and is deliberately NOT here. Its search
    # gain was +0.0038 on seed 7, barely over the 0.003 fold-noise threshold
    # and on seed 42 it came out at -0.0002. The gain was the search fitting
    # one fold assignment, which is exactly what the separate tuning seed
    # exists to expose. Same for lgbm_desc_esmsvd_nnk_p08 (+0.0004 over 25
    # trials) and the CatBoost configurations, left untuned at their defaults.
]


# --------------------------------------------------------------------------- #
# Feature assembly
# --------------------------------------------------------------------------- #

@dataclass
class FeatureStore:
    """Every precomputable block, held once and sliced per fold.

    Nothing in here is fitted on labels. The label-derived neighbourhood
    features are produced per fold by `assemble`, which is the only place that
    touches `y`.
    """
    desc_train: np.ndarray
    desc_test: np.ndarray
    dpc_train: np.ndarray
    dpc_test: np.ndarray
    sim_tt: Dict[str, np.ndarray]
    sim_et: Dict[str, np.ndarray]
    esm_train: Optional[np.ndarray] = None
    esm_test: Optional[np.ndarray] = None
    esm2_train: Optional[np.ndarray] = None
    esm2_test: Optional[np.ndarray] = None
    svd_components: int = 40
    esm_svd_components: int = 64
    esm2_svd_components: int = 64

    @property
    def has_esm(self) -> bool:
        return self.esm_train is not None

    @property
    def has_esm2(self) -> bool:
        return self.esm2_train is not None


def build_feature_store(train_seqs: Sequence[str], test_seqs: Sequence[str],
                        esm_train: Optional[np.ndarray] = None,
                        esm_test: Optional[np.ndarray] = None,
                        esm2_train: Optional[np.ndarray] = None,
                        esm2_test: Optional[np.ndarray] = None,
                        verbose: bool = True) -> FeatureStore:
    """Compute descriptors, dipeptide counts and similarity matrices once."""
    t0 = time.time()
    desc_train, names = featurise_many(train_seqs, include_dpc=False)
    desc_test, _ = featurise_many(test_seqs, include_dpc=False)
    keep = desc_train.std(axis=0) > 1e-12
    desc_train, desc_test = desc_train[:, keep], desc_test[:, keep]

    full_train, full_names = featurise_many(train_seqs, include_dpc=True)
    full_test, _ = featurise_many(test_seqs, include_dpc=True)
    dpc_idx = [i for i, n in enumerate(full_names) if n.startswith("dpc_")]

    store = FeatureStore(
        desc_train=desc_train, desc_test=desc_test,
        dpc_train=full_train[:, dpc_idx], dpc_test=full_test[:, dpc_idx],
        sim_tt={"edit": edit_similarity(train_seqs, train_seqs),
                "kmer2": kmer_similarity(train_seqs, train_seqs, k=2)},
        sim_et={"edit": edit_similarity(test_seqs, train_seqs),
                "kmer2": kmer_similarity(test_seqs, train_seqs, k=2)},
        esm_train=esm_train, esm_test=esm_test,
        esm2_train=esm2_train, esm2_test=esm2_test)
    if verbose:
        print(f"feature store: descriptors {desc_train.shape}, "
              f"dpc {store.dpc_train.shape}"
              + (f", esm {esm_train.shape}" if store.has_esm else "")
              + (f", esm2 {esm2_train.shape}" if store.has_esm2 else "")
              + f"  ({time.time() - t0:.1f}s)")
    return store


# An application target is either ("train", row_index_array) or ("test", None).
Application = Tuple[str, Optional[np.ndarray]]


def assemble(store: FeatureStore, blocks: Sequence[str], y: np.ndarray,
             fit_idx: np.ndarray, applications: Sequence[Application]
             ) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Build the fit matrix and one matrix per application target.

    Anything with parameters, the SVD projections and the neighbourhood target
    encoder, is fitted on `fit_idx` alone. Training rows receive neighbourhood
    features with their own label excluded, which is the same information a test
    peptide gets, so the two are on equal footing.

    Several targets are assembled in one call so that each fold fits its SVD and
    its encoder once, whether the caller wants validation rows, the test set, or
    both.
    """
    fit_parts: List[np.ndarray] = []
    apply_parts: List[List[np.ndarray]] = [[] for _ in applications]

    def emit(train_fn: Callable[[np.ndarray], np.ndarray],
             test_fn: Callable[[], np.ndarray]) -> None:
        for slot, (kind, idx) in enumerate(applications):
            if kind == "train":
                apply_parts[slot].append(train_fn(idx))
            elif kind == "test":
                apply_parts[slot].append(test_fn())
            else:
                raise ValueError(f"unknown application target {kind!r}")

    for block in blocks:
        if block == "desc":
            fit_parts.append(store.desc_train[fit_idx])
            emit(lambda idx: store.desc_train[idx], lambda: store.desc_test)
        elif block == "dpc":
            fit_parts.append(store.dpc_train[fit_idx])
            emit(lambda idx: store.dpc_train[idx], lambda: store.dpc_test)
        elif block == "dpcsvd":
            svd = TruncatedSVD(n_components=store.svd_components,
                               random_state=0)
            fit_parts.append(svd.fit_transform(store.dpc_train[fit_idx]))
            emit(lambda idx, s=svd: s.transform(store.dpc_train[idx]),
                 lambda s=svd: s.transform(store.dpc_test))
        elif block == "esm":
            _require_esm(store)
            fit_parts.append(store.esm_train[fit_idx])
            emit(lambda idx: store.esm_train[idx], lambda: store.esm_test)
        elif block == "esmsvd":
            _require_esm(store)
            svd = TruncatedSVD(n_components=store.esm_svd_components,
                               random_state=0)
            fit_parts.append(svd.fit_transform(store.esm_train[fit_idx]))
            emit(lambda idx, s=svd: s.transform(store.esm_train[idx]),
                 lambda s=svd: s.transform(store.esm_test))
        elif block == "esm2":
            _require_esm2(store)
            fit_parts.append(store.esm2_train[fit_idx])
            emit(lambda idx: store.esm2_train[idx], lambda: store.esm2_test)
        elif block == "esm2svd":
            _require_esm2(store)
            svd = TruncatedSVD(n_components=store.esm2_svd_components,
                               random_state=0)
            fit_parts.append(svd.fit_transform(store.esm2_train[fit_idx]))
            emit(lambda idx, s=svd: s.transform(store.esm2_train[idx]),
                 lambda s=svd: s.transform(store.esm2_test))
        elif block.startswith("nn_"):
            view = block[3:]
            encoder = SimilarityTargetEncoder(prefix=view).fit(y[fit_idx])
            fit_parts.append(encoder.transform(
                store.sim_tt[view][np.ix_(fit_idx, fit_idx)],
                exclude_self=True))
            emit(lambda idx, e=encoder, v=view: e.transform(
                     store.sim_tt[v][np.ix_(idx, fit_idx)]),
                 lambda e=encoder, v=view: e.transform(
                     store.sim_et[v][:, fit_idx]))
        else:
            raise ValueError(f"unknown feature block {block!r}")

    return np.hstack(fit_parts), [np.hstack(parts) for parts in apply_parts]


def _require_esm(store: FeatureStore) -> None:
    if not store.has_esm:
        raise RuntimeError(
            "an ESM feature block was requested but no embeddings were loaded; "
            "run esm_embeddings.py first or pass --no-esm")


def _require_esm2(store: FeatureStore) -> None:
    if not store.has_esm2:
        raise RuntimeError(
            "an esm2 feature block was requested but the second embedding was "
            "not loaded; run esm_embeddings.py --model esm2_t33_650M_UR50D "
            "first or pass --no-esm2")


# --------------------------------------------------------------------------- #
# Cross-validation
# --------------------------------------------------------------------------- #

@dataclass
class CVResult:
    name: str
    oof: np.ndarray                 # averaged over repeats
    oof_per_repeat: np.ndarray
    test: np.ndarray
    r2_mean: float
    r2_sd: float
    seconds: float


def _param_fingerprint(config: BaseConfig) -> str:
    """A short, stable hash of the estimator's hyper-parameters.

    Without this the cache key ignores the model's own settings, so editing a
    configuration's parameters in place would silently reuse the results of the
    old ones. Nested estimator objects are skipped because their reprs are not
    stable; `deep=True` already exposes their parameters under prefixed keys.
    """
    try:
        params = config.factory().get_params(deep=True)
    except Exception:
        return "nofp"
    blob = ";".join(f"{k}={v}" for k, v in sorted(
        (k, str(v)) for k, v in params.items()
        if not hasattr(v, "get_params")))
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:10]


def _cache_signature(config: BaseConfig, n_splits: int, n_repeats: int,
                     seed: int, n_train: int, esm_tag: str = "",
                     esm2_tag: str = "") -> str:
    """Identity of a cached result: anything that would change the numbers.

    The embedding tags belong in here. Two runs that differ only in which ESM
    checkpoint was loaded produce different numbers under the same config
    name, so without the tag a 650M run would silently reuse 35M results. Only
    the tags a config actually reads are recorded, which keeps a change of
    checkpoint from invalidating the descriptor-only results.

    The sample-weight exponent follows the same rule and is appended only when
    it is non-zero. Recording it unconditionally would have been correct but
    wasteful: it changes the signature of all 49 configurations when only 9 of
    them are weighted, discarding hours of valid cached work.
    """
    parts = [config.name, ",".join(config.blocks), config.target,
             str(n_splits), str(n_repeats), str(seed), str(n_train),
             _param_fingerprint(config)]
    if config.weight_alpha:
        parts.append(f"w{config.weight_alpha:g}")
    if any(b in ("esm", "esmsvd") for b in config.blocks):
        parts.append(esm_tag)
    if any(b in ("esm2", "esm2svd") for b in config.blocks):
        parts.append(esm2_tag)
    return "|".join(parts)


def load_cached(config: BaseConfig, cache_dir: Path, signature: str
                ) -> Optional[CVResult]:
    """Return a cached CV result if one matching this exact setup exists."""
    path = cache_dir / f"{config.name}.npz"
    if not path.exists():
        return None
    try:
        data = np.load(path, allow_pickle=False)
        if str(data["signature"]) != signature:
            return None
        return CVResult(name=config.name, oof=data["oof"],
                        oof_per_repeat=data["oof_per_repeat"],
                        test=data["test"], r2_mean=float(data["r2_mean"]),
                        r2_sd=float(data["r2_sd"]),
                        seconds=float(data["seconds"]))
    except (KeyError, ValueError, OSError):
        return None


def save_cached(result: CVResult, cache_dir: Path, signature: str) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache_dir / f"{result.name}.npz", oof=result.oof,
             oof_per_repeat=result.oof_per_repeat, test=result.test,
             r2_mean=result.r2_mean, r2_sd=result.r2_sd,
             seconds=result.seconds, signature=signature)


def _fit_weighted(model: object, X: np.ndarray, y: np.ndarray,
                  weights: Optional[np.ndarray]) -> None:
    """Fit `model`, routing sample weights through a pipeline if need be.

    Pipeline.fit only accepts fit parameters addressed to a named step, so a
    bare sample_weight= would be rejected; the final step's name prefixes it.
    MLPRegressor and KNeighborsRegressor accept no weights at all, which is why
    the configs built on them keep weight_alpha at 0.
    """
    if weights is None:
        model.fit(X, y)
    elif isinstance(model, Pipeline):
        model.fit(X, y, **{f"{model.steps[-1][0]}__sample_weight": weights})
    else:
        model.fit(X, y, sample_weight=weights)


def run_config(config: BaseConfig, store: FeatureStore, y: np.ndarray,
               splits: Sequence[Tuple[np.ndarray, np.ndarray]],
               n_splits: int, clip: Tuple[float, float],
               verbose: bool = True) -> CVResult:
    """Cross-validate one configuration and predict the test set from the folds.

    The test prediction is the average of every fold model's prediction rather
    than one refit on all the data. That keeps the test column statistically
    comparable to the out-of-fold column the blend weights are fitted on: both
    are averages over the same number of models trained on the same fraction of
    the data. A single full refit would be a lower-variance predictor than the
    OOF it is blended against, which quietly miscalibrates the weights.
    """
    forward, inverse = TARGET_TRANSFORMS[config.target]
    y_transformed = forward(y)
    n_repeats = len(splits) // n_splits
    weights = None
    if config.weight_alpha:
        weights = y ** config.weight_alpha
        weights = weights / weights.mean()
    oof = np.zeros((n_repeats, len(y)))
    test_accumulator = np.zeros(store.desc_test.shape[0])
    lo, hi = clip
    t0 = time.time()

    for i, (fit_idx, val_idx) in enumerate(splits):
        X_fit, (X_val, X_test) = assemble(
            store, config.blocks, y, fit_idx,
            [("train", val_idx), ("test", None)])
        model = config.factory()
        _fit_weighted(model, X_fit, y_transformed[fit_idx],
                      None if weights is None else weights[fit_idx])
        oof[i // n_splits, val_idx] = np.clip(
            inverse(model.predict(X_val)), lo, hi)
        test_accumulator += np.clip(inverse(model.predict(X_test)), lo, hi)

    test_pred = test_accumulator / len(splits)
    per_repeat = np.array([r2_score(y, oof[r]) for r in range(n_repeats)])
    result = CVResult(name=config.name, oof=oof.mean(axis=0),
                      oof_per_repeat=oof, test=test_pred,
                      r2_mean=float(per_repeat.mean()),
                      r2_sd=float(per_repeat.std()),
                      seconds=time.time() - t0)
    if verbose:
        print(f"  {config.name:24s} R2 = {result.r2_mean:.4f} "
              f"+- {result.r2_sd:.4f}   [{result.seconds:.0f}s]", flush=True)
    return result


# --------------------------------------------------------------------------- #
# Blending
# --------------------------------------------------------------------------- #

def blend_mean(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.ones(P.shape[1]) / P.shape[1]


def blend_nnls(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    weights, _ = nnls(P, y)
    return weights


def blend_ridge_positive(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    model = Ridge(alpha=1.0, positive=True, fit_intercept=False)
    model.fit(P, y)
    return model.coef_


def blend_caruana(P: np.ndarray, y: np.ndarray, rounds: int = 60) -> np.ndarray:
    """Greedy forward selection with replacement (Caruana et al., 2004).

    Starts from an empty ensemble and repeatedly adds whichever model most
    improves the running average, allowing repeats so a strong model can take
    more weight. Because the result is always a convex combination of base
    predictions it cannot extrapolate, which makes it markedly harder to
    overfit than an unconstrained regression on the same inputs.
    """
    n_models = P.shape[1]
    counts = np.zeros(n_models)
    current = np.zeros(len(y))
    chosen = 0
    for _ in range(rounds):
        best_score, best_idx = -np.inf, 0
        for i in range(n_models):
            candidate = (current * chosen + P[:, i]) / (chosen + 1)
            score = r2_score(y, candidate)
            if score > best_score:
                best_score, best_idx = score, i
        current = (current * chosen + P[:, best_idx]) / (chosen + 1)
        chosen += 1
        counts[best_idx] += 1
    return counts / counts.sum()


def blend_convex(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least squares under a simplex constraint: weights >= 0 and summing to 1.

    This is the blend the diagnostics argue for. Caruana selection is convex but
    greedy, so it concentrates weight on a few models and leaves some of the
    achievable fit behind. NNLS and positive ridge optimise properly but let the
    weights sum above one (measured: 1.10 and 1.09), which amplifies the base
    predictions and can extrapolate past them, unattractive on a ~128-row
    private split.

    Constraining the weights to the simplex keeps the result a genuine convex
    combination, every prediction stays inside the range its base models
    span, while still solving for the optimum rather than approaching it one
    greedy step at a time.
    """
    from scipy.optimize import minimize

    n_models = P.shape[1]
    start = np.full(n_models, 1.0 / n_models)

    def loss(w):
        return float(np.mean((P @ w - y) ** 2))

    def grad(w):
        residual = P @ w - y
        return 2.0 * (P.T @ residual) / len(y)

    result = minimize(
        loss, start, jac=grad, method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0,
                      "jac": lambda w: np.ones_like(w)}],
        options={"maxiter": 500, "ftol": 1e-10})
    weights = np.clip(result.x, 0.0, None)
    total = weights.sum()
    return weights / total if total > 0 else start


def blend_convex_calibrated(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Convex blend, then one scalar gain correcting ensemble shrinkage.

    Averaging regresses predictions toward the mean: an ensemble's spread is
    narrower than the truth's, so the large values it should be reaching are
    systematically under-predicted. Unconstrained blends recover some of that
    by letting their weights sum above one (measured: 1.09-1.10), which is why
    they score ~0.005 higher than any convex blend here.

    Rather than buy that correction with 28 free weights, this fits the convex
    combination first and then a single slope through the origin, one
    parameter, fitted on the same rows, for a bias that is genuinely there.
    The returned weights are the scaled ones, so the caller needs no special
    handling.
    """
    weights = blend_convex(P, y)
    blended = P @ weights
    denominator = float(blended @ blended)
    if denominator <= 0:
        return weights
    gain = float(blended @ y) / denominator
    # A gain far from 1 would mean something is wrong rather than shrunk.
    gain = float(np.clip(gain, 0.8, 1.3))
    return weights * gain


BLENDERS: Dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "mean": blend_mean,
    "nnls": blend_nnls,
    "ridge": blend_ridge_positive,
    "caruana": blend_caruana,
    "convex": blend_convex,
    "convex_cal": blend_convex_calibrated,
}


def fit_monotone_cubic(pred: np.ndarray, y: np.ndarray,
                       n_grid: int = 512) -> Callable[[np.ndarray], np.ndarray]:
    """Fit a non-decreasing cubic calibration of blend prediction onto label.

    R2 here is capped at the squared correlation of the prediction with the
    label, and the blend sits within 0.002 of that cap, so no change to the
    weights can help any more. What is still available is the gap between
    Pearson (0.6975) and Spearman (0.7100): the ranking carries slightly more
    than a straight line extracts, and a curve can collect it.

    The curve must be monotone. An unconstrained cubic scores better by bending
    *downward* over the top ~18% of the prediction range, which is a rank
    inversion in the sparsest and highest-leverage band, it would reorder
    exactly the peptides that dominate the squared error. Forcing the curve to
    be non-decreasing (a running maximum over the fitted grid) removes that
    behaviour and *improves* the honest score, which says the downward bend was
    noise: +0.0062 against +0.0039 unconstrained, at 11 sigma over 25 paired
    outer-fold seeds.

    Unregularised isotonic regression is monotone too, but has a knot per point
    and overfits here (-0.0043 honest). Four parameters is the right budget.
    """
    coeffs = np.polyfit(pred, y, 3)
    grid = np.linspace(float(pred.min()), float(pred.max()), n_grid)
    curve = np.maximum.accumulate(np.polyval(coeffs, grid))

    def apply(values: np.ndarray) -> np.ndarray:
        return np.interp(np.clip(values, grid[0], grid[-1]), grid, curve)

    return apply


def evaluate_blend(P: np.ndarray, y: np.ndarray, blender: Callable,
                   clip: Tuple[float, float], n_splits: int = 5,
                   n_seeds: int = 5,
                   calibrate: bool = False) -> Tuple[float, float]:
    """Score a blending rule under an outer K-fold over the OOF rows.

    Fitting blend weights on the same rows used to score them is optimistic,
    so the weights are refitted inside each outer fold.
    """
    lo, hi = clip
    scores = []
    for seed in range(n_seeds):
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        pred = np.zeros(len(y))
        for fit_idx, val_idx in kf.split(P):
            weights = blender(P[fit_idx], y[fit_idx])
            raw = np.clip(P[val_idx] @ weights, lo, hi)
            if calibrate:
                # Fitted on this fold's own blend predictions, so the
                # calibrator never sees a row it is scored on.
                fitted = np.clip(P[fit_idx] @ weights, lo, hi)
                raw = np.clip(fit_monotone_cubic(fitted, y[fit_idx])(raw),
                              lo, hi)
            pred[val_idx] = raw
        scores.append(r2_score(y, pred))
    return float(np.mean(scores)), float(np.std(scores))


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def load_data(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    for frame in (train, test):
        frame["sequence"] = frame["sequence"].str.strip().str.upper()
    return train, test


def load_esm(cache_dir: Path, tag: str, n_train: int, n_test: int
             ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    train_path = cache_dir / f"esm_train_{tag}.npy"
    test_path = cache_dir / f"esm_test_{tag}.npy"
    if not (train_path.exists() and test_path.exists()):
        return None, None
    train_emb = np.load(train_path).astype(np.float64)
    test_emb = np.load(test_path).astype(np.float64)
    if train_emb.shape[0] != n_train or test_emb.shape[0] != n_test:
        print(f"warning: ESM cache row counts {train_emb.shape[0]}/"
              f"{test_emb.shape[0]} do not match the data "
              f"({n_train}/{n_test}); ignoring the cache")
        return None, None
    return train_emb, test_emb


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train peptide activity regressors and write a submission.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    io_group = parser.add_argument_group("input / output")
    io_group.add_argument("--data", type=Path, default=Path("data"),
                          help="directory containing train.csv and test.csv")
    io_group.add_argument("--cache", type=Path, default=Path("cache"),
                          help="directory holding the ESM embedding caches")
    io_group.add_argument("--output", type=Path, default=Path("submission.csv"),
                          help="path for the submission CSV")
    io_group.add_argument("--report", type=Path, default=None,
                          help="optional path for a JSON report of CV scores")
    io_group.add_argument("--oof-cache", type=Path, default=Path("oof"),
                          help="directory for cached out-of-fold predictions; "
                               "a configuration is reused when its name, "
                               "blocks, target and fold settings all match")
    io_group.add_argument("--no-cache", action="store_true",
                          help="ignore and do not write the OOF cache")

    cv_group = parser.add_argument_group("cross-validation")
    cv_group.add_argument("--folds", type=int, default=5,
                          help="number of K-fold splits")
    cv_group.add_argument("--repeats", type=int, default=3,
                          help="number of times the K-fold is repeated")
    cv_group.add_argument("--seed", type=int, default=42,
                          help="random seed for the fold assignment")

    model_group = parser.add_argument_group("models")
    model_group.add_argument("--models", nargs="*", default=None,
                             metavar="NAME",
                             help="subset of the model zoo to run "
                                  "(default: all available)")
    model_group.add_argument("--list-models", action="store_true",
                             help="print the available configurations and exit")
    model_group.add_argument("--blend", choices=sorted(BLENDERS),
                             default="mean",
                             help="how base predictions are combined; with the "
                                  "monotone cubic recalibration in place the "
                                  "parameter-free 'mean' beats every fitted "
                                  "rule (+0.0102 over ridge at 17 sigma) and "
                                  "has no weights to overfit, see README "
                                  "section 6")
    model_group.add_argument("--no-calibrate", action="store_true",
                             help="skip the monotone cubic recalibration of "
                                  "the blend (worth +0.0062 at 11 sigma; see "
                                  "fit_monotone_cubic)")
    model_group.add_argument("--no-esm", action="store_true",
                             help="skip configurations that need embeddings")
    model_group.add_argument("--esm-tag", default="esm2_t12_35M_UR50D_mean",
                             help="which ESM cache files to load")
    model_group.add_argument("--no-esm2", action="store_true",
                             help="skip configurations that need the second, "
                                  "larger embedding")
    model_group.add_argument("--esm2-tag", default="esm2_t33_650M_UR50D_mean",
                             help="a second ESM cache loaded alongside the "
                                  "first, giving the blend a view that is "
                                  "decorrelated from the rest of the pool")
    model_group.add_argument("--quick", action="store_true",
                             help="fast smoke test: 3 folds, 1 repeat, "
                                  "descriptor models only")
    parser.add_argument("--quiet", action="store_true",
                        help="suppress per-model progress output")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    verbose = not args.quiet

    if args.list_models:
        for config in MODEL_ZOO:
            flag = "".join([" (needs ESM)" if config.needs_esm else "",
                            " (needs ESM2)" if config.needs_esm2 else ""])
            print(f"{config.name:28s} blocks={','.join(config.blocks):<40s} "
                  f"target={config.target}{flag}")
        return 0

    if args.quick:
        args.folds, args.repeats = 3, 1

    train_df, test_df = load_data(args.data)
    y = train_df["label"].to_numpy(float)
    clip = (float(y.min()), float(y.max()))
    if verbose:
        print(f"train {len(train_df)} rows, test {len(test_df)} rows; "
              f"label range [{clip[0]:g}, {clip[1]:g}]")

    esm_train = esm_test = None
    if not args.no_esm and not args.quick:
        esm_train, esm_test = load_esm(args.cache, args.esm_tag,
                                       len(train_df), len(test_df))
        if esm_train is None and verbose:
            print("no ESM cache found; continuing with descriptor models only")

    esm2_train = esm2_test = None
    if not args.no_esm2 and not args.quick:
        esm2_train, esm2_test = load_esm(args.cache, args.esm2_tag,
                                         len(train_df), len(test_df))
        if esm2_train is None and verbose:
            print(f"no cache for {args.esm2_tag}; skipping the "
                  f"configurations that need it")

    store = build_feature_store(train_df["sequence"].tolist(),
                                test_df["sequence"].tolist(),
                                esm_train, esm_test, esm2_train, esm2_test,
                                verbose=verbose)

    selected = [c for c in MODEL_ZOO
                if (args.models is None or c.name in args.models)
                and (store.has_esm or not c.needs_esm)
                and (store.has_esm2 or not c.needs_esm2)]
    if args.quick:
        selected = [c for c in selected if "esm" not in c.name][:4]
    if not selected:
        print("error: no configurations selected", file=sys.stderr)
        return 1
    if args.models:
        unknown = set(args.models) - {c.name for c in MODEL_ZOO}
        if unknown:
            print(f"error: unknown model(s): {', '.join(sorted(unknown))}",
                  file=sys.stderr)
            return 1

    cv = RepeatedKFold(n_splits=args.folds, n_repeats=args.repeats,
                       random_state=args.seed)
    splits = list(cv.split(store.desc_train))

    if verbose:
        print(f"\ncross-validating {len(selected)} configurations "
              f"({args.folds}-fold x {args.repeats})")
    results: List[CVResult] = []
    for config in selected:
        signature = _cache_signature(config, args.folds, args.repeats,
                                     args.seed, len(y), args.esm_tag,
                                     args.esm2_tag)
        cached = (None if args.no_cache
                  else load_cached(config, args.oof_cache, signature))
        if cached is not None:
            results.append(cached)
            if verbose:
                print(f"  {config.name:24s} R2 = {cached.r2_mean:.4f} "
                      f"+- {cached.r2_sd:.4f}   [cached]")
            continue
        result = run_config(config, store, y, splits, args.folds, clip, verbose)
        if not args.no_cache:
            save_cached(result, args.oof_cache, signature)
        results.append(result)

    P = np.column_stack([r.oof for r in results])
    T = np.column_stack([r.test for r in results])

    if verbose:
        print("\nblending rules (outer 5-fold over the OOF rows):")
    calibrate = not args.no_calibrate
    blend_scores = {}
    for name, blender in BLENDERS.items():
        mean, sd = evaluate_blend(P, y, blender, clip, calibrate=calibrate)
        blend_scores[name] = {"r2": mean, "sd": sd}
        if verbose:
            print(f"  {name:8s} R2 = {mean:.4f} +- {sd:.4f}")

    weights = BLENDERS[args.blend](P, y)
    oof_blend = np.clip(P @ weights, clip[0], clip[1])
    predictions = np.clip(T @ weights, clip[0], clip[1])
    if calibrate:
        # Fitted on the out-of-fold blend column and applied to the test
        # column. No test label is involved, and the score reported above was
        # obtained with the calibrator refitted inside each outer fold.
        calibrator = fit_monotone_cubic(oof_blend, y)
        before = predictions
        predictions = np.clip(calibrator(predictions), clip[0], clip[1])
        if verbose:
            print(f"\nmonotone cubic recalibration: test predictions "
                  f"mean {before.mean():.1f} -> {predictions.mean():.1f}, "
                  f"sd {before.std():.1f} -> {predictions.std():.1f}")
    best_solo = max(results, key=lambda r: r.r2_mean)

    if verbose:
        print(f"\nblend = {args.blend}; "
              f"honest R2 = {blend_scores[args.blend]['r2']:.4f} "
              f"(best single model {best_solo.name} at {best_solo.r2_mean:.4f})")
        print("weights:")
        for idx in np.argsort(-weights):
            if weights[idx] > 1e-4:
                print(f"  {results[idx].name:24s} {weights[idx]:.3f}")

    submission = pd.DataFrame({"id": test_df["id"], "label": predictions})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False)
    if verbose:
        print(f"\nwrote {args.output} ({len(submission)} rows); "
              f"predictions span [{predictions.min():.2f}, "
              f"{predictions.max():.2f}], mean {predictions.mean():.1f}")

    if args.report:
        report = {
            "folds": args.folds, "repeats": args.repeats, "seed": args.seed,
            "blend": args.blend,
            "base_models": {r.name: {"r2": r.r2_mean, "sd": r.r2_sd,
                                     "seconds": r.seconds} for r in results},
            "blend_scores": blend_scores,
            "weights": {r.name: float(w) for r, w in zip(results, weights)},
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2))
        if verbose:
            print(f"wrote {args.report}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
