"""Hyper-parameter search for the strongest base configurations.

Guard against tuning into the validation
----------------------------------------
Searching hyper-parameters against a CV score and then reporting that same
score is self-congratulatory: with enough trials the search finds the fold
assignment's quirks, not a better model. So the search here runs on a
DIFFERENT fold seed (`--tune-seed`, default 7) from the one `train.py`
evaluates on (default 42). The number this script prints is the tuning score;
the number that counts is what `train.py` reports afterwards on folds the
search never saw.

The search is also deliberately narrow. Each space is centred on the defaults
already in `train.py`, because on 1540 rows the difference between a good and
a great hyper-parameter set is worth a fraction of what feature choice and
blending are worth, and a wide search mostly buys variance.

Usage
-----
    python tune.py --config lgbm_desc_nnk --trials 40
    python tune.py --config et_desc_svd --trials 30 --folds 5
    python tune.py --all --trials 25 --out tuned_params.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import optuna
from sklearn.metrics import r2_score
from sklearn.model_selection import RepeatedKFold

from train import (BaseConfig, FeatureStore, TARGET_TRANSFORMS, assemble,
                   build_feature_store, load_data, load_esm,
                   _catboost, _extra_trees, _knn, _lightgbm, _mlp, _ridge,
                   _svr, _xgboost)

optuna.logging.set_verbosity(optuna.logging.WARNING)


# --------------------------------------------------------------------------- #
# Search spaces
# --------------------------------------------------------------------------- #

def space_extra_trees(trial: optuna.Trial) -> Dict:
    return dict(
        n_estimators=trial.suggest_int("n_estimators", 400, 1200, step=200),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 6),
        max_features=trial.suggest_float("max_features", 0.25, 0.95),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 12),
    )


def space_lightgbm(trial: optuna.Trial) -> Dict:
    return dict(
        n_estimators=trial.suggest_int("n_estimators", 400, 1600, step=200),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
        num_leaves=trial.suggest_int("num_leaves", 7, 48),
        min_child_samples=trial.suggest_int("min_child_samples", 8, 45),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 0.9),
        reg_lambda=trial.suggest_float("reg_lambda", 0.1, 20.0, log=True),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
    )


def space_catboost(trial: optuna.Trial) -> Dict:
    return dict(
        iterations=trial.suggest_int("iterations", 500, 1800, step=100),
        learning_rate=trial.suggest_float("learning_rate", 0.015, 0.09, log=True),
        depth=trial.suggest_int("depth", 4, 8),
        l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
        random_strength=trial.suggest_float("random_strength", 0.2, 3.0),
    )


def space_xgboost(trial: optuna.Trial) -> Dict:
    return dict(
        n_estimators=trial.suggest_int("n_estimators", 400, 1600, step=200),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
        max_depth=trial.suggest_int("max_depth", 3, 9),
        min_child_weight=trial.suggest_float("min_child_weight", 1.0, 20.0,
                                             log=True),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 0.9),
        reg_lambda=trial.suggest_float("reg_lambda", 0.5, 20.0, log=True),
    )


# Which family each tunable configuration belongs to, and the blocks it sees.
# The gradient-boosted spaces above cover the pool's most correlated members.
# The spaces below cover the least correlated ones, which is where the blend
# actually puts its weight: ridge, SVR, k-NN and the MLPs together hold about
# 38% of the ridge blend's mass while running on untouched defaults. Section 6
# of the README explains why that is the more promising target.

MLP_SHAPES = [(128,), (256,), (512,), (256, 64), (512, 128), (256, 128, 32)]


def space_mlp(trial: optuna.Trial) -> Dict:
    return dict(
        hidden=MLP_SHAPES[trial.suggest_int("shape", 0, len(MLP_SHAPES) - 1)],
        alpha=trial.suggest_float("alpha", 1e-5, 1.0, log=True),
        learning_rate_init=trial.suggest_float("learning_rate_init",
                                               5e-4, 1e-2, log=True),
    )


def space_ridge(trial: optuna.Trial) -> Dict:
    return dict(alpha=trial.suggest_float("alpha", 1.0, 3000.0, log=True))


def space_svr(trial: optuna.Trial) -> Dict:
    return dict(
        C=trial.suggest_float("C", 1.0, 600.0, log=True),
        epsilon=trial.suggest_float("epsilon", 0.01, 5.0, log=True),
        gamma=trial.suggest_float("gamma", 1e-5, 1e-2, log=True),
    )


def space_knn(trial: optuna.Trial) -> Dict:
    return dict(n_neighbors=trial.suggest_int("n_neighbors", 3, 40))


TUNABLE: Dict[str, Dict] = {
    "et_desc": dict(blocks=["desc"], factory=_extra_trees,
                    space=space_extra_trees, target="raw"),
    "et_desc_svd": dict(blocks=["desc", "dpcsvd"], factory=_extra_trees,
                        space=space_extra_trees, target="raw"),
    "lgbm_desc_nnk": dict(blocks=["desc", "nn_kmer2"], factory=_lightgbm,
                          space=space_lightgbm, target="raw"),
    "lgbm_desc_svd_nnk": dict(blocks=["desc", "dpcsvd", "nn_kmer2"],
                              factory=_lightgbm, space=space_lightgbm,
                              target="raw"),
    "cat_desc_nnk": dict(blocks=["desc", "nn_kmer2"], factory=_catboost,
                         space=space_catboost, target="raw"),
    "xgb_desc_nnk": dict(blocks=["desc", "nn_kmer2"], factory=_xgboost,
                         space=space_xgboost, target="raw"),
    "lgbm_desc_esmsvd_nnk": dict(blocks=["desc", "esmsvd", "nn_kmer2"],
                                 factory=_lightgbm, space=space_lightgbm,
                                 target="raw", needs_esm=True),
    "cat_all": dict(blocks=["desc", "dpcsvd", "esmsvd", "nn_kmer2"],
                    factory=_catboost, space=space_catboost, target="raw",
                    needs_esm=True),

    # --- where the blend's weight actually sits --------------------------
    # `defaults` records the kwargs the zoo entry uses, so the baseline this
    # script compares against is the model train.py really runs, not the
    # factory default. ridge_esm*_sqrt is built as _ridge(100.0), for example.
    "mlp_esm650_sqrt": dict(blocks=["esm2"], factory=_mlp, space=space_mlp,
                            target="sqrt", needs_esm2=True),
    "ridge_esm650_sqrt": dict(blocks=["esm2"], factory=_ridge,
                              space=space_ridge, target="sqrt",
                              needs_esm2=True, defaults=dict(alpha=100.0)),
    "svr_esm650_sqrt": dict(blocks=["esm2"], factory=_svr, space=space_svr,
                            target="sqrt", needs_esm2=True),
    "knn_esm650_sqrt": dict(blocks=["esm2"], factory=_knn, space=space_knn,
                            target="sqrt", needs_esm2=True),
    "mlp_esm_sqrt": dict(blocks=["esm"], factory=_mlp, space=space_mlp,
                         target="sqrt", needs_esm=True),
    "mlp_desc_sqrt": dict(blocks=["desc"], factory=_mlp, space=space_mlp,
                          target="sqrt"),
    "cat_all_p08": dict(blocks=["desc", "dpcsvd", "esmsvd", "nn_kmer2"],
                        factory=_catboost, space=space_catboost,
                        target="pow08", needs_esm=True),
    "cat_all650_p08": dict(blocks=["desc", "dpcsvd", "esm2svd", "nn_kmer2"],
                           factory=_catboost, space=space_catboost,
                           target="pow08", needs_esm2=True),
    "lgbm_desc_esmsvd_nnk_p08": dict(blocks=["desc", "esmsvd", "nn_kmer2"],
                                     factory=_lightgbm, space=space_lightgbm,
                                     target="pow08", needs_esm=True),

    # The remaining tree models carrying real blend weight.
    "xgb_desc_nnk_p08": dict(blocks=["desc", "nn_kmer2"], factory=_xgboost,
                             space=space_xgboost, target="pow08"),
    "lgbm_desc_nnk_p08": dict(blocks=["desc", "nn_kmer2"], factory=_lightgbm,
                              space=space_lightgbm, target="pow08"),
    "et_desc_sqrt": dict(blocks=["desc"], factory=_extra_trees,
                         space=space_extra_trees, target="sqrt"),

    # The gamma="scale" mis-scaling that cost svr_esm650 ~0.07 R2 is a property
    # of the default, not of the 650M embedding, so it applies to every SVR in
    # the zoo. These two are the same bug at 480 and 186 input dimensions.
    "svr_esm_sqrt": dict(blocks=["esm"], factory=_svr, space=space_svr,
                         target="sqrt", needs_esm=True),
    "svr_desc_sqrt": dict(blocks=["desc"], factory=_svr, space=space_svr,
                          target="sqrt"),
    "knn_esm_sqrt": dict(blocks=["esm"], factory=_knn, space=space_knn,
                         target="sqrt", needs_esm=True),
}


def score_params(spec: Dict, params: Dict, store: FeatureStore, y: np.ndarray,
                 splits: Sequence, n_splits: int,
                 clip: tuple) -> float:
    """Mean out-of-fold R^2 for one parameter set."""
    forward, inverse = TARGET_TRANSFORMS[spec["target"]]
    params = {**spec.get("defaults", {}), **params}
    y_t = forward(y)
    lo, hi = clip
    n_repeats = max(len(splits) // n_splits, 1)
    oof = np.zeros((n_repeats, len(y)))
    for i, (fit_idx, val_idx) in enumerate(splits):
        X_fit, (X_val,) = assemble(store, spec["blocks"], y, fit_idx,
                                   [("train", val_idx)])
        model = spec["factory"](**params)
        model.fit(X_fit, y_t[fit_idx])
        oof[i // n_splits, val_idx] = np.clip(
            inverse(model.predict(X_val)), lo, hi)
    return float(np.mean([r2_score(y, oof[r]) for r in range(n_repeats)]))


def tune_one(name: str, store: FeatureStore, y: np.ndarray, splits: Sequence,
             n_splits: int, clip: tuple, trials: int,
             verbose: bool = True, storage: Optional[Path] = None,
             study_tag: str = "") -> Dict:
    """Search one configuration, optionally resuming a stored study.

    With `storage`, trials persist to SQLite and repeated calls ADD trials to
    the same study instead of starting over. That matters because a long search
    has to be run in bounded chunks here, and a search that cannot be resumed
    silently restarts from nothing each time.
    """
    spec = TUNABLE[name]

    def objective(trial: optuna.Trial) -> float:
        return score_params(spec, spec["space"](trial), store, y, splits,
                            n_splits, clip)

    sampler = optuna.samplers.TPESampler(seed=0, n_startup_trials=8)
    study = optuna.create_study(
        direction="maximize", sampler=sampler,
        storage=(f"sqlite:///{Path(storage).as_posix()}" if storage else None),
        study_name=f"{name}{study_tag}", load_if_exists=True)

    # The baseline costs a full fit; compute it once per study, not per chunk.
    if "baseline" in study.user_attrs:
        baseline = float(study.user_attrs["baseline"])
    else:
        baseline = score_params(spec, {}, store, y, splits, n_splits, clip)
        study.set_user_attr("baseline", baseline)
    done_before = len([t for t in study.trials
                       if t.state == optuna.trial.TrialState.COMPLETE])
    if verbose:
        print(f"\n{name}: default parameters score {baseline:.4f} "
              f"on the tuning folds"
              + (f"  [resuming, {done_before} trials already done]"
                 if done_before else ""))

    t0 = time.time()
    study.optimize(objective, n_trials=trials, show_progress_bar=False)
    elapsed = time.time() - t0
    total = len([t for t in study.trials
                 if t.state == optuna.trial.TrialState.COMPLETE])

    improved = study.best_value - baseline
    if verbose:
        print(f"  best {study.best_value:.4f} "
              f"({improved:+.4f} vs default) after {total} trials "
              f"[{elapsed:.0f}s this chunk]")
        for key, value in sorted(study.best_params.items()):
            print(f"    {key}: {value}")
        if improved < 0.003:
            print("  gain is within fold noise; keeping the defaults is "
                  "the safer choice")
    return {"config": name, "baseline": baseline, "best": study.best_value,
            "improvement": improved, "params": study.best_params,
            "trials": total, "seconds": elapsed}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tune base model hyper-parameters on a held-apart fold seed.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--esm-tag", default="esm2_t12_35M_UR50D_mean")
    parser.add_argument("--esm2-tag", default="esm2_t33_650M_UR50D_mean")
    parser.add_argument("--storage", type=Path, default=Path("tune_studies.db"),
                        help="SQLite file holding the Optuna studies so a "
                             "search can be resumed in chunks; pass an empty "
                             "string to keep studies in memory only")
    parser.add_argument("--study-tag", default="",
                        help="suffix appended to study names, to start a "
                             "fresh search without deleting the old one")
    parser.add_argument("--config", action="append", dest="configs",
                        choices=sorted(TUNABLE), default=None,
                        help="configuration to tune; repeat for several")
    parser.add_argument("--all", action="store_true",
                        help="tune every configuration in the table")
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=1,
                        help="repeats during the search; 1 keeps trials cheap")
    parser.add_argument("--tune-seed", type=int, default=7,
                        help="fold seed for the search; must differ from the "
                             "seed train.py evaluates on")
    parser.add_argument("--out", type=Path, default=Path("tuned_params.json"))
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    names = sorted(TUNABLE) if args.all else (args.configs or ["lgbm_desc_nnk"])

    train_df, test_df = load_data(args.data)
    y = train_df["label"].to_numpy(float)
    clip = (float(y.min()), float(y.max()))
    esm_train, esm_test = load_esm(args.cache, args.esm_tag,
                                   len(train_df), len(test_df))
    esm2_train, esm2_test = load_esm(args.cache, args.esm2_tag,
                                     len(train_df), len(test_df))
    store = build_feature_store(train_df["sequence"].tolist(),
                                test_df["sequence"].tolist(),
                                esm_train, esm_test, esm2_train, esm2_test)

    names = [n for n in names
             if (store.has_esm or not TUNABLE[n].get("needs_esm"))
             and (store.has_esm2 or not TUNABLE[n].get("needs_esm2"))]
    if not names:
        print("nothing to tune (ESM cache missing?)")
        return 1

    cv = RepeatedKFold(n_splits=args.folds, n_repeats=args.repeats,
                       random_state=args.tune_seed)
    splits = list(cv.split(store.desc_train))
    print(f"tuning on fold seed {args.tune_seed} "
          f"({args.folds}-fold x {args.repeats}); "
          f"train.py evaluates on its own seed")

    results = [tune_one(n, store, y, splits, args.folds, clip, args.trials,
                        storage=(args.storage if str(args.storage) else None),
                        study_tag=args.study_tag)
               for n in names]

    payload = {r["config"]: r for r in results}
    if args.out.exists():
        try:
            existing = json.loads(args.out.read_text())
            existing.update(payload)
            payload = existing
        except json.JSONDecodeError:
            pass
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {args.out}")

    print("\nsummary (tuning folds, not the evaluation folds):")
    for r in results:
        verdict = "adopt" if r["improvement"] >= 0.003 else "keep defaults"
        print(f"  {r['config']:24s} {r['baseline']:.4f} -> {r['best']:.4f}  "
              f"({r['improvement']:+.4f})  {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
