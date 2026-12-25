"""Fine-tune ESM-2 end to end for MIC regression, one CV fold per invocation.

Why this exists
---------------
Every lever tried after the feature set was complete improved a component and
left the submission alone: a checkpoint 18x larger (+0.075 on a component,
+0.0028 on the blend), a hyper-parameter bug worth +0.11 on a component
(+0.0024), the best single column in the project (+0.0005). The reason is a
hard ceiling, R2 cannot exceed the squared correlation of the prediction with
the label, and the blend sits within 0.002 of it. Pearson is about 0.70 and the
ranking signal reachable from descriptors, homology and *frozen* embeddings is
exhausted.

Mean-pooling a frozen encoder throws away most of what a protein language model
knows: the pooled vector is fixed before the task is ever seen. Fine-tuning
lets the representation itself move, which is the one remaining way to raise
Pearson rather than re-spend it.

Design notes
------------
* 1540 training rows against 33M parameters overfits readily, so: a low encoder
  learning rate with a much higher one on the head, weight decay, dropout, and
  early stopping on an inner split carved out of the training fold (never out
  of the scoring fold).
* The target is sqrt-compressed and then standardised on the training fold.
  Raw MIC spans 0.19-1000 and gives MSE gradients that swamp a transformer; the
  prediction is squared back before scoring, so the metric is still raw-scale.
* Pooling masks BOS, EOS and padding, matching `esm_embeddings.py`.
* Folds are the first repeat of `RepeatedKFold(5, 3, random_state=42)`, the
  same assignment every other column in `train.py` uses, so the resulting
  column is directly comparable.
* One fold per process, written to its own .npz, because a long run here does
  not survive being backgrounded. `--fold all` is available when it can.

Usage
-----
    python esm_finetune.py --fold 0 --epochs 12
    python esm_finetune.py --assemble        # combine folds into one column
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

N_SPLITS, SEED = 5, 42


def load_frames(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    for f in (train, test):
        f["sequence"] = f["sequence"].str.strip().str.upper()
    return train, test


def fold_splits(n_rows: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """The first repeat of the fold assignment train.py uses."""
    from sklearn.model_selection import RepeatedKFold
    cv = RepeatedKFold(n_splits=N_SPLITS, n_repeats=3, random_state=SEED)
    return list(cv.split(np.zeros((n_rows, 1))))[:N_SPLITS]


class Regressor:
    """ESM-2 encoder with a masked-mean-pool head, trained end to end."""

    def __init__(self, model_name: str, dropout: float, seed: int,
                 n_threads: int):
        import torch
        import esm
        torch.manual_seed(seed)
        torch.set_num_threads(n_threads)
        loader = getattr(esm.pretrained, model_name)
        self.encoder, self.alphabet = loader()
        self.n_layers = self.encoder.num_layers
        self.width = self.encoder.embed_dim
        self.converter = self.alphabet.get_batch_converter()
        self.head = torch.nn.Sequential(
            torch.nn.Dropout(dropout),
            torch.nn.Linear(self.width, 1),
        )
        torch.nn.init.zeros_(self.head[1].bias)

    def _pool(self, tokens, seqs):
        import torch
        reps = self.encoder(tokens, repr_layers=[self.n_layers]
                            )["representations"][self.n_layers]
        mask = torch.zeros(tokens.shape, dtype=torch.bool)
        for row, s in enumerate(seqs):
            mask[row, 1:len(s) + 1] = True
        m = mask.unsqueeze(-1).to(reps.dtype)
        return (reps * m).sum(1) / m.sum(1).clamp(min=1.0)

    def forward(self, seqs: Sequence[str]):
        _, _, tokens = self.converter([(f"p{i}", s) for i, s in enumerate(seqs)])
        return self.head(self._pool(tokens, seqs)).squeeze(-1)

    def predict(self, seqs: Sequence[str], batch_size: int) -> np.ndarray:
        import torch
        self.encoder.eval(); self.head.eval()
        out: List[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(seqs), batch_size):
                out.append(self.forward(list(seqs[i:i + batch_size])).numpy())
        return np.concatenate(out)


def train_fold(seqs: List[str], y: np.ndarray, fit_idx: np.ndarray,
               args) -> Regressor:
    import torch
    rng = np.random.default_rng(args.seed)
    net = Regressor(args.model, args.dropout, args.seed, args.threads)

    # Inner split for early stopping, taken out of the TRAINING fold only.
    perm = rng.permutation(fit_idx)
    n_inner = max(int(len(perm) * args.inner_frac), 32)
    inner_val, inner_fit = perm[:n_inner], perm[n_inner:]

    # sqrt-compress, then standardise on the inner training rows.
    t_all = np.sqrt(np.clip(y, 0.0, None))
    mu, sd = t_all[inner_fit].mean(), t_all[inner_fit].std() + 1e-9
    target = (t_all - mu) / sd

    opt = torch.optim.AdamW(
        [{"params": net.encoder.parameters(), "lr": args.encoder_lr},
         {"params": net.head.parameters(), "lr": args.head_lr}],
        weight_decay=args.weight_decay)
    loss_fn = torch.nn.SmoothL1Loss(beta=1.0)

    best, best_state, bad = np.inf, None, 0
    lo, hi = float(y.min()), float(y.max())
    for epoch in range(1, args.epochs + 1):
        net.encoder.train(); net.head.train()
        order = rng.permutation(inner_fit)
        t0, total = time.time(), 0.0
        for i in range(0, len(order), args.batch_size):
            idx = order[i:i + args.batch_size]
            pred = net.forward([seqs[j] for j in idx])
            loss = loss_fn(pred, torch.tensor(target[idx],
                                              dtype=pred.dtype))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(net.encoder.parameters()) + list(net.head.parameters()),
                args.clip)
            opt.step(); opt.zero_grad()
            total += float(loss.detach()) * len(idx)

        raw = net.predict([seqs[j] for j in inner_val], args.batch_size)
        back = np.clip((raw * sd + mu) ** 2, lo, hi)
        from sklearn.metrics import r2_score
        mse = float(np.mean((back - y[inner_val]) ** 2))
        r2 = r2_score(y[inner_val], back)
        print(f"    epoch {epoch:2d}  train {total/len(order):.4f}  "
              f"inner-val R2 {r2:+.4f}  mse {mse:.0f}  "
              f"[{time.time()-t0:.0f}s]", flush=True)
        if mse < best - 1e-6:
            best, bad = mse, 0
            best_state = ({k: v.detach().clone()
                           for k, v in net.encoder.state_dict().items()},
                          {k: v.detach().clone()
                           for k, v in net.head.state_dict().items()})
        else:
            bad += 1
            if bad >= args.patience:
                print(f"    early stop at epoch {epoch}", flush=True)
                break

    if best_state is not None:
        net.encoder.load_state_dict(best_state[0])
        net.head.load_state_dict(best_state[1])
    net.scale = (mu, sd)
    return net


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out-dir", type=Path, default=Path("finetune"))
    p.add_argument("--model", default="esm2_t12_35M_UR50D")
    p.add_argument("--fold", default="0",
                   help="fold index 0-4, or 'all'")
    p.add_argument("--assemble", action="store_true",
                   help="combine the per-fold files into one OOF column")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--encoder-lr", type=float, default=3e-5)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--inner-frac", type=float, default=0.12)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=14)
    args = p.parse_args(argv)

    train_df, test_df = load_frames(args.data)
    y = train_df["label"].to_numpy(float)
    seqs = train_df["sequence"].tolist()
    test_seqs = test_df["sequence"].tolist()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    splits = fold_splits(len(y))

    if args.assemble:
        from sklearn.metrics import r2_score
        oof = np.full(len(y), np.nan)
        tests = []
        for k in range(N_SPLITS):
            f = args.out_dir / f"fold{k}.npz"
            if not f.exists():
                print(f"missing {f}; run --fold {k} first")
                return 1
            d = np.load(f)
            oof[d["val_idx"]] = d["val_pred"]
            tests.append(d["test_pred"])
        assert not np.isnan(oof).any(), "fold coverage is incomplete"
        out = args.out_dir / "oof_column.npz"
        np.savez_compressed(out, oof=oof, test=np.mean(tests, axis=0))
        print(f"wrote {out}\nfine-tuned column R2 = {r2_score(y, oof):.4f}")
        return 0

    folds = range(N_SPLITS) if args.fold == "all" else [int(args.fold)]
    for k in folds:
        fit_idx, val_idx = splits[k]
        print(f"\n=== fold {k}: {len(fit_idx)} train / {len(val_idx)} val ===",
              flush=True)
        t0 = time.time()
        net = train_fold(seqs, y, fit_idx, args)
        mu, sd = net.scale
        lo, hi = float(y.min()), float(y.max())
        back = lambda v: np.clip((v * sd + mu) ** 2, lo, hi)
        val_pred = back(net.predict([seqs[j] for j in val_idx],
                                    args.batch_size))
        test_pred = back(net.predict(test_seqs, args.batch_size))
        from sklearn.metrics import r2_score
        print(f"  fold {k} held-out R2 = {r2_score(y[val_idx], val_pred):.4f}"
              f"   [{time.time()-t0:.0f}s]", flush=True)
        np.savez_compressed(args.out_dir / f"fold{k}.npz", val_idx=val_idx,
                            val_pred=val_pred, test_pred=test_pred)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
