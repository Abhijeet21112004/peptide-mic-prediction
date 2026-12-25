"""ESM-2 protein language model embeddings for peptide sequences.

ESM-2 (Lin et al., 2023) is a transformer trained by masked-language modelling
over UniRef. Its residue representations encode structural and evolutionary
context that hand-built descriptors cannot express, helical propensity in the
actual sequence context, residue substitutability, motif identity.

Each peptide is reduced to a single vector by mean-pooling the final-layer
representations over real residues (the BOS/EOS tokens and padding are masked
out). For a 10-40 residue peptide this is a faithful summary; the sequences are
far shorter than the model's context window.

Embeddings are deterministic given the model, so they are cached to .npy and
reused. Running this module directly builds the cache:

    python esm_embeddings.py --data data --out cache --model esm2_t12_35M_UR50D

The first run downloads the model weights (~150 MB for the 35M checkpoint) into
the local torch hub cache.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Sequence

import numpy as np

# Checkpoint name -> (number of layers, embedding width). Larger models encode
# more, at a roughly linear cost in download size and CPU inference time.
AVAILABLE_MODELS = {
    "esm2_t6_8M_UR50D": (6, 320),
    "esm2_t12_35M_UR50D": (12, 480),
    "esm2_t30_150M_UR50D": (30, 640),
    "esm2_t33_650M_UR50D": (33, 1280),
}


def embed_sequences(sequences: Sequence[str],
                    model_name: str = "esm2_t12_35M_UR50D",
                    batch_size: int = 32,
                    device: str = "cpu",
                    pooling: str = "mean") -> np.ndarray:
    """Return an (n_sequences, embedding_dim) matrix of pooled ESM-2 features.

    `pooling` is "mean" (average over residues), "max", or "meanmax" which
    concatenates both and therefore doubles the width.
    """
    import torch
    import esm

    if model_name not in AVAILABLE_MODELS:
        raise ValueError(f"unknown model {model_name!r}; "
                         f"choose from {sorted(AVAILABLE_MODELS)}")

    loader = getattr(esm.pretrained, model_name)
    model, alphabet = loader()
    model = model.to(device).eval()
    n_layers = AVAILABLE_MODELS[model_name][0]
    converter = alphabet.get_batch_converter()

    outputs: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(sequences), batch_size):
            chunk = list(sequences[start:start + batch_size])
            batch = [(f"p{i}", s) for i, s in enumerate(chunk)]
            _, _, tokens = converter(batch)
            tokens = tokens.to(device)
            result = model(tokens, repr_layers=[n_layers])
            reps = result["representations"][n_layers]

            # Mask out BOS, EOS and padding so pooling sees real residues only.
            mask = torch.zeros(tokens.shape, dtype=torch.bool, device=device)
            for row, seq in enumerate(chunk):
                mask[row, 1:len(seq) + 1] = True
            mask_f = mask.unsqueeze(-1).to(reps.dtype)

            pooled = []
            if pooling in ("mean", "meanmax"):
                summed = (reps * mask_f).sum(dim=1)
                counts = mask_f.sum(dim=1).clamp(min=1.0)
                pooled.append(summed / counts)
            if pooling in ("max", "meanmax"):
                neg_inf = torch.finfo(reps.dtype).min
                pooled.append((reps.masked_fill(~mask.unsqueeze(-1),
                                                neg_inf)).max(dim=1).values)
            if not pooled:
                raise ValueError(f"unknown pooling {pooling!r}")
            outputs.append(torch.cat(pooled, dim=-1).cpu().numpy())

            done = min(start + batch_size, len(sequences))
            print(f"  embedded {done}/{len(sequences)}", end="\r", flush=True)

    print()
    return np.vstack(outputs).astype(np.float32)


def cached_embeddings(sequences: Sequence[str], cache_path: str | Path,
                      model_name: str = "esm2_t12_35M_UR50D",
                      **kwargs) -> np.ndarray:
    """Load embeddings from `cache_path`, computing and saving them if absent."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        cached = np.load(cache_path)
        if cached.shape[0] == len(sequences):
            return cached
        print(f"cache {cache_path} has {cached.shape[0]} rows but "
              f"{len(sequences)} sequences were given; recomputing")
    embeddings = embed_sequences(sequences, model_name=model_name, **kwargs)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, embeddings)
    return embeddings


def main() -> None:
    import pandas as pd

    parser = argparse.ArgumentParser(
        description="Pre-compute ESM-2 embeddings for the peptide datasets.")
    parser.add_argument("--data", default="data",
                        help="directory holding train.csv and test.csv")
    parser.add_argument("--out", default="cache",
                        help="directory to write the .npy caches into")
    parser.add_argument("--model", default="esm2_t12_35M_UR50D",
                        choices=sorted(AVAILABLE_MODELS),
                        help="ESM-2 checkpoint to use")
    parser.add_argument("--pooling", default="mean",
                        choices=["mean", "max", "meanmax"],
                        help="how residue representations are pooled")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu",
                        help="torch device, e.g. cpu or cuda")
    args = parser.parse_args()

    data_dir, out_dir = Path(args.data), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.model}_{args.pooling}"

    for split in ("train", "test"):
        frame = pd.read_csv(data_dir / f"{split}.csv")
        seqs = frame["sequence"].str.strip().str.upper().tolist()
        print(f"{split}: {len(seqs)} sequences")
        emb = cached_embeddings(seqs, out_dir / f"esm_{split}_{tag}.npy",
                                model_name=args.model, pooling=args.pooling,
                                batch_size=args.batch_size, device=args.device)
        print(f"  -> {emb.shape} saved")


if __name__ == "__main__":
    main()
