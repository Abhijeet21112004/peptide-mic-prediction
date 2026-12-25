"""Mutation-aware features for a peptide and a close sequence neighbour.

Why this module exists
----------------------
Measured on the training set: 87% of pairs at >=0.9 similarity are pure
substitutions with a median of ONE substituted residue, and 48.7% of test
peptides have such a neighbour. A single substitution moves MIC by a median
factor of two. So for half the test set the question is not "predict the
activity of this peptide" but "this peptide differs from one of known activity
at a single position -- what does that change do?"

The earlier delta model (README 5.3) asked the first question with global
descriptor differences, which cannot distinguish a lysine lost from the
hydrophobic face of a helix from one lost at the terminus. These features
describe the substitution itself: which residue, to what, where, and how the
local physicochemistry moves.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AA)}

# Kyte-Doolittle hydropathy.
KD = dict(zip(AA, [1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8,
                   1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3]))
# Net charge at pH 7.
CHG = {a: 0.0 for a in AA}
CHG.update({"K": 1.0, "R": 1.0, "H": 0.1, "D": -1.0, "E": -1.0})
# Residue volume, cubic angstroms.
VOL = dict(zip(AA, [88.6, 108.5, 111.1, 138.4, 189.9, 60.1, 153.2, 166.7,
                    168.6, 166.7, 162.9, 114.1, 112.7, 143.8, 173.4, 89.0,
                    116.1, 140.0, 227.8, 193.6]))
# Pace-Scholtz helix propensity, kcal/mol; lower favours helix.
HEL = dict(zip(AA, [0.0, 0.68, 0.69, 0.40, 0.54, 1.00, 0.61, 0.41, 0.26,
                    0.21, 0.24, 0.65, 3.16, 0.39, 0.21, 0.50, 0.66, 0.61,
                    0.49, 0.53]))
# Aromatic / small / polar membership, useful as coarse class changes.
AROM, SMALL, POLAR = set("FWY"), set("AGS"), set("STNQCYH")

SCALES: Dict[str, Dict[str, float]] = {"kd": KD, "chg": CHG, "vol": VOL,
                                       "hel": HEL}


def _opcodes(a: str, b: str):
    from rapidfuzz.distance import Levenshtein
    return Levenshtein.opcodes(a, b)


def substitutions(query: str, ref: str) -> Tuple[List[Tuple[int, str, str]],
                                                 int, int]:
    """Aligned substitutions as (position_in_query, ref_residue, query_residue).

    Also returns the number of inserted and deleted residues, so a pair that
    is not a clean substitution series can be told apart.
    """
    subs: List[Tuple[int, str, str]] = []
    n_ins = n_del = 0
    for op in _opcodes(ref, query):
        if op.tag == "replace":
            for k in range(min(op.src_end - op.src_start,
                               op.dest_end - op.dest_start)):
                subs.append((op.dest_start + k,
                             ref[op.src_start + k], query[op.dest_start + k]))
        elif op.tag == "insert":
            n_ins += op.dest_end - op.dest_start
        elif op.tag == "delete":
            n_del += op.src_end - op.src_start
    return subs, n_ins, n_del


def _mut_block(pos: int, frm: str, to: str, n: int) -> List[float]:
    """Per-substitution description: where it is and how chemistry moves."""
    rel = pos / max(n - 1, 1)
    return [
        float(AA_IDX.get(frm, -1)), float(AA_IDX.get(to, -1)),
        float(pos), rel, float(min(pos, n - 1 - pos)),
        float(n - 1 - pos),
        KD.get(to, 0.0) - KD.get(frm, 0.0),
        CHG.get(to, 0.0) - CHG.get(frm, 0.0),
        VOL.get(to, 0.0) - VOL.get(frm, 0.0),
        HEL.get(to, 0.0) - HEL.get(frm, 0.0),
        float(to in AROM) - float(frm in AROM),
        float(to in SMALL) - float(frm in SMALL),
        float(to in POLAR) - float(frm in POLAR),
        # Position on a canonical amphipathic helix: residues 100 degrees
        # apart, so the cosine says which face the substitution sits on.
        float(np.cos(np.deg2rad(100.0) * pos)),
        float(np.sin(np.deg2rad(100.0) * pos)),
    ]


MUT_BLOCK = 15
N_SLOTS = 3


def pair_features(query: str, ref: str) -> np.ndarray:
    """One feature vector describing how `query` differs from `ref`."""
    subs, n_ins, n_del = substitutions(query, ref)
    n = max(len(query), 1)

    d = {k: [SCALES[k].get(t, 0.0) - SCALES[k].get(f, 0.0)
             for _, f, t in subs] for k in SCALES}
    agg: List[float] = [float(len(subs)), float(n_ins), float(n_del),
                        float(len(query)), float(len(ref)),
                        float(len(query) - len(ref))]
    for k in ("kd", "chg", "vol", "hel"):
        v = np.array(d[k]) if subs else np.zeros(1)
        agg += [float(v.sum()), float(np.abs(v).sum()), float(v.mean()),
                float(v.max()), float(v.min())]

    # Helical-face weighted hydropathy shift: a hydrophobic residue lost from
    # the apolar face matters more than the same change on the polar face.
    face = 0.0
    for (p, f, t) in subs:
        face += (KD.get(t, 0.0) - KD.get(f, 0.0)) * np.cos(
            np.deg2rad(100.0) * p)
    agg.append(float(face))

    # The individually largest substitutions, by hydropathy shift.
    ordered = sorted(subs, key=lambda s: -abs(KD.get(s[2], 0.0)
                                              - KD.get(s[1], 0.0)))
    slots: List[float] = []
    for i in range(N_SLOTS):
        if i < len(ordered):
            p, f, t = ordered[i]
            slots += _mut_block(p, f, t, n)
        else:
            slots += [0.0] * MUT_BLOCK
    return np.asarray(agg + slots, dtype=float)


def feature_names() -> List[str]:
    names = ["n_sub", "n_ins", "n_del", "len_q", "len_r", "len_diff"]
    for k in ("kd", "chg", "vol", "hel"):
        names += [f"{k}_{s}" for s in ("sum", "abssum", "mean", "max", "min")]
    names += ["helical_face_kd"]
    for i in range(N_SLOTS):
        names += [f"m{i}_{s}" for s in
                  ("from", "to", "pos", "relpos", "edge_dist", "from_cterm",
                   "d_kd", "d_chg", "d_vol", "d_hel", "d_arom", "d_small",
                   "d_polar", "helix_cos", "helix_sin")]
    return names


def pair_matrix(queries: Sequence[str], refs: Sequence[str]) -> np.ndarray:
    return np.vstack([pair_features(q, r) for q, r in zip(queries, refs)])
