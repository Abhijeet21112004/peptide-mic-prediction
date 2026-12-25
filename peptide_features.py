"""Physicochemical and compositional feature extraction for peptide sequences.

The feature blocks implemented here are the standard descriptor families used in
antimicrobial-peptide (AMP) activity modelling:

    length / composition   amino-acid composition, dipeptide composition, Shannon entropy
    scale averages         mean value of 14 published amino-acid property scales
    electrostatics         net charge (Henderson-Hasselbalch), charge density, isoelectric point
    amphipathicity         Eisenberg hydrophobic moment for helix (100 deg) and sheet (160 deg)
    group fractions        cationic / anionic / aromatic / aliphatic / polar / tiny residue shares
    terminal context       properties of the N- and C-terminal windows
    CTD                    Composition-Transition descriptors over 7 property alphabets

Every function takes an uppercase one-letter sequence over the standard 20 amino
acids and returns plain floats, so the module has no dependency beyond numpy.

References for the scales are given beside each table.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {a: i for i, a in enumerate(AA)}

# --------------------------------------------------------------------------- #
# Amino-acid property scales
# --------------------------------------------------------------------------- #
# Each dict maps the one-letter code to the published value of that scale.

SCALES: Dict[str, Dict[str, float]] = {
    # Kyte & Doolittle (1982) hydropathy. Mean over the sequence is GRAVY.
    "kd_hydropathy": {
        "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
        "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
        "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
    },
    # Eisenberg et al. (1984) consensus hydrophobicity - used for the moment.
    "eisenberg": {
        "A": 0.62, "R": -2.53, "N": -0.78, "D": -0.90, "C": 0.29, "Q": -0.85,
        "E": -0.74, "G": 0.48, "H": -0.40, "I": 1.38, "L": 1.06, "K": -1.50,
        "M": 0.64, "F": 1.19, "P": 0.12, "S": -0.18, "T": -0.05, "W": 0.81,
        "Y": 0.26, "V": 1.08,
    },
    # Hopp & Woods (1981) hydrophilicity.
    "hopp_woods": {
        "A": -0.5, "R": 3.0, "N": 0.2, "D": 3.0, "C": -1.0, "Q": 0.2, "E": 3.0,
        "G": 0.0, "H": -0.5, "I": -1.8, "L": -1.8, "K": 3.0, "M": -1.3, "F": -2.5,
        "P": 0.0, "S": 0.3, "T": -0.4, "W": -3.4, "Y": -2.3, "V": -1.5,
    },
    # Boman (2003) potential protein-interaction index (kcal/mol).
    "boman": {
        "A": -1.81, "R": 14.92, "N": 6.64, "D": 8.72, "C": -1.28, "Q": 5.54,
        "E": 6.81, "G": 0.94, "H": 4.66, "I": -4.92, "L": -4.92, "K": 5.55,
        "M": -2.35, "F": -2.98, "P": 0.0, "S": 3.40, "T": 2.57, "W": -2.33,
        "Y": -0.14, "V": -4.04,
    },
    # Residue molecular weights (Da).
    "mol_weight": {
        "A": 71.08, "R": 156.19, "N": 114.10, "D": 115.09, "C": 103.14,
        "Q": 128.13, "E": 129.12, "G": 57.05, "H": 137.14, "I": 113.16,
        "L": 113.16, "K": 128.17, "M": 131.19, "F": 147.18, "P": 97.12,
        "S": 87.08, "T": 101.10, "W": 186.21, "Y": 163.18, "V": 99.13,
    },
    # Chou & Fasman (1978) helix propensity.
    "helix_prop": {
        "A": 1.42, "R": 0.98, "N": 0.67, "D": 1.01, "C": 0.70, "Q": 1.11,
        "E": 1.51, "G": 0.57, "H": 1.00, "I": 1.08, "L": 1.21, "K": 1.16,
        "M": 1.45, "F": 1.13, "P": 0.57, "S": 0.77, "T": 0.83, "W": 1.08,
        "Y": 0.69, "V": 1.06,
    },
    # Chou & Fasman (1978) sheet propensity.
    "sheet_prop": {
        "A": 0.83, "R": 0.93, "N": 0.89, "D": 0.54, "C": 1.19, "Q": 1.10,
        "E": 0.37, "G": 0.75, "H": 0.87, "I": 1.60, "L": 1.30, "K": 0.74,
        "M": 1.05, "F": 1.38, "P": 0.55, "S": 0.75, "T": 1.19, "W": 1.37,
        "Y": 1.47, "V": 1.70,
    },
    # Chou & Fasman (1978) turn propensity.
    "turn_prop": {
        "A": 0.66, "R": 0.95, "N": 1.56, "D": 1.46, "C": 1.19, "Q": 0.98,
        "E": 0.74, "G": 1.56, "H": 0.95, "I": 0.47, "L": 0.59, "K": 1.01,
        "M": 0.60, "F": 0.60, "P": 1.52, "S": 1.43, "T": 0.96, "W": 0.96,
        "Y": 1.14, "V": 0.50,
    },
    # Grantham (1974) polarity.
    "polarity": {
        "A": 8.1, "R": 10.5, "N": 11.6, "D": 13.0, "C": 5.5, "Q": 10.5,
        "E": 12.3, "G": 9.0, "H": 10.4, "I": 5.2, "L": 4.9, "K": 11.3,
        "M": 5.7, "F": 5.2, "P": 8.0, "S": 9.2, "T": 8.6, "W": 5.4,
        "Y": 6.2, "V": 5.9,
    },
    # Zimmerman (1968) bulkiness.
    "bulkiness": {
        "A": 11.50, "R": 14.28, "N": 12.82, "D": 11.68, "C": 13.46, "Q": 14.45,
        "E": 13.57, "G": 3.40, "H": 13.69, "I": 21.40, "L": 21.40, "K": 15.71,
        "M": 16.25, "F": 19.80, "P": 17.43, "S": 9.47, "T": 15.77, "W": 21.67,
        "Y": 18.03, "V": 21.57,
    },
    # Jones (1975) refractivity.
    "refractivity": {
        "A": 4.34, "R": 26.66, "N": 13.28, "D": 12.00, "C": 35.77, "Q": 17.56,
        "E": 17.26, "G": 0.00, "H": 21.81, "I": 19.06, "L": 18.78, "K": 21.29,
        "M": 21.64, "F": 29.40, "P": 10.93, "S": 6.35, "T": 11.01, "W": 42.53,
        "Y": 31.53, "V": 13.92,
    },
    # Vihinen (1994) average flexibility.
    "flexibility": {
        "A": 0.984, "R": 1.008, "N": 1.048, "D": 1.068, "C": 0.906, "Q": 1.037,
        "E": 1.094, "G": 1.031, "H": 0.950, "I": 0.927, "L": 0.935, "K": 1.102,
        "M": 0.952, "F": 0.915, "P": 1.049, "S": 1.046, "T": 0.997, "W": 0.904,
        "Y": 0.929, "V": 0.931,
    },
    # Fauchere & Pliska (1983) octanol-water transfer free energy.
    "fauchere": {
        "A": 0.31, "R": -1.01, "N": -0.60, "D": -0.77, "C": 1.54, "Q": -0.22,
        "E": -0.64, "G": 0.00, "H": 0.13, "I": 1.80, "L": 1.70, "K": -0.99,
        "M": 1.23, "F": 1.79, "P": 0.72, "S": -0.04, "T": 0.26, "W": 2.25,
        "Y": 0.96, "V": 1.22,
    },
    # Janin (1979) interior-to-surface transfer energy.
    "janin": {
        "A": 0.3, "R": -1.4, "N": -0.5, "D": -0.6, "C": 0.9, "Q": -0.7,
        "E": -0.7, "G": 0.3, "H": -0.1, "I": 0.7, "L": 0.5, "K": -1.8,
        "M": 0.4, "F": 0.5, "P": -0.3, "S": -0.1, "T": -0.2, "W": 0.3,
        "Y": -0.4, "V": 0.6,
    },
}

# Sandberg et al. (1998) z-scales: 5 principal physicochemical axes per residue.
Z_SCALES: Dict[str, Tuple[float, float, float, float, float]] = {
    "A": (0.24, -2.32, 0.60, -0.14, 1.30),
    "R": (3.52, 2.50, -3.50, 1.99, -0.17),
    "N": (3.05, 1.62, 1.04, -1.15, 1.61),
    "D": (3.98, 0.93, 1.93, -2.46, 0.75),
    "C": (0.84, -1.67, 3.71, 0.18, -2.65),
    "Q": (1.75, 0.50, -1.44, -1.34, 0.66),
    "E": (3.11, 0.26, -0.11, -3.04, -0.25),
    "G": (2.05, -4.06, 0.36, -0.82, -0.38),
    "H": (2.47, 1.95, 0.26, 3.90, 0.09),
    "I": (-3.89, -1.73, -1.71, -0.84, 0.26),
    "L": (-4.28, -1.30, -1.49, -0.72, 0.84),
    "K": (2.29, 0.89, -2.49, 1.49, 0.31),
    "M": (-2.85, -0.22, 0.47, 1.94, -0.98),
    "F": (-4.22, 1.94, 1.06, 0.54, -0.62),
    "P": (-1.66, 0.27, 1.84, 0.70, 2.00),
    "S": (2.39, -1.07, 1.15, -1.85, 0.22),
    "T": (0.75, -2.18, -1.12, -1.46, -0.40),
    "W": (-4.36, 3.94, 0.59, 3.44, -1.59),
    "Y": (-2.54, 2.44, 0.43, 0.04, -1.47),
    "V": (-2.59, -2.64, -1.54, -0.85, -0.02),
}

# Residue groups used for the fraction features.
GROUPS: Dict[str, str] = {
    "cationic": "KRH",      # positive charge drives membrane binding in AMPs
    "strong_cationic": "KR",
    "anionic": "DE",
    "aromatic": "FWY",
    "aliphatic": "AVLIM",
    "polar_uncharged": "STNQ",
    "tiny": "AGS",
    "small": "AGSTCNDVP",
    "proline": "P",
    "cysteine": "C",
    "glycine": "G",
    "tryptophan": "W",
}

# Side-chain pKa values (Lehninger) plus terminal pKa, for the charge model.
PKA_SIDE = {"D": 3.65, "E": 4.25, "C": 8.18, "Y": 10.07, "H": 6.00,
            "K": 10.53, "R": 12.48}
PKA_N_TERM = 9.69
PKA_C_TERM = 2.34
POSITIVE_RESIDUES = {"H", "K", "R"}
NEGATIVE_RESIDUES = {"D", "E", "C", "Y"}

# CTD property alphabets: each property splits the 20 residues into 3 classes.
# (Dubchak et al. 1995, the standard grouping used by iFeature / PROFEAT.)
CTD_PROPERTIES: Dict[str, Tuple[str, str, str]] = {
    "hydrophobicity": ("RKEDQN", "GASTPHY", "CLVIMFW"),
    "vdw_volume": ("GASTPDC", "NVEQIL", "MHKFRYW"),
    "polarity": ("LIFWCMVY", "PATGS", "HQRKNED"),
    "polarizability": ("GASDT", "CPNVEQIL", "KMHFRYW"),
    "charge": ("KR", "ANCQGHILMFPSTWYV", "DE"),
    "secondary_struct": ("EALMQKRH", "VIYCWFT", "GNPSD"),
    "solvent_access": ("ALFCGIVW", "RKQEND", "MPSTHY"),
}


# --------------------------------------------------------------------------- #
# Primitive descriptors
# --------------------------------------------------------------------------- #

def net_charge(seq: str, ph: float = 7.0) -> float:
    """Net charge at the given pH from the Henderson-Hasselbalch equation.

    Each basic group contributes  +1 / (1 + 10^(pH - pKa)) and each acidic group
    -1 / (1 + 10^(pKa - pH)); the free N- and C-termini are included.
    """
    charge = 1.0 / (1.0 + 10 ** (ph - PKA_N_TERM))
    charge -= 1.0 / (1.0 + 10 ** (PKA_C_TERM - ph))
    for residue in seq:
        pka = PKA_SIDE.get(residue)
        if pka is None:
            continue
        if residue in POSITIVE_RESIDUES:
            charge += 1.0 / (1.0 + 10 ** (ph - pka))
        else:
            charge -= 1.0 / (1.0 + 10 ** (pka - ph))
    return charge


def isoelectric_point(seq: str, lo: float = 0.0, hi: float = 14.0,
                      tol: float = 1e-4) -> float:
    """pH at which net_charge is zero, found by bisection."""
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if net_charge(seq, mid) > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return (lo + hi) / 2.0


def aliphatic_index(seq: str) -> float:
    """Ikai (1980) aliphatic index: relative volume of aliphatic side chains."""
    n = len(seq)
    if n == 0:
        return 0.0
    counts = Counter(seq)
    mole_pct = {aa: 100.0 * counts.get(aa, 0) / n for aa in "AVIL"}
    return (mole_pct["A"] + 2.9 * mole_pct["V"]
            + 3.9 * (mole_pct["I"] + mole_pct["L"]))


def hydrophobic_moment(seq: str, angle_deg: float = 100.0,
                       window: int = 11) -> Tuple[float, float]:
    """Maximum Eisenberg hydrophobic moment over sliding windows.

    The moment measures how strongly hydrophobic residues segregate onto one
    face when the peptide is drawn as an ideal helix (100 deg per residue) or
    sheet (160 deg). High values indicate an amphipathic structure, which is the
    classic hallmark of a membrane-active peptide.

    Returns (max moment, mean hydrophobicity of the window attaining it).
    """
    scale = SCALES["eisenberg"]
    values = [scale.get(aa, 0.0) for aa in seq]
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    width = min(window, n)
    delta = math.radians(angle_deg)
    best_moment, best_h = 0.0, 0.0
    for start in range(n - width + 1):
        chunk = values[start:start + width]
        sin_sum = sum(h * math.sin(delta * i) for i, h in enumerate(chunk))
        cos_sum = sum(h * math.cos(delta * i) for i, h in enumerate(chunk))
        moment = math.sqrt(sin_sum ** 2 + cos_sum ** 2) / width
        if moment > best_moment:
            best_moment = moment
            best_h = sum(chunk) / width
    return best_moment, best_h


def shannon_entropy(seq: str) -> float:
    """Shannon entropy of the residue distribution (bits)."""
    n = len(seq)
    if n == 0:
        return 0.0
    counts = Counter(seq)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def max_run_length(seq: str, alphabet: str) -> int:
    """Longest consecutive stretch of residues drawn from `alphabet`."""
    best = run = 0
    for residue in seq:
        run = run + 1 if residue in alphabet else 0
        best = max(best, run)
    return best


# --------------------------------------------------------------------------- #
# Feature blocks
# --------------------------------------------------------------------------- #

def aac(seq: str) -> Dict[str, float]:
    """Amino-acid composition: the fraction of the peptide made of each residue."""
    n = max(len(seq), 1)
    counts = Counter(seq)
    return {f"aac_{aa}": counts.get(aa, 0) / n for aa in AA}


def dipeptide_composition(seq: str) -> Dict[str, float]:
    """Composition over all 400 ordered residue pairs (sparse for short peptides)."""
    pairs = [seq[i:i + 2] for i in range(len(seq) - 1)]
    total = max(len(pairs), 1)
    counts = Counter(pairs)
    return {f"dpc_{a}{b}": counts.get(a + b, 0) / total for a in AA for b in AA}


def scale_features(seq: str) -> Dict[str, float]:
    """Mean, standard deviation and extremes of each property scale."""
    out: Dict[str, float] = {}
    for name, table in SCALES.items():
        values = np.array([table.get(aa, 0.0) for aa in seq], dtype=float)
        if values.size == 0:
            values = np.zeros(1)
        out[f"{name}_mean"] = float(values.mean())
        out[f"{name}_std"] = float(values.std())
        out[f"{name}_min"] = float(values.min())
        out[f"{name}_max"] = float(values.max())
    # Sum of molecular weight is the peptide mass, which length alone misses.
    out["mol_weight_sum"] = float(
        sum(SCALES["mol_weight"].get(aa, 0.0) for aa in seq) + 18.02)
    # z-scale averages give a compact 5-axis summary of the whole sequence.
    z = np.array([Z_SCALES.get(aa, (0.0,) * 5) for aa in seq], dtype=float)
    if z.size == 0:
        z = np.zeros((1, 5))
    for i in range(5):
        out[f"z{i + 1}_mean"] = float(z[:, i].mean())
        out[f"z{i + 1}_std"] = float(z[:, i].std())
    return out


def group_features(seq: str) -> Dict[str, float]:
    """Fractions and longest runs of residues in each physicochemical group."""
    n = max(len(seq), 1)
    out: Dict[str, float] = {}
    for name, alphabet in GROUPS.items():
        count = sum(1 for aa in seq if aa in alphabet)
        out[f"frac_{name}"] = count / n
        out[f"count_{name}"] = float(count)
    out["run_hydrophobic"] = float(max_run_length(seq, "AVLIMFWC"))
    out["run_cationic"] = float(max_run_length(seq, "KR"))
    return out


def electrostatic_features(seq: str) -> Dict[str, float]:
    """Charge-related descriptors at three physiologically relevant pH values."""
    n = max(len(seq), 1)
    q7 = net_charge(seq, 7.0)
    return {
        "charge_ph5": net_charge(seq, 5.0),
        "charge_ph7": q7,
        "charge_ph74": net_charge(seq, 7.4),
        "charge_density": q7 / n,
        "isoelectric_point": isoelectric_point(seq),
        # Charge x hydrophobicity is the interaction term behind the classic
        # "cationic and amphipathic" rule for membrane-active peptides.
        "charge_x_gravy": q7 * float(
            np.mean([SCALES["kd_hydropathy"].get(aa, 0.0) for aa in seq] or [0.0])),
    }


def structure_features(seq: str) -> Dict[str, float]:
    """Amphipathicity and secondary-structure descriptors."""
    mu_helix, h_helix = hydrophobic_moment(seq, 100.0)
    mu_sheet, h_sheet = hydrophobic_moment(seq, 160.0)
    n = max(len(seq), 1)
    return {
        "moment_helix": mu_helix,
        "moment_helix_hydro": h_helix,
        "moment_sheet": mu_sheet,
        "moment_sheet_hydro": h_sheet,
        # Amphipathic peptides combine a large moment with a positive charge.
        "moment_x_charge": mu_helix * net_charge(seq, 7.0),
        "aliphatic_index": aliphatic_index(seq),
        "aromaticity": sum(1 for aa in seq if aa in "FWY") / n,
        "boman_index": float(
            np.mean([SCALES["boman"].get(aa, 0.0) for aa in seq] or [0.0])),
        "entropy": shannon_entropy(seq),
    }


def terminal_features(seq: str, window: int = 3) -> Dict[str, float]:
    """Charge and hydrophobicity of the N- and C-terminal windows.

    Terminal composition matters for AMPs: the N-terminus usually carries the
    initial membrane-binding charge and the C-terminus is often amidated.
    """
    out: Dict[str, float] = {}
    kd = SCALES["kd_hydropathy"]
    for label, chunk in (("nterm", seq[:window]), ("cterm", seq[-window:])):
        chunk = chunk or "A"
        out[f"{label}_charge"] = sum(
            1.0 if aa in "KR" else -1.0 if aa in "DE" else 0.0 for aa in chunk)
        out[f"{label}_hydro"] = float(
            np.mean([kd.get(aa, 0.0) for aa in chunk]))
        out[f"{label}_aromatic"] = sum(1.0 for aa in chunk if aa in "FWY")
    # Identity of the two outermost residues, as low-cardinality indicators.
    for position, label in ((0, "first"), (-1, "last")):
        residue = seq[position] if seq else "A"
        for group_name, alphabet in (("cationic", "KR"), ("hydrophobic", "AVLIMFW"),
                                     ("cys", "C"), ("gly", "G")):
            out[f"{label}_is_{group_name}"] = float(residue in alphabet)
    return out


def ctd_features(seq: str) -> Dict[str, float]:
    """Composition and Transition descriptors over 7 property alphabets.

    Composition is the share of residues in each of the three classes;
    Transition counts how often neighbouring residues switch class. Together
    they capture coarse patterning that plain composition cannot.
    """
    out: Dict[str, float] = {}
    n = max(len(seq), 1)
    for prop, classes in CTD_PROPERTIES.items():
        encoded = []
        for aa in seq:
            for idx, alphabet in enumerate(classes):
                if aa in alphabet:
                    encoded.append(idx)
                    break
            else:
                encoded.append(1)
        for idx in range(3):
            out[f"ctd_{prop}_c{idx}"] = encoded.count(idx) / n
        transitions = max(len(encoded) - 1, 1)
        for a, b in ((0, 1), (0, 2), (1, 2)):
            hits = sum(
                1 for i in range(len(encoded) - 1)
                if {encoded[i], encoded[i + 1]} == {a, b})
            out[f"ctd_{prop}_t{a}{b}"] = hits / transitions
    return out


def basic_features(seq: str) -> Dict[str, float]:
    """Length descriptors."""
    n = len(seq)
    return {
        "length": float(n),
        "log_length": math.log1p(n),
    }


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #

def featurise(seq: str, include_dpc: bool = False) -> Dict[str, float]:
    """All descriptor blocks for one sequence, as a flat name -> value mapping."""
    seq = seq.strip().upper()
    features: Dict[str, float] = {}
    features.update(basic_features(seq))
    features.update(aac(seq))
    features.update(scale_features(seq))
    features.update(group_features(seq))
    features.update(electrostatic_features(seq))
    features.update(structure_features(seq))
    features.update(terminal_features(seq))
    features.update(ctd_features(seq))
    if include_dpc:
        features.update(dipeptide_composition(seq))
    return features


def featurise_many(sequences: Iterable[str], include_dpc: bool = False
                   ) -> Tuple[np.ndarray, List[str]]:
    """Feature matrix for a list of sequences, plus the column names."""
    rows = [featurise(seq, include_dpc=include_dpc) for seq in sequences]
    if not rows:
        return np.zeros((0, 0)), []
    names = list(rows[0].keys())
    matrix = np.array([[row[name] for name in names] for row in rows],
                      dtype=np.float64)
    return matrix, names
