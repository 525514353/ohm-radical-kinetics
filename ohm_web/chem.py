"""Molecular graphs and the fixed physical operators of OHM (RDKit + NumPy only).

Everything here reproduces the training code of the paper exactly:
  * atom and bond features            model/ohm/data.py
  * water viscosity, molar volume,
    Wilke-Chang diffusion, k_D (.OH)   curation/src/common.py
  * k_D of SO4.- with a Debye factor   curation/src/so4_assemble.py
  * fractions of protonation states    curation/src/common.py (species_fractions)
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

T0 = 298.15
R_KJ = 8.314462618e-3
N_A = 6.02214076e23

# ------------------------------------------------------------------ structure handling
_uncharger = rdMolStandardize.Uncharger()
_largest = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)


def mol_from(smi):
    if smi is None or (isinstance(smi, float) and math.isnan(smi)):
        return None
    return Chem.MolFromSmiles(str(smi))


def canon(smi):
    m = mol_from(smi)
    return Chem.MolToSmiles(m) if m else None


def neutral_parent(smi):
    """Largest organic fragment, charges neutralised where chemically allowed."""
    m = mol_from(smi)
    if m is None:
        return None
    m = _largest.choose(m)
    m = _uncharger.uncharge(m)
    return Chem.MolToSmiles(m)


# ------------------------------------------------------------------ graph features (model/ohm/data.py)
ELEMENTS = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "Si", "B", "Se"]
HYB = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3]
BONDS = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]


def _onehot(v, choices):
    out = [0.0] * (len(choices) + 1)
    out[choices.index(v) if v in choices else len(choices)] = 1.0
    return out


def atom_features(a):
    return (_onehot(a.GetSymbol(), ELEMENTS) + _onehot(a.GetDegree(), [0, 1, 2, 3, 4, 5])
            + _onehot(a.GetFormalCharge(), [-1, 0, 1]) + _onehot(a.GetTotalNumHs(), [0, 1, 2, 3, 4])
            + _onehot(a.GetHybridization(), HYB) + [float(a.GetIsAromatic()), float(a.IsInRing())])


def bond_features(b):
    return _onehot(b.GetBondType(), BONDS)[:-1] + [float(b.GetIsConjugated()), float(b.IsInRing())]


def graph(smiles):
    """Heavy-atom graph: x (n, 36), src (E,), dst (E,), edge features (E, 6); both bond directions."""
    m = Chem.MolFromSmiles(smiles)
    x = np.array([atom_features(a) for a in m.GetAtoms()], dtype=np.float32)
    src, dst, ea = [], [], []
    for b in m.GetBonds():
        i, j, f = b.GetBeginAtomIdx(), b.GetEndAtomIdx(), bond_features(b)
        src += [i, j]
        dst += [j, i]
        ea += [f, f]
    src = np.array(src, dtype=np.int64)
    dst = np.array(dst, dtype=np.int64)
    ea = np.array(ea, dtype=np.float32) if ea else np.zeros((0, 6), dtype=np.float32)
    return x, src, dst, ea


def element_report(smiles):
    """Elements outside the training alphabet and other structural flags of a parent."""
    m = mol_from(smiles)
    flags = []
    if m is None:
        return ["unreadable structure"]
    other = sorted({a.GetSymbol() for a in m.GetAtoms() if a.GetSymbol() not in ELEMENTS})
    if other:
        flags.append("elements outside the training data: " + ", ".join(other))
    if any(a.GetNumRadicalElectrons() for a in m.GetAtoms()):
        flags.append("radical species")
    if m.GetNumHeavyAtoms() > 60:
        flags.append(f"{m.GetNumHeavyAtoms()} heavy atoms (training compounds have at most about 60)")
    return flags


_PERFLUORO = Chem.MolFromSmarts("[CX4](F)(F)[CX4](F)(F)[CX4](F)(F)")


def mechanism_report(smiles):
    """Flags for chemistry that the reaction channels of the training data do not cover.
    Returns (flags, unsupported): unsupported is True when the molecule has neither a C-H bond nor a C=C / C#C /
    aromatic system, so that •OH could react only by electron transfer or at heteroatoms."""
    m = mol_from(smiles)
    if m is None:
        return ["unreadable structure"], True
    flags = []
    ch = sum(a.GetTotalNumHs() for a in m.GetAtoms() if a.GetSymbol() == "C")
    pi = any(a.GetIsAromatic() for a in m.GetAtoms()) or any(
        b.GetBondType() in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE)
        and b.GetBeginAtom().GetSymbol() == "C" and b.GetEndAtom().GetSymbol() == "C" for b in m.GetBonds())
    unsupported = ch == 0 and not pi
    if unsupported:
        flags.append("no C–H bond and no C=C or aromatic system: •OH can react only by electron transfer or at "
                     "heteroatoms, which the training data barely cover; treat the value as unsupported")
    if m.HasSubstructMatch(_PERFLUORO):
        flags.append("perfluoroalkyl chain: outside the chemistry of the training data (one short analogue)")
    return flags, unsupported


# ------------------------------------------------------------------ water and diffusion (curation/src/common.py)
def water_viscosity_mPas(T):
    """Vogel equation for liquid water, 273-373 K (0.5 % vs Kestin 1978)."""
    return 0.02939 * math.exp(507.88 / (T - 149.3))


JOBACK_VC = [
    ("COOH", "[CX3](=O)[OX2H1]", 89, (0, 1, 2)),
    ("COO_ester", "[CX3](=O)[OX2H0][#6]", 82, (0, 1, 2)),
    ("CHO", "[CX3H1](=O)[#6,#1]", 82, (0, 1)),
    ("formyl_H", "[CX3H2]=O", 82, (0, 1)),
    ("C=O_ring", "[#6;R](=O)", 55, (0, 1)),
    ("C=O_chain", "[#6;!R](=O)", 62, (0, 1)),
    ("NO2", "[N+](=O)[O-]", 91, (0, 1, 2)),
    ("CN", "C#N", 91, (0, 1)),
    ("OH_phenol", "[OX2H1][c]", -25, (0,)),
    ("OH_alcohol", "[OX2H1][C,N,S,P]", 28, (0,)),
    ("O_ring", "[OX2;R]", 13, (0,)),
    ("O_chain", "[OX2;!R]", 18, (0,)),
    ("O_other", "[OX1]", 36, (0,)),
    ("NH2", "[NX3H2]", 49, (0,)),
    ("NH_ring", "[NX3H1;R]", 27, (0,)),
    ("NH_chain", "[NX3H1;!R]", 43, (0,)),
    ("N_ring", "[#7X3H0;R]", 22, (0,)),
    ("N_chain", "[#7X3H0;!R]", 22, (0,)),
    ("N_arom", "[n;X2]", 32, (0,)),
    ("N_dbl", "[NX2]", 32, (0,)),
    ("SH", "[SX2H1]", 63, (0,)),
    ("S_ring", "[#16X2;R]", 38, (0,)),
    ("S_chain", "[#16X2;!R]", 54, (0,)),
    ("S_other", "[#16]", 54, (0,)),
    ("F", "[F]", 27, (0,)),
    ("Cl", "[Cl]", 58, (0,)),
    ("Br", "[Br]", 71, (0,)),
    ("I", "[I]", 97, (0,)),
    ("P", "[P]", 67, (0,)),
    ("CH3", "[CX4H3]", 65, (0,)),
    ("CH2_chain", "[CX4H2;!R]", 56, (0,)),
    ("CH_chain", "[CX4H1;!R]", 41, (0,)),
    ("C_chain", "[CX4H0;!R]", 32, (0,)),
    ("CH2_ring", "[CX4H2;R]", 48, (0,)),
    ("CH_ring", "[CX4H1;R]", 38, (0,)),
    ("C_ring", "[CX4H0;R]", 27, (0,)),
    ("=CH2", "[CX3H2]", 56, (0,)),
    ("=CH_chain", "[#6X3H1;!R]", 46, (0,)),
    ("=C_chain", "[#6X3H0;!R]", 38, (0,)),
    ("=CH_ring", "[#6X3H1;R]", 41, (0,)),
    ("=C_ring", "[#6X3H0;R]", 32, (0,)),
    ("=C=", "[CX2H0](=*)=*", 36, (0,)),
    ("#CH", "[CX2H1]#*", 46, (0,)),
    ("#C", "[CX2H0]#*", 37, (0,)),
]
_JOBACK = [(n, Chem.MolFromSmarts(s), v, idx) for n, s, v, idx in JOBACK_VC]


def joback_vc(smi):
    m = mol_from(neutral_parent(smi) or smi)
    if m is None:
        return None, -1
    claimed = set()
    vc = 17.5
    for _name, patt, val, idx in _JOBACK:
        for match in m.GetSubstructMatches(patt):
            atoms = [match[i] for i in idx]
            if any(a in claimed for a in atoms):
                continue
            claimed.update(atoms)
            vc += val
    return vc, m.GetNumHeavyAtoms() - len(claimed)


@lru_cache(maxsize=20000)
def molar_volume_bp(smi):
    """Molar volume at the normal boiling point (Tyn-Calus from Joback Vc; McGowan fallback), cm3 mol-1."""
    vc, un = joback_vc(smi)
    if vc is not None and un == 0:
        return 0.285 * vc ** 1.048
    m = mol_from(smi)
    if m is None:
        return None
    mh = Chem.AddHs(m)
    contrib = {"C": 16.35, "H": 8.71, "O": 12.43, "N": 14.39, "S": 22.91, "F": 10.48, "Cl": 20.95,
               "Br": 26.21, "I": 34.53, "P": 24.87, "B": 18.32, "Si": 26.83, "Se": 27.81}
    vx = sum(contrib.get(a.GetSymbol(), 20.0) for a in mh.GetAtoms()) - 6.56 * mh.GetNumBonds()
    return 1.34 * vx


D_OH_298, R_OH = 2.2e-9, 0.22e-9          # m2 s-1, m
D_SO4_298, R_SO4 = 1.07e-9, 0.23e-9


def wilke_chang_D(vm_cm3, T):
    d_cm2 = 7.4e-8 * math.sqrt(2.26 * 18.015) * T / (water_viscosity_mPas(T) * vm_cm3 ** 0.6)
    return d_cm2 * 1e-4


def eps_water(T):
    t = T - 273.15
    return 87.74 - 0.40008 * t + 9.398e-4 * t ** 2 - 1.41e-6 * t ** 3


def k_diff(smi, T=T0, oxidant="OH"):
    """Smoluchowski encounter rate constant (M-1 s-1) of the oxidant with a solute state.
    .OH is neutral (no electrostatic factor); SO4.- carries the Debye factor of the charges."""
    vm = molar_volume_bp(smi)
    if vm is None:
        return None
    r = (3 * vm * 1e-6 / (4 * math.pi * N_A)) ** (1 / 3)
    d = wilke_chang_D(vm, T)
    if oxidant == "OH":
        d_ox = D_OH_298 * (T / T0) * (water_viscosity_mPas(T0) / water_viscosity_mPas(T))
        return 4 * math.pi * N_A * (d + d_ox) * (r + R_OH) * 1e3
    m = mol_from(smi)
    z = Chem.GetFormalCharge(m)
    d_ox = D_SO4_298 * (T / T0) * (water_viscosity_mPas(T0) / water_viscosity_mPas(T))
    R = r + R_SO4
    lb = (1.602176634e-19 ** 2) / (4 * math.pi * 8.8541878128e-12 * eps_water(T) * 1.380649e-23 * T)
    delta = (-1) * z * lb / R
    f = 1.0 if abs(delta) < 1e-9 else delta / math.expm1(delta)
    return 4 * math.pi * N_A * (d + d_ox) * R * 1e3 * f


def ln_kd(smi, T, oxidant="OH"):
    k = k_diff(smi, T, oxidant)
    return math.log(k if k else (1.3e10 if oxidant == "OH" else 6e9))


# ------------------------------------------------------------------ protonation states
def species_fractions(pkas_acid, pH):
    """Fractions of [H_nA, H_(n-1)A, ..., A] for stepwise pKa of the fully protonated form."""
    pk = sorted(pkas_acid)
    terms = [0.0]
    acc = 0.0
    for p in pk:
        acc += pH - p
        terms.append(acc)
    terms = np.array(terms)
    terms -= terms.max()
    w = 10 ** terms
    return w / w.sum()


def species_fractions_grid(pkas_acid, ph_grid):
    """Fractions for a vector of pH values: array (n_pH, n_states)."""
    pk = np.sort(np.asarray(pkas_acid, dtype=float))
    ph = np.asarray(ph_grid, dtype=float)[:, None]
    terms = np.concatenate([np.zeros_like(ph), np.cumsum(ph - pk[None, :], axis=1)], axis=1) if len(pk) else \
        np.zeros_like(ph)
    terms = terms - terms.max(axis=1, keepdims=True)
    w = 10.0 ** terms
    return w / w.sum(axis=1, keepdims=True)
