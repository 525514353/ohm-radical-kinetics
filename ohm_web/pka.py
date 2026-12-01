"""Protonation states and pKa values of a compound.

Compounds of the training data use exactly the states and pKa values the model was trained with
(curation/curated/pka_table.csv).  For any other compound the paper's pipeline is applied
(curation/src/ionization.py, pka_knn.py, speciation.py):
  1. experimental pKa from the IUPAC Digitized pKa Dataset v2.4a (Zheng & Lafontant-Joseph,
     doi:10.5281/zenodo.7236452, CC BY-NC 4.0; "Reproduced by permission of International Union of Pure
     and Applied Chemistry"), matched by InChIKey;
  2. otherwise site-environment nearest-neighbour estimates trained on that dataset (leave-one-out MAE
     0.86 pKa units), on the ionisable sites of the dimorphite-dl substructure library (Ropp et al. 2019,
     Apache-2.0).
Users can always override the pKa values.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from scipy.optimize import linear_sum_assignment

from .chem import canon, mol_from

DATA = Path(__file__).resolve().parents[1] / "data"


@dataclass
class Site:
    name: str
    atom: int
    pka: float
    sd: float
    kind: str          # 'acid' or 'base'


# ------------------------------------------------------------------ ionisable sites (ionization.py)
def _load_patterns():
    txt = (DATA / "site_substructures.smarts").read_text(encoding="utf-8")
    pats = []
    for line in txt.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        name, smarts = parts[0].lstrip("*"), parts[1]
        rest = [float(x) for x in parts[2:]]
        triples = [rest[i:i + 3] for i in range(0, len(rest), 3)]
        patt = Chem.MolFromSmarts(smarts.replace("-[H]", "").replace("[H]", ""))
        pats.append((name, smarts, patt, triples))
    return pats


_PATTERNS = _load_patterns()
_EXTRA = [
    ("Aromatic_lactam_NH", "[nH;$([nH]c=O),$([nH]c=S)]", [(0, 9.3, 1.2)]),
    ("Tetrazole_NH", "[nH]1nnnc1", [(0, 4.9, 0.5)]),
    ("Tetrazole_NH2", "[nH]1cnnn1", [(0, 4.9, 0.5)]),
    ("Tetrazole_NH3", "[nH]1nncn1", [(0, 4.9, 0.5)]),
]
for _n, _sm, _tr in _EXTRA:
    _PATTERNS.append((_n, _sm, Chem.MolFromSmarts(_sm), [[float(i), p, sd] for i, p, sd in _tr]))
_BASE_NAMES = {"AmidineGuanidine1", "Anilines_primary", "Anilines_secondary", "Anilines_tertiary",
               "Aromatic_nitrogen_unprotonated", "Amines_primary_secondary_tertiary", "AmidineGuanidine2",
               "Primary_hydroxyl_amine"}
_SKIP = {"Nitro", "Azide", "Aromatic_nitrogen_protonated", "Indole_pyrrole", "Amide", "Alcohol", "Peroxide2"}


def find_sites(smi):
    """Ionisable sites of the neutral molecule, one per atom, lowest-index pattern wins."""
    m = mol_from(smi)
    if m is None:
        return []
    mh = Chem.AddHs(m)
    seen, sites = set(), []
    for name, smarts, patt, triples in _PATTERNS:
        if name in _SKIP or patt is None:
            continue
        for match in mh.GetSubstructMatches(patt):
            for idx, pka, sd in triples:
                atom = match[int(idx)] if int(idx) < len(match) else match[-1]
                if atom in seen:
                    continue
                a = mh.GetAtomWithIdx(atom)
                kind = "base" if name in _BASE_NAMES else "acid"
                if kind == "acid" and a.GetTotalNumHs(includeNeighbors=True) == 0:
                    continue
                if kind == "base":
                    if a.GetFormalCharge() != 0:
                        continue
                    if any(nb.GetSymbol() == "N" and any(b.GetOtherAtom(nb).GetSymbol() == "O" for b in nb.GetBonds())
                           for nb in a.GetNeighbors()):
                        continue
                    if any(nb.GetSymbol() in ("C", "S", "P") and any(
                            b.GetBondTypeAsDouble() == 2 and b.GetOtherAtom(nb).GetSymbol() in ("O", "S")
                            for b in nb.GetBonds()) for nb in a.GetNeighbors()):
                        continue
                    if name == "Amines_primary_secondary_tertiary" and any(
                            nb.GetSymbol() == "C" and any(b.GetBondTypeAsDouble() == 2
                                                          and b.GetOtherAtom(nb).GetSymbol() == "N"
                                                          for b in nb.GetBonds()) for nb in a.GetNeighbors()):
                        continue
                    if name == "Aromatic_nitrogen_unprotonated":
                        heavy = [nb for nb in a.GetNeighbors() if nb.GetSymbol() != "H"]
                        if len(heavy) != 2 or any(nb.GetSymbol() in ("O", "S", "N") for nb in heavy):
                            continue
                seen.add(atom)
                sites.append(Site(name, atom, pka, sd, kind))
    count = {}
    for s in sorted(sites, key=lambda x: x.pka if x.kind == "acid" else -x.pka):
        n = count.get((s.name, s.kind), 0)
        if n:
            s.pka = s.pka + 1.5 * n if s.kind == "acid" else s.pka - 1.5 * n
        count[(s.name, s.kind)] = n + 1
    return sites


# ------------------------------------------------------------------ site-environment kNN (pka_knn.py)
K, SIM_FLOOR, MIN_CLASS = 3, 0.25, 8
SHELL, NBITS = 5, 4096
_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=1)


def _heavy(m, idx):
    return idx if idx < m.GetNumAtoms() else -1


def _env_fp(m, idx):
    dist = Chem.GetDistanceMatrix(m)[idx]
    fp = DataStructs.ExplicitBitVect(NBITS)
    for a, d in enumerate(dist):
        if d > SHELL:
            continue
        for bit in _GEN.GetSparseCountFingerprint(m, fromAtoms=[a]).GetNonzeroElements():
            fp.SetBit(hash((bit, int(d))) % NBITS)
    return fp


class SiteKNN:
    def __init__(self):
        rows = json.loads((DATA / "pka_knn_train.json").read_text(encoding="utf-8"))["rows"]
        self.by_cls = {}
        for cls in sorted({r["cls"] for r in rows}):
            rs = [r for r in rows if r["cls"] == cls]
            fps = [_env_fp(mol_from(r["smiles"]), r["atom"]) for r in rs]
            self.by_cls[cls] = (fps, np.array([r["pka"] for r in rs]))
        self.class_median = {c: float(np.median(v[1])) for c, v in self.by_cls.items()}
        f = DATA / "pka_knn_class_error.json"
        self.class_error = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}

    def predict(self, m, atom, cls, default):
        if cls not in self.by_cls or len(self.by_cls[cls][1]) < MIN_CLASS:
            return default, "dimorphite_mean"
        fps, y = self.by_cls[cls]
        sims = np.array(DataStructs.BulkTanimotoSimilarity(_env_fp(m, atom), fps))
        order = [i for i in np.argsort(-sims)[:K] if sims[i] >= SIM_FLOOR]
        if not order:
            return self.class_median[cls], "class_median"
        w, v = sims[order], y[order]
        srt = np.argsort(v)
        cw = np.cumsum(w[srt])
        return float(v[srt][np.searchsorted(cw, cw[-1] / 2)]), f"knn(n={len(order)},sim={sims[order[0]]:.2f})"


_KNN = None


def knn():
    global _KNN
    if _KNN is None:
        _KNN = SiteKNN()
    return _KNN


def refine_sites(parent, sites):
    if not sites:
        return sites
    m = mol_from(parent)
    mdl = knn()
    base_default = {}
    for s in sites:
        key = (s.name, s.kind)
        base_default[key] = min(base_default.get(key, s.pka), s.pka) if s.kind == "acid" else \
            max(base_default.get(key, s.pka), s.pka)
    for s in sites:
        if _heavy(m, s.atom) < 0:
            s.pka = base_default[(s.name, s.kind)]
            continue
        p, how = mdl.predict(m, s.atom, s.name, base_default[(s.name, s.kind)])
        s.pka = p
        s.sd = float(mdl.class_error.get(s.name, s.sd)) if how.startswith("knn") else s.sd
    count = {}
    for s in sorted(sites, key=lambda x: x.pka if x.kind == "acid" else -x.pka):
        n = count.get((s.name, s.kind), 0)
        if n:
            s.pka = s.pka + 1.5 * n if s.kind == "acid" else s.pka - 1.5 * n
        count[(s.name, s.kind)] = n + 1
    return sites


# ------------------------------------------------------------------ IUPAC experimental pKa (speciation.py)
_IUPAC = None


def _iupac():
    global _IUPAC
    if _IUPAC is None:
        f = DATA / "iupac_pka_index.json"
        _IUPAC = json.loads(f.read_text(encoding="utf-8"))["index"] if f.exists() else {}
    return _IUPAC


def _has_ez(m):
    return any(b.GetStereo() != Chem.BondStereo.STEREONONE for b in m.GetBonds())


def _has_stereo(m):
    return bool(Chem.FindMolChiralCenters(m, includeUnassigned=False, useLegacyImplementation=False)) or _has_ez(m)


def _iupac_summary(rows):
    steps = {}
    for r in rows:
        steps.setdefault((r["fam"], r["type"]), []).append(r)
    vals = []
    for (fam, typ), rs in sorted(steps.items()):
        for window in ((20.0, 30.0), (15.0, 35.0), None):
            if window is None:
                pick = [r for r in rs if r["T"] is None]
            else:
                pick = [r for r in rs if r["T"] is not None and window[0] <= r["T"] <= window[1]]
            if pick:
                break
        good = [r for r in pick if r["assess"] != "Very uncertain"] or pick
        vals.append((float(np.median([r["v"] for r in good])), fam, typ, len(good)))
    vals.sort()
    merged = []
    for v, fam, typ, n in vals:
        if merged and abs(v - merged[-1][0]) <= 0.4 and fam not in merged[-1][1]:
            pv, fams, labels = merged[-1]
            merged[-1] = ((pv + v) / 2, fams | {fam}, labels + [f"{typ}={v:.2f}(n={n})"])
        else:
            merged.append((v, {fam}, [f"{typ}={v:.2f}(n={n})"]))
    out = [round(v, 2) for v, _, _ in merged if -1.0 <= v <= 14.5]
    note = "IUPAC Digitized pKa Dataset v2.4a: " + "; ".join(lab for _, _, labs in merged for lab in labs)
    return out, note[:300]


def iupac_pka(parent):
    m = mol_from(parent)
    idx = _iupac()
    if m is None or not idx:
        return None
    ik = Chem.MolToInchiKey(m)
    rows = idx.get(ik[:14], [])
    if not rows:
        return None
    exact = [r for r in rows if r["key"] == ik[:25]]
    if exact:
        use = exact
    elif _has_stereo(m):
        use = [r for r in rows if not r["stereo"]]
    elif any(r["ez"] for r in rows):
        use = []
    else:
        by_key = {}
        for r in rows:
            by_key.setdefault(r["key"], []).append(r)
        summaries = [_iupac_summary(v)[0] for v in by_key.values()]
        agree = all(len(s) == len(summaries[0]) and all(abs(a - b) <= 0.3 for a, b in zip(s, summaries[0]))
                    for s in summaries)
        use = rows if agree else []
    if not use:
        return None
    vals, note = _iupac_summary(use)
    return (vals, note) if vals else None


# ------------------------------------------------------------------ macro-states
@dataclass
class Speciation:
    parent: str
    pkas: list
    states: list                      # SMILES of states H_nA ... A ('' when the graph of a state is unknown)
    source: str                       # training | iupac | estimated | none | user (+estimated)
    note: str = ""
    sites: list = field(default_factory=list)

    def fractions(self, pH):
        from .chem import species_fractions
        if not self.pkas:
            return np.array([1.0])
        return species_fractions(self.pkas, pH)


def _state_smiles(parent, sites, j):
    m = Chem.RWMol(Chem.AddHs(mol_from(parent)))
    drop = []
    for i, s in enumerate(sites):
        a = m.GetAtomWithIdx(s.atom)
        if s.kind == "acid" and i < j:
            hs = [nb.GetIdx() for nb in a.GetNeighbors() if nb.GetSymbol() == "H"]
            if not hs:
                return None
            drop.append(hs[0])
            a.SetFormalCharge(a.GetFormalCharge() - 1)
        elif s.kind == "base" and i >= j:
            a.SetFormalCharge(a.GetFormalCharge() + 1)
            a.SetNumExplicitHs(a.GetNumExplicitHs() + 1)
            a.SetNoImplicit(False)
    for idx in sorted(drop, reverse=True):
        m.RemoveAtom(idx)
    try:
        out = Chem.RemoveHs(m)
        Chem.SanitizeMol(out)
        return Chem.MolToSmiles(out)
    except Exception:  # noqa: BLE001
        return None


_OXYACIDS = {"Carboxyl", "Phenyl_carboxyl", "Sulfonate", "Sulfate", "Phosphate", "Phosphonate"}
_PRIORITY = {"Carboxyl": 3, "Phenyl_carboxyl": 3, "Sulfonate": 3, "Sulfate": 3, "Phosphate": 3, "Phosphonate": 3,
             "Amines_primary_secondary_tertiary": 3, "AmidineGuanidine1": 3, "AmidineGuanidine2": 3,
             "Phenol": 2, "Thiol": 2, "Phenyl_Thiol": 2, "Sulfonamide": 2, "Imide": 2, "Imide2": 2,
             "Ringed_imide1": 2, "Ringed_imide2": 2, "Aromatic_nitrogen_unprotonated": 2, "Vinyl_alcohol": 2,
             "O=C-C=C-OH": 2, "Aromatic_lactam_NH": 2, "Tetrazole_NH": 3, "Tetrazole_NH2": 3, "Tetrazole_NH3": 3,
             "Anilines_primary": 1, "Anilines_secondary": 1, "Anilines_tertiary": 1}


def build_speciation(parent, pka_window=(-1.0, 15.0)):
    """States of a compound that is not in the training data (IUPAC experimental values or kNN estimates)."""
    parent = canon(parent)
    sites = [s for s in refine_sites(parent, find_sites(parent)) if pka_window[0] <= s.pka <= pka_window[1]]
    est = sorted(sites, key=lambda s: s.pka)
    iu = iupac_pka(parent)
    if iu is not None:
        exp, note, src = iu[0], iu[1], "iupac"
    else:
        exp, note, src = None, "", "estimated" if est else "none"
    if exp is not None:
        exp = [v for v in exp if -1.0 <= v <= 14.5] or None
        if exp is None:
            src, note = ("estimated" if est else "none"), note + " [listed pKa all outside -1..14.5]"
    if exp is not None and not est:
        exp = [v for v in exp if 1.0 <= v <= 13.0] or None
        if exp is None:
            src, note = "none", note + " [listed pKa outside pH 1-13, no ionisable site]"
    if exp is not None and est:
        exp = sorted(exp)
        cost = np.array([[abs(site.pka - v) + 2.0 * (3 - _PRIORITY.get(site.name, 1)) for site in est] for v in exp])
        rows, cols = linear_sum_assignment(cost)
        assigned = {c: exp[r] for r, c in zip(rows, cols) if abs(est[c].pka - exp[r]) <= max(4.0, 2.0 * est[c].sd)}
        if len(assigned) < len(exp):
            note = note + f" [{len(exp) - len(assigned)} listed value(s) matched no site]"
        pairs, dropped, kept_est = [], 0, 0
        for j, site in enumerate(est):
            if j in assigned:
                pairs.append((site, float(assigned[j])))
            elif site.name in _OXYACIDS:
                pairs.append((site, float(site.pka)))
                kept_est += 1
            else:
                dropped += 1
        if kept_est:
            src = src + "+estimated"
        est = [site for site, _ in pairs]
        pk = [v for _, v in pairs]
        order = np.argsort(pk)
        est = [est[i] for i in order]
        pk = [float(pk[i]) for i in order]
    elif exp is not None and not est:
        return Speciation(parent, [float(x) for x in sorted(exp)], [""] * (len(exp) + 1), src,
                          note + " [no site recognised: states have no graph]")
    else:
        pk = [s.pka for s in est]
    for s, v in zip(est, pk):
        s.pka = v
    states = [(_state_smiles(parent, est, j) or "") for j in range(len(est) + 1)] if est else [parent]
    return Speciation(parent, [float(p) for p in pk], states, src, note, sites=est)


def with_user_pkas(sp, pkas):
    """Same states with the user's pKa values (one per site, ascending)."""
    pk = sorted(float(p) for p in pkas)
    if len(pk) != len(sp.pkas):
        raise ValueError(f"{len(sp.pkas)} pKa value(s) expected, {len(pk)} given")
    return Speciation(sp.parent, pk, list(sp.states), "user", "pKa values entered by the user", sites=sp.sites)
