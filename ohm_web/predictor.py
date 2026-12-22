"""Predictions of OHM for organic compounds: the network supplies the site parameters, the fixed kinetic laws
compute the rate constant as a function of pH and temperature.

  channels     k_act,s(T) = sum_a exp(ln k298_a - E_a/R (1/T - 1/298.15))      (parallel sites of a state s)
  encounter    1/k_s = 1/k_act,s + 1/k_D,s(T)                                  (series with diffusion)
  speciation   k_obs(pH, T) = sum_s alpha_s(pH) k_s(T)                         (states mixed by mass action)
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from .chem import (R_KJ, T0, canon, element_report, ln_kd, mechanism_report, mol_from, neutral_parent,
                   species_fractions_grid)
from .nnet import Ensemble
from .pka import Speciation, build_speciation

DATA = Path(__file__).resolve().parents[1] / "data"
LN10 = math.log(10.0)
MIN_FRACTION = 1e-6                             # states below this fraction carry less than 0.1 % of any rate constant
CAP = 1.25                                      # upper end of the prediction intervals, times the encounter limit

ENSEMBLES = {
    "OH": {"sites": "weights_oh_sites.npz", "rates": "weights_oh.npz"},
    "SO4": {"rates": "weights_so4.npz"},
}
PH_MAX = {"OH": 10.9, "SO4": 9.0}             # above: the oxidant changes (O.- ; SO4.- + OH- -> .OH)
T_RANGE = {"OH": (275.0, 358.0), "SO4": (278.0, 353.0)}   # temperatures of the training records (K)


@dataclass
class Rates:
    """Ensemble predictions on a grid of pH and temperature."""
    ph: np.ndarray                 # (P,)
    T: np.ndarray                  # (N,)
    states: list                   # SMILES of the states that carry weight anywhere on the grid
    alpha: np.ndarray              # (P, S) fractions (renormalised over the states used)
    log10_kact: np.ndarray         # (M, S, N) chemical step of each state
    log10_kD: np.ndarray           # (S, N) encounter limit of each state
    log10_k_state: np.ndarray      # (M, S, N) each state with the encounter in series
    log10_kobs: np.ndarray         # (M, P, N) observable

    def mean(self):
        return self.log10_kobs.mean(axis=0)

    def sd(self):
        return self.log10_kobs.std(axis=0)


class Predictor:
    def __init__(self, data_dir: Path = DATA):
        self.data = Path(data_dir)
        self._ens = {}
        self.tables = {ox: json.loads((self.data / f"pka_table_{ox.lower()}.json").read_text(encoding="utf-8"))
                       for ox in ("OH", "SO4")}
        self.train = {ox: json.loads((self.data / f"training_{ox.lower()}.json").read_text(encoding="utf-8"))
                      for ox in ("OH", "SO4")}
        self.conformal = json.loads((self.data / "conformal.json").read_text(encoding="utf-8"))
        self._fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        self._train_fps = {}

    # ------------------------------------------------------------ models
    def ensemble(self, oxidant="OH", which="sites") -> Ensemble:
        if which not in ENSEMBLES[oxidant]:
            which = "rates"
        key = (oxidant, which)
        if key not in self._ens:
            self._ens[key] = Ensemble(self.data / ENSEMBLES[oxidant][which])
        return self._ens[key]

    # ------------------------------------------------------------ structures
    @staticmethod
    def parent_of(smiles):
        p = neutral_parent(smiles)
        return canon(p) if p else None

    def speciation(self, parent, oxidant="OH") -> Speciation:
        """Training compounds: the states and pKa the model was trained with; others: the paper's pipeline."""
        row = self.tables[oxidant].get(parent) or self.tables["OH"].get(parent)
        if row is not None:
            states = row["states"]
            pkas = row["pkas"]
            if len(states) > 1 and len(pkas) == len(states) - 1:
                src = (row.get("source") or "curated").replace("source", "kinetic source")
                return Speciation(parent, pkas, states, f"{src} (curated table)", row.get("note", ""))
            return Speciation(parent, [], [parent], "no ionisable group (curated table)", row.get("note", ""))
        return build_speciation(parent)

    # ------------------------------------------------------------ kinetics
    def rates(self, sp: Speciation, ph, T, oxidant="OH", which="sites") -> Rates:
        ph = np.atleast_1d(np.asarray(ph, dtype=float))
        T = np.atleast_1d(np.asarray(T, dtype=float))
        if sp.pkas and len(sp.states) == len(sp.pkas) + 1:
            frac = species_fractions_grid(sp.pkas, ph)          # (P, S_all)
            states = list(sp.states)
        else:
            frac, states = np.ones((len(ph), 1)), [sp.parent]
        usable = [j for j, s in enumerate(states) if s and mol_from(s) is not None]
        if not usable:
            usable, states, frac = [0], [sp.parent], np.ones((len(ph), 1))
        raw = frac[:, usable]
        states = [states[j] for j in usable]
        frac = np.where(raw >= MIN_FRACTION, raw, 0.0)
        for i in np.where(frac.sum(axis=1) == 0)[0]:            # no usable state above the floor: dominant one
            frac[i, int(np.argmax(raw[i]))] = 1.0
        alpha = frac / frac.sum(axis=1, keepdims=True)          # all states kept, so indices are stable
        ens = self.ensemble(oxidant, which)
        inv = (1.0 / T - 1.0 / T0) / R_KJ                         # (N,)
        lkact, lkd = [], []
        for s in states:
            lnk298, E = ens.atoms(s)                               # (M, A)
            term = lnk298[:, :, None] - E[:, :, None] * inv[None, None, :]
            lkact.append(np.logaddexp.reduce(term, axis=1))        # (M, N)
            lkd.append([ln_kd(s, t, oxidant) for t in T])
        ln_kact = np.stack(lkact, axis=1)                          # (M, S, N)
        ln_kD = np.array(lkd)                                      # (S, N)
        ln_k = -np.logaddexp(-ln_kact, -ln_kD[None])               # (M, S, N)
        with np.errstate(divide="ignore"):
            la = np.log(alpha)                                      # (P, S)
        ln_obs = np.logaddexp.reduce(la[None, :, :, None] + ln_k[:, None, :, :], axis=2)   # (M, P, N)
        return Rates(ph, T, states, alpha, ln_kact / LN10, ln_kD / LN10, ln_k / LN10, ln_obs / LN10)

    def site_shares(self, state, T=T0, oxidant="OH", which="sites"):
        """Share of each heavy atom's channel in the chemical rate constant of a state (mean, sd over members)."""
        lnk298, E = self.ensemble(oxidant, which).atoms(state)
        term = lnk298 - E * (1.0 / T - 1.0 / T0) / R_KJ
        sh = np.exp(term - np.logaddexp.reduce(term, axis=1, keepdims=True))
        bar = E                                                     # kJ/mol, per atom and member
        return sh.mean(axis=0), sh.std(axis=0), bar.mean(axis=0)

    @staticmethod
    def apparent_ea(T, log10_k):
        """Apparent activation energy (kJ/mol) from a curve log10 k(T): -R d ln k / d(1/T)."""
        x = 1.0 / np.asarray(T)
        y = np.asarray(log10_k) * LN10
        return -R_KJ * np.gradient(y, x)

    @staticmethod
    def interval(log10_k, q, log10_kD):
        """Prediction interval in log10 units. The upper end is cut at CAP times the encounter limit: no measured
        value of the training data lies above it."""
        return log10_k - q, np.minimum(log10_k + q, np.asarray(log10_kD) + math.log10(CAP))

    # ------------------------------------------------------------ applicability domain
    def _fps(self, oxidant):
        if oxidant not in self._train_fps:
            parents = [r["smiles"] for r in self.train[oxidant]["compounds"]]
            fps = [self._fpgen.GetFingerprint(Chem.MolFromSmiles(p)) for p in parents]
            self._train_fps[oxidant] = fps
        return self._train_fps[oxidant]

    def applicability(self, parent, oxidant="OH", n_neighbours=5):
        comp = self.train[oxidant]["compounds"]
        m = Chem.MolFromSmiles(parent)
        sims = np.array(DataStructs.BulkTanimotoSimilarity(self._fpgen.GetFingerprint(m), self._fps(oxidant)))
        order = np.argsort(-sims)[:n_neighbours]
        in_train = any(c["smiles"] == parent for c in comp)
        others = sims[[i for i in range(len(comp)) if comp[i]["smiles"] != parent]]
        smax = float(others.max()) if len(others) else 0.0
        band = None
        for key, q in self.conformal["by_similarity"].items():
            lo, hi = (float(x) for x in key.split("-"))
            if lo <= smax < hi:
                band = dict(bin=key, **q)
        mech, unsupported = mechanism_report(parent)
        return dict(in_training=in_train, max_similarity=smax, band=band, flags=element_report(parent) + mech,
                    unsupported=unsupported,
                    neighbours=[dict(name=comp[i]["name"], smiles=comp[i]["smiles"], similarity=float(sims[i]))
                                for i in order])
