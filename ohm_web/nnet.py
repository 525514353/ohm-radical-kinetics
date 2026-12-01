"""NumPy forward pass of the OHM network (weights exported from the PyTorch models of the paper).

Encoder: linear embedding, then `depth` residual GINE layers (torch_geometric GINEConv with an edge linear map,
sum aggregation, eps fixed at 0), each followed by layer normalisation and SiLU.  Head: a two-layer perceptron
on [atom embedding, mean embedding of the state] that returns, for every heavy atom, the channel's ln k at
298.15 K and a barrier E = softplus(.) in kJ mol-1.  The kinetic operators that turn these into an observable
rate constant are in predictor.py.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .chem import graph


def _silu(x):
    return x / (1.0 + np.exp(-x))


def _softplus(x):
    return np.logaddexp(0.0, x)


def _layernorm(x, w, b, eps=1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


class Member:
    """One trained network."""

    def __init__(self, W, prefix, depth):
        g = lambda k: W[f"{prefix}{k}"].astype(np.float64)  # noqa: E731
        self.inp_w, self.inp_b = g("enc.inp.weight"), g("enc.inp.bias")
        self.layers = []
        for i in range(depth):
            p = f"enc.convs.{i}."
            self.layers.append(dict(
                eps=float(g(p + "eps")[0]), lin_w=g(p + "lin.weight"), lin_b=g(p + "lin.bias"),
                w0=g(p + "nn.0.weight"), b0=g(p + "nn.0.bias"), w1=g(p + "nn.3.weight"), b1=g(p + "nn.3.bias"),
                ln_w=g(f"enc.norms.{i}.weight"), ln_b=g(f"enc.norms.{i}.bias")))
        self.h0_w, self.h0_b = g("head.0.weight"), g("head.0.bias")
        self.h1_w, self.h1_b = g("head.3.weight"), g("head.3.bias")

    def atoms(self, x, src, dst, ea):
        """ln k298 and E of every heavy atom of one state."""
        h = x @ self.inp_w.T + self.inp_b
        for L in self.layers:
            e = ea @ L["lin_w"].T + L["lin_b"]
            msg = np.maximum(h[src] + e, 0.0)
            agg = np.zeros_like(h)
            if len(src):
                np.add.at(agg, dst, msg)
            out = agg + (1.0 + L["eps"]) * h
            out = _silu(out @ L["w0"].T + L["b0"]) @ L["w1"].T + L["b1"]
            h = h + _silu(_layernorm(out, L["ln_w"], L["ln_b"]))
        gmean = h.mean(axis=0, keepdims=True)
        feat = np.concatenate([h, np.repeat(gmean, len(h), axis=0)], axis=1)
        o = _silu(feat @ self.h0_w.T + self.h0_b) @ self.h1_w.T + self.h1_b
        return o[:, 0], _softplus(o[:, 1])


class Ensemble:
    def __init__(self, path: Path):
        W = np.load(path, allow_pickle=False)
        self.n = int(W["n_members"])
        depth = int(W["depth"])
        self.members = [Member(W, f"m{i}/", depth) for i in range(self.n)]
        self._cache = {}

    def atoms(self, smiles):
        """Arrays (n_members, n_atoms) of ln k298 and E for a state, cached by SMILES."""
        if smiles not in self._cache:
            x, src, dst, ea = graph(smiles)
            out = [m.atoms(x, src, dst, ea) for m in self.members]
            self._cache[smiles] = (np.stack([o[0] for o in out]), np.stack([o[1] for o in out]))
            if len(self._cache) > 4000:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[smiles]
