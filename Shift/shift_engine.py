"""P4 shift engine: simulates measurement error on the 29 raw columns of the HiggsReg data.

The data in encoded_data/ is z-scored (mean 0, std 1) and the 4 b-tag columns are one-hot (3 columns per jet),
so every shift is defined in units of the training standard deviation ("SD") and never touches targets or labels.

Three shift families (all deterministic for a given name, level and seed):
  noise   : x += level * SD * N(0,1) on the 17 continuous columns (detector resolution). phi wraps around, pT and MET stay in the training range.
  offset  : pT and MET columns (lepton pT, MET magnitude, 4 jet pT) += level * SD (energy-scale drift; level can be negative).
  btag    : each jet's b-tag category is re-drawn uniformly from the other 2 categories with probability `level` (mis-tagging).
Also: "combined" = noise(level) + offset(level/2) + btag(level/4), a single severity knob.

Usage:
    from shift_engine import ShiftEngine, SHIFT_GRID
    eng = ShiftEngine.fit(X_train, cols)          # cols: the 29 raw column names in order
    X_shifted = eng.apply(X_test, "noise", 0.25)  # seed fixed per (kind, level)
"""
import json
import numpy as np

SEED = 0
PHI_PERIOD = 2 * 2 * np.sqrt(3)      # phi is z-scored from a uniform [-pi, pi]: z in [-sqrt(3), sqrt(3)], period 2*sqrt(3)

SHIFT_GRID = {
    "noise":    [0.1, 0.25, 0.5, 1.0],
    "offset":   [-0.2, -0.1, 0.1, 0.2],
    "btag":     [0.05, 0.1, 0.2],
    "combined": [0.1, 0.25, 0.5, 1.0],
}


def column_roles(cols):
    cols = list(cols)
    idx = lambda f: [i for i, c in enumerate(cols) if f(c)]
    cont = idx(lambda c: "btag" not in c)
    return {
        "continuous": cont,
        "pt": idx(lambda c: c.endswith("_pT") or c.endswith("_pt") or c == "missing_energy_magnitude"),
        "eta": idx(lambda c: c.endswith("_eta")),
        "phi": idx(lambda c: c.endswith("_phi")),
        "btag_groups": [idx(lambda c, j=j: c.startswith(f"jet{j}_btag")) for j in (1, 2, 3, 4)],
    }


class ShiftEngine:
    def __init__(self, cols, sd, lo, hi):
        self.cols = list(cols)
        self.roles = column_roles(cols)
        self.sd, self.lo, self.hi = np.asarray(sd, "float32"), np.asarray(lo, "float32"), np.asarray(hi, "float32")
        for g in self.roles["btag_groups"]:
            assert len(g) == 3, "each jet needs 3 one-hot b-tag columns"

    @classmethod
    def fit(cls, X_train, cols):
        X = np.asarray(X_train, "float32")
        return cls(cols, X.std(0), X.min(0), X.max(0))

    def to_json(self):
        return {"cols": self.cols, "sd": self.sd.tolist(), "lo": self.lo.tolist(), "hi": self.hi.tolist(), "phi_period": float(PHI_PERIOD)}

    @classmethod
    def from_json(cls, d):
        return cls(d["cols"], d["sd"], d["lo"], d["hi"])

    # ---- the three building blocks -------------------------------------------------
    def _noise(self, X, level, rng):
        c = self.roles["continuous"]
        X[:, c] += (level * self.sd[c] * rng.standard_normal((len(X), len(c)))).astype("float32")
        ph = self.roles["phi"]
        X[:, ph] = (X[:, ph] + PHI_PERIOD / 2) % PHI_PERIOD - PHI_PERIOD / 2            # wrap around
        for k in self.roles["pt"] + self.roles["eta"]:
            X[:, k] = np.clip(X[:, k], self.lo[k] - 0.5 * self.sd[k], self.hi[k] + 0.5 * self.sd[k])   # stay physical

    def _offset(self, X, level):
        pt = self.roles["pt"]
        X[:, pt] += (level * self.sd[pt]).astype("float32")

    def _btag(self, X, level, rng):
        for g in self.roles["btag_groups"]:
            cat = X[:, g].argmax(1)
            flip = rng.random(len(X)) < level
            new = (cat + rng.integers(1, 3, len(X))) % 3                                 # one of the other 2 categories
            cat = np.where(flip, new, cat)
            X[:, g] = np.eye(3, dtype="float32")[cat]

    # ---- public --------------------------------------------------------------------
    def apply(self, X, kind, level, seed=SEED):
        """Return a shifted copy of X. level 0 returns an unchanged copy."""
        X = np.array(X, dtype="float32", copy=True)
        if kind == "clean" or level == 0:
            return X
        assert kind in SHIFT_GRID, f"unknown shift {kind}"
        rng = np.random.default_rng([seed, sum(map(ord, kind)), int(round(abs(level) * 1000)), int(level < 0)])
        if kind == "noise":
            self._noise(X, level, rng)
        elif kind == "offset":
            self._offset(X, level)
        elif kind == "btag":
            self._btag(X, level, rng)
        else:                                                                             # combined
            self._noise(X, level, rng); self._offset(X, level / 2); self._btag(X, level / 4, rng)
        return X

    def grid(self):
        return [("clean", 0.0)] + [(k, l) for k, ls in SHIFT_GRID.items() for l in ls]


def shift_name(kind, level):
    return "clean" if kind == "clean" or level == 0 else f"{kind}_{level:+.2f}".replace("+", "p").replace("-", "m").replace(".", "")
