"""P2: predicted-feature columns for classification setup C, built out-of-fold.

For each predictor (MLP untuned = best NN, XGBoost tuned = best tree):
  train rows : 5-fold out-of-fold predictions of the 7 regression targets (a row is never predicted by a model that saw it)
  val / test : mean prediction of the 5 fold models (same distribution of 'model quality' as the train features)
Inputs to the regressors are the 29 raw columns only (label and the 7 high-level targets are never inputs).
Saves float32 arrays in Features_SetupC/<predictor>/{train_oof,val,test}.npy + folds.npy + labels, then runs checks.
FAST=1 = smoke test on small subsets.
"""
import os, json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from xgboost import XGBRegressor
warnings.filterwarnings("ignore")

FAST = os.environ.get("FAST") == "1"
SEED, K = 0, (3 if FAST else 5)
N_TRAIN, N_EVAL = (60_000, 20_000) if FAST else (1_000_000, 500_000)
TARGETS = ["m_jj", "m_jjj", "m_lv", "m_jlv", "m_bb", "m_wbb", "m_wwbb"]
ROOT = Path(__file__).resolve()
while not (ROOT / "encoded_data").exists() and ROOT != ROOT.parent: ROOT = ROOT.parent
OUT = ROOT / ("Features_SetupC_FAST" if FAST else "Features_SetupC"); OUT.mkdir(exist_ok=True)
best_xgb = json.load(open(ROOT / "Models_HyperparameterTunned/best_params/XGBoost_best_params.json"))

def load(split, n):
    df = pd.read_csv(ROOT / "encoded_data" / f"higgs_{split}_encoded_onehot.csv", nrows=n, dtype=np.float32)
    return df.drop(columns=["label"] + TARGETS).values, df[TARGETS].values, df["label"].values

PRED = {"MLP_untuned": lambda: TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(256, 128, 64), early_stopping=True,
                                                                   max_iter=100, batch_size=512, random_state=SEED)),
            transformer=StandardScaler()),
        "XGBoost_tuned": lambda: XGBRegressor(tree_method="hist", random_state=SEED, n_jobs=-1, **best_xgb)}

Xtr, Ytr, Ltr = load("train", N_TRAIN); Xva, Yva, Lva = load("val", N_EVAL); Xte, Yte, Lte = load("test", N_EVAL)
print(f"FAST={FAST} train {Xtr.shape} val {Xva.shape} test {Xte.shape} | 29 raw columns, regressors never see label/targets", flush=True)
assert Xtr.shape[1] == 29
np.save(OUT / "labels_train.npy", Ltr.astype("int8")); np.save(OUT / "labels_val.npy", Lva.astype("int8")); np.save(OUT / "labels_test.npy", Lte.astype("int8"))
np.save(OUT / "targets_train.npy", Ytr); np.save(OUT / "targets_val.npy", Yva); np.save(OUT / "targets_test.npy", Yte)

folds = np.empty(N_TRAIN, dtype=np.int8)
for k, (_, te) in enumerate(KFold(K, shuffle=True, random_state=SEED).split(np.arange(N_TRAIN))): folds[te] = k
np.save(OUT / "folds.npy", folds)

report = {}
for name, build in PRED.items():
    d = OUT / name; d.mkdir(exist_ok=True)
    if all((d / f).exists() for f in ("train_oof.npy", "val.npy", "test.npy")):
        print(name, "done already", flush=True); continue
    oof = np.full((N_TRAIN, 7), np.nan, dtype=np.float32)
    pv = np.zeros((N_EVAL, 7)); pt = np.zeros((N_EVAL, 7)); t0 = time.time()
    for k in range(K):
        tr, te = folds != k, folds == k
        m = build(); m.fit(Xtr[tr], Ytr[tr])
        oof[te] = m.predict(Xtr[te]); pv += m.predict(Xva) / K; pt += m.predict(Xte) / K
        print(f"  {name} fold {k+1}/{K} ({time.time()-t0:.0f}s)", flush=True)
    np.save(d / "train_oof.npy", oof); np.save(d / "val.npy", pv.astype("float32")); np.save(d / "test.npy", pt.astype("float32"))
    json.dump({"seconds": time.time() - t0}, open(d / "build_time.json", "w"))

# ---------------- checks ----------------
print("\nCHECKS", flush=True)
for name in PRED:
    d = OUT / name
    oof, pv, pt = (np.load(d / f) for f in ("train_oof.npy", "val.npy", "test.npy"))
    assert oof.shape == (N_TRAIN, 7) and pv.shape == (N_EVAL, 7) and pt.shape == (N_EVAL, 7), "shape"
    assert not np.isnan(oof).any() and not np.isnan(pv).any() and not np.isnan(pt).any(), "NaN: some row was never predicted"
    assert set(np.unique(folds)) == set(range(K)) and np.bincount(folds).min() > 0, "folds"
    r_oof, r_val, r_test = r2_score(Ytr, oof), r2_score(Yva, pv), r2_score(Yte, pt)
    # leak check (one-sided): out-of-fold features must NOT look better than truly unseen rows.
    # val/test are the mean of K fold models, so they are expected to be a little BETTER than a single-model OOF column.
    assert r_oof <= r_val + 0.005, f"OOF R2 {r_oof:.4f} > val R2 {r_val:.4f}: train features look too good (leak?)"
    if r_val - r_oof > 0.03:
        print(f"  WARNING {name}: val R2 exceeds OOF R2 by {r_val - r_oof:.3f}; train/val feature quality differs (ensemble averaging)")
    report[name] = {"R2_train_oof": r_oof, "R2_val": r_val, "R2_test": r_test, "oof_minus_val": r_oof - r_val}
    print(f"  {name}: R2 oof {r_oof:.4f} | val {r_val:.4f} | test {r_test:.4f} | gap {r_oof-r_val:+.4f}  OK", flush=True)
json.dump(report, open(OUT / "p2_report.json", "w"), indent=1)
print("all checks passed;", OUT, flush=True)
