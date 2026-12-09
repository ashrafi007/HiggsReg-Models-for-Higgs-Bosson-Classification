"""Seeds 1-4 for the models named in configs/models.yaml (option B).

  XGBoost (tuned)   - full retrain on N_TRAIN rows with seed s
  MLP (untuned)     - same
  MLP (tuned)       - same (needed as a base model of the tuned stack)
  Stacking (tuned)  - seed-s XGBoost and MLP + a new fold split (KFold seed s);
                      the other 4 base models stay at seed 0 (their saved OOF / predictions).
Seed 0 comes from the existing predictions. Resumable: finished pieces are skipped.
Run:  .venv/bin/python MachineLearningModelTraining/MultiSeed/run_multiseed.py     (FAST=1 for a smoke test)
"""
import os, sys, json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
warnings.filterwarnings("ignore")

FAST = os.environ.get("FAST") == "1"
SEEDS = [1] if FAST else [1, 2, 3, 4]
TARGETS = ["m_jj", "m_jjj", "m_lv", "m_jlv", "m_bb", "m_wbb", "m_wwbb"]
N_TRAIN = 50_000 if FAST else 1_000_000
N_EVAL = 20_000 if FAST else 500_000
N_STACK = 20_000 if FAST else 250_000
K = 3 if FAST else 5

ROOT = Path(__file__).resolve()
while not (ROOT / "encoded_data").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
OUT = ROOT / ("Models_MultiSeed_FAST" if FAST else "Models_MultiSeed")
PRED = OUT / "predictions"; PRED.mkdir(parents=True, exist_ok=True)
BP = ROOT / "Models_HyperparameterTunned" / "best_params"
best = lambda n: json.load(open(BP / f"{n}_best_params.json"))

def load(split, n):
    df = pd.read_csv(ROOT / "encoded_data" / f"higgs_{split}_encoded_onehot.csv", nrows=n, dtype=np.float32)
    return df.drop(columns=["label"] + TARGETS).values, df[TARGETS].values

def build_mlp(seed, tuned):
    if tuned:
        p = best("MLP")
        mlp = MLPRegressor(hidden_layer_sizes=(p["units"],) * p["n_layers"], alpha=p["alpha"],
                           learning_rate_init=p["learning_rate_init"], batch_size=p["batch_size"],
                           early_stopping=True, max_iter=100, random_state=seed)
    else:
        mlp = MLPRegressor(hidden_layer_sizes=(256, 128, 64), early_stopping=True, max_iter=100,
                           batch_size=512, random_state=seed)
    return TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), mlp), transformer=StandardScaler())

def build_xgb(seed):
    return XGBRegressor(tree_method="hist", random_state=seed, n_jobs=-1, **best("XGBoost"))

BUILD = {"XGBoost_tuned": lambda s: build_xgb(s),
         "MLP_untuned": lambda s: build_mlp(s, False),
         "MLP_tuned": lambda s: build_mlp(s, True)}

def metrics(Y, P, model, seed, split="test"):
    rows = []
    for j, t in enumerate(TARGETS):
        mse = mean_squared_error(Y[:, j], P[:, j])
        rows.append(dict(model=model, seed=seed, split=split, target=t, R2=r2_score(Y[:, j], P[:, j]),
                         MAE=mean_absolute_error(Y[:, j], P[:, j]), RMSE=float(np.sqrt(mse))))
    return rows

Xtr, Ytr = load("train", N_TRAIN)
Xva, Yva = load("val", N_EVAL)
Xte, Yte = load("test", N_EVAL)
print(f"FAST={FAST} train {Xtr.shape} val {Xva.shape} test {Xte.shape}", flush=True)

# ---------- 1. full retrains with seeds 1-4 ----------
times = json.loads((OUT / "fit_times.json").read_text()) if (OUT / "fit_times.json").exists() else {}
for name, build in BUILD.items():
    for s in SEEDS:
        pv, pt = PRED / f"{name}_seed{s}_val.npy", PRED / f"{name}_seed{s}_test.npy"
        if pv.exists() and pt.exists():
            print(f"{name} seed {s}: done already", flush=True); continue
        t0 = time.time(); m = build(s); m.fit(Xtr, Ytr); dt = time.time() - t0
        np.save(pv, m.predict(Xva).astype("float32")); np.save(pt, m.predict(Xte).astype("float32"))
        times[f"{name}_seed{s}"] = dt; (OUT / "fit_times.json").write_text(json.dumps(times, indent=1))
        print(f"{name} seed {s}: test R2 {r2_score(Yte, np.load(pt)):.4f} ({dt:.0f}s)", flush=True)
        del m

# ---------- 2. stacking (tuned) ----------
ALL = ["MLP", "XGBoost", "CatBoost", "NystroemRidge", "RandomForest", "Ridge"]
TUNED_PRED = ROOT / "Models_HyperparameterTunned" / "predictions"
OOF0 = ROOT / "Models_Ensembles" / "tuned" / "stacking" / "oof"
Xs, Ys = Xtr[:N_STACK], Ytr[:N_STACK]
if not FAST:
    assert Xs.shape[0] == N_STACK
for s in SEEDS:
    out_t = PRED / f"Stacking_tuned_seed{s}_test.npy"
    if out_t.exists():
        print(f"stacking seed {s}: done already", flush=True); continue
    oof = {}
    for m_, build in (("MLP", lambda sd: build_mlp(sd, True)), ("XGBoost", build_xgb)):
        f = OUT / f"oof_{m_}_seed{s}.npy"
        if f.exists(): oof[m_] = np.load(f); continue
        t0 = time.time(); o = np.zeros((N_STACK, 7), dtype=np.float32)
        for k, (tr, te) in enumerate(KFold(K, shuffle=True, random_state=s).split(np.arange(N_STACK))):
            mdl = build(s); mdl.fit(Xs[tr], Ys[tr]); o[te] = mdl.predict(Xs[te])
        np.save(f, o); oof[m_] = o; print(f"  OOF {m_} seed {s}: R2 {r2_score(Ys, o):.4f} ({time.time()-t0:.0f}s)", flush=True)
    for m_ in ALL:
        if m_ not in oof:
            if FAST:   # no seed-0 OOF at this size; make a cheap stand-in so the pipeline is exercised
                oof[m_] = oof["XGBoost"] * 0.9
            else:
                oof[m_] = np.load(OOF0 / f"{m_}_oof.npy")
    Pv, Pt = {}, {}
    for m_ in ALL:
        if m_ in ("MLP", "XGBoost"):
            nm = "MLP_tuned" if m_ == "MLP" else "XGBoost_tuned"
            Pv[m_] = np.load(PRED / f"{nm}_seed{s}_val.npy"); Pt[m_] = np.load(PRED / f"{nm}_seed{s}_test.npy")
        elif FAST:
            Pv[m_], Pt[m_] = Pv["XGBoost"] * 0.9, Pt["XGBoost"] * 0.9
        else:
            Pv[m_] = np.load(TUNED_PRED / f"{m_}_val.npy")[:N_EVAL]; Pt[m_] = np.load(TUNED_PRED / f"{m_}_test.npy")[:N_EVAL]
    W = np.zeros((len(ALL), 7)); b = np.zeros(7)
    for j in range(7):
        r = Ridge(alpha=1.0, positive=True).fit(np.column_stack([oof[m_][:, j] for m_ in ALL]), Ys[:, j])
        W[:, j], b[j] = r.coef_, r.intercept_
    sp = lambda P: np.column_stack([sum(W[i, j] * P[m_][:, j] for i, m_ in enumerate(ALL)) + b[j] for j in range(7)]).astype("float32")
    np.save(PRED / f"Stacking_tuned_seed{s}_val.npy", sp(Pv)); np.save(out_t, sp(Pt))
    print(f"stacking seed {s}: test R2 {r2_score(Yte, sp(Pt)):.4f}", flush=True)

# ---------- 3. per-target metrics for seed 0 and seeds 1-4 ----------
SRC = {"XGBoost_tuned": ("XGBoost_tuned", ROOT / "Models_HyperparameterTunned/predictions/XGBoost_test.npy"),
       "MLP_untuned": ("MLP_untuned", ROOT / "Models_WithoutTuning/predictions/MLP_test.npy"),
       "MLP_tuned": ("MLP_tuned", ROOT / "Models_HyperparameterTunned/predictions/MLP_test.npy"),
       "Stacking_tuned": ("Stacking_tuned", ROOT / "Models_Ensembles/tuned/stacking/predictions/Stacking_test.npy")}
rows = []
for name, (_, p0) in SRC.items():
    if p0.exists():
        rows += metrics(Yte, np.load(p0)[:N_EVAL], name, 0)
    else:
        print("seed 0 file missing:", p0, flush=True)
    for s in SEEDS:
        f = PRED / f"{name}_seed{s}_test.npy"
        if f.exists(): rows += metrics(Yte, np.load(f), name, s)
pd.DataFrame(rows).to_csv(OUT / "seed_metrics_long.csv", index=False)
print("saved", OUT / "seed_metrics_long.csv", flush=True)
