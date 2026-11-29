# HiggsReg: Model Training Plan (two-device setup)

Context file so both MacBooks (Device A and Device B) work from the same plan.

## 1. Goal
Train **6 models** (3 per device), once **without tuning** and once **with hyperparameter tuning**, then combine them with **stacking** and **blending**. The base models used in blending must be **heterogeneous** (4 different model families).

Task: multi-output regression. Predict 7 targets from the raw features:
`m_jj, m_jjj, m_lv, m_jlv, m_bb, m_wbb, m_wwbb`

## 2. Folder layout
```
MachineLearningModelTraining/
├── WithoutTuning/          # 2 notebooks: device A, device B (default settings)
└── HyperparameterTunned/   # 2 notebooks: device A, device B (Optuna-tuned)
Models_WithoutTuning/       # saved models + predictions (gitignored)
Models_HyperparameterTunned/# saved models + predictions (gitignored)
encoded_data/               # the 3 one-hot CSVs (gitignored, copied by AirDrop)
draft/                      # old practice work (gitignored, local only)
Data Preprocessing/         # preprocessing notebooks, EDA, diagrams
```
Stacking and blending are two separate notebooks. Each can run on tuned or untuned results.

## 3. Model split

| Device | Models | Family |
|---|---|---|
| **A** | MLP | Neural network |
| **A** | RandomForest | Bagged trees |
| **A** | Ridge | Linear |
| **B** | XGBoost | Boosted trees |
| **B** | CatBoost | Boosted trees (spare) |
| **B** | Nystroem RBF features + Ridge | Kernel |

## 4. Ensembles
- **Blending:** meta model = the best single model (expected: MLP). Base models = 4 from different families: XGBoost, RandomForest, Ridge, kernel model. CatBoost is the spare. The meta model trains on **validation-set predictions** of the base models, with `passthrough=False` (it sees only the base predictions, not the raw features). Score on the test set.
- **Stacking:** all 6 models as base models, Ridge (non-negative weights) as the meta learner, trained on **out-of-fold** predictions from K-fold on a training subsample.
- If the top-ranked model is not the MLP, re-pick: best = meta, next 4 from distinct families = base.

## 5. Rules that keep both devices compatible
- Same data files, same split, same `SEED = 0`, same `TARGETS` order.
- Same `N_TRAIN`, `N_EVAL`, `N_TUNE_TRAIN`, `N_TUNE_VAL` on both devices.
- Same metrics code (MAE, MSE, RMSE, MedAE, MaxErr, R2, ExplVar, Pearson), macro-averaged over the 7 targets.
- Never tune on the test set. Tune on a training subsample, score on validation.
- Save for each model: `{name}.joblib`, `{name}_val.npy`, `{name}_test.npy` (float32, rows in original CSV order), `{name}_best_params.json` (tuned runs), and fit time.
- Use one shared fold-index file for stacking, so out-of-fold predictions line up across devices.
- Don't edit shared code on one device without telling the other.
- Do not commit data, models, `.npy`, `.venv`, or `draft/`.

## 5a. Shared settings and naming (both devices MUST match)
```python
SEED = 0
TARGETS = ["m_jj", "m_jjj", "m_lv", "m_jlv", "m_bb", "m_wbb", "m_wwbb"]
N_TRAIN      = 1_000_000   # first N rows of the train CSV
N_EVAL       = 500_000     # first N rows of the val CSV and of the test CSV
N_TUNE_TRAIN = 300_000     # tuned notebooks: tuning subsample of the loaded training rows
N_TUNE_VAL   = 100_000     # tuned notebooks: validation rows that score each trial
```
- Rows are the **first N rows** of each CSV (`pd.read_csv(..., nrows=N, dtype="float32")`), never a random sample. This keeps row order identical, so predictions from both devices line up.
- Notebook names: `DeviceA_WithoutTuning.ipynb`, `DeviceB_WithoutTuning.ipynb`, `DeviceA_Tuned.ipynb`, `DeviceB_Tuned.ipynb`.
- Model names: `Ridge`, `RandomForest`, `MLP` (Device A); `XGBoost`, `CatBoost`, `NystroemRidge` (Device B).
- Output layout inside `Models_WithoutTuning/` and `Models_HyperparameterTunned/`: `models/{name}.joblib`, `predictions/{name}_val.npy`, `predictions/{name}_test.npy` (float32), `best_params/{name}_best_params.json` (tuned only), and `summary_deviceA.csv` or `summary_deviceB.csv` with columns `val_<metric>`, `test_<metric>`, `fit_time_s`.

## 6. Setup on a device
1. `git clone https://github.com/ashrafi007/HiggsReg-Models-for-Higgs-Bosson-Classification.git` (or `git pull`).
2. Put these files in `encoded_data/` at the repo root:
   - `higgs_train_encoded_onehot.csv`
   - `higgs_val_encoded_onehot.csv`
   - `higgs_test_encoded_onehot.csv`
3. Verify the copy matches the other device:
   ```
   shasum -a 256 encoded_data/higgs_*_encoded_onehot.csv
   wc -l encoded_data/higgs_*_encoded_onehot.csv
   ```
4. Create your own `.venv` and install the same library versions on both devices (scikit-learn, pandas, numpy, scipy, matplotlib, xgboost, catboost, optuna, joblib). Never copy a venv between machines.

## 7. Hand-off between devices
After training, copy these to one device (AirDrop, USB drive or shared drive). Not through git:
- `*_val.npy`, `*_test.npy` for every model
- `*_oof.npy` for stacking
- `*_best_params.json` (small, can go through git)

Check that row counts match before running blending or stacking.

## 8. Timing reference (earlier practice run, untuned, full data)
MLP ~610 s, XGBoost ~716 s, CatBoost ~1750 s, RandomForest ~2380 s, Ridge ~10 s, LightGBM ~20,800 s (too slow, so it is not used).
For quick tests, lower `N_TRAIN`, `N_EVAL` and the tuning trial counts first.

## 9. Status and decisions (update this section after each step, then push)

Last updated: 2026-11-29 by Device A.

**Decisions made**
- Both devices load the **first N rows** of each CSV (see 5a). No random sampling.
- 6 models: Device A = Ridge, RandomForest, MLP; Device B = XGBoost, CatBoost, NystroemRidge.
- Blending: meta model = best single model (expected MLP). Base models = 4 different families: XGBoost (boosting), RandomForest (bagging), Ridge (linear), NystroemRidge (kernel). CatBoost is the spare. The meta model sees only the base predictions (`passthrough=False`) and trains on validation-set predictions. Test set is used only for the final score.
- Stacking: all 6 models, Ridge (non-negative) meta learner on out-of-fold predictions.
- Tuning: Optuna on a 300k-row subsample, scored on a 100k-row validation subset, then retrain the best settings on the full 1M training rows. Never tune on the test set.
- Old practice work lives in `draft/` (local only, not pushed).

**Progress**

| Step | Device A | Device B |
|---|---|---|
| Untuned run | Done (see results below) | _Device B: fill in_ |
| Tuned run | Not started | _Device B: fill in_ |

**Device A untuned results** (1M train rows, 500k val and test rows, macro average over the 7 targets)

| Model | Val R2 | Test R2 | Test RMSE | Test MAE | Fit time |
|---|---|---|---|---|---|
| MLP | 0.6340 | 0.6337 | 0.5575 | 0.3654 | 63 s |
| RandomForest | 0.3756 | 0.3764 | 0.7827 | 0.5340 | 214 s |
| Ridge | 0.2550 | 0.2562 | 0.8594 | 0.5976 | 0.8 s |

An earlier run on the full 7.5M training rows scored MLP 0.6562, RandomForest 0.4075, Ridge 0.2565 (test R2). It is kept only as a reference, not for comparison, because the tuned run uses 1M rows.

**Still to do**
1. Device A: run `DeviceA_Tuned.ipynb` (FAST test first, then the full run).
2. Device B: finish its untuned and tuned runs and fill in the table above.
3. Copy each device's `predictions/*.npy` to the other (AirDrop or drive). Every file must be 500,000 x 7.
4. Write the blending notebook and the stacking notebook (outside the two training folders).
5. Final comparison tables and charts: untuned vs tuned, plus the ensembles.

## 10. Open questions
- Is "boosting" a separate third ensemble method, or did it mean blending? Ask the supervisor.
- How strict is "heterogeneous"? The base set uses 4 different families, with CatBoost as a second boosting model outside the blend.
