# HiggsReg — After Regression: Step-by-Step Work

**Project:** HiggsReg (CSE445, Group 8)
**Use together with:** `SPEC.md` (main spec), `SPEC_LLM_NLP.md` (language-model extension), `HiggsReg_Project_Workflow.md` (overview)
**This file covers:** everything that comes **after** the 8 regression models are trained.

---

## 0. The order of work (one screen)

| Phase | What | Why |
|---|---|---|
| **P0** | Close out regression (checklist and saved files) | Everything below depends on these files |
| **P1** | Conformal prediction intervals | Gives each predicted feature a safety range |
| **P2** | Build setup-C features (out-of-fold predictions) | Needed so setup C is fair |
| **P3** | Classification A / B / C with 8 models (no shift) | Baseline for the shift test |
| **P4** | Shift engine | Simulates measurement error on raw features |
| **P5** | Shift experiments (A / B / C, conformal under shift) | **The main finding** |
| **P6** | Trees vs neural networks, data efficiency | Answers the "who is better" question |
| **P7** | Package results and push to GitHub | Everyone's work gets combined |
| **P8** | Hand-off to the rest: language models, Kaggle confirmation, report | Final stretch |

### Prompt for Claude Code at the start of each phase

```text
Read SPEC.md and HiggsReg_PostRegression_Steps.md fully. We are working on Phase P<N> only.
1. Restate the tasks and acceptance criteria of Phase P<N> in your own words.
2. Write the checks/tests first, then implement until they pass.
3. Do not touch other phases. Do not change the specs; if one seems wrong, write the issue in docs/decisions.md and ask me.
4. At the end, print the outputs created and the acceptance results.
```

---

## 1. Ground rules (carry over from the main spec)

1. **Never** train or tune on the UCI test rows (the last 500,000).
2. Fit scalers, imputers and models on **training** data only.
3. The **blending hold-out**, the **conformal calibration set** and the **test set** are three different sets.
4. For setup C, the training rows use **out-of-fold** predicted features.
5. Never use a high-level feature as an input to the regression models.
6. Seeds `[0,1,2,3,4]` from the config. Report mean ± std over seeds.
7. Every number in the report comes from a file in `results/tables/`.
8. Honest reporting: if setup C does not help, that is still a valid result.

**Compute plan (Mac):** do the development and most experiments on a **1–2 million row training sample** (set in `configs/base.yaml`). Run all 8 models on normal (unshifted) data. Run the full shift grid with 4 key models only: best tree, best neural network, stacking, blending.

---

## 2. P0 — Close out regression

**Goal:** make sure nothing is missing before moving on.

### Checklist

- [ ] All 8 regression models have results for all 7 targets, with 5 seeds.
- [ ] Per-feature **R²** (and MAE, RMSE) table for all 8 models, plus mean ± std over seeds.
- [ ] A one-paragraph note: which of the 7 features are recovered well and which are not (use the per-feature R²). Best overall: tuned blending ensemble, mean R² ≈ 0.63.
- [ ] **Best tree model, best neural network and best ensemble** chosen and named in `configs/models.yaml`.
- [ ] Trained models saved (`models/<name>_seed<k>.joblib` or `.pt`), **not committed to GitHub** (add `models/` to `.gitignore`).