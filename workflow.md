# HiggsReg — Whole Project, Step by Step

**Project:** HiggsReg: Learning Physics Features from Raw Collider Data and Testing Their Robustness to Measurement Shift
**Course:** CSE445 (Machine Learning), Group 8
**Team:** Aunggon Chowdhury, Syed Mahi Ashrafi, Anisha Ashfiya Alamgir, Meherun Nesa
**Tools:** Mac (Apple Silicon), VS Code, Claude Code, GitHub

This file is the **plain-language roadmap** for the whole project, from start to report.
For code-level detail, use the two spec files next to it:
- `SPEC.md` (main project spec, phases 0–10)
- `SPEC_LLM_NLP.md` (the 2 NLP + 2 LLM extension, phases L0–L10)

---

## 1. The project in simple words

Physicists take raw measurements from particle collisions and calculate "smart features" (masses) by hand. Models work better with them.

We ask:
1. **Can a model learn the 7 smart features by itself from the 21 raw numbers?** (Regression — our main work)
2. **If the raw numbers shift a little, do the old smart features go wrong ("stale"), and does re-predicting them fix it?** (Classification is the scoring tool)
3. **Who is better at this: trees or neural networks?** (Plus ensembles, and language models as an extra)

**One-line claim:** "Can machines recover high-level physics features from raw collider events, and do they stay correct when the measurements shift?"

**Type of work:** regression-led. Classification is used to test whether the predicted features are useful and stable.

**Not our work:** a new Higgs classifier, or a new method for handling systematic errors.

---

## 2. Where we are now

| Part | Status |
|---|---|
| Idea, novelty, literature papers | Done |
| Proposal presentation | Done |
| Regression with 8 models | Done. Best model is the tuned **blending ensemble, R² ≈ 0.63** |
| Per-feature R² table for all 8 models | Check that it exists (needed for the report) |
| Out-of-fold predictions saved | Check (needed for setup C) |
| Everything else in section 5 | To do |

---

## 3. Datasets

| Dataset | Role | Key facts |
|---|---|---|
| **UCI HIGGS** | **Main.** All big experiments | 11,000,000 simulated events; 21 raw + 7 high-level features; label 0/1; **last 500,000 rows are the test set**; no missing values (verify) |
| **Kaggle / ATLAS HiggsML** | Practice first, confirmation last | About 250,000 labelled events; 17 raw (PRI) + 13 derived (DER) features; −999 means "undefined"; has event weights and the AMS metric; different physics process |

Links:
- UCI: https://archive.ics.uci.edu/dataset/280/higgs
- HiggsML on Kaggle: https://www.kaggle.com/c/higgs-boson/data
- HiggsML on CERN Open Data (cite this one): https://opendata.cern.ch/record/328

**UCI columns**
- Raw (21): lepton pT, η, φ; missing-energy magnitude and φ; for each of 4 jets: pT, η, φ, b-tag.
- High-level targets (7): m_jj, m_jjj, m_lv, m_jlv, m_bb, m_wbb, m_wwbb.

---

## 4. Models

### 4.1 The 8 models per task (supervisor requirement)

| Task | Models |
|---|---|
| **Regression** | (Ridge Regression, Random Forest, XGBoost, LightGBM, CatBoost, MLP, **Stacking**, **Blending**) |
| **Classification** | (Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost, MLP, **Stacking**, **Blending**) |
