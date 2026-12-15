# Paper pipelines on the Higgs data

Two re-implementations (our own code, written from the papers' descriptions, not the authors' code).

| Folder | Paper | What it does |
|---|---|---|
| `TabPack/` | TabPack: Efficient Hyperparameter Ensembles for Tabular Deep Learning (ICML 2026, arXiv 2607.05380) | Trains a pack of MLPs with different hyper-parameters in parallel, then picks an ensemble by greedy selection on validation data |
| `TabPrep/` | TabPrep: Closing the Feature Engineering Gap in Tabular Benchmarks (NeurIPS 2026, arXiv 2606.02384) | Generates arithmetic features (OAFE) and out-of-fold target-encoded random-subset features (RSFC), then compares models with and without them |

Run each notebook top to bottom (kernel: `.venv`). Choose `TASK` ("classification" or "regression") and `SETUP` ("A", "B", "C") in the second cell. Regression is only valid for setup A. Results go to `Models_PaperPipelines/<paper>/<task>_setup<X>/` (gitignored).

Both notebooks use the same rows as the rest of the project: the first N rows of each CSV, `SEED = 0`.
Set the environment variable `FAST=1` before starting Jupyter for a tiny smoke test.
