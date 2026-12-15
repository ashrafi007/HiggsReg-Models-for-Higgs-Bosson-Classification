# HiggsReg — Extension Spec: Language-Model Experiments (2 NLP + 2 LLM)

**Extends:** `SPEC.md` (main HiggsReg spec). Everything in the main spec still applies (seeds, leakage rules, splits, logging, "numbers come from results files").
**Environment:** Mac (Apple Silicon), VS Code, Claude Code
**Status:** v1.0 — source of truth for this extension. If code and spec disagree, fix the spec first.

---

## 0. How to use this file

Same rules as the main spec:

1. One phase at a time. Do not start Phase N+1 until all acceptance checks of Phase N pass.
2. Write the checks/tests first, then the code.
3. Every experiment runs from a config file in `configs/`. No magic numbers in code.
4. If something is unclear or wrong, write the question in `docs/decisions.md` and ask. Do not guess silently.
5. Never edit `data/raw/`.

### Prompt to give Claude Code at the start of each phase

```text
Read SPEC.md and SPEC_LLM_NLP.md fully. We are working on Phase L<N> of SPEC_LLM_NLP.md only.
1. Restate the Phase L<N> tasks and acceptance criteria in your own words.
2. Write tests/checks first.
3. Implement until the checks pass.
4. Do not touch other phases. If the spec seems wrong, write the issue in docs/decisions.md and ask me.
5. At the end, print the outputs created and the acceptance results (including R2 numbers where the phase produces them).
```

---

## 1. Purpose and honest framing

Our supervisor asked for **2 NLP models and 2 LLMs** in addition to the 8 classical models per task.

Our data is **numeric tabular physics data**, not text. So the experiment is:

> Turn every event into a short sentence of numbers, fine-tune language models on it, and test whether they can (a) predict the 7 high-level physics features (regression) and (b) classify signal vs background (classification).

**Expected outcome (do not hide it):** language models handle numbers poorly, so they will probably score **below** the best tree / MLP / blending models. That is a valid finding. The report must present the results honestly, as an **extra experiment**, not the main result.

### Questions this extension answers

| ID | Question |
|---|---|
| Q-L1 | Can NLP encoders (DistilBERT, RoBERTa) predict the 7 high-level features from text-serialized raw features? What R2? |
| Q-L2 | Can small LLMs (Qwen2.5-0.5B, Llama-3.2-1B) do it with LoRA fine-tuning? What R2? |
| Q-L3 | How do they compare with our best tree, MLP and blending models **on the same rows**? |
| Q-L4 | Which raw features do the models rely on (LIME / SHAP), and do language models rely on the same features as tree models? |

### Out of scope

- Training on all 11 million events (impossible on a laptop and unnecessary).
- Prompting a chat LLM to "guess" values (no fine-tuning). Not part of this spec.
- Shift experiments for all four language models. Optional only (Phase L8).

---

## 2. The four models

| # | Type | Model (Hugging Face name) | Fine-tuning |
|---|---|---|---|
| 1 | NLP | `distilbert-base-uncased` | Full fine-tuning |
| 2 | NLP | `roberta-base` | Full fine-tuning |
| 3 | LLM | `Qwen/Qwen2.5-0.5B` | LoRA |
| 4 | LLM | `meta-llama/Llama-3.2-1B` (fallback: `TinyLlama/TinyLlama-1.1B-Chat-v1.0` or `Qwen/Qwen2.5-1.5B`) | LoRA |

Notes:
