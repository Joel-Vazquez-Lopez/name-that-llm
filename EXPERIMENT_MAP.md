# Name That LLM — full experiment map

Every Kaggle notebook on the account `joelvazquezlop` for this competition (43 pulled on 24 Dec 2026), plus the
local analyses run alongside them. Code of each notebook: `history/notebooks/<slug>/`; its last committed run log,
where Kaggle kept one: `history/logs/<slug>.log`. Scores are quoted only where a log, a saved output or the
submission history shows them. **BA** = balanced accuracy (the competition metric). "Dev" = Joel's development
split of the official train set (2,159 rows, 3 prompt-grouped folds; 540 rows kept as a protected holdout).

Three notebooks are verbatim copies of public community pipelines (`ntl-v4-base`, `ntl-rehearsal-run`, `ntl-v766`).
They are listed and credited here, but their code is not copied into this repo (same rule as `public/`).

## Public leaderboard history (all submissions)

| Date | Notebook (version) | Public LB | Whose |
|---|---|---|---|
| 19 Nov | V1 Sparse Fingerprint Ensemble (v3) | 0.352 | Joel |
| 20 Nov | V2 Full B2m Fingerprint Ensemble (v2) | 0.405 | Joel |
| 20 Nov | llm_addition (v3) | 0.413 | Joel |
| 21 Nov | V3.4 Full-corpus Qwen (v6) | no score shown | Joel |
| 23 Nov | "baseline" (v2) | 0.429 | Joel (notebook since renamed/removed) |
| 23–24 Nov | V3.6 Full-Corpus Generalist + Family Refiners (v2, v3) | no score shown | Joel |
| 24 Nov | V3.6 Full-Corpus Generalist + Family Refiners (v4) | 0.447 | Joel |
| 25 Nov | V3.7 INFERENCE (v1) | 0.521 | Joel |
| 3 Dec | **V3.8 CORE INFERENCE (v1)** | **0.565** | **Joel (best own)** |
| 21 Dec | NTL V4 base: exact copy of the public 0.757 pipeline (reference only) | 0.756 | public authors |

## Map of the work

```mermaid
flowchart TD
  subgraph P1["Phase 1 · 19–20 Nov · style fingerprints (CPU)"]
    V1[V1 sparse fingerprints<br/>LB 0.352] --> V2[V2 full B2m pool<br/>LB 0.405]
    V2 --> LA[llm_addition<br/>+ Qwen2.5-7B · LB 0.413]
  end
  subgraph P2["Phase 2 · 21–23 Nov · validation + first post-training"]
    V31[V3.1 validated hybrid<br/>dev split + protected holdout] --> V33[V3.3 first QLoRA<br/>Qwen2.5-7B five-choice]
    V33 --> V34[V3.4 full-corpus Qwen<br/>restartable]
  end
  subgraph P3["Phase 3 · 23–24 Nov"]
    V36[V3.6 generalist + 4 family refiners<br/>LB 0.447]
  end
  subgraph P4["Phase 4 · 24–25 Nov · Qwen3-4B multi-view"]
    R37[V3.7 GPU research<br/>→ policy] --> F37[V3.7-Q final training<br/>→ bundle] --> I37[V3.7 inference<br/>LB 0.521]
  end
  subgraph P5["Phase 5 · 25 Nov–3 Dec · V3.8 programme"]
    A[V3.8-A incumbent error audit]
    B[V3.8-B external dataset audit]
    S00[V3.8-00 shared data infrastructure<br/>204,253 rows, hash-verified, 3 folds]
    C1[C1 QLoRA preflight] --> C1T[C1T Qwen3-4B LoRA · TPU v5e-8 SPMD<br/>folds 0.560 / 0.572 / 0.528]
    S00 --> C1 & B2[B2 targeted corpus audit] & B3[B3 matched-prompt audit]
    C1T --> C3[C3 hard negatives<br/>fold0 0.568]
    B3 --> C3
    C1T --> B4[B4 ensemble eval] --> B5[B5 V3.7-Q hybrid recovery<br/>50/50 dev 0.590]
    C3 --> C4[C4 Gemini specialist<br/>Gemini 0.656 vs 0.625]
    B5 --> C5[C5 ModernBERT<br/>0.503] & C6[C6 byte LM<br/>0.275]
    C4 & C5 & C6 & B5 --> B6[B6 final ensemble selection<br/>70/30 core, dev 0.598]
    B6 --> CORE[V3.8 CORE INFERENCE<br/>LB 0.565]
  end
  subgraph P6["Phase 6 · 21–24 Dec · public pipeline + own reader (with Claude)"]
    V4[V4 base: public copy<br/>LB 0.756] --> REH[rehearsal: 4,000-row fake test<br/>7.1–7.7 h, held-out pool proxy]
    Q14[Qwen3-14B TPU reader<br/>failed: torch_xla] --> Q8[Qwen3-8B QLoRA GPU<br/>322 steps · 0.336]
    Q8 --> SM[speed fix fp16<br/>117 → 18 s/step] --> Q8v2[Qwen3-8B v2, hard classes ×1.5<br/>running]
    REH --> BL[local blend tests]
    Q8v2 --> BL
    JR[Joel V3.8 on rehearsal<br/>ready, blocked by GPU quota] --> BL
  end
  P1 --> P2 --> P3 --> P4 --> P5 --> P6
  I37 --> S00
  CORE --> JR
```

## Notebook by notebook

### Phase 1 — style fingerprints (19–20 Nov, CPU)

| Notebook | What it does | Result |
|---|---|---|
| `name-that-llm-v1-sparse-fingerprint-ensemble` | Word + character TF-IDF logistic regression plus stylometry (length, punctuation, formatting, lexical diversity, recurring phrases), plus a character linear SVM; ensemble. | LB 0.352 |
| `notebooke7cc05637a` | Downloads ModernBERT-base for offline use (helper for V1). | — |
| `name-that-llm-v2-full-b2m-fingerprint-ensemble` | V1 recipe retrained with the full external B2m pool (`mrralphie/ntl-pool-b2m`, ~55k rows). | LB 0.405 |
| `name-that-llm-v2-external-data-ai-assisted` | Development notebook: official-only vs with-external, locked holdout comparisons. | (no log) |
| `llm-addition` | Adds a Qwen2.5-7B (Keras) signal to the TF-IDF models. | LB 0.413 |
| `notebooke6563b05cf` | Empty Kaggle starter. | — |

### Phase 2 — validation discipline and the first post-training (21–23 Nov)

| Notebook | What it does | Result |
|---|---|---|
| `notebook7c83721c3e` | V3.1 setup: reproducible official split, 2,159 development / 540 protected holdout. | split fixed |
| `name-that-llm-v3-1-validated-hybrid-attribute` | Prompt-grouped cross-validation (StratifiedGroupKFold), B2m pool with 1,800 quarantined rows; hybrid attribute model; Stage-1 selector. | dev BA 0.427–0.481 across variants (V2 dev reference 0.4005) |
| `name-that-llm-v3-3-first-qlora` | **First real post-training:** QLoRA on Qwen2.5-7B-Instruct as a five-choice selector over Stage-1's top candidates, restricted-token cross-entropy (five answer tokens only). | forced-choice 0.222 before training (saved output); trained score not saved |
| `name-that-llm-v3-4-full-corpus-qwen` | Same selector, trained on every eligible external pool (Open Pool, extra API passages, B2m, 130k clean), restartable from a step-200 checkpoint dataset; never trains on official OOF rows. | submitted, no score shown |

### Phase 3 — full-corpus generalist + family refiners (23–24 Nov, CPU)

| Notebook | What it does | Result |
|---|---|---|
| `full-corpus-generalist-family-refiners` (V3.6) | One 18-class TF-IDF/SGD generalist on all external data, plus four family-only specialists (Claude, Gemini, GPT, GLM) that may only redistribute probability *within* their family; two blend weights tuned on development rows. | **LB 0.447** (v4) |
| `notebook4e2bc08db2`, `notebooke1c4346503`, `notebookf8b1f7e7a3` | Working copies of V3.6. | — |

### Phase 4 — Qwen3-4B multi-view model (24–25 Nov, GPU)

| Notebook | What it does | Result |
|---|---|---|
| `name-that-llm-v37-gpu-research` | V3.7-Q: Qwen3-4B-Base causal features + TF-IDF/style views, CatBoost and logistic heads, adaptive dual specialists; research mode writes the policy (`v37q_policy.json`). | policy |
| `name-that-llm-v37q-final-training` | Final fit on all official + external rows → `v37q_bundle.joblib`. | bundle |
| `name-that-llm-v3-7-inference` | Offline inference with the bundle. | **LB 0.521** |

### Phase 5 — the V3.8 programme (25 Nov–3 Dec)

A planned set of audits (A, B, B2–B6) and components (C1–C6) on one verified corpus and fixed folds; every
component is scored on the same development fold, and the protected holdout is never read.

| Notebook | What it does | Result (dev BA) |
|---|---|---|
| `name-that-llm-v3-8-a-incumbent` | Read-only error audit of V3.7-Q (public 0.521). | audit |
| `external-dataset-audit` | Screens candidate public datasets: provenance, label mapping, conflicts, exact duplicates. | audit |
| `shared-data-infrastructure` (V3.8-00) | Rebuilds the external corpus with V3.7-Q normalisation: 204,253 rows, SHA-256 digests, fixed 3 folds. | verified corpus |
| `name-that-llm-v3-8-c1-qlora` | QLoRA preflight for a discriminative Qwen3-4B classifier (GPU). | preflight |
| `v3-8-c1t`, `v3-8-c1t-fold1`, `v3-8-c1t-fold2` | **C1T: Qwen3-4B LoRA (r 16, α 32, max length 192, 1 epoch, lr 1e-4) on TPU v5e-8 with torch_xla SPMD**, single process over 8 devices, numerical smoke test gating training. | **0.560 / 0.572 / 0.528** (pooled OOF 0.553) |
| `v3-8-b2-targeted-corpus-improvement` | Error patterns of C1T fold 0; screens unused passages (does not approve a new corpus). | audit |
| `v3-8-b3-matched-prompt-learning` | Builds same-prompt panels for hard-negative training; ensemble readiness. | panels |
| `v3-8-c3-matched-prompt-hard-negatives` | Warm-starts C1T; adds restricted cross-entropy against same-prompt rival models in GLM/Fable, Gemini and GPT clusters. | 0.568 (C1T fold 0: 0.560) |
| `v3-8-b4-ensemble-evaluation` | Compares C1T and C3 on the same fold. | (no log) |
| `v3-8-b5-v3-7-q-hybrid-recovery` | Recovers V3.7-Q OOF and blends with C1T. | V3.7 cross-fit 0.566; **50/50 hybrid 0.590** |
| `v3-8-c4-gemini-specialist` | 4-class Qwen3-4B LoRA for the Gemini family, mass-preserving integration. | Gemini-only 0.656 vs general 0.625; 18-way 0.580 |
| `v3-8-c5-modernbert-authorship` | Full fine-tune of ModernBERT-base, 18 classes. | 0.503 (B5 same fold 0.603) |
| `v3-8-c6-generative-authorship` | From-scratch author-conditioned byte language model; scores the 18 likelihoods. | 0.275 |
| `v3-8-b6-final-ensemble-selection` | Picks the deployable core: 70% V3.7 + 30% mean of the 3 C1T adapters; optional C3–C6 not auto-selected. | dev pooled 0.598 |
| `v3-8-core-inference` | Offline inference of that core, with GPU-vs-TPU parity checks per adapter. | **LB 0.565** |
| `auditgate-train-fact` | Not this competition: trains a grounding-fact model for the separate AuditGate project. | — |

### Phase 6 — public pipeline + own reader (21–24 Dec, with Claude)

| Notebook | What it does | Result |
|---|---|---|
| `ntl-v4-base` | Exact copy of the public 0.757 pipeline (banany338 / lightningv08 and others), submitted once as a labelled reference. | LB 0.756 (not ours) |
| `ntl-hw-probe` | Prints the hardware and library versions of a Kaggle GPU session. | env check |
| `ntl-rehearsal-run` | The public pipeline on a 4,000-row labelled fake test (private dataset `ntl-rehearsal`), timing every stage. | 7.1 h (v1) / 7.7 h (v2) of 9 h; held-out pool rows 0.740 (v1), 0.715 on the 649 unseen rows (v2 logits) |
| `ntl-train-q14-pool` | Our Qwen3-14B LoRA reader on TPU v5e-8 (torch_xla SPMD), pool only, official train as holdout. | queued ~1 day, then failed (`torch` has no attribute `xla`) |
| `ntl-train-q8-gpu` | Fallback: Qwen3-8B QLoRA sequence classifier, DDP on 2×T4. Ran in emulated bf16. | 117 s/step, 322 steps, holdout 0.336 |
| `ntl-train-q8-gpu-smoke` | Speed test after switching T4 to fp16. | 18.2 s/step; 207 steps, holdout 0.302 |
| `ntl-train-q8-gpu-v2` | Full run: 1.5× training rows for GPT-5.6 luna/sol/terra, GLM-5.3 / flash and Kimi (the pipeline's weakest classes). | running |
| `ntl-v766` | Verbatim copy of lightningv08's public 0.766 notebook. | not submitted |
| `ntl-joel-v38-rehearsal` (local `work/joel-reh/`) | Joel's V3.8 core, unchanged, scored on the rehearsal set, plus a leakage flag against his corpus. | ready; Kaggle refused (weekly GPU quota) |

**Local analyses (Mac, free; scripts in `scripts/`):**

| Analysis | Result |
|---|---|
| `tfidf_check.py`: char TF-IDF trained on the pool only, scored on official train | 0.441 |
| `extra_data_test_v2.py`: two extra public datasets added to the pool | +0.007 to +0.021 over 3 seeds |
| `blend_eval.py`: 8B reader (0.336 version) blended into the pipeline, 649 unseen rows | −0.002 at best; worse at every weight |
| Error analysis of the pipeline on the same rows | 70% of errors within a family; weakest: Kimi 0.19, GLM-5.3-flash 0.29, GLM-5.3 0.44, GPT-5.6 0.60–0.67 |
| `blend_eval.py`: 8B v2 reader (0.559) blended into the pipeline | best −0.001 (95% CI −0.008 to +0.005): no gain |
| Within-family use of the 8B v2 reader (strength cross-fitted on halves, 50 splits) | GPT −0.001, GLM −0.003, all families −0.004: no gain; within-family it is weaker than the pipeline except GLM (0.51 vs 0.49) |
| `sibling_spec.py`: TF-IDF family specialists | weaker than the pipeline in every family (GPT-5.6 0.48 vs 0.72, Claude 0.64 vs 0.85, Gemini 0.56 vs 0.82, GLM 0.47 vs 0.49) |

## What the record shows

- **Own work rose from 0.352 to 0.565 in two weeks**, through validation discipline (protected holdout, grouped
  folds, verified corpus), post-training (QLoRA / LoRA on Qwen2.5-7B and Qwen3-4B, TPU SPMD), specialists and
  audited ensembling.
- Helped: external data, LLM readers, the V3.7 + C1T hybrid (+0.024 dev), the Gemini specialist (+0.031 within
  Gemini), hard negatives (+0.008).
- Did not help: ModernBERT (0.503), byte LM (0.275), cheap TF-IDF specialists, an undertrained 8B reader.
- The public 0.75+ line came from much larger community readers (14–27B) and shared assets. The remaining
  measured opportunity is the sibling confusions, which is what the running reader targets.

## Closed (24 Dec 2026)

Work on the competition stopped here. Final state:

- **Best own submission: V3.8 CORE INFERENCE, public LB 0.565.**
- The 8B reader trained this week (0.559 holdout alone) gave no gain on unseen rows in any blend, so it was not
  submitted. The three-way blend test with V3.8 (`work/joel-reh/`) was dropped; it needed GPU quota after the
  reset and the two-model tests had already shown no gain from a weaker reader.
- Left to Joel on the Kaggle site before 14 Jan 2027: choose the two final submissions.

Archived before deleting the local copy (24 Dec 2026): `runs/traingpu*/` (logs, holdout and rehearsal logits,
adapter configs; the 333 MB adapter weights stay in the Kaggle kernel outputs), `mine/` (local copies of Joel's
notebooks) and `lb/` (public leaderboard snapshot). Not archived: competition data (not redistributable), others'
public datasets (`ext/`) and public pipeline copies (`public/`, `runs/v766` etc.), all re-downloadable from Kaggle.
