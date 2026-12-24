<h1 align="center">Name That LLM</h1>
<p align="center"><strong>Fine-grained authorship attribution for large language models</strong></p>
<p align="center">Joel Vázquez López · Applied NLP / Machine Learning · November–December 2026</p>
<p align="center"><a href="https://www.kaggle.com/competitions/name-that-llm">Kaggle competition</a> · <a href="EXPERIMENT_MAP.md">Experiment archive</a> · <a href="notes/pipeline_map.md">Technical notes</a></p>

> **Private research archive — competition embargo.** Keep this repository private until the competition ends on 14 January 2027, subject to the competition's code-sharing rules. Competition data and third-party pipeline copies are not distributed here.

## Overview

Can we identify which of 18 frontier language models wrote a passage of just 40–250 words? This project investigates model-specific writing fingerprints through statistical NLP, representation learning, post-training and probability ensembles.

| Best own public LB | Improvement from V1 | V3.8 development OOF | Archived notebooks |
| :---: | :---: | :---: | :---: |
| **56.5%** | **+21.3 pp** | **59.83%** | **43** |

All scores use balanced accuracy unless noted. Public leaderboard and development scores are from different evaluation sets.

## Leaderboard progression

![Own leaderboard progression, from 35.2% to 56.5%](assets/progression.svg)

| Version | Main contribution | Public LB |
|---|---|---:|
| V1 | Sparse word/character fingerprints | 0.352 |
| V2 | Expanded B2m external corpus | 0.405 |
| LLM addition | Qwen2.5 signal | 0.413 |
| Baseline | Intermediate model | 0.429 |
| V3.6 | Generalist + family refiners | 0.447 |
| V3.7-Q | Multi-view Qwen features and learned heads | 0.521 |
| **V3.8** | **Hybrid with three post-trained Qwen adapters** | **0.565** |

## Final independently developed system — V3.8

```mermaid
flowchart TD
    T["Unknown passage"] --> V["V3.7-Q<br/>Lexical, stylistic, neural and causal features"]
    T --> Q["Qwen3-4B LoRA<br/>Three prompt-grouped fold adapters"]
    Q --> M["Mean of three probability vectors"]
    V -->|"70%"| E["Probability ensemble"]
    M -->|"30%"| E
    E --> P["18-class authorship prediction"]
```

The V3.8 programme used 204,253 hash-verified external passages, 2,159 official development examples across three prompt-grouped folds, and a separately reserved 540-row holdout. The V3.7 final-fit model used all official training examples, so the reserved split is **not** an independent holdout for the deployed hybrid.

| Component | Development balanced accuracy | Scope |
|---|---:|---|
| Qwen3-4B LoRA (C1T) | 0.5534 | Pooled OOF |
| V3.7-Q | 0.5663 | Historical cross-fitted predictions |
| Fixed 50/50 hybrid | 0.5904 | Pooled OOF |
| Selected 70/30 hybrid | **0.5983** | Exploratory pooled OOF |

The selected blend was tuned on development data; its score is not independent final validation. Deployment averages the three adapters, while OOF evaluation uses one adapter per fold.

## Research findings

| Direction | Observed outcome |
|---|---|
| External data and sparse fingerprints | Improved early leaderboard results |
| Hybrid statistical + post-trained models | Strongest own system; complementary errors |
| Matched-prompt hard negatives | 0.568 vs 0.560 on Fold 0 |
| Gemini specialist | 0.656 vs 0.625 conditional family BA; small ensemble gain |
| ModernBERT full fine-tuning | 0.503 on Fold 0; limited hybrid gain |
| Author-conditioned byte language model | 0.275 on Fold 0; excluded from final core |
| Larger Qwen3-8B reader | 0.559 on official-train holdout; no measured gain in community-pipeline blends |

## Community reference experiments

A separate December research phase studied the public community pipeline (lightningv08, banany338, wellkilo, kozykappa, nischaydnk and other contributors). **The community pipeline is not our original model.**

| Experiment | Measured result |
|---|---|
| Unchanged public reference submission | 0.756 public LB |
| Reference rehearsal | 0.740 BA on 649 held-out pool rows; 7.1 h on 4,000 rows |
| External-only char TF-IDF transfer | 0.441 BA on official train |
| Qwen3-8B initial reader (322 steps) | 0.336 official-train holdout BA |
| Qwen3-8B improved reader, trained using expanded 457k-passage pool | 0.559 official-train holdout BA |
| Improved reader + public pipeline | Best change −0.001 BA (95% CI −0.008 to +0.005), no measured gain |

The three-way integration with V3.8 was not run because of GPU quota and weak evidence from the two-model tests. No improvement over the public reference is claimed.

## Repository guide

| Path | Contents |
|---|---|
| [EXPERIMENT_MAP.md](EXPERIMENT_MAP.md) | Complete experiment chronology, notebook names, results and dependencies |
| [history/](history/) | Archived Kaggle notebooks and available execution logs |
| [scripts/](scripts/) | Local transfer, blending and specialist analyses |
| [work/train14/train.py](work/train14/train.py) | TPU LoRA reader training and adapter export |
| [work/ours/ours_reader.py](work/ours/ours_reader.py) | Offline NF4 reader inference |
| [notes/pipeline_map.md](notes/pipeline_map.md) | Public reference architecture and runtime analysis |
| [notes/RUNBOOK.md](notes/RUNBOOK.md) | Historical operational notes (22 December snapshot) |
| [runs/](runs/) | Archived run artifacts and diagnostics |
| [mine/](mine/) | Earlier independent notebook copies |

## Methods and engineering

**NLP:** word and character TF-IDF, stylometry, causal token statistics, neural classifiers, conditional language modelling and family-specific refinement.

**Training:** Qwen LoRA/QLoRA, ModernBERT full fine-tuning, PyTorch/XLA SPMD on TPU v5e-8, GPU mixed precision and offline inference.

**Evaluation:** prompt-grouped folds, corpus fingerprints, provenance audits, matched-prompt panels, out-of-fold probability blending, paired prompt bootstrap and GPU–TPU parity checks.

See the [full experiment map](EXPERIMENT_MAP.md) for negative results, failed infrastructure attempts and evaluation limitations. Large weights and external datasets are intentionally kept outside this code archive.

---

**Research status:** closed on 24 December 2026. Best independently developed submission: **V3.8, 0.565 public LB**. Community reference: **0.756 public LB**, credited separately. Final Kaggle submission selection remains pending.
