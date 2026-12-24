# Name That LLM — Joel Vázquez López

Work for the Kaggle competition [Name That LLM](https://www.kaggle.com/competitions/name-that-llm): given a 40–250 word passage, identify which of 18 frontier LLMs wrote it (metric: balanced accuracy).

**Private until the competition ends (2027-01-14)** — the rules only allow public code sharing on Kaggle during the competition. Competition data is not included.

## Approach
1. **Base:** the public community pipeline (public LB 0.757) by lightningv08, banany338, wellkilo, kozykappa, nischaydnk and others — credited, not ours. Used unchanged as the reference.
2. **Our contribution:** an own Qwen3 LoRA classifier ("reader") trained on 457k cleaned external passages (Open Pool v23, prompts near the official train set removed), evaluated on the official 2,699-row train set as a clean holdout, then added to the pipeline's ensemble.

## Layout
- `EXPERIMENT_MAP.md` — **full map of every Kaggle notebook and local analysis**, with scores and a dependency diagram.
- `history/` — mirror of all Kaggle notebooks (code + run logs).
- `scripts/tfidf_check.py` — pool-to-train transfer check (char TF-IDF): 0.441 balanced accuracy on the untouched official train set.
- `work/train14/train.py` — TPU v5e-8 LoRA training (torch_xla SPMD/FSDPv2), holdout evaluation, adapter export.
- `work/ours/ours_reader.py` — offline inference for our reader on 2×T4 (NF4) inside the submission notebook.
- `notes/pipeline_map.md` — technical map of the public pipeline (stages, blend, thresholds, runtime).
- `notes/RUNBOOK.md` — current state, results and next steps.
- `nb2py.py` — flatten notebooks to text for review.

## Results (measured)
| What | Score |
|---|---|
| Earlier own work (V3.8, Qwen3-4B LoRA ensemble) | 0.565 public LB |
| TF-IDF trained on external pool only → official train | 0.441 balanced acc |
| Public pipeline baseline (not ours) | 0.756 public LB; 0.740 on held-out pool rows (own rehearsal) |
| Public pipeline runtime on 4,000 rows (own rehearsal) | 7.1 h of 9 h |
| Own Qwen3-8B reader (QLoRA, 322 steps) on official-train holdout | 0.336 |
| Same reader blended into the public pipeline (649 unseen rehearsal rows) | −0.002 (no gain) |
| Own Qwen3-8B reader, full run with hard-class weighting | running |
