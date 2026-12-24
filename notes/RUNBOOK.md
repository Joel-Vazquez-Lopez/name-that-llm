# Name That LLM — runbook (state 2026-12-22)

Kaggle user: joelvazquezlop. Final submission deadline 2027-01-14 23:59 UTC. 5 subs/day, 2 final picks.
Quota per week: 30h GPU, 20h TPU (only 1 TPU session at a time).

## Where things are
- data/ — competition train/test (train = 2699 rows, 150 prompts x 18 models)
- ext/pool_clean.parquet — 457k cleaned external passages (Open Pool v23, train-near prompts removed)
- public/ — best public notebooks (0.757 line); notes/pipeline_map.md explains how that pipeline decides
- work/v4-base/ — exact copy of the banany338 0.757 notebook = Kaggle kernel ntl-v4-base
  (submitted once as a labelled public baseline, submission ref 60238355)
- work/train14/ — OUR reader training (TPU v5e-8, torch_xla SPMD): Qwen3-14B-base LoRA r64 on the pool only.
  Kaggle kernel ntl-train-q14-pool. Holdout = official train.csv (never trained on) -> honest score, log lines "EVAL ...".
  Outputs: adapter_best/, holdout_logits_*.npy. First run is untested code: expect to fix torch_xla issues.
- work/ours/ours_reader.py — inference for our reader inside the submission notebook (NF4 on 2xT4,
  bitsandbytes wheel from the pipeline's qwen38-offline-linux inputs)
- work/rehearsal/ — full public pipeline on a fake 4000-row test (private dataset joelvazquezlop/ntl-rehearsal),
  prints [CELL-TIMER] lines = per-stage runtimes. notes/rehearsal_labels.csv holds its labels.
- mine/ — Joel's earlier V3.8 work (best LB 0.565)

## Results so far
- TF-IDF char 2-5 trained on the pool only: 0.441 balanced accuracy on official train (train-only CV ~0.35). The pool transfers.
- Public pipeline: LB 0.757 (~450 teams tied). On 2026-12-21: bronze ~0.754, silver ~0.756, gold ~0.796, #1 0.844.

## Rehearsal findings (2026-12-22)
- Full public pipeline on 4000 rows took 426 min (7.1 h): base ensemble cell 266 min, GLM stage 89 min, rest ~67 min -> ~1.9 h slack under 9 h. Our 14B reader (~30-40 min) fits without dropping Kimi.
- Pipeline accuracy: official-train rows 0.98 (in-sample, components trained on them), pool rows 0.755 (matches LB 0.756/0.757) -> held-out pool rows are a usable proxy for the LB.
- notes/rehearsal_unseen.csv marks rehearsal rows NOT in v1's training sample (649 pool rows). Pipeline there: 0.740 balanced acc. This is the bar for blend tests.
- Public baseline submission scored 0.756 public LB.
- Rehearsal v2 finished 22 Dec: 461.7 min total (7.7 h; longest cells 312, 75, 63 min). Under the notebook's own
  515-min GPU guard by ~53 min and under 9 h by ~78 min: room for our reader only if it stays well under ~40 min.
  Kimi's fast unpacking raised an AssertionError and fell back to plain PyTorch unpacking (handled; Kimi applied).
  Its npz files (final-logits.npz: ids, labels, (4000,18) logits) are in runs/ntl-rehearsal-v2/keep/ for blend_eval --pipe.

## Next steps
1. Training log: `kaggle kernels output joelvazquezlop/ntl-train-q14-pool -p runs/train14`, grep EVAL.
   If good (expect ~0.6+), upload adapter_best/ as a private dataset.
2. Rehearsal log: read [CELL-TIMER] lines, find slack vs 9h. Cheapest stage to drop: Kimi (USE_KIMI in cell 2).
3. Integrate: in infer.py add LP["ours"] = W * log_softmax(ours_logits) before `tot = sum(LP.values())`
   (pipeline_map.md §8; the divide-by-active-count changes the scale of later gap thresholds).
   Run ours_reader.py as a subprocess like r27_stage.py. Try W in {1.5, 2.5} = 2 LB submissions.
4. If TPU time allows: same recipe on Qwen3.8-27B (model dangkhoa2016/qwen-qwen3-8-27b), the biggest expected gain.
5. Final picks: best LB submission with our reader + the public baseline as the safe pick. Ignore public-LB moves under ±0.005.

## CV framing (honest)
"Built on the public community pipeline; trained my own Qwen3 LoRA reader on 457k external passages with a clean
held-out evaluation, and integrated it into a 9-hour offline ensemble." Quote only measured numbers; credit the public authors.
