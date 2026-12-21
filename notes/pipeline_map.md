# Pipeline map: banany338 "Name That LLM 0.754 explained" (V35, public line 0.757)

Source: `public/banany.py` (flattened notebook; all `Lnnnn` refs below are lines in that file).
Inputs: `public/name-that-llm-0-754-explained-readers-glm-kimi/kernel-metadata.json`
(19 datasets, 20 models, 1 kernel output `estopadilla/ntl-glm-prefix-ab`, 2xT4, internet off).
Lineage (header L2-L45): lightningv08 0.756 (v26), code cell for cell, + two banany changes:
Kimi `PROBE_WEIGHT` 0.10 -> 0.07 (L5069) and cross-family `MAX_MARGIN` 0.80 -> 0.70 (L9519).
The header says V32 (probe 0.07, margin 0.80) scored 0.757; V35 (this file) is an untested-at-write-time experiment.

Global switches (cell [2], L49-L54): `MIX_FROM=6`, `USE_STREAMED_GLM=True`, `USE_KIMI=True`,
`USE_ATLAS=True`, `GLM_ALPHA=0.55`, `CLM_W=0.60`.
`FAST_COMMIT` (L101) = True only on the 3-row public preview (hash-matched); on a rerun
(`KAGGLE_IS_COMPETITION_RERUN` set) it is False and every `if not FAST_COMMIT:` cell runs.

---------------------------------------------------------------------------------------------
## 1. Execution order on the scoring run

| # | Cell / module | Model / data | What it computes | Output |
|---|---|---|---|---|
| 0 | [7] L577-L1397 | all mounts | Verifies the exact file list and size of all 41 inputs (`located`, L1381) | `MOUNTS` |
| 1 | [8] L1400-L1531 | Llama-3.1-8B copy to /tmp; `ntl666-prefit` zip (5 parts, `pool_rows==190588`, L1498) | Staging; DeBERTa copied to /kaggle/working | paths |
| 2 | [16] L3272-L3402 -> `infer.py` (cell [13], L2306-L3004) as one subprocess | see 2a-2h | Base ensemble | `submission.parquet`, `/kaggle/temp/final-logits.npz` (ids, labels, logits) |
| 2a | infer.py L2376-L2387 | TF-IDF (word, min_df 2, max_df 0.05) | prompt groups `Gte` = `capped_agglo(sim, cap 18, thr adapt_thr=0.15)` | `Gte` |
| 2b | infer.py L2389-L2442 + `qwen_groups.py` (cell [6]) | Qwen3-Embedding-8B base + lightningv08 native assets | last-token embeddings, cosine, `capped_agglo(cap 18, thr group_sim=0.70)`; replaces TF-IDF groups unless it fails | `Gte` |
| 2c | infer.py L2443-L2452, `ntl660_readout.core_votes` L1689 | prefit sparse models (pool of 190,588 rows) | `svc4` x12.0, `tfidf` x0.25, `distort` x0.10 log-softmax votes | `LP[...]` |
| 2d | `run_l24` L2711-L2762 for 5 specs (L3274-L3340) | Qwen3-14B (q14v5, 6 adapters = 5 folds + full), Qwen3-8B (q8v5, 6), Llama-3.1-8B (ll8v5, 6), Qwen3-14B n14b_clean ([OQ4, N14B] weights 0.72/0.28), Qwen2.5-14B q25_14 | LoRA merged in place, truncated to `keep` layers, mean-pooled hidden states at LAYERS [2..24] -> LayerNorm -> linear "plain" head; group-mean-centered "centered" head; q14v5/q8v5 also fit a Gaussian prompt-effect model (`gauss.py`) on train features and score test groups exactly/approx. | `LP[name]`, `LP[name_twin]`, `LP[name_gauss]` |
| 2e | `run_r27` L2799-L2834 -> `r27_stage.py` (cell [15]) | Qwen3.8-27B NF4 (4 shards) + e162 LoRA + 18-way score head (nischaydnk) | last-token logits; split across both GPUs layers 0-29 / 30-63 (L3149-L3151); bs 12; no time limit; failure is fatal (`raise`, L2842) | `LP["r27"]` = logsoftmax x2.2 |
| 2f | `run_enc` L2765-L2796 | DeBERTa-v3-large + head (nishantdahal) | mean-pool, linear head | `LP["deb"]` x1.0 |
| 2g | infer.py L2851-L2907 | - | `blend` + Sinkhorn `decide_scores` | `submission.parquet` "base blend" |
| 2h | `native_stage` L2916-L3004 -> `native_q8.py` (cell [12]) | Qwen3-Embedding-8B + 5 fold LoRA states (CHEN Han, "0679") | per-fold plain + group-centered logits, calibrated per fold (L1996-L2022); mixed at share 0.40 | final `submission.parquet`, `FINAL_LOGITS = log(probs)`; failure deletes the submission and raises (L2999-L3004) |
| 3 | [17] L3405-L3414, [28] L6452-L6518 | ntl-segrun binary (sha-pinned) + IQ3 GGUF segments | setup for GLM stage; `V1_COST` constants (L3411) are passed but never read by `v1_stage.py` | - |
| 4 | [29] L6521-L6603 -> `v1_stage.py` (cell [26]) -> `paired_reader.py` (cell [25]), `stream_author.py`/`glm_reader.py` (GLM-5.3 INT4, 78 layers streamed), `run_pipeline.py` (GLM-5.3-Flash IQ3_XXS 6 segs), `kimi_plan.py` | GLM-5.3 INT4 (rameshln), GLM-5.3-Flash IQ3 (jinghengwu), train features `pb_train_int4_d9.parquet` + `ntl-prefixb-full-115` | Per-token log-likelihood under both GLMs for a queue of rows (prefix of 29 GLM chat tokens), 115 paired features, LR + 3 LightGBM fit on the 2,699 train rows **at inference**, 18-way log-probs; hybrid update of the selected rows only | `/kaggle/temp/prefix-votes.npz` (`_post`, with `sel_mask`); replaces OUT if `status=="applied"`, otherwise keeps base |
| 5 | [31] L6617-L6777 (`pngy_residual.py` cell [10], `prefix_decisions.py` cell [30]) | handcrafted stylometry LR fit on train (C=0.03, balanced) | sibling residual -> `refined_lp`; sibling odds from GLM delta; Fable return protection; typography masks | OUT rewritten; defines `base_lp`, `refined_lp`, `_post` |
| 6 | [35] L8249-L8265 -> `kimi_apply.py` (cell [34]) -> `kimi_worker.py`/`kimi_reader.py` (cells [33],[32]) | Kimi-K3 INT3 (94 safetensors shards, ~1.2 TB, layer-by-layer stream), layer-69 probe `kprobe_d9_69_c01.npz`, contrast `kint3_fusion_d9i_top3_kp69.json`, GLM reference stats cached in step 4 | pooled layer-69 states for a queue of close calls (<= `KIMI_POSITIONS=104_000` tokens), probe logits + Kimi-vs-GLM likelihood contrast | OUT rewritten; `kimi_plan.PAIR_HINT` |
| 7 | [37] L8462-L8690 -> `clm_member.py` (cell [36]) | Qwen3-4B-Base + class-tag LoRA r16 + LR head (sanpier) | each row currently predicted as one of the 4 GPT classes is read under 4 tags "Model: <class>"; 54 tag-difference feats -> p(4) | OUT rewritten |
| 8 | [44] L9647-L9688 -> `duel_apply.py` (cell [42]), `atlas_rules.py` [38], `atlas_duel.py` [39], `duel_worker.py` [40], `sibling_variant.py` [41], `cross_review.py` [43] | ATLAS: Qwen3-4B-Base + label-routed LoRA r16 + 8 prefix tokens (harshitakumari256), `oof_all.parquet` (OOF train LLs) | text likelihood under 2 candidate labels for close pairs; paired duel, then sibling (matched) variant, then cross-family review; both ATLAS queues share one model load (`SharedRead`, L9596) | OUT rewritten |
| 9 | [45]-[47] L9691-L9726 | - | validation, fingerprint (`FAST_COMMIT` path writes a TF-IDF LinearSVC preview) | final file |

### Runtime budget and guards
* No global wall clock in this notebook. The header says it removed the source's time-based checkpoints
  (L33: "these decisions have no elapsed-time cutoff"). Contrast: wellkilo's 0.755 (fork `name-that-llm-0-755-...`)
  stops all GPU work at `NOTEBOOK_STARTED + 515*60` s, gives the 27B reader `time_limit_h 1.15`, and needs
  >32 min left to start Kimi. The `kaggle-name-the-llm-v6` fork adds back a shared deadline (9 h - 15 min).
* lightningv08's own table (L39-L46) lists two runs that hit the **runtime limit** (V17, V21), and v6's notes say the
  pipeline "runs close to Kaggle's 9-hour limit". No measured stage times are in any of the forks (the notebooks have no saved outputs).
* Fixed work caps instead of a clock:
  - GLM INT4 + Flash queue: `TOKEN_LIMIT = 184_000` text tokens (L5395), `MAX_TEXT_TOKENS = 512`, `--max-cover 0.40` of rows
    (L6550; `candidates = order[: int(a.max_cover*N)]`, L5597), `--min-texts 50`. With ~4,000 test rows of ~200 tokens the
    184k token cap binds before 40 % (roughly 800-900 rows, about 20-25 %).
  - Up to `GLM_POSITIONS_FOR_KIMI = 20_000` of those GLM positions go to Kimi reference rows (L5070, L5617-L5641).
  - Kimi: `KIMI_POSITIONS = 104_000` (L5071, used L8049).
  - ATLAS duel: `MAX_POSITIONS = 500_000` (L9210, counted `2*(len+8)` per pair, L9362-L9364).
  - Cross-family review: `POSITION_LIMIT = 64000` (L9520, L9584-L9585).
  - Unused `V1_COST` (L3411-L3413): GLM 1325.7 s + 0.019489 s/token and Flash 638.4 s + 0.01172 s/token, measured
    for the older GGUF runner. Applied to 184k tokens that is about 1.4 h for GLM and 0.7 h for Flash (rough, and the GLM reader is now INT4).
* Every optional stage writes a checked parquet file and leaves the previous file if it fails. Two failures are fatal: the r27 reader
  (L2842) and the native stage (L2999-L3004).

---------------------------------------------------------------------------------------------
## 2. How the final decision is made

### 2.1 Base blend (infer.py)
Members in `LP` and their effective multipliers (spec L3274-L3340, runners L2711-L2834):

| key | weight | note |
|---|---|---|
| svc4 / tfidf / distort | 12.0 / 0.25 / 0.10 | `core_votes` L1691 |
| q14v5 | w 3.0 | mean of 6 adapters (equal `aw`) |
| q14v5_twin | 1.0*3.0*0.35 | centered head; only rows in groups of size >=2 (L2752-L2760) |
| q14v5_gauss | 0.70 | Gaussian prompt DP, rows in groups 2..18 only |
| q8v5 / _twin / _gauss | 2.0 / 0.70 / 0.44 | two GPU copies (`dp`) |
| ll8v5 / _twin | 1.0 / 0.35 | |
| n14b_clean / _twin | 2.5 / 0.875 | adapters 0.72 OQ4 + 0.28 N14B |
| q25_14 / _twin | 1.0 / 0.35 | |
| r27 | 2.2 | no twin (`twin 0.0`, run_r27 does not use groups) |
| deb | 1.0 | |

`blend` (L2856-L2862): `lpn = sum(LP)/active`, where `active` = number of terms with any nonzero entry (17 here),
then `P = softmax(lpn)`.
`decide_scores` (L2865-L2877): Sinkhorn balancing toward `target = 0.65*mean(P) + 0.35*train_prior`
(`--sinkhorn_target_mix 0.35`), 100 iterations; score = `0.70*log P + 0.30*log Q` (`--sinkhorn 0.30`).
Native stage (L2968-L2985): for each of 5 folds k,
`probs += softmax(decide_scores(softmax(0.60*log P + 0.40*lp_k)))/5`; refuses to run if any fold agrees with the
blend argmax on < 0.35 of rows (L2977). `FINAL_LOGITS = log(probs)`; argmax = base submission.

### 2.2 Prompt-group reconstruction and posteriors (no prompt_id on test)
* Groups: Qwen3-Embedding-8B cosine with average-link agglomeration, capped at 18 members, threshold 0.70
  (`prompt_groups.capped_agglo`, L411-L456; used L2429). The fallback is TF-IDF at 0.15 (L2381).
* Uses of `Gte`: (i) "twin" centered heads (subtract the group mean of features), (ii) the Gaussian heads, and (iii) the native
  centered calibration (`selected_centered_weight` <= 0.5 per fold, L2018). No hard Hungarian assignment remains.
* Gaussian head (`gauss.py`, L208-L407): fit on **train** features with real `prompt_id` (two-way class + prompt
  effects, whitened PCA d=128, Ledoit-Wolf shrinkage, L2719-L2735); temperatures `T1=Tg=3.0` (L2736).
  Per test group of size n (`group_logpost`, L373-L393):
  - n == 1: independent Gaussian;
  - n <= `n_exact`=5: **exact** marginals over injective (distinct-author) assignments, integrating a shared
    Gaussian prompt effect (`prompt_dp.distinct_marginals`, subset DP over 2^18 masks, L141-L177);
  - n > 5: mean-field EM with repulsion (`em_marginals`, 5 iters);
  - `MIX_FROM`=6 <= n <= 18: average of exact and approximate in probability space (`logaddexp - log 2`, L390-L392).
  Header history: `n_exact 7` scored 0.748 versus 0.754.
* The train features come from the **last adapter in each list, the full-data one** (`ai == len(adapters)-1`, L2667). That adapter
  was probably trained on these rows, so the Gaussian centers are likely fit on in-sample features (inferred from the code, not stated).

### 2.3 GLM likelihood stage (v1_stage.py / paired_reader.py)
* Queue order: rows sorted by base P(glm-5.3)+P(glm-5.3-flash) (L5938-L5939). With Kimi on, the first 20 % stay and the rest
  are re-sorted by a flatter (x0.60) GLM mass (`shared_priority`, L5129-L5139).
* Head: StandardScaler, then `0.55*LR(C=0.025) + 0.45*mean(3 LightGBM)` on 115 features (L5750-L5782).
* Update on selected rows only (L5823-L5835, L5955-L5968):
  `delta = (1-GLM_ALPHA)*w18*ll_18 + GLM_ALPHA*w3*ll_m3`, with `w18 = W/tp18`, `W=1.5`; `tp18` is the temperature that makes the
  mean entropy of the base logits equal `entropy_ref=0.5692` (ll_model.json L6439-L6441); `w3 = 1.2/tp3` with `marg_href=0.90`;
  `ll_m3` = GLM vs non-GLM marginal log-odds (L5735-L5747), which is zero on the 16 non-GLM columns.
  Ramp: rows at queue position 30-40 % get an extra `0.10*ramp*(w3*m3 - w18*ll)` (L5962-L5966). In practice the ramp is idle when the token cap binds.
  Sanity check: abort if > 25 % of all predictions change (`--max-changed 0.25`, L5976).
* `GLM_ALPHA` 0.50 scored 0.753 versus 0.55 at 0.754 (header L10).

### 2.4 Post-hoc rules, in order of application
1. **Sibling residual** (cell [31], L6636): `refine` (L1813-L1825) mixes the softmax within each family (claude/gpt/gemini/glm) with
   stylometric LR evidence, gate `clip((0.65 - top2gap)/0.65,0,1)*0.10`.
2. **Sibling odds** (L6669-L6683), only if GLM was applied: `adjusted = refined + 0.55*clip(within-family centered (post-base), +-3)`
   for claude/gpt/gemini. Accepted only if the family stays the same and the refined top-2 gap is < 0.8.
3. **Override:** for every row whose current prediction is not GLM and not protected, the prediction becomes `refined_preds`
   (L6694-L6699). So GLM-stage flips *to non-GLM* classes are overwritten unless they are protected.
   **Fable return** (`fable_return`, L6613): rows where base argmax was GLM and post argmax is not GLM are protected.
4. **Typography hard masks** (L6723-L6772):
   " — " (spaced em dash) allowed only for {claude-opus-4-6, claude-opus-5, glm-5.3, glm-5.3-flash};
   curly quotes forbid claude-* and glm-*; any "—" forbids gemini-*. The masked argmax of `P_final` (V1 posterior on selected rows) is taken.
   The same rule is `kimi_plan.can_write` (L5249) and gates all later challengers.
5. **Kimi probe** (`kimi_plan.decision_scores` L5222-L5246 rebuilds the pre-typography scores: refined scores, sibling-odds
   adjusted where used, and `posterior` on locked rows. Locked = base or post argmax is GLM).
   Queue (`candidates`, L5264-L5289): `near` = Kimi rank <= 3 and |Kimi margin| < 2.0; `extra` = top-2 gap < 1.0, excluding
   gpt-5.x vs gpt-5.x. Both require: not locked, current == top-1, and neither top-2 is GLM.
   Vote (`update`, L5317-L5355): among {top1, top2 (+kimi as 3rd if paired contrast)} maximize
   `score + 0.07*probe + shift` (shift only on the kimi column). Abort if changes > 25 % of read rows or > 8 % of N.
   Header: probe 0.07 and 0.10 both scored 0.754.
6. **Class-tagged GPT reader** (L8558-L8632): rows currently in {gpt-5.5, luna, sol, terra} become
   `argmax_4(L_post_or_final[gpt4] + 0.60*log p_clm)`. It uses the post-GLM logits, not the Kimi output. Abort if > 25 % of read rows change.
   Header: `CLM_W` 0.50 scored 0.753.
7. **ATLAS paired duel** (`duel_apply.propose` L9356-L9385, `atlas_rules` L8692-L8824):
   logits = `decision_scores`, fused with the Kimi probe margin (`fuse_pair`, L9329-L9353, `PAIR_FUSION=True`).
   Eligible: top-1 == current, not locked, neither of the top-2 in glm-*/gpt-* (nor kimi-k3 if Kimi applied), gap < `MAX_GAP=1.75`,
   challenger passes `can_write`. Sorted by gap, cut at 500k positions, needs >= 48 rows.
   Evidence: `ratio = clip((sqrt(n)*(LL_b-LL_a) - center_ab)*slope_ab, +-8)`. Center and slope come from ATLAS OOF train LLs per ordered pair (`fit_pairs`).
   Switch if `0.44*ratio > gap`. Abort if > 25 % of read rows or > 8 % of N change.
   Header: weight 0.48 scored 0.751 (fork table: 0.43 scored 0.753).
8. **Sibling variant** (`sibling_variant.choose` L9173-L9189): for rows with |gap - 0.44*ratio| <= 0.35, same family and
   family in {gemini, claude}: re-decide with a prompt-matched (paired) 3-feature discriminant fit on train
   (`fit_contrast`, cov shrink 0.55/0.45). Applied only if the number of changed rows is <= N//100 (L9453).
9. **Cross-family review** (`cross_review`, L9518-L9644): only rows unchanged since the base (`_unchanged`) whose top-1 is the same
   in base, refined, post and current. Routes: (a) top-2 from two *different* families in {gpt, kimi, qwen3.8},
   scored with `decision_scores` and not locked; (b) claude<->glm pairs, scored with post-GLM odds.
   Gap < `MAX_MARGIN=0.70` (0.80 in all other forks), challenger passes `can_write`, cut at 64k positions.
   `support = w*ratio - gap`, w = 0.30, or 0.20 for a "novel" claude/glm challenger that was second in neither base nor refined (L9629-L9634).
   Keep the top N//100 positive supports (L9561-L9568).
* Not in banany (present in forks): **Flash Morphology Gate** and **prompt-peer review** (see section 5).

---------------------------------------------------------------------------------------------
## 3. Training data per component, and any validation numbers

| Component | Trained on (per code/credits) | Validation stated |
|---|---|---|
| svc4/tfidf/distort | `ntl666-prefit`, pool of 190,588 rows ("dataset_version 13", L1497-L1499), an external open pool + train | none |
| L24 readers q14v5/q8v5/ll8v5 | dhruvtibarewal v5: 5 fold adapters + full; credits mention a "matched-text pool" | none in notebook |
| n14b_clean, q25_14, DeBERTa | nuridudak q14 v4, nishantdahal handwriting blend (`pool_v4.parquet`), vnton37nguyn Qwen2.5 | none |
| r27 (Qwen3.8-27B NF4 e162) | nischaydnk adapter + classifier head | LB only (2.0 -> 0.752, 2.2 -> 0.754, 2.3 -> 0.751, 2.15 -> runtime limit) |
| native (Qwen3-Embedding-8B) | CHEN Han, 5 folds; `oof_reference.npz` and per-fold calibration json present; dir name "0679" = that notebook's LB | numbers not printed |
| Gaussian heads | fit **at inference** on train features with real prompt_id | none |
| GLM PB-115 head | fit **at inference** on 2,699 train rows (`pb_train_int4_d9.parquet`, sha-pinned) | `ll_model.json` `"train_changed_in_sample": 0.156` (fraction of train predictions changed in-sample) |
| Sibling residual | LR on stylometry, fit at inference on train | none |
| Kimi probe | siddhantrajhans layer-69 PCA+LR probe and contrast json | none |
| CLM GPT-4 tags | sanpier Qwen3-4B LoRA + LR head; checks train reference rows for drift | none |
| ATLAS | harshitakumari256 4B bundle; `oof_all.parquet` = OOF train likelihoods used for calibration | the OOF file exists, the notebook prints no score |
| Flash gate (forks) | 6,100 Open Pool same-prompt Gemini 3.7/3.8 pairs | none |
No OOF balanced-accuracy number for the full ensemble appears anywhere. The 0.755 fork's history reports
public-LB noise of about +-0.005 between identical runs, with ranjeet258's code scoring 0.720/0.720/0.720/0.719/0.720.

---------------------------------------------------------------------------------------------
## 4. Headroom

### (a) Runtime slack
* Probably little. Two lightningv08 variants hit the 9 h limit, and nothing here measures time. A clean slot for a new
  GPU model has to come from removing or capping work. Candidates:
  - Kimi stage (a ~1.2 TB INT3 weight stream, <= 104k tokens). Probe 0.07 and 0.10 tie on LB, and it changes <= 8 % of rows by construction.
    Turning it off (`USE_KIMI=False`) also frees the 20k GLM positions reserved for Kimi.
  - q14v5/q8v5/ll8v5 run 6 adapter passes each (5 folds + full) over test, plus one train pass for the Gaussian fit:
    18 partial-LLM passes in total. Fewer folds would cut runtime at a small accuracy risk.
  - The 27B reader has no time cap here (wellkilo capped it at 1.15 h).
* Add a wall clock before adding work (port the deadline from `kaggle-name-the-llm-v6` or wellkilo's `run_until` at 515 min),
  because r27 and native failures are fatal and a timeout gives no score.

### (b) Weights tuned only on public LB (no OOF justification in code)
r27 `w=2.2`; all reader weights (3.0/2.0/1.0/2.5/1.0, twin 0.35, gauss 0.70/0.44, svc4 12.0); Sinkhorn 0.30/0.35;
native share 0.40; `group_sim 0.70`; `MIX_FROM 6`/`n_exact 5`; `GLM_ALPHA 0.55`, `max_cover 0.40`, `TOKEN_LIMIT 184k`;
sibling odds 0.55/0.8 window; `PROBE_WEIGHT 0.07`; `CLM_W 0.60`; ATLAS `WEIGHT 0.44`, `MAX_GAP 1.75`, sibling window 0.35;
cross-review 0.30/0.20, `MAX_MARGIN 0.70`, 1 % cap. Every one-change test in the header lies within 0.006 of 0.754,
which is about LB noise. The exceptions are calibrated from train or OOF: ATLAS pair center/slope, the PB-115 head,
native fold calibration and the Gaussian heads.

### (c) Where to plug in a new (N,18) log-prob matrix (for example our Qwen LoRA)
Label order everywhere is alphabetical: `LABELS` in infer.py L2312-L2331 equals `sorted(train.model.unique())`.
1. **Best place (the matrix becomes part of every downstream stage):** infer.py, before `tot = sum(LP.values())` (L2851) and
   `P = blend(LP)` (L2906). Add a runner type next to `RUNNERS = {"l24": ..., "enc": ..., "r27": ...}` (L2837), for example
   `"npz": lambda spec: LP.__setitem__(spec["name"], spec["w"] * logsoftmax(np.load(spec["path"])["logp"]))`,
   and append `{"name": "ours", "type": "npz", "path": ..., "w": W}` to `MODELS` (cell [16], after L3340).
   Compute the matrix in an earlier separate subprocess cell so GPU memory is released.
   Caveat: the blend divides by `active` (17 -> 18), which shrinks every logit by 17/18. All later gap thresholds
   (1.75, 0.8, 0.70, 0.35) live on this scale, so either rescale or keep W small and re-check change counts.
   If our model gives features with group-centering, it can also feed `_twin`/`_gauss` like `run_l24` (L2711-L2762).
2. **Alternative, after the native mix:** L2983, `rowsoftmax((1-share-s)*logP + share*lp[i] + s*ours)`.
   This is an analogue of the 0.40 native share and keeps the blend scale unchanged.
3. **Late specialist (narrow):** model it on the CLM cell (L8632), `argmax over family(L_post + W*log p_ours)` on routed rows,
   with the same 25 % change cap. This is lowest risk but only touches confusions within one family.
Do not edit `final-logits.npz` after cell [16]. Cell [16] asserts that its argmax equals the base submission (L3391-L3397),
and `base_lp` must stay consistent with `_post`.

---------------------------------------------------------------------------------------------
## 5. Fork diff (all 6 have identical input lists: 19 datasets, 20 models, 1 kernel)

| Fork | Base | Differences from banany.py |
|---|---|---|
| `name-that-llm-0-754-explained-readers-glm-kimi` | this file | byte-identical to `banany.py` |
| `name-that-llm-v1` (matterhorn3838) | lightningv08 0.756 | `PROBE_WEIGHT 0.10`, `MAX_MARGIN 0.80`, plus an appended **Flash Morphology Gate** cell. Code identical to the next row. |
| `0-756-line-qwen3-8-27b-flash-morphology-gate` (maratsaratov) | 0.756 + evereschen gate | same as v1. The gate covers rows predicted gemini-3.7/3.8-flash that still equal the base argmax and have Flash mass > 0.40. It pairs each with a reciprocal TF-IDF neighbour (sim >= max(0.14, 1.4x the 2nd best)). Both rows must carry the same Flash label. `score = m_i - 0.85*m_j + 0.22*conf*lex` (conf 1 or 0.40), applied if |m_i| <= 0.95, and at most one member of the pair moves. Weights are base64-embedded LR models. |
| `kaggle-name-the-llm-v6` (maverickss26) | the flash-gate line (called 0.757) | adds a run-safety layer: `USE_DEADLINE`, `RUN_BUDGET_H=9.0`, `STAGE_RESERVE_MIN=15` timeouts patched into GLM/Kimi/CLM/ATLAS; `StageLedger` stage times; a **practice mode** that builds a 4,000-row test from train.csv (sentence-dropped duplicates) and prints balanced accuracy per stage. The practice test is in-sample for train-fit components. It also adds knobs `SINKHORN_STRENGTH`, `REVIEW_CAP_SHARE`, `KIMI_POSITIONS_SCALE`. Default `RUN="original"` keeps decisions unchanged. |
| `lb-0-757-ntl-probe-calibration-family-atlas` (kozykappa) | 0.756 | `PROBE_WEIGHT 0.10`, cross `WEIGHT 0.32`, `MAX_MARGIN 0.80`, **no** novel-challenger 0.20 rule. infer.py also saves `prompt_groups`/`lexical_groups` in final-logits. Adds a **prompt-peer review**: in Qwen groups of 3-18, a stable gemini/claude row with gap < 0.40 whose top-1 label appears twice in the group (the other copy confident, gap >= 1.25, same TF-IDF group) and whose same-family runner-up is absent moves to the runner-up. At most 8 changes and N//100, one per group. |
| `name-that-llm-0-755-what-moved-the-board` (alexchilton) | wellkilo 0.755 (older line) | different code generation: global wall clock (`stop_at = start + 515 min`, `ntl_guard.run_until`), r27 `bs 4, max_len 512, time_limit_h 1.15`, Kimi needs > 32 min left, `PROBE_WEIGHT 0.10`, no novel-challenger rule. Main value is the **190-submission history**: nearly all LB gains came from running newer public notebooks verbatim, knob changes stayed within about 0.005 noise, and "the gap to rank 20 is ~0.04 ... needs a new signal, not tuning". |
