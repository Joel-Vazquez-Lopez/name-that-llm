# GPU fallback: QLoRA (4-bit base) sequence classifier, DDP over all visible GPUs via torchrun.
# Same data recipe and holdout as the TPU script (pool only; official train.csv + rehearsal rows held out).
import os, sys, subprocess, time, json, math, re, glob
if os.environ.get("LOCAL_RANK") is None:
    subprocess.run("pip install -q bitsandbytes", shell=True)
    import torch
    n = torch.cuda.device_count()
    sys.exit(subprocess.run(["torchrun", f"--nproc_per_node={n}", os.path.abspath(__file__)]).returncode)

import numpy as np, pandas as pd, torch, torch.distributed as dist
from transformers import AutoTokenizer, AutoModelForSequenceClassification, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import balanced_accuracy_score
dist.init_process_group("nccl"); rank = dist.get_rank(); world = dist.get_world_size()
torch.cuda.set_device(int(os.environ["LOCAL_RANK"])); dev = torch.device("cuda")
T0 = time.time()
def log(*a):
    if rank == 0: print(f"[{(time.time()-T0)/60:6.1f}m]", *a, flush=True)
CFG = dict(n_train=int(os.environ.get("NTL_N", "48000")), max_len=320, lr=1.5e-4, gbs=32, lora_r=32, lora_alpha=64,
           warmup=100, eval_every=800, hours=float(os.environ.get("NTL_HOURS", "10.5")), seed=0)
bf16 = torch.cuda.get_device_capability()[0] >= 8  # T4 (7.5) only emulates bf16: ~10x slower (22 Dec run: 117 s/step)
DT = torch.bfloat16 if bf16 else torch.float16
LABELS = sorted(["gpt-5.5","gpt-5.6-luna","gpt-5.6-sol","gpt-5.6-terra","gpt-6-astra","gemini-3.1-pro-preview","gemini-3.6-flash",
  "gemini-3.7-flash","gemini-3.8-flash","claude-fable-5","claude-opus-4-6","claude-opus-4-8","claude-opus-5","claude-sonnet-5",
  "qwen3.8-max","glm-5.3","glm-5.3-flash","kimi-k3"]); L2I = {l: i for i, l in enumerate(LABELS)}
INP = "/kaggle/input"
tr = pd.read_csv(glob.glob(f"{INP}/**/name-that-llm/train.csv", recursive=True)[0])
reh = pd.read_csv(glob.glob(f"{INP}/**/ntl-rehearsal/test.csv", recursive=True)[0])
d = pd.read_parquet(glob.glob(f"{INP}/**/ntl_open_pool.parquet", recursive=True)[0],
    columns=["text","model","w","n_words","flag_near_train_prompt","flag_train_prompt_regen","flag_kb_proxy_after_ruling"])
d = d[~d.flag_near_train_prompt & ~d.flag_train_prompt_regen & ~d.flag_kb_proxy_after_ruling]
d = d[(d.n_words >= 30) & (d.n_words <= 280)]
norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
d = d[~d.text.map(norm).isin(set(tr.text.map(norm)) | set(reh.text.map(norm)))].drop_duplicates("text")
rng = np.random.default_rng(CFG["seed"]); parts = []
for m, g in d.groupby("model"):
    HARD = {"gpt-5.6-luna","gpt-5.6-sol","gpt-5.6-terra","glm-5.3","glm-5.3-flash","kimi-k3"}  # pipeline's weakest classes (rehearsal)
    k = min(len(g), int(CFG["n_train"] // 18 * (1.5 if m in HARD else 1.0))); p = np.sqrt(g.w.clip(lower=1e-4).values); p /= p.sum()
    parts.append(g.iloc[rng.choice(len(g), k, replace=False, p=p)])
d = pd.concat(parts).sample(frac=1, random_state=0).reset_index(drop=True)
base = os.path.dirname(sorted(glob.glob(f"{INP}/**/config.json", recursive=True), key=len)[0])
log("rows", len(d), "base", base, "world", world, "dtype", DT)
tok = AutoTokenizer.from_pretrained(base); tok.pad_token = tok.pad_token or tok.eos_token
model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=18, torch_dtype=DT, device_map={"": dev},
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=DT))
model.config.pad_token_id = tok.pad_token_id
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
model = get_peft_model(model, LoraConfig(task_type="SEQ_CLS", r=CFG["lora_r"], lora_alpha=CFG["lora_alpha"], lora_dropout=0.0,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[dev.index])
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=CFG["lr"], weight_decay=0.0)
scaler = torch.amp.GradScaler("cuda", enabled=not bf16)
enc = lambda t: tok(list(t), truncation=True, max_length=CFG["max_len"])["input_ids"]
tr_ids = enc(d.text); tr_y = d.model.map(L2I).values
mb = CFG["gbs"] // world
order = np.arange(len(tr_ids)); rng.shuffle(order)
steps = len(order) // CFG["gbs"]
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s+1)/CFG["warmup"]) * 0.5 * (1 + math.cos(math.pi * min(1, s/steps))))
def collate(idx, ids):
    b = tok.pad({"input_ids": [ids[j] for j in idx]}, padding=True, return_tensors="pt"); return b.input_ids.to(dev), b.attention_mask.to(dev)
def predict(ids):
    model.eval(); out = np.zeros((len(ids), 18), np.float32); mine = np.arange(rank, len(ids), world)
    o = np.argsort([len(ids[j]) for j in mine]); mine = mine[o]
    with torch.no_grad():
        for i in range(0, len(mine), 16):
            idx = mine[i:i+16]; x, a = collate(idx, ids)
            with torch.autocast("cuda", dtype=DT): out[idx] = model(input_ids=x, attention_mask=a).logits.float().cpu().numpy()
    t = torch.tensor(out, device=dev); dist.all_reduce(t); model.train(); return t.cpu().numpy()
ho_ids = enc(tr.text); ho_y = tr.model.map(L2I).values; reh_ids = enc(reh.text)
def save(tag):
    if rank: return
    from safetensors.torch import save_file
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items() if "lora_" in k or ("score" in k and "original_module" not in k)}
    os.makedirs(f"/kaggle/working/adapter_{tag}", exist_ok=True); save_file(sd, f"/kaggle/working/adapter_{tag}/adapter_model.safetensors")
    json.dump({"task_type": "SEQ_CLS", "r": CFG["lora_r"], "lora_alpha": CFG["lora_alpha"], "labels": LABELS, "base": base, "cfg": CFG},
              open(f"/kaggle/working/adapter_{tag}/adapter_config.json", "w"), indent=1)
best = -1; model.train(); tl = time.time()
for step in range(steps):
    idx = order[step*CFG["gbs"] + rank*mb: step*CFG["gbs"] + (rank+1)*mb]
    x, a = collate(idx, tr_ids); y = torch.tensor(tr_y[idx], device=dev)
    with torch.autocast("cuda", dtype=DT):
        loss = torch.nn.functional.cross_entropy(ddp(input_ids=x, attention_mask=a).logits.float(), y, label_smoothing=0.05)
    scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
    if step % 50 == 0: log(f"step {step}/{steps} loss {loss.item():.4f} {(time.time()-tl)/max(1,50):.2f}s/step"); tl = time.time()
    stop = (time.time() - T0) / 3600 > CFG["hours"]
    if (step + 1) % CFG["eval_every"] == 0 or stop or step == steps - 1:
        lg = predict(ho_ids); ba = balanced_accuracy_score(ho_y, lg.argmax(1)); log(f"EVAL step {step+1}: holdout balanced acc {ba:.4f}")
        if ba > best:
            best = ba; save("best")
            if rank == 0: np.save("/kaggle/working/holdout_logits_best.npy", lg)
            rl = predict(reh_ids)
            if rank == 0: np.savez("/kaggle/working/rehearsal_logits_best.npz", ids=reh.id.astype(str).values.astype("U"), logits=rl, labels=np.array(LABELS))
    if stop: log("time budget reached"); break
log("done best", best); dist.destroy_process_group()
