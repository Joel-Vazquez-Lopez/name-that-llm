# NTL reader training on TPU v5e-8 (torch_xla SPMD FSDPv2), stage 1: external pool only.
# Holdout = official train.csv (never used for training) -> honest balanced accuracy.
import os, sys, subprocess, time, json, math, re, glob, importlib, importlib.util
T0 = time.time()
def log(*a): print(f"[{(time.time()-T0)/60:6.1f}m]", *a, flush=True)
def sh(c): log(c); r = subprocess.run(c, shell=True, capture_output=True, text=True); print(r.stdout[-2000:], r.stderr[-2000:], flush=True); return r.returncode

CFG = dict(
    base=os.environ.get("NTL_BASE", ""), max_len=384, n_train=int(os.environ.get("NTL_N", "240000")),
    lr=1e-4, epochs=1, gbs=64, lora_r=64, lora_alpha=128, warmup=200, eval_every=1000,
    time_budget_h=float(os.environ.get("NTL_HOURS", "8.0")), seed=0,
)
LABELS = sorted(["gpt-5.5","gpt-5.6-luna","gpt-5.6-sol","gpt-5.6-terra","gpt-6-astra","gemini-3.1-pro-preview",
  "gemini-3.6-flash","gemini-3.7-flash","gemini-3.8-flash","claude-fable-5","claude-opus-4-6","claude-opus-4-8",
  "claude-opus-5","claude-sonnet-5","qwen3.8-max","glm-5.3","glm-5.3-flash","kimi-k3"])
L2I = {l: i for i, l in enumerate(LABELS)}

try:
    import torch_xla  # noqa
except ImportError:
    import torch
    v = torch.__version__.split("+")[0]
    sh(f"pip install -q 'torch_xla[tpu]=={v}' -f https://storage.googleapis.com/libtpu-releases/index.html")
for mod, pkg in (("peft", "peft"), ("accelerate", "accelerate")):  # missing from the TPU image (crash 22 Dec)
    if importlib.util.find_spec(mod) is None:
        sh(f"pip install -q --no-deps {pkg}")
import numpy as np, pandas as pd, torch
import torch_xla, torch_xla.core.xla_model as xm, torch_xla.runtime as xr
import torch_xla.distributed.spmd as xs
from torch_xla.experimental.spmd_fully_sharded_data_parallel import SpmdFullyShardedDataParallel as FSDPv2
log("torch", torch.__version__, "xla", torch_xla.__version__, "devices", xr.global_runtime_device_count())
xr.use_spmd()
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import LoraConfig, get_peft_model
from sklearn.metrics import balanced_accuracy_score

# ---------- data ----------
INP = "/kaggle/input"
pool_path = glob.glob(f"{INP}/**/ntl_open_pool.parquet", recursive=True)[0]
train_path = glob.glob(f"{INP}/**/name-that-llm/train.csv", recursive=True) or glob.glob(f"{INP}/**/train.csv", recursive=True)
tr = pd.read_csv(train_path[0])
d = pd.read_parquet(pool_path, columns=["id","text","model","w","n_words","flag_near_train_prompt","flag_train_prompt_regen","flag_kb_proxy_after_ruling","prompt_canon"])
d = d[~d.flag_near_train_prompt & ~d.flag_train_prompt_regen & ~d.flag_kb_proxy_after_ruling]
d = d[(d.n_words >= 30) & (d.n_words <= 280)]
norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
reh_path = glob.glob(f"{INP}/**/ntl-rehearsal/test.csv", recursive=True)
reh = pd.read_csv(reh_path[0]) if reh_path else None
excl = set(tr.text.map(norm)) | (set(reh.text.map(norm)) if reh is not None else set())
d = d[~d.text.map(norm).isin(excl)].drop_duplicates("text")
# weighted, class-balanced sampling: per class quota, rows drawn with prob ~ sqrt(w)
rng = np.random.default_rng(CFG["seed"])
quota = CFG["n_train"] // 18
parts = []
for m, g in d.groupby("model"):
    k = min(len(g), quota)
    p = np.sqrt(g.w.clip(lower=1e-4).values); p /= p.sum()
    parts.append(g.iloc[rng.choice(len(g), k, replace=False, p=p)])
d = pd.concat(parts).sample(frac=1, random_state=CFG["seed"]).reset_index(drop=True)
log("train rows", len(d), d.model.value_counts().min(), d.model.value_counts().max(), "holdout", len(tr))

# ---------- model ----------
base = CFG["base"] or sorted(glob.glob(f"{INP}/**/config.json", recursive=True), key=len)[0].rsplit("/", 1)[0]
log("base", base)
tok = AutoTokenizer.from_pretrained(base)
if tok.pad_token is None: tok.pad_token = tok.eos_token
tok.padding_side = "right"
model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=18, torch_dtype=torch.bfloat16)
model.config.pad_token_id = tok.pad_token_id
model = get_peft_model(model, LoraConfig(task_type="SEQ_CLS", r=CFG["lora_r"], lora_alpha=CFG["lora_alpha"], lora_dropout=0.0,
                       target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
model.print_trainable_parameters()
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
dev = xm.xla_device()
model = model.to(dev)
n = xr.global_runtime_device_count()
mesh = xs.Mesh(np.arange(n), (n, 1), ("fsdp", "tensor"))
def shard_output(output, mesh):
    xs.mark_sharding(output.logits, mesh, ("fsdp", None))
model = FSDPv2(model, mesh=mesh, shard_output=shard_output)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=CFG["lr"], weight_decay=0.0)

BUCKETS = [128, 192, 256, 320, 384]
def encode(texts):
    return tok(list(texts), add_special_tokens=True, truncation=True, max_length=CFG["max_len"])["input_ids"]
def batches(ids, labels, bs, shuffle):
    order = np.argsort([len(x) for x in ids], kind="stable")
    chunks = [order[i:i+bs] for i in range(0, len(order), bs)]
    if shuffle: rng.shuffle(chunks)
    for c in chunks:
        L = next(b for b in BUCKETS if b >= max(len(ids[j]) for j in c))
        x = np.full((bs, L), tok.pad_token_id, np.int64); a = np.zeros((bs, L), np.int64); y = np.zeros(bs, np.int64); valid = np.zeros(bs, bool)
        for r, j in enumerate(c):
            x[r, :len(ids[j])] = ids[j]; a[r, :len(ids[j])] = 1; y[r] = labels[j]; valid[r] = True
        yield c, x, a, y, valid

tr_ids = encode(d.text); tr_y = d.model.map(L2I).values
ho_ids = encode(tr.text); ho_y = tr.model.map(L2I).values
reh_ids = encode(reh.text) if reh is not None else None
steps_total = math.ceil(len(tr_ids) / CFG["gbs"]) * CFG["epochs"]
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s+1)/CFG["warmup"]) * 0.5 * (1 + math.cos(math.pi * min(1, s/steps_total))))
log("steps", steps_total)

def evaluate(tag):
    model.eval(); out = np.zeros((len(ho_ids), 18), np.float32)
    with torch.no_grad():
        for c, x, a, y, valid in batches(ho_ids, ho_y, CFG["gbs"], False):
            xb = torch.tensor(x).to(dev); ab = torch.tensor(a).to(dev)
            xs.mark_sharding(xb, mesh, ("fsdp", None)); xs.mark_sharding(ab, mesh, ("fsdp", None))
            lg = model(input_ids=xb, attention_mask=ab).logits.float().cpu().numpy()
            out[c] = lg[valid]
    ba = balanced_accuracy_score(ho_y, out.argmax(1))
    log(f"EVAL {tag}: holdout balanced acc {ba:.4f}")
    np.save(f"/kaggle/working/holdout_logits_{tag}.npy", out)
    model.train(); return ba

def save(tag):
    import safetensors.torch as st
    sd = {k: v.detach().cpu() for k, v in model.module.state_dict().items() if "lora_" in k or "score" in k}
    sd = {k.replace("_orig_module.", "").replace(".default", ""): v.contiguous() for k, v in sd.items()}
    os.makedirs(f"/kaggle/working/adapter_{tag}", exist_ok=True)
    st.save_file(sd, f"/kaggle/working/adapter_{tag}/adapter_model.safetensors")
    json.dump({"task_type": "SEQ_CLS", "r": CFG["lora_r"], "lora_alpha": CFG["lora_alpha"], "labels": LABELS, "base": base, "cfg": CFG},
              open(f"/kaggle/working/adapter_{tag}/adapter_config.json", "w"), indent=1)
    log("saved", tag, len(sd), "tensors")

model.train(); step = 0; best = -1; t_last = time.time()
for ep in range(CFG["epochs"]):
    for c, x, a, y, valid in batches(tr_ids, tr_y, CFG["gbs"], True):
        xb = torch.tensor(x).to(dev); ab = torch.tensor(a).to(dev); yb = torch.tensor(y).to(dev)
        xs.mark_sharding(xb, mesh, ("fsdp", None)); xs.mark_sharding(ab, mesh, ("fsdp", None))
        logits = model(input_ids=xb, attention_mask=ab).logits.float()
        loss = torch.nn.functional.cross_entropy(logits, yb, label_smoothing=0.05)
        loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True); xm.mark_step(); step += 1
        if step % 50 == 0:
            log(f"step {step}/{steps_total} loss {loss.item():.4f} lr {sched.get_last_lr()[0]:.2e} {(time.time()-t_last)/50:.2f}s/step"); t_last = time.time()
        if step % CFG["eval_every"] == 0:
            ba = evaluate(f"s{step}")
            if ba > best: best = ba; save("best")
        if (time.time() - T0) / 3600 > CFG["time_budget_h"]:
            log("time budget reached"); break
ba = evaluate("final")
if reh_ids is not None:
    model.eval(); out = np.zeros((len(reh_ids), 18), np.float32)
    with torch.no_grad():
        for c, x, a, y, valid in batches(reh_ids, np.zeros(len(reh_ids), np.int64), CFG["gbs"], False):
            xb = torch.tensor(x).to(dev); ab = torch.tensor(a).to(dev)
            xs.mark_sharding(xb, mesh, ("fsdp", None)); xs.mark_sharding(ab, mesh, ("fsdp", None))
            out[c] = model(input_ids=xb, attention_mask=ab).logits.float().cpu().numpy()[valid]
    np.savez("/kaggle/working/rehearsal_logits_final.npz", ids=reh.id.astype(str).values.astype("U"), logits=out, labels=np.array(LABELS))
    log("saved rehearsal logits")
if ba > best: save("best")
save("final")
log("done best", max(best, ba))
