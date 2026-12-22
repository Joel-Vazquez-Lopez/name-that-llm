"""Our own reader (Joel Vazquez Lopez): Qwen3 base + our LoRA classifier trained on the external pool.
Loads the base in NF4 on 2xT4, applies the LoRA as forward hooks, last-token pooling, 18-way head.
Writes an npz with ids, labels (alphabetical) and logits."""
import argparse, json, os, sys, time, glob
from pathlib import Path
import numpy as np, pandas as pd

def log(*a): print(f"[ours {time.strftime('%H:%M:%S')}]", *a, flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--adapter-dir", required=True); ap.add_argument("--base", required=True)
    ap.add_argument("--max-len", type=int, default=384); ap.add_argument("--tokens-per-batch", type=int, default=6144)
    ap.add_argument("--wheels", default="")
    a = ap.parse_args(); T0 = time.time()
    if a.wheels and not os.environ.get("_OURS_REEXEC"):
        import subprocess
        target = Path("/kaggle/temp/py_ours")
        if not (target / "bitsandbytes").is_dir():
            # Only bitsandbytes: the image already has torch/transformers/peft; keep their versions.
            whl = sorted(glob.glob(f"{a.wheels}/**/bitsandbytes*.whl", recursive=True))[:1]
            assert whl, f"no bitsandbytes wheel under {a.wheels}"
            subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--quiet", "--target", str(target)] + whl, check=True)
        env = dict(os.environ, PYTHONPATH=str(target) + ":" + os.environ.get("PYTHONPATH", ""), _OURS_REEXEC="1",
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        os.execve(sys.executable, [sys.executable, "-u", os.path.abspath(__file__)] + sys.argv[1:], env)
    import torch, torch.nn.functional as F
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig
    cfg = json.loads((Path(a.adapter_dir) / "adapter_config.json").read_text())
    labels = cfg["labels"]; r = int(cfg["r"]); scale = float(cfg["lora_alpha"]) / r
    q = pd.read_csv(a.query, dtype={"id": str}) if a.query.endswith(".csv") else pd.read_parquet(a.query)
    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=False)
    n_layers = json.loads((Path(a.base) / "config.json").read_text())["num_hidden_layers"]
    ngpu = torch.cuda.device_count()
    dm = {"embed_tokens": 0, "rotary_emb": 0, "norm": ngpu - 1}
    dm.update({f"layers.{i}": (0 if i < n_layers // 2 or ngpu == 1 else 1) for i in range(n_layers)})
    model = AutoModel.from_pretrained(a.base, quantization_config=bnb, device_map=dm, dtype=torch.float16)
    model.eval().requires_grad_(False)
    # Accept both adapter formats: TPU script (plain keys) and PEFT GPU script (".default." infix).
    st = {k.replace(".default", ""): v for k, v in load_file(str(Path(a.adapter_dir) / "adapter_model.safetensors")).items()}
    n = 0
    for k in sorted(x for x in st if x.endswith("lora_A.weight")):
        name = k.removesuffix(".lora_A.weight").split("model.layers.", 1)[1]
        mod = model.get_submodule("layers." + name)
        dev = next(mod.parameters()).device
        A = st[k].to(dev, torch.float16); B = (st[k.replace("lora_A", "lora_B")] * scale).to(dev, torch.float16)
        mod.register_forward_hook(lambda m, args, out, A=A, B=B: out + F.linear(F.linear(args[0].to(A.dtype), A), B).to(out.dtype))
        n += 1
    hk = [k for k in st if "score" in k and ("modules_to_save" in k or k.endswith("score.weight")) and "original_module" not in k]
    assert len(hk) == 1, hk
    head = st[hk[0]].to(f"cuda:{ngpu-1}", torch.float32); assert head.shape[0] == 18
    log(f"loaded base NF4 + {n} LoRA modules in {time.time()-T0:.0f}s")
    ids = tok(q.text.fillna("").astype(str).tolist(), truncation=True, max_length=a.max_len)["input_ids"]
    order = np.argsort([-len(x) for x in ids], kind="stable")
    out = np.zeros((len(ids), 18), np.float32); i = 0
    while i < len(order):
        L = len(ids[order[i]]); bs = max(1, a.tokens_per_batch // max(L, 32))
        idx = order[i:i + bs]
        b = tok.pad({"input_ids": [ids[j] for j in idx]}, padding=True, return_tensors="pt")
        with torch.inference_mode():
            h = model(input_ids=b.input_ids.to("cuda:0"), attention_mask=b.attention_mask.to("cuda:0")).last_hidden_state
            # Rightmost real token, correct for left or right padding (matches HF sequence-classification pooling).
            m = b.attention_mask
            pos = (m * torch.arange(m.shape[1])).argmax(1)
            last = h[torch.arange(len(idx), device=h.device), pos.to(h.device)]
            out[idx] = F.linear(last.float().to(head.device), head).cpu().numpy()
        i += len(idx)
    assert np.isfinite(out).all()
    np.savez(a.out, ids=q.id.astype(str).values.astype("U"), labels=np.array(labels), logits=out)
    log(f"wrote {a.out} rows={len(q)} in {time.time()-T0:.0f}s")

if __name__ == "__main__":
    main()
