import subprocess, sys, os, importlib
def sh(c):
    try: print(subprocess.run(c, shell=True, capture_output=True, text=True, timeout=120).stdout[-3000:])
    except Exception as e: print("ERR", c, e)
sh("nvidia-smi"); sh("free -g; nproc; df -h /kaggle/working /kaggle/temp 2>/dev/null")
print(sys.version)
for m in ["torch","torch_xla","jax","flax","transformers","peft","accelerate","bitsandbytes","optax","datasets","flash_attn","vllm"]:
    try:
        mod=importlib.import_module(m); print(m, getattr(mod,"__version__","?"))
    except Exception as e: print(m, "MISSING", type(e).__name__)
try:
    import jax; print("jax devices", jax.devices())
except Exception as e: print("jax dev err", e)
try:
    import torch; print("cuda", torch.cuda.is_available(), torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
except Exception as e: print(e)
sh("ls /kaggle/input")
