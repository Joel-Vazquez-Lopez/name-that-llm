"""Offline blend test: does adding our reader to the public pipeline help on rows neither has seen?

Inputs
  --pipe   npz saved by the rehearsal run (/kaggle/working/keep/*.npz): needs an id array and an (N,18) logit array
  --ours   npz from our training job (rehearsal_logits_*.npz): ids, labels, logits
  labels   notes/rehearsal_labels.csv (id, model, src); notes/rehearsal_unseen.csv (id, src, unseen)

Evaluates on held-out pool rows only (rows the reader never trained on; the pipeline's
components were trained on official train rows, so those are in-sample for it).
Prints balanced accuracy for pipeline alone, ours alone, and pipeline + W * log_softmax(ours)
over a grid of W, with a paired bootstrap interval for the gain at the best W.

Run with the project venv:  .venv/bin/python -I scripts/blend_eval.py --pipe ... --ours ...
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

ROOT = "/Users/joelvazquezlopez/kaggle/name-that-llm/"


def log_softmax(x):
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def load(path, want_labels):
    z = np.load(path, allow_pickle=False)
    keys = list(z.keys())
    id_key = next(k for k in keys if k.lower() in ("ids", "id", "row_ids"))
    mats = [k for k in keys if z[k].ndim == 2 and z[k].shape[1] == 18]
    if not mats:
        raise SystemExit(f"{path}: no (N,18) array among {keys}")
    mat_key = next((k for k in mats if "final" in k or "logit" in k or "lp" in k), mats[0])
    labels = list(z["labels"]) if "labels" in keys else list(want_labels)
    m = z[mat_key].astype(np.float64)
    m = m[:, [labels.index(l) for l in want_labels]]
    print(f"{path.split('/')[-1]}: using '{mat_key}' {m.shape} (arrays: {keys})")
    return pd.DataFrame(m, index=z[id_key].astype(str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipe", required=True)
    ap.add_argument("--ours", required=True)
    ap.add_argument("--subset", default="unseen_pool", choices=["unseen_pool", "pool", "train"])
    a = ap.parse_args()
    lab = pd.read_csv(ROOT + "notes/rehearsal_labels.csv", dtype={"id": str})
    uns = pd.read_csv(ROOT + "notes/rehearsal_unseen.csv", dtype={"id": str})
    lab = lab.merge(uns, on=["id", "src"])
    LABELS = sorted(lab.model.unique()) if lab.model.nunique() == 18 else None
    ours_z = np.load(a.ours, allow_pickle=False)
    LABELS = list(ours_z["labels"])
    P = load(a.pipe, LABELS)
    O = load(a.ours, LABELS)
    if a.subset == "unseen_pool":
        rows = lab[(lab.src == "pool") & lab.unseen]
    elif a.subset == "pool":
        rows = lab[lab.src == "pool"]
    else:
        rows = lab[lab.src == "train"]
    rows = rows[rows.id.isin(P.index) & rows.id.isin(O.index)]
    y = rows.model.map({l: i for i, l in enumerate(LABELS)}).values
    p = log_softmax(P.loc[rows.id].values)
    o = log_softmax(O.loc[rows.id].values)
    ba = lambda s: balanced_accuracy_score(y, s.argmax(1))
    print(f"\nsubset={a.subset} rows={len(rows)}")
    print(f"pipeline alone   {ba(p):.4f}")
    print(f"ours alone       {ba(o):.4f}")
    grid = [0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    res = {w: ba(p + w * o) for w in grid}
    for w, v in res.items():
        print(f"pipe + {w:<4} ours  {v:.4f}  ({v - ba(p):+.4f})")
    best = max(res, key=res.get)
    rng = np.random.default_rng(0)
    gains = []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        yy = y[i]
        if len(np.unique(yy)) < len(np.unique(y)):
            continue
        gains.append(balanced_accuracy_score(yy, (p[i] + best * o[i]).argmax(1)) - balanced_accuracy_score(yy, p[i].argmax(1)))
    lo, hi = np.percentile(gains, [2.5, 97.5])
    print(f"\nbest W={best}: gain {res[best] - ba(p):+.4f}, 95% bootstrap CI [{lo:+.4f}, {hi:+.4f}]")
    print("Note: best W is chosen on these same rows, so the gain is slightly optimistic; prefer a W in a flat region.")


if __name__ == "__main__":
    main()
