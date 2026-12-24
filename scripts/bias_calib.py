"""Per-class logit bias for balanced accuracy, tuned and scored by cross-fitting on held-out pool rows only."""
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score as bas
d = np.load('runs/ntl-rehearsal-v2/keep/final-logits.npz'); L = list(d['labels'])
lab = pd.read_csv('notes/rehearsal_labels.csv').set_index('id'); un = pd.read_csv('notes/rehearsal_unseen.csv').set_index('id')
ids = d['ids'].astype(str); m = np.array([(un.loc[i, 'src'] == 'pool') and bool(un.loc[i, 'unseen']) for i in ids])
X = d['logits'][m].astype(np.float64); y = np.array([L.index(lab.loc[i, 'model']) for i in ids[m]])
X = X - np.log(np.exp(X - X.max(1, keepdims=True)).sum(1, keepdims=True)) - X.max(1, keepdims=True)  # log-probs
print('rows', len(y), 'baseline balanced acc', round(bas(y, X.argmax(1)), 4))

def fit(Xa, ya, steps=300, lr=0.05):
    """Coordinate search on per-class biases maximising balanced accuracy, with shrinkage toward 0."""
    b = np.zeros(18)
    for _ in range(4):
        for c in range(18):
            best = (bas(ya, (Xa + b).argmax(1)), b[c])
            for v in np.linspace(-1.5, 1.5, 31):
                bb = b.copy(); bb[c] = v; s = bas(ya, (Xa + bb).argmax(1)) - 0.002 * abs(v)
                if s > best[0] + 1e-9: best = (s, v)
            b[c] = best[1]
    return b

rng = np.random.default_rng(0); res = []
for rep in range(10):
    idx = rng.permutation(len(y)); h = len(y) // 2; A, B = idx[:h], idx[h:]
    for tr, te in ((A, B), (B, A)):
        b = fit(X[tr], y[tr])
        res.append((bas(y[te], X[te].argmax(1)), bas(y[te], (X[te] + b).argmax(1))))
r = np.array(res); diff = r[:, 1] - r[:, 0]
print(f'held-out halves (20 splits): baseline {r[:,0].mean():.4f} -> calibrated {r[:,1].mean():.4f}; '
      f'gain {diff.mean():+.4f} (sd {diff.std():.4f}, better in {(diff>0).sum()}/20)')
