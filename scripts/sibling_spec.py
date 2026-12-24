"""Our own sibling specialists: within-family classifiers (GPT-5.6 trio, GLM pair, ...) trained on the pool only,
blended into the public pipeline's output by redistributing probability *inside* a family (family mass kept).

Honesty rules:
- evaluated on held-out pool rows of the rehearsal (rows the pipeline never trained on: notes/rehearsal_unseen.csv)
- every pool row that shares a prompt with ANY rehearsal row is removed from training (no same-prompt leakage)
- the blend strength is chosen on one half of the eval rows and scored on the other (20 random splits)
"""
import re, sys, numpy as np, pandas as pd
from scipy.special import logsumexp, softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_union
from sklearn.metrics import balanced_accuracy_score as bas

R = "/Users/joelvazquezlopez/kaggle/name-that-llm/"
PER_CLASS = int(sys.argv[1]) if len(sys.argv) > 1 else 15000
FAMS = {"gpt56": ["gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.5"],
        "glm": ["glm-5.3", "glm-5.3-flash"],
        "claude": ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-sonnet-5", "claude-opus-5"],
        "gemini": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash", "gemini-3.1-pro-preview"]}
norm = lambda s: re.sub(r"\W+", " ", str(s).lower()).strip()

z = np.load(R + "runs/ntl-rehearsal-v2/keep/final-logits.npz"); L = list(z["labels"]); ids = z["ids"].astype(str)
lab = pd.read_csv(R + "notes/rehearsal_labels.csv", dtype={"id": str}).set_index("id")
un = pd.read_csv(R + "notes/rehearsal_unseen.csv", dtype={"id": str}).set_index("id")
reh = pd.read_csv(R + "work/rehearsal-data/test.csv", dtype={"id": str}).set_index("id")
m = np.array([un.loc[i, "src"] == "pool" and bool(un.loc[i, "unseen"]) for i in ids])
E_ids = ids[m]; P = z["logits"][m].astype(np.float64); P = P - logsumexp(P, 1, keepdims=True)
y = np.array([L.index(lab.loc[i, "model"]) for i in E_ids]); E_txt = reh.loc[E_ids, "text"].values

pool = pd.read_parquet(R + "ext/pool_clean.parquet", columns=["text", "model", "prompt_canon", "n_words"])
pool["k"] = pool.text.map(norm)
rk = set(reh.text.map(norm))
bad_prompts = set(pool.loc[pool.k.isin(rk), "prompt_canon"].dropna())
before = len(pool)
pool = pool[~pool.k.isin(rk) & ~pool.prompt_canon.isin(bad_prompts)]
print(f"pool {before} -> {len(pool)} after removing rehearsal texts and their {len(bad_prompts)} prompts", flush=True)
pool = pool[(pool.n_words >= 30) & (pool.n_words <= 400)]

base = bas(y, P.argmax(1)); print(f"eval rows {len(y)}  pipeline alone {base:.4f}", flush=True)
S = {}  # family -> (class idx list, specialist log-probs on eval rows)
for f, cls in FAMS.items():
    tr = pd.concat([g.sample(min(len(g), PER_CLASS), random_state=0) for c, g in pool[pool.model.isin(cls)].groupby("model")])
    vec = make_union(TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 5), min_df=3, max_features=400000, sublinear_tf=True),
                     TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200000, sublinear_tf=True, lowercase=False,
                                     token_pattern=r"(?u)\b\w+\b|[^\w\s]"))
    X = vec.fit_transform(tr.text)
    clf = LogisticRegression(C=4.0, max_iter=2000).fit(X, tr.model)
    lp = clf.predict_log_proba(vec.transform(E_txt))
    order = [list(clf.classes_).index(c) for c in cls]
    idx = [L.index(c) for c in cls]; S[f] = (idx, lp[:, order])
    inf = np.isin(y, idx)
    print(f"{f}: trained on {len(tr)} | specialist within-family acc on its {inf.sum()} eval rows "
          f"{(np.array(idx)[lp[inf][:, order].argmax(1)] == y[inf]).mean():.3f} vs pipeline-restricted "
          f"{(np.array(idx)[P[inf][:, idx].argmax(1)] == y[inf]).mean():.3f}", flush=True)

def blend(P, a, fams):
    Q = P.copy()
    for f in fams:
        idx, s = S[f]
        mass = logsumexp(P[:, idx], 1, keepdims=True)
        within = P[:, idx] - mass                      # pipeline's within-family distribution
        Q[:, idx] = mass + (1 - a) * within + a * s     # geometric mix inside the family, family mass kept
    return Q

grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8]
for fams in [[f] for f in FAMS] + [list(FAMS), ["gpt56", "glm"]]:
    full = {a: bas(y, blend(P, a, fams).argmax(1)) for a in grid}
    rng = np.random.default_rng(0); gains = []
    for _ in range(20):
        i = rng.permutation(len(y)); A, B = i[: len(y) // 2], i[len(y) // 2:]
        for t, e in ((A, B), (B, A)):
            a = max(grid, key=lambda a: bas(y[t], blend(P[t], a, fams).argmax(1)))
            gains.append(bas(y[e], blend(P[e], a, fams).argmax(1)) - bas(y[e], P[e].argmax(1)))
    print(f"{'+'.join(fams):28s} " + " ".join(f"{a}:{v - base:+.4f}" for a, v in full.items())
          + f" | cross-fit gain {np.mean(gains):+.4f} (sd {np.std(gains):.4f})", flush=True)
