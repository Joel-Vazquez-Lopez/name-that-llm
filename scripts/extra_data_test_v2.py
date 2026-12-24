"""Do the 2 candidate datasets add value beyond the pool? TF-IDF char 2-5 + linear SVM, holdout = official train.csv.
New rows = not in the raw pool at all (rows the pool removed are excluded), then screened for similarity to train texts."""
import re, glob, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import balanced_accuracy_score as bas
norm = lambda s: re.sub(r"\W+", " ", str(s).lower()).strip()
raw = set(pd.read_parquet(glob.glob('ext/pool/*.parquet')[0], columns=['text']).text.map(norm))
pool = pd.read_parquet('ext/pool_clean.parquet', columns=['text', 'model'])
tr = pd.read_csv('data/train.csv')
new = []
for f in ['ext/cand/name-that-llm-generated-passages-18-models/name_that_llm_generated_passages.parquet',
          'ext/cand/name-that-llm-claude-paragraphs/claude_paragraphs.csv']:
    d = pd.read_parquet(f) if f.endswith('parquet') else pd.read_csv(f)
    if 'possible_reroute_to_gemini_3_8' in d:  # README: these 1,776 'gemini-3.7-flash' rows are probably gemini-3.8 text
        d = d[~d.possible_reroute_to_gemini_3_8.fillna(False).astype(bool)]
    new.append(d.loc[~d.text.map(norm).isin(raw), ['text', 'model']])
new = pd.concat(new).dropna(subset=['text', 'model']).drop_duplicates('text')
# screen: drop rows whose word TF-IDF cosine to any train text is high (same-prompt leakage)
wv = TfidfVectorizer(ngram_range=(1, 1), min_df=2, stop_words='english').fit(pd.concat([tr.text, new.text]))
sim = (wv.transform(new.text) @ wv.transform(tr.text).T).max(1).toarray().ravel()
print('new rows', len(new), '| max similarity to a train text: median', round(float(np.median(sim)), 2),
      '| >0.5:', int((sim > 0.5).sum()), '| >0.35:', int((sim > 0.35).sum()))
new = new[sim <= 0.35]; print('kept after screening', len(new), dict(new.model.value_counts()))
res = []
for seed in range(3):
    base = pd.concat([g.sample(min(len(g), 3000), random_state=seed) for _, g in pool.groupby('model')])
    q = new[new.model == 'qwen3.8-max']
    for name, data in (('pool', base), ('pool+qwen', pd.concat([base, q])), ('pool+new', pd.concat([base, new]))):
        v = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=3, max_features=400000, sublinear_tf=True)
        X = v.fit_transform(data.text); clf = LinearSVC(C=0.5, class_weight='balanced').fit(X, data.model)
        s = bas(tr.model, clf.predict(v.transform(tr.text))); res.append((seed, name, s)); print(seed, name, round(s, 4), flush=True)
r = pd.DataFrame(res, columns=['seed', 'data', 'bacc']).pivot(index='seed', columns='data', values='bacc')
print(r.round(4))
for c in ('pool+qwen', 'pool+new'): print(c, 'gain per seed', (r[c] - r['pool']).round(4).tolist())
# per-class view for qwen, the class the new rows target

