# Sanity check: train on the cleaned pool only, evaluate on the official train.csv (never seen).
import pandas as pd, numpy as np, time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
P='/Users/joelvazquezlopez/kaggle/name-that-llm/'
d=pd.read_parquet(P+'ext/pool_clean.parquet').sample(200000,random_state=0)
tr=pd.read_csv(P+'data/train.csv')
t=time.time()
v=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=5,sublinear_tf=True,max_features=800000)
X=v.fit_transform(d.text); Xt=v.transform(tr.text)
clf=SGDClassifier(loss='modified_huber',alpha=2e-6,max_iter=15,class_weight='balanced',n_jobs=-1,random_state=0).fit(X,d.model)
p=clf.predict(Xt)
print('pool->train balanced acc', round(balanced_accuracy_score(tr.model,p),4), 'secs',round(time.time()-t))
labs=sorted(tr.model.unique()); cm=confusion_matrix(tr.model,p,labels=labs)
print(pd.Series(cm.diagonal()/cm.sum(1),index=labs).round(2).to_string())
