# ---- [0] markdown
# Name That LLM — V3.8 CORE INFERENCE (70/30)

Inference only: preserve the successful V3.7 final-fit prediction code and add the mean of the three completed C1T adapters. No training, no optional C3–C6 models, no protected holdout evaluation. B6 selected the weights on development OOF; actual deployment is not independently validated.

Attach original competition, original Qwen3-4B-Base V1, original V3.7-Q final-training output (bundle), original V3.7 GPU research output (policy), Shared data infrastructure, C1T Fold 0/1/2 outputs, saved B6 output. Use only your trusted artifacts. First run the CPU preflight alone. Then GPU T4 ×2, internet off, Save & Run All in a fresh session. Original V3.7 GPU 0 only; C1T GPU 0 only, sequential adapter swaps. The first visible run may have only three sample rows; hidden inference is not yet verified. T4 uses FP16 for C1T with a strict GPU/TPU reproduction check. If any check fails, do not submit; inspect the error.

# ---- [1] code
# CPU-only preflight. Run this cell alone before requesting GPU.
from pathlib import Path
import hashlib, json, math, gc
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
ROOT=Path('/kaggle/input')
OUT38=Path('/kaggle/working/v38_inference'); OUT38.mkdir(parents=True,exist_ok=True)
EXPECTED_BASE='9e2d25e63a24c26d58adf7452d3e7603747ef530f89be3a1165c16be5d2abf25'
EXPECTED_CORPUS='390ca6d1ee94540359925877963e8f663264ce00f3191bfe72d00b7d0412565c'
EXPECTED_POLICY='aa91a0f556b23ad7364b6fbea1d5df8b3f6b1b3ceee8c839a86a07307ae0ed31'
EXPECTED_BA=[0.5602207977207977,0.5722222222222222,0.5277777777777778]
BASE_DIR=ROOT/'models/qwen-lm/qwen-3/transformers/4b-base/1'
def sha38(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()
def read38(p): return json.loads(p.read_text())
def only38(paths):
    paths=list(paths); assert len(paths)==1, ('Expected exactly one matching artifact',paths)
    return paths[0]
plan_path=only38(ROOT.rglob('candidate_plan.json')); plan38=read38(plan_path)
assert plan38['stage']=='v38_candidate_core' and plan38['v37_weight']==.7 and plan38['c1t_weight']==.3
assert plan38['optional_components']==[] and plan38['protected_evaluated'] is False
assert abs(plan38['development_pooled_BA']-0.598292094615624)<1e-10
labels38=plan38['labels']; assert len(labels38)==len(set(labels38))==18
mp38=only38(p for p in ROOT.rglob('split_manifest.json') if p.with_name('corpus.parquet').exists())
audit38=read38(mp38); assert audit38['stage']=='v38_shared_verified' and audit38['corpus_sha']==EXPECTED_CORPUS
assert audit38['classes']==labels38 and audit38['corpus_file_sha256']==plan38['corpus_file_sha256']
assert sha38(mp38.with_name('corpus.parquet'))==audit38['corpus_file_sha256']
# Read the verified corpus, not the protected holdout. Only development rows used for GPU parity.
dev38=pd.read_parquet(mp38.with_name('corpus.parquet'),filters=[('split','==','development')],columns=['id','fold','label','group','text'])
dev38['id']=dev38.id.astype(str); assert len(dev38)==2159 and dev38.id.is_unique
assert set(dev38.fold)=={0,1,2} and dev38.groupby('group').fold.nunique().max()==1
assert set(dev38.label)==set(labels38)
# Original research policy must match the one recovered by B5.
policy_path38=only38(p for p in ROOT.rglob('v37q_policy.json') if sha38(p)==EXPECTED_POLICY)
policy38=read38(policy_path38)
assert policy38['corpus_sha']==EXPECTED_CORPUS and policy38['classes']==labels38
assert policy38['encoder_sha']==EXPECTED_BASE and policy38['feature_version']=='qwen3-causal-v1-s16'
bundle_path38=only38(ROOT.rglob('v37q_bundle.joblib'))
print('V3.7 bundle located:',bundle_path38,'bytes:',bundle_path38.stat().st_size,flush=True)
assert BASE_DIR.is_dir(), BASE_DIR
base_config38=read38(BASE_DIR/'config.json')
assert base_config38['model_type']=='qwen3' and base_config38['hidden_size']==2560 and base_config38['num_hidden_layers']==36 and not base_config38.get('quantization_config')
h=hashlib.sha256()
for p in sorted(BASE_DIR.iterdir()):
    if p.is_file() and p.suffix in {'.safetensors','.bin','.json','.model'}:
        h.update(p.name.encode())
        with p.open('rb') as f:
            for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
assert h.hexdigest()==EXPECTED_BASE
print('BASE VERIFIED:',BASE_DIR,EXPECTED_BASE,flush=True)
cols38=[f'p_{j:02d}' for j in range(18)]
runs38={}
for rp in sorted(ROOT.rglob('result.json')):
    if 'v38c1_spmd' not in rp.parts: continue
    r=read38(rp)
    if r.get('stage')!='v38c1_spmd_development_fold': continue
    f=int(r['fold']); assert f in (0,1,2) and f not in runs38
    cp=rp.with_name('config.json'); pp=rp.with_name('fold_predictions.csv'); ap=rp.with_name('adapter.pt'); ck=rp.with_name('checkpoint.pt')
    assert r['complete'] is True and r['protected_evaluated'] is False and r['labels']==labels38
    assert sha38(cp)==r['config_sha256'] and sha38(pp)==r['predictions_sha256']
    c=read38(cp); ident=c['identity']
    assert c['fold']==ident['fold']==f and c['labels']==ident['labels']==labels38
    assert ident['method']=='native_lora_tpu_spmd_v2' and ident['encoder_sha']==EXPECTED_BASE
    assert ident['corpus_file_sha256']==audit38['corpus_file_sha256']
    assert ident['max_length']==192 and ident['lora_r']==16 and ident['lora_alpha']==32 and ident['precision']=='bf16' and ident['padding']=='right_static'
    assert ident['seed']==3803 and ident['epochs']==1 and ident['global_batch']==32 and ident['lr']==1e-4
    ref=dev38.loc[dev38.fold.eq(f)].sort_values('id').reset_index(drop=True)
    pred=pd.read_csv(pp,dtype={'id':str}).sort_values('id').reset_index(drop=True)
    assert pred.id.is_unique and len(pred)==len(ref)==r['rows']==ident['eval_rows']
    assert ident['train_rows']==204253+2159-len(ref)
    for k in ['id','fold','label']: assert np.array_equal(ref[k],pred[k]),(f,k)
    prob=pred[cols38].to_numpy(float)
    assert np.isfinite(prob).all() and (prob>=0).all() and np.allclose(prob.sum(1),1,atol=1e-4)
    assert np.array_equal(np.asarray(labels38)[prob.argmax(1)],pred.prediction)
    ba=balanced_accuracy_score(ref.label,pred.prediction)
    assert abs(ba-r['balanced_accuracy'])<1e-10 and abs(ba-EXPECTED_BA[f])<1e-10
    # Trusted own artifacts only, safe tensor loader. Verify final adapter equals completed checkpoint.
    state=torch.load(ap,map_location='cpu',weights_only=True)
    checkpoint=torch.load(ck,map_location='cpu',weights_only=True)
    progress=read38(rp.with_name('progress.json'))
    steps=math.ceil(ident['train_rows']/32)
    assert progress['complete'] is True and progress['next_step']==progress['total_steps']==checkpoint['next_step']==steps
    assert checkpoint['identity']==ident
    assert len(state)==289 and sum(t.numel() for t in state.values())==11842560
    assert set(state)==set(checkpoint['adapter'])
    assert all(t.dtype==torch.float32 and torch.isfinite(t).all().item() and torch.equal(t,checkpoint['adapter'][k]) for k,t in state.items())
    assert 'score.weight' in state and tuple(state['score.weight'].shape)==(18,2560)
    runs38[f]=dict(path=ap,adapter_sha256=sha38(ap),config=c,ref=ref,prob=prob)
    del checkpoint,state; gc.collect()
    print('ADAPTER VERIFIED:',f,'rows',len(ref),'TPU BA',ba,'SHA',runs38[f]['adapter_sha256'],flush=True)
assert set(runs38)=={0,1,2},'Attach all three completed C1T notebooks'
print('CPU PREFLIGHT PASSED — frozen 70/30 plan, policy, backbone and all three adapters verified. Bundle load and GPU parity still pending.',flush=True)

# ---- [2] code
# CELL 1 — Config, dependencies, deterministic official OOF split
import os, re, gc, json, math, time, hashlib, unicodedata, warnings
from pathlib import Path
from collections import Counter
import numpy as np, pandas as pd, pyarrow.parquet as pq
import scipy.sparse as sp
import joblib
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from IPython.display import display

warnings.filterwarnings('ignore', category=FutureWarning)
ROOT=Path('/kaggle/input'); OUT=Path('/kaggle/working/v37q')
OUT.mkdir(parents=True,exist_ok=True)
assert ROOT.exists(), 'This notebook is designed for Kaggle with attached datasets.'
SEED=42
MIN_WORDS,MAX_WORDS=35,280
BATCH=768                          # bounded sparse memory
EPOCHS=2                          # 2 sequential online passes per fold
OFFICIAL_WEIGHT_MULTIPLIER=5.0
STYLE_WEIGHT=0.12
CHAR_WEIGHT,WORD_WEIGHT,SHAPE_WEIGHT=1.0,0.8,0.45
RUN_FINAL_FIT=True                # also fit all 2699 official + all external and save submission
SAVE_FINAL_MODELS=True            # joblib export for reproducibility
# Cost knobs for initial debugging only; leave False for full data.
SMOKE_TEST=False
if SMOKE_TEST:
    EPOCHS=1
    print('WARNING: SMOKE TEST; NOT A VALID SUBMISSION!')

comp=ROOT/'competitions'/'name-that-llm'
if not (comp/'train.csv').exists():
    matches=[p.parent for p in ROOT.rglob('train.csv') if (p.parent/'test.csv').is_file()]
    assert len(matches)==1, f'Competition path ambiguous: {matches}'
    comp=matches[0]
train_df=pd.read_csv(comp/'train.csv'); test_df=pd.read_csv(comp/'test.csv')
assert {'id','model','text','prompt_id'}<=set(train_df)
assert {'id','text'}<=set(test_df)
X=train_df.text.fillna('').astype(str).to_numpy()
y=train_df.model.astype(str).to_numpy()
groups=train_df.prompt_id.astype(str).to_numpy()
classes=np.sort(np.unique(y)); assert len(classes)==18
LABELS=list(classes)
FAMILIES=('Claude','Gemini','GPT','GLM','Kimi','Qwen')
def family_of(label):
    label=str(label)
    for p,f in [('claude-','Claude'),('gemini-','Gemini'),('gpt-','GPT'),('glm-','GLM'),('kimi-','Kimi'),('qwen','Qwen')]:
        if label.startswith(p): return f
    raise ValueError(label)
family_cols={f:np.flatnonzero([family_of(c)==f for c in classes]) for f in FAMILIES}
assert sorted(map(len,family_cols.values()))==[1,1,2,4,5,5]

dev_idx,hold_idx=next(GroupShuffleSplit(n_splits=1,test_size=0.20,random_state=2026).split(X,y,groups))
folds=[(dev_idx[a],dev_idx[b]) for a,b in StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=SEED).split(X[dev_idx],y[dev_idx],groups[dev_idx])]
for tr,va in folds:
    assert not set(groups[tr]).intersection(groups[va])
assert not set(groups[dev_idx]).intersection(groups[hold_idx])
print('Official:',len(X),'classes:',len(classes),'development:',len(dev_idx),'protected holdout:',len(hold_idx))
print('Fold sizes:',[(len(tr),len(va)) for tr,va in folds])
print('Model family members:',{f:list(classes[idx]) for f,idx in family_cols.items()})
# Run mode: change only after freezing the research policy.
MODE = 'INFERENCE'  # RESEARCH | SUBMISSION | INFERENCE
ENCODER_ID = 'Qwen/Qwen3-4B-Base'
ENCODER_DIR = str(BASE_DIR)  # optional exact local model directory; automatic discovery otherwise
MAX_TOKENS = 192
GPU_BATCH = 8
NEURAL_EPOCHS = 5
CAT_ITER = 350
RUN_LOCKBOX = False
USE_RELATIVE = True
SAVE_BUNDLE = True
SAVE_DENSE_CACHE = True  # reusable training embeddings only; ~2.2 GB
assert MODE in {'RESEARCH','SUBMISSION','INFERENCE'}
assert not SMOKE_TEST, 'This release is for the full run; do not use smoke-test policy for submission.'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from catboost import CatBoostClassifier
assert set(runs38)=={0,1,2}, 'Run CPU preflight first.'
assert torch.cuda.is_available(), 'Select a Kaggle GPU accelerator.'
DEVICE=torch.device('cuda:0')
print('GPU:',torch.cuda.get_device_name(0),'mode:',MODE,flush=True)
CACHE=Path('/kaggle/temp/v37q'); CACHE.mkdir(parents=True,exist_ok=True)

# ---- [3] code
# CELL 3 — Audited multi-source corpus. Read responses only; filter quality flags.
def norm_text(t):
    return re.sub(r'\s+',' ',unicodedata.normalize('NFKC',str(t)).casefold()).strip()
def truthy(s):
    return s.fillna(False).astype(str).str.strip().str.lower().isin({'true','1','1.0','yes','y','t'})
if MODE != 'INFERENCE':
    parts=[]; reports=[]; ignored=[]
    b2ms=sorted(ROOT.rglob('pool_b2m_public.parquet'))
    assert len(b2ms)==1, f'Expected B2m pool once, found {b2ms}'
    b2m_file=b2ms[0]; prov_file=b2m_file.with_name('pool_b2m_provenance.parquet')
    assert prov_file.exists()
    b2m=pd.read_parquet(b2m_file).reset_index(drop=True)
    prov=pd.read_parquet(prov_file).sort_values('row_index').reset_index(drop=True)
    assert len(b2m)==len(prov)
    assert np.array_equal(prov['row_index'].to_numpy(),np.arange(len(b2m)))
    for col in ['model','prompt_id','source']:
        assert b2m[col].fillna('').astype(str).equals(prov[col].fillna('').astype(str))
    quar=prov.g37_rule.fillna('').astype(str).str.strip().str.casefold().eq('quarantine')
    part=b2m.loc[~quar,['text','model','source','prompt_id']].copy()
    part['source_file']=str(b2m_file.relative_to(ROOT)); part['prompt_text']=''
    parts.append(part)
    reports.append(dict(file=str(b2m_file.relative_to(ROOT)),read=len(b2m),removed=int(quar.sum()),accepted=len(part)))
    del b2m,prov,part

    # Avoid loading a quality-flag-stripped subset of the more detailed 130k corpus.
    SKIP=('gemini37_unverified','ntl_encoder_pool_122k','provenance','prompts.parquet',
          'official_folds','sample_submission','fidelity_','dataq_','source_audit',
          'training_log','oof','submission','removed_rows','sources.csv',
          'v11_append','v12_append','v13_append','v14_append','v15_append','v16_append')
    for path in sorted(list(ROOT.rglob('*.parquet'))+list(ROOT.rglob('*.csv'))):
        if path in {b2m_file,prov_file} or '/competitions/' in str(path): continue
        name=path.name.lower()
        if any(s in name for s in SKIP):
            ignored.append((name,'excluded subset/metadata/risky'));continue
        try:
            cols=set(pq.ParquetFile(path).schema_arrow.names) if path.suffix=='.parquet' else set(pd.read_csv(path,nrows=0).columns)
        except Exception as e:
            ignored.append((name,'unreadable schema: '+str(e)[:60]));continue
        typ='long' if {'text','model'}<=cols else ('wide' if len(cols.intersection(classes))>=5 else None)
        if not typ:
            ignored.append((name,'not labeled responses'));continue
        group_cols=('prompt','prompt_canon','prompt_group','grp','prompt_id','id')
        risk_cols=('flag_kb_proxy','flag_gemini37_routing_risk','flag_near_train_prompt',
                   'flag_train_prompt_regen','label_conflict','neardup_drop')
        if typ=='long':
            wanted=['text','model','source','source_dataset',*group_cols,*risk_cols,'style_ok']
        else:
            wanted=[*group_cols,*sorted(set(classes)&cols)]
        wanted=list(dict.fromkeys(c for c in wanted if c in cols))
        d=pd.read_parquet(path,columns=wanted) if path.suffix=='.parquet' else pd.read_csv(path,usecols=wanted,low_memory=False)
        read_n=len(d);bad=pd.Series(False,index=d.index)
        if typ=='long':
            for c in risk_cols:
                if c in d: bad|=truthy(d[c])
            if 'style_ok' in d:
                bad|=d.style_ok.fillna('').astype(str).str.lower().isin({'false','0','0.0','no','n','f'})
            d=d.loc[~bad].copy()
            src=d['source'].fillna('unknown').astype(str) if 'source' in d else (d['source_dataset'].fillna('unknown').astype(str) if 'source_dataset' in d else pd.Series('unknown',index=d.index))
            d['source']=src
        else:
            present=[c for c in group_cols if c in d]
            d['__row_group__']=np.arange(len(d)).astype(str)
            d=d.melt(id_vars=present+['__row_group__'],value_vars=sorted(set(classes)&cols),var_name='model',value_name='text').dropna(subset=['text'])
            d['source']='wide'
        pp=pd.Series('',index=d.index,dtype=object)
        for c in ('prompt','prompt_canon'):
            if c in d:
                v=d[c].fillna('').astype(str)
                pp.loc[pp.eq('')&v.str.strip().ne('')]=v[pp.eq('')&v.str.strip().ne('')]
        gg=pd.Series('',index=d.index,dtype=object)
        for c in ('prompt_group','grp','prompt_id','id','__row_group__'):
            if c in d:
                v=d[c].fillna('').astype(str)
                mask=gg.eq('')&v.str.strip().ne('')
                gg.loc[mask]=v.loc[mask]
        missing=gg.eq('');gg.loc[missing]='unknown_row_'+gg.loc[missing].index.astype(str)
        d['prompt_text']=pp;d['prompt_id']=gg
        d['source_file']=str(path.relative_to(ROOT))
        parts.append(d[['text','model','source','prompt_id','source_file','prompt_text']].copy())
        reports.append(dict(file=str(path.relative_to(ROOT)),read=read_n,removed=int(bad.sum()),accepted=len(d)))
        print('Read:',path.name,'raw:',read_n,'kept:',len(d),flush=True)
        del d;gc.collect()

    assert parts,'No external response corpora loaded'
    source_audit=pd.DataFrame(reports)
    external=pd.concat(parts,ignore_index=True)
    del parts
    external=external.dropna(subset=['text','model']).copy()
    external['text']=external.text.astype(str)
    external['model']=external.model.astype(str)
    external=external.loc[external.model.isin(classes)]
    external=external.loc[external.text.str.split().str.len().between(MIN_WORDS,MAX_WORDS)].copy()
    external['_norm']=external.text.map(norm_text)
    conflict_ct=external.groupby('_norm').model.nunique()
    conflict_keys=set(conflict_ct[conflict_ct>1].index)
    external=external.loc[~external._norm.isin(conflict_keys)].copy()
    pre=len(external)
    external=external.drop_duplicates('_norm').reset_index(drop=True)
    dups=pre-len(external)
    exact=set(map(norm_text,X));over=external._norm.isin(exact)
    official_overlap=int(over.sum());external=external.loc[~over].reset_index(drop=True)
    external['src_group']='srcgrp::'+external.source_file.astype(str)+'::'+external.prompt_id.fillna('').astype(str)
    has_prompt=external.prompt_text.fillna('').astype(str).str.strip().ne('')
    external.loc[has_prompt,'src_group']=external.loc[has_prompt,'prompt_text'].map(lambda p:'promptsha::'+hashlib.sha256(norm_text(p).encode()).hexdigest())
    external['rowhash']=external._norm.map(lambda x: hashlib.sha256(x.encode()).hexdigest()[:16])
    if SMOKE_TEST:
        external=external.groupby('model',group_keys=False).head(300).reset_index(drop=True)
    assert set(external.model)==set(classes)
    source_audit.to_csv(OUT/'source_audit.csv',index=False)
    external[['model','source_file','src_group','rowhash']].to_csv(OUT/'corpus_manifest.csv',index=False)
    print('\n=== AUDITED TRAINING CORPUS ===')
    print('Eligible unique external responses:',len(external))
    print('Quality flags removed:',int(source_audit.removed.sum()),'duplicates:',dups,'conflicting texts:',len(conflict_keys),'exact official overlaps:',official_overlap)
    print('Labels:',external.model.nunique(),'sources:',external.source_file.nunique())
    print('Per label:\n',external.model.value_counts().reindex(classes,fill_value=0).to_string())
    print('Per source:\n',external.source_file.value_counts().to_string())
    print('Source audit:\n',source_audit.to_string(index=False))
    print('IMPORTANT: Shared/near-identical prompts remain a possible contamination channel.')

# ---- [4] code
# CELL 4 — Shared multiview fingerprint features; bounded batches
# Stateless hashing captures all training examples without huge TF-IDF vocabulary.
# The main and four family specialists see exactly the same evidence.
char_vec=HashingVectorizer(analyzer='char_wb',ngram_range=(3,5),n_features=2**17,
                           alternate_sign=False,norm='l2',dtype=np.float32)
word_vec=HashingVectorizer(analyzer='word',ngram_range=(1,2),n_features=2**16,
                           alternate_sign=False,norm='l2',dtype=np.float32)
shape_vec=HashingVectorizer(analyzer='char',ngram_range=(2,5),n_features=2**15,
                            alternate_sign=False,norm='l2',dtype=np.float32)
FEATURE_DIM=2**17+2**16+2**15

def shape_text(s):
    # Preserve capitalization, punctuation, digits, spacing and word lengths.
    s=re.sub(r'[A-Z]', 'A', str(s))
    s=re.sub(r'[a-z]', 'a', s)
    return re.sub(r'[0-9]', '0', s)

def style_features(texts):
    rows=[]
    for t in texts:
        t=str(t);words=t.split();w=max(1,len(words));n=max(1,len(t))
        sents=[z for z in re.split(r'(?<=[.!?])\s+',t.strip()) if z]
        ns=max(len(sents),1); lens=np.asarray([len(z.split()) for z in sents] or [0],dtype=float)
        rows.append([
            len(t),len(words),ns,len(t)/w,w/ns,lens.mean(),lens.std(),lens.max(),
            len(set(z.casefold() for z in words))/w,
            t.count('—')/w,t.count('–')/w,t.count('--')/w,t.count(' - ')/w,
            t.count('“')/w+t.count('”')/w,t.count('"')/w,
            (t.count('‘')+t.count('’'))/w,t.count("'")/w,
            t.count(':')/w,t.count(';')/w,t.count(',')/w,
            t.count('!')/w,t.count('?')/w,t.count('…')/w,
            t.count('(')/w,t.count(')')/w,t.count('*')/w,t.count('`')/w,
            t.count('\n')/w,t.count('\n\n')/w,t.count('•')/w,
            sum(z.isupper() for z in t)/n,sum(z.isdigit() for z in t)/n,
            sum(ord(z)>127 for z in t)/n,
            sum(len(z)>=9 for z in words)/w,
            sum(z[:1].isupper() for z in words)/w,
            len(re.findall(r'\b(?:I|me|my|we|our|us)\b',t))/w,
            len(re.findall(r'\b(?:you|your|yours)\b',t,re.I))/w,
            len(re.findall(r'\b(?:however|moreover|furthermore|therefore)\b',t,re.I))/w,
            len(re.findall(r'\b(?:delve|tapestry|crucial|robust)\b',t,re.I))/w,
            float(t.rstrip().endswith('.')),
        ])
    return np.asarray(rows,dtype=np.float32)

# Fit style scaling only on external examples, not official OOF validation responses.
if MODE != 'INFERENCE':
    rs=np.random.default_rng(SEED)
    style_sample=rs.choice(len(external),size=min(8000,len(external)),replace=False)
    style_scaler=StandardScaler().fit(style_features(external.text.iloc[style_sample]))
    STYLE_DIM=style_scaler.n_features_in_
def featurize(texts):
    texts=[str(t) for t in texts]
    a=char_vec.transform(texts).multiply(CHAR_WEIGHT)
    b=word_vec.transform(texts).multiply(WORD_WEIGHT)
    c=shape_vec.transform(map(shape_text,texts)).multiply(SHAPE_WEIGHT)
    s=np.clip(style_scaler.transform(style_features(texts)),-6,6)*STYLE_WEIGHT
    return sp.hstack([a,b,c,sp.csr_matrix(s)],format='csr',dtype=np.float32)


# ---- [5] code
# CELL 5 — Train main 18-way model + 4 family specialists together
# Each specialist only learns to distinguish members of its own family.
if MODE != 'INFERENCE':
    external_text=external.text.to_numpy(dtype=object)
    external_y=external.model.to_numpy(dtype=str)
    class_counts=pd.Series(external_y).value_counts().reindex(classes,fill_value=0)
    assert class_counts.min()>0
    family_classes={f:classes[family_cols[f]] for f in FAMILIES if len(family_cols[f])>1}

def make_clf(seed_offset=0):
    return SGDClassifier(loss='log_loss',penalty='l2',alpha=8e-6,
                         learning_rate='optimal',average=True,random_state=SEED+seed_offset)

def train_system(official_train_idx, tag):
    tr_text=np.asarray(X[official_train_idx],dtype=object)
    tr_y=np.asarray(y[official_train_idx],dtype=str)
    texts=np.concatenate([external_text,tr_text])
    labels=np.concatenate([external_y,tr_y])
    official_mask=np.zeros(len(labels),dtype=bool);official_mask[len(external_y):]=True
    count=pd.Series(labels).value_counts()
    class_w={z:len(labels)/(len(classes)*int(count[z])) for z in classes}
    weight=np.asarray([class_w[z] for z in labels],dtype=np.float32)
    weight[official_mask]*=OFFICIAL_WEIGHT_MULTIPLIER
    label_family=np.asarray([family_of(z) for z in labels])
    specs={f:make_clf(10+j) for j,f in enumerate(family_classes)}
    main=make_clf(0)
    started_main=False;started={f:False for f in specs}
    ticks=time.time();last=0
    for epoch in range(EPOCHS):
        order=np.random.default_rng(SEED+epoch).permutation(len(labels))
        for st in range(0,len(order),BATCH):
            ii=order[st:st+BATCH]
            ft=featurize(texts[ii]);lb=labels[ii];ww=weight[ii]
            if not started_main:
                main.partial_fit(ft,lb,classes=classes,sample_weight=ww)
                started_main=True
            else:
                main.partial_fit(ft,lb,sample_weight=ww)
            for fam,spec in specs.items():
                sel=(label_family[ii]==fam)
                if not np.any(sel):continue
                if not started[fam]:
                    spec.partial_fit(ft[sel],lb[sel],classes=family_classes[fam],sample_weight=ww[sel])
                    started[fam]=True
                else:
                    spec.partial_fit(ft[sel],lb[sel],sample_weight=ww[sel])
            del ft
            if (st//BATCH+1)%60==0:
                print(tag,'epoch',epoch+1,'batch',st//BATCH+1,'/',math.ceil(len(order)/BATCH),
                      'elapsed min',round((time.time()-ticks)/60,1),flush=True)
        print(tag,'EPOCH COMPLETE',epoch+1,'/',EPOCHS,'min',round((time.time()-ticks)/60,1),flush=True)
    assert started_main and all(started.values())
    assert np.array_equal(main.classes_,classes)
    for f,s in specs.items():assert np.array_equal(s.classes_,family_classes[f])
    return main,specs

def predict_system(main,specs,texts):
    texts=np.asarray(texts,dtype=str)
    main_probs=np.zeros((len(texts),len(classes)),dtype=np.float32)
    spec_probs=np.ones((len(texts),len(classes)),dtype=np.float32)
    for st in range(0,len(texts),BATCH):
        sl=slice(st,min(st+BATCH,len(texts)))
        xf=featurize(texts[sl])
        main_probs[sl]=main.predict_proba(xf).astype(np.float32)
        for f,clf in specs.items():
            cols=family_cols[f]
            spec_probs[sl,cols]=clf.predict_proba(xf).astype(np.float32)
        del xf
    assert np.isfinite(main_probs).all() and np.allclose(main_probs.sum(1),1,atol=1e-3)
    for f,cols in family_cols.items():
        assert np.allclose(spec_probs[:,cols].sum(1),1,atol=1e-3)
    return main_probs,spec_probs
print('Main classifier and family specialists ready for 3 prompt-grouped folds.')
# ---- [6] code
# CELL 7 — Conservative refinement: main model stays in charge of FAMILY mass.
# beta: amount of new main vs V3.1. alpha: within-family specialist correction.

def refined_predictions(primary,specialists,alpha):
    out=np.zeros_like(primary,dtype=np.float32)
    for f,cols in family_cols.items():
        fam_mass=primary[:,cols].sum(axis=1,keepdims=True)
        if len(cols)==1:
            out[:,cols]=fam_mass
        else:
            cond=primary[:,cols]/np.maximum(fam_mass,1e-9)
            soft=(1.0-alpha)*cond+alpha*specialists[:,cols]
            out[:,cols]=fam_mass*soft
    out/=np.maximum(out.sum(axis=1,keepdims=True),1e-9)
    return out


# ---- [7] code
# CELL 6 — Fit final calibrated models and export submission
# If CAL chose beta<1 we retrain a V3.1-compatible full official baseline; DO NOT
# use development OOF probabilities as predictions for the hidden test!
from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# V3.1's exact original feature definition (independent of the new hash features).
def v31_style_features(texts):
    feats=[]
    for raw in texts:
        t=str(raw);words=t.split();nc=max(len(t),1);nw=max(len(words),1)
        sentences=[s.strip() for s in re.split(r'[.!?]+',t) if s.strip()]
        ns=max(len(sentences),1)
        feats.append([
            nc,nw,ns,nc/nw,nw/ns,
            t.count('—'),t.count('--'),
            t.count('“')+t.count('”'),t.count('"'),
            t.count('‘')+t.count('’'),t.count("'"),
            t.count('*'),t.count('- '),t.count('•'),
            t.count('1. ')+t.count('2. '),
            t.count('`'),t.count('$'),t.count('\n\n'),
            t.count(';'),t.count(':'),t.count(','),
            t.count('?'),t.count('!'),
            t.count('(')+t.count(')'),
            sum(c.isupper() for c in t)/nc,
            sum(c.isdigit() for c in t)/nc,
            len({w.lower() for w in words})/nw,
            int(bool(re.search(r'[\u4e00-\u9fff]',t))),
            len(re.findall(r'\b(delve|crucial|testament|tapestry|moreover|furthermore)\b',t,re.I)),
            len(re.findall(r'\b(in summary|in conclusion|overall|to conclude)\b',t,re.I)),
        ])
    return np.asarray(feats,dtype=np.float32)

def fit_v31(official_idx):
    # Mirrors V3.1 B2m + WIDE Parquet ingestion. More recent long corpora are
    # intentionally excluded: that was the source policy of the 0.429 baseline.
    b2m_file=sorted(ROOT.rglob('pool_b2m_public.parquet'))[0]
    prov_file=b2m_file.with_name('pool_b2m_provenance.parquet')
    pub=pd.read_parquet(b2m_file).reset_index(drop=True)
    prov=pd.read_parquet(prov_file).sort_values('row_index').reset_index(drop=True)
    assert len(pub)==len(prov)
    assert np.array_equal(prov.row_index.to_numpy(),np.arange(len(pub)))
    for k in ('model','prompt_id','source'):
        assert pub[k].fillna('').astype(str).equals(prov[k].fillna('').astype(str))
    q=prov.g37_rule.fillna('').astype(str).str.strip().str.casefold().eq('quarantine')
    part=pub.loc[~q,['text','model','prompt_id','source']].copy()
    part['source']='b2m::'+part.source.astype(str)
    ext_parts=[part]
    del pub,prov,part
    for path in sorted(ROOT.rglob('*.parquet')):
        if path in {b2m_file,prov_file} or path.name.startswith('sample_submission') or '/competitions/' in str(path):continue
        cols=pq.ParquetFile(path).schema_arrow.names
        candidates=sorted(set(classes).intersection(cols))
        if len(candidates)<5: continue
        d=pd.read_parquet(path)
        id_cols=[k for k in ('prompt_id','prompt','id') if k in d]
        long=d.melt(id_vars=id_cols,value_vars=candidates,var_name='model',value_name='text').dropna(subset=['text'])
        if 'prompt_id' not in long:
            if 'prompt' in long: long['prompt_id']=long.prompt.astype(str).map(norm_text)
            elif 'id' in long: long['prompt_id']=long.id.astype(str)
            else: long['prompt_id']=long.index.astype(str)
        long['source']='wide::'+str(path.relative_to(ROOT))
        ext_parts.append(long[['text','model','prompt_id','source']].copy())
        del d,long
    ext=pd.concat(ext_parts,ignore_index=True)
    ext=ext.dropna(subset=['text','model','source','prompt_id']).copy()
    ext['text']=ext.text.astype(str);ext['model']=ext.model.astype(str)
    ext=ext.loc[ext.model.isin(classes)]
    ext=ext.loc[ext.text.str.split().str.len().between(MIN_WORDS,MAX_WORDS)].copy()
    ext['_norm']=ext.text.map(norm_text)
    conflicts=ext.groupby('_norm').model.nunique()
    ext=ext.loc[~ext._norm.isin(set(conflicts[conflicts>1].index))]
    ext=ext.drop_duplicates('_norm').copy()
    ext=ext.loc[~ext._norm.isin(set(map(norm_text,X)))].copy()
    rng=np.random.default_rng(SEED);chunks=[]
    for c in classes:
        rows=ext.loc[ext.model==c]
        if len(rows)>2200: rows=rows.loc[rng.choice(rows.index,size=2200,replace=False)]
        chunks.append(rows)
    ext_balanced=pd.concat(chunks,ignore_index=True)
    assert set(ext_balanced.model)==set(classes)
    print('V3.1 final: external',len(ext_balanced),'official',len(X),flush=True)
    assert len(ext_balanced)==36747, f'V3.1 external corpus changed: {len(ext_balanced)}'
    all_text=np.concatenate([X[official_idx],ext_balanced.text.to_numpy(dtype=object)])
    all_y=np.concatenate([y[official_idx],ext_balanced.model.to_numpy(dtype=str)])
    freq=pd.Series(all_y).value_counts()
    cw={c:len(all_y)/(len(classes)*int(freq[c])) for c in classes}
    sw=np.r_[np.full(len(official_idx),OFFICIAL_WEIGHT_MULTIPLIER,dtype=np.float32),np.ones(len(ext_balanced),dtype=np.float32)]
    weights=np.asarray([cw[c] for c in all_y],dtype=np.float32)*sw
    vec=FeatureUnion([
        ('char_wb',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=3,sublinear_tf=True,max_features=70000)),
        ('char',TfidfVectorizer(analyzer='char',ngram_range=(2,4),min_df=3,sublinear_tf=True,max_features=35000)),
        ('word',TfidfVectorizer(analyzer='word',ngram_range=(1,2),min_df=2,sublinear_tf=True,max_features=45000)),
    ])
    a=vec.fit_transform(all_text)
    scaler=StandardScaler()
    sa=scaler.fit_transform(v31_style_features(all_text))
    a=sp.hstack([a,sp.csr_matrix(sa)],format='csr')
    del sa
    lr=LogisticRegression(C=1.0,max_iter=2500,random_state=SEED)
    lr.fit(a,all_y,sample_weight=weights)
    assert np.array_equal(lr.classes_,classes)
    del a,ext_balanced,ext,all_text,all_y,weights
    gc.collect()
    return (vec,scaler,lr)

def predict_v31(bundle,texts):
    vec,scaler,lr=bundle
    res=np.empty((len(texts),len(classes)),dtype=np.float32)
    for st in range(0,len(texts),256):
        sl=slice(st,min(st+256,len(texts))); batch=texts[sl]
        b=sp.hstack([vec.transform(batch),sp.csr_matrix(scaler.transform(v31_style_features(batch)))],format='csr')
        res[sl]=lr.predict_proba(b).astype(np.float32)
    return res

# ---- [8] code
# V3.7 feature engines — offline encoder + expanded lexical/style views
from sklearn.preprocessing import normalize
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import SGDClassifier

def encoder_path():
    if ENCODER_DIR:
        return Path(ENCODER_DIR)
    hits=[]
    for f in ROOT.rglob('config.json'):
        try:
            c=json.loads(f.read_text())
            if c.get('model_type')!='qwen3': continue
            if not (f.parent/'tokenizer.json').exists(): continue
            if not (list(f.parent.glob('*.safetensors')) or list(f.parent.glob('pytorch_model*.bin'))):continue
            if c.get('hidden_size')==2560 and c.get('num_hidden_layers')==36 and ('base' in str(f.parent).lower() or 'base' in str(c.get('_name_or_path','')).lower()): hits.append(f.parent)
        except (OSError,ValueError): pass
    assert len(hits)==1, f'Attach exactly one complete {ENCODER_ID} snapshot or set ENCODER_DIR. Found {hits}'
    return hits[0]
ENC_PATH=encoder_path()
if MODE=='SUBMISSION':
    assert len(list(ROOT.rglob('v37q_policy.json')))==1, 'Attach the frozen v37q_policy.json from the completed research run before training.'
if MODE=='INFERENCE':
    assert len(list(ROOT.rglob('v37q_bundle.joblib')))==1, 'Attach the final training artifact.'
# Fingerprint actual config and weight bytes; reject a different checkpoint during inference.
def model_digest(path):
    h=hashlib.sha256()
    for p in sorted(path.iterdir()):
        if p.is_file() and (p.suffix in {'.safetensors','.bin','.json','.model'}):
            h.update(p.name.encode())
            with p.open('rb') as f:
                for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
assert ENC_PATH.resolve()==BASE_DIR.resolve()
ENC_SHA=EXPECTED_BASE  # verified actual bytes in CPU preflight
tok=AutoTokenizer.from_pretrained(str(ENC_PATH),local_files_only=True,trust_remote_code=False)
# Verify the architecture even when a local path was supplied manually.
cfg=json.loads((ENC_PATH/'config.json').read_text())
assert cfg.get('model_type')=='qwen3' and cfg.get('hidden_size')==2560 and cfg.get('num_hidden_layers')==36, 'Expected Qwen3-4B architecture.'
assert not cfg.get('quantization_config'), 'Attach the unquantized HF checkpoint.'
assert tok.pad_token_id is not None or tok.eos_token_id is not None
if tok.pad_token_id is None:tok.pad_token=tok.eos_token
tok.padding_side='right'
enc=None
HIDDEN_SIZE=cfg['hidden_size']
LAYERS=[12,24,36]
EMB_DIM=HIDDEN_SIZE*len(LAYERS)+12
print('Encoder:',ENC_PATH,'sha:',ENC_SHA[:16],flush=True)
FUNC=set('a an the and or but if then than as of at by for from in into on to with without about above after before between during through over under is am are was were be been being have has had do does did can could may might must should shall will would not no nor so yet just also very too more most less least this that these those it its i me my mine we us our you your he him his she her they them their which who whom whose what when where why how there here each every some any all both either neither only other such own one two first next now'.split())

def fw_text(t):
    return ' '.join(z if z in FUNC else ('_' if z.isalpha() else z) for z in re.findall(r"[a-z]+|[^\w\s]",str(t).lower()))

def extra_style(texts):
    base=style_features(texts); extra=[]
    for t in texts:
        t=str(t); w=re.findall(r"\b[\w’']+\b",t); n=max(1,len(w)); lines=t.splitlines(); wl=np.array([len(x) for x in w] or [0]);
        quotes=t.count('"')+t.count('“')+t.count('”'); apos=t.count("'")+t.count('’'); wc=Counter(z.lower() for z in w)
        extra.append([wl.mean(),wl.std(),np.median(wl),np.percentile(wl,90),len(lines),len(set(w))/n,
            t.count('"')/max(1,quotes),t.count("'")/max(1,apos),t.count(' — ')/n,t.count('...')/n,
            len(re.findall(r"\b\w+(?:n't|'re|'ve|'ll|'d|'m|’t|’re|’ve|’ll|’d|’m)\b",t,re.I))/n,
            len(re.findall(r'^\s*[-*#>]+',t,re.M))/n,len(re.findall(r'^\s*\d+[.)]',t,re.M))/n,
            len(re.findall(r'\b[A-Z]{2,}\b',t))/n,len(re.findall(r'\s{2,}',t))/n,
            sum(z.lower() in FUNC for z in w)/n,len(re.findall(r'\b(?:and|but|yet|so)\b',t,re.I))/n,
            len(re.findall(r'\b(?:perhaps|might|may|could|seems|likely)\b',t,re.I))/n,
            *[wc[k]/n for k in sorted(FUNC)]])
    return np.hstack([base,np.asarray(extra,dtype=np.float32)])

views=[(HashingVectorizer(analyzer='char_wb',ngram_range=(2,5),lowercase=False,n_features=2**18,alternate_sign=False,dtype=np.float32),1.),
       (HashingVectorizer(analyzer='word',ngram_range=(1,3),n_features=2**17,alternate_sign=False,dtype=np.float32),.75),
       (HashingVectorizer(analyzer='char',ngram_range=(2,5),lowercase=False,n_features=2**16,alternate_sign=False,dtype=np.float32),.40),
       (HashingVectorizer(analyzer='word',token_pattern=r'(?u)\S+',ngram_range=(1,4),n_features=2**15,alternate_sign=False,dtype=np.float32),.65),
       (HashingVectorizer(analyzer='word',token_pattern=r'(?u)\S+',ngram_range=(1,3),n_features=2**16,alternate_sign=False,dtype=np.float32),.70)]

def lexical(texts):
    texts=list(map(str,texts))
    ids=tok(texts,add_special_tokens=False,truncation=True,max_length=512,return_attention_mask=False)['input_ids']
    inputs=[texts,texts,[shape_text(t) for t in texts],[fw_text(t) for t in texts],[' '.join('t'+str(z) for z in a) for a in ids]]
    return sp.hstack([v.transform(x).multiply(w) for (v,w),x in zip(views,inputs)],format='csr',dtype=np.float32)

# Sample teacher-forced next-token statistics; no text generation or chat templates.
# Sixteen evenly spaced valid transitions per passage, bounded vocabulary projection.
STAT_SAMPLES=16
STAT_DIM=12
HEAD_CHUNK=32
FEATURE_VERSION='qwen3-causal-v1-s16'

def load_encoder():
    global enc
    if enc is None:
        enc=AutoModelForCausalLM.from_pretrained(str(ENC_PATH),local_files_only=True,trust_remote_code=False,attn_implementation='sdpa',torch_dtype=torch.float16).to(DEVICE).eval()
        for p in enc.parameters():p.requires_grad_(False)
    return enc

def release_encoder():
    global enc
    enc=None
    gc.collect();torch.cuda.empty_cache()

@torch.inference_mode()
def causal_stats(last, ids, attention, head):
    # Right padding; h[t] predicts actual input token t+1.
    rows=[]; positions=[]
    lengths=attention.sum(1).cpu().tolist()
    for i,n in enumerate(lengths):
        if n<2:continue
        pp=np.linspace(0,n-2,min(STAT_SAMPLES,n-1),dtype=int)
        rows.extend([i]*len(pp));positions.extend(pp.tolist())
    result=np.zeros((len(lengths),STAT_DIM),np.float32)
    if not rows:return result
    vals=[]
    for st in range(0,len(rows),HEAD_CHUNK):
        r=torch.tensor(rows[st:st+HEAD_CHUNK],device=last.device)
        t=torch.tensor(positions[st:st+HEAD_CHUNK],device=last.device)
        logits=head(last[r,t]).float()
        target=logits.gather(1,ids[r,t+1,None]).squeeze(1)
        lse=logits.logsumexp(1); prob=(logits-lse[:,None]).exp()
        nll=lse-target; entropy=lse-(prob*logits).sum(1)
        rank=(logits>target[:,None]).sum(1)+1
        top=logits.topk(2,dim=1).values
        vals.append(torch.stack([nll,entropy,rank.float().log(),(rank==1).float(),(top[:,0]-lse).exp(),top[:,0]-top[:,1]],dim=1).cpu().numpy())
        del logits,prob,target,lse,nll,entropy,rank,top
    v=np.concatenate(vals,axis=0); rr=np.asarray(rows)
    for i in range(len(lengths)):
        a=v[rr==i]
        if len(a):result[i]=np.r_[a.mean(0),a.std(0)]
    assert np.isfinite(result).all(),'Nonfinite causal features'
    return result

@torch.inference_mode()
def embed(texts):
    model=load_encoder()
    out=np.empty((len(texts),EMB_DIM),np.float16); st=0; bs=GPU_BATCH
    while st<len(texts):
        end=min(len(texts),st+bs)
        try:
            batch=tok(list(map(str,texts[st:end])),padding=True,truncation=True,max_length=MAX_TOKENS,return_tensors='pt',add_special_tokens=False)
            batch={k:v.to(DEVICE) for k,v in batch.items() if k in ('input_ids','attention_mask')}
            hs=model.model(**batch,output_hidden_states=True,return_dict=True,use_cache=False).hidden_states
            mask=batch['attention_mask'].unsqueeze(-1).float(); den=mask.sum(1).clamp_min(1)
            z=torch.cat([(hs[k].float()*mask).sum(1)/den for k in LAYERS],dim=1)
            stats=causal_stats(hs[-1],batch['input_ids'],batch['attention_mask'],model.get_output_embeddings())
            assert torch.isfinite(z).all() and z.abs().max()<65504, 'Nonfinite or overflowing encoder activations'
            out[st:end]=np.hstack([stats,z.cpu().numpy()]).astype(np.float16)
            del batch,hs,mask,den,z,stats;st=end
        except torch.cuda.OutOfMemoryError:
            if bs<=1:raise
            batch=None;hs=None;mask=None;den=None;z=None;stats=None
            gc.collect();torch.cuda.empty_cache();bs=max(1,bs//2)
            print('Reduced Qwen batch to',bs,flush=True)
    return out

def extract_dense(texts, tag):
    A=np.empty((len(texts),EMB_DIM),np.float16); S=[]
    start=time.time()
    for st in range(0,len(texts),512):
        sl=slice(st,min(st+512,len(texts))); t=texts[sl]; A[sl]=embed(t); S.append(extra_style(t))
        if st==0 or st//512%10==0: print(tag,'encoded',sl.stop,'/',len(texts),'elapsed min',round((time.time()-start)/60,2),flush=True)
    release_encoder()
    return A,np.hstack([np.concatenate(S,axis=0),A[:,:STAT_DIM].astype(np.float32)])

assert lexical(['One sentence.','Another sentence.']).shape[0]==2
assert embed(['One sentence.']).shape==(1,EMB_DIM)
release_encoder()
print('Qwen causal GPU and lexical smoke tests passed.',flush=True)

# ---- [9] code
# Expert training — common external rows + fold-specific official rows
# Pairs are hypotheses from previous development confusion analysis; no lockbox labels used.
PAIR_LABELS={
'Claude_GLM':list(classes[np.r_[family_cols['Claude'],family_cols['GLM']]]),
'GPT_Kimi':list(classes[np.r_[family_cols['GPT'],family_cols['Kimi']]]),
'GPT_Qwen':list(classes[np.r_[family_cols['GPT'],family_cols['Qwen']]]),
'Gemini37_38':['gemini-3.7-flash','gemini-3.8-flash'],
'GPT_luna_sol':['gpt-5.6-luna','gpt-5.6-sol'],
'GPT_sol_terra':['gpt-5.6-sol','gpt-5.6-terra'],
'Claude_opus':['claude-opus-4-6','claude-opus-4-8','claude-opus-5']}
TASKS={'main':np.arange(len(classes)),**{f:c for f,c in family_cols.items() if len(c)>1},**{k:np.sort([list(classes).index(x) for x in v]) for k,v in PAIR_LABELS.items()}}

def corpus_digest():
    h=hashlib.sha256()
    for a,b in zip(external.text,external.model):h.update((hashlib.sha256(str(a).encode()).hexdigest()+'|'+str(b)+'\n').encode())
    for a,b,c in zip(train_df.id,y,X):h.update((str(a)+'|'+str(b)+'|'+hashlib.sha256(str(c).encode()).hexdigest()+'\n').encode())
    return h.hexdigest()

if MODE!='INFERENCE':
    N_EXT=len(external); all_texts=np.concatenate([external.text.to_numpy(dtype=object),X]); all_y=np.searchsorted(classes,np.r_[external.model.to_numpy(dtype=str),y]);
    # Extract once, not once per fold. Cache only train features; never cache hidden test predictions.
    if MODE=='SUBMISSION':
        early=json.loads(sorted(ROOT.rglob('v37q_policy.json'))[0].read_text());assert early['corpus_sha']==corpus_digest() and early['encoder_sha']==ENC_SHA and early['max_tokens']==MAX_TOKENS and early['layers']==LAYERS,'Research policy/corpus/encoder mismatch.'
    CACHE_ID=hashlib.sha256(json.dumps([corpus_digest(),ENC_SHA,MAX_TOKENS,LAYERS,FEATURE_VERSION],sort_keys=True).encode()).hexdigest()
    cache_hits=sorted(ROOT.rglob('v37q_train_dense.npz'))
    assert len(cache_hits)<=1,'Attach only one training feature cache.'
    if cache_hits:
        with np.load(cache_hits[0],allow_pickle=False) as z:
            assert str(z['cache_id'].item())==CACHE_ID,'Dense feature cache does not match the corpus or encoder.'
            ALL_EMB=z['embedding'];ALL_STYLE=z['style']
        assert ALL_EMB.shape==(len(all_texts),EMB_DIM) and ALL_STYLE.shape[0]==len(all_texts)
        print('Reused verified training-only dense features.',flush=True)
    else:
        ALL_EMB,ALL_STYLE=extract_dense(all_texts,'corpus')
        if MODE=='RESEARCH' and SAVE_DENSE_CACHE:
            np.savez(OUT/'v37q_train_dense.npz',cache_id=CACHE_ID,embedding=ALL_EMB,style=ALL_STYLE)
            print('Training-only dense cache saved for final fitting.',flush=True)
    # Store bounded sparse shards. A deterministic initial shuffle mixes sources/classes.
    shard_order=np.random.default_rng(SEED).permutation(len(all_texts)); shards=[]
    for st in range(0,len(shard_order),BATCH):
        ii=shard_order[st:st+BATCH]; p=CACHE/f'lex_{st//BATCH:04d}.npz'
        sp.save_npz(p,lexical(all_texts[ii]),compressed=False); shards.append((p,ii))
        if st//BATCH%60==0:print('Lexical cache:',min(st+BATCH,len(all_texts)),'/',len(all_texts),flush=True)
    emb_scaler=StandardScaler()
    for st in range(0,N_EXT,4096):emb_scaler.partial_fit(ALL_EMB[st:min(st+4096,N_EXT)].astype(np.float32))
    print('Cached dense:',ALL_EMB.shape,'style:',ALL_STYLE.shape,'shards:',len(shards),flush=True)

def weights_for(labels,indices):
    counts=np.bincount(labels,minlength=len(classes)); w=len(labels)/(len(classes)*np.maximum(counts[labels],1))
    return (w*np.where(indices>=N_EXT,OFFICIAL_WEIGHT_MULTIPLIER,1)).astype(np.float32)

def train_lex(official_idx,tag):
    allowed=np.ones(len(all_y),bool);allowed[N_EXT:]=False;allowed[N_EXT+official_idx]=True
    fit_idx=np.flatnonzero(allowed); W=np.zeros(len(all_y),np.float32);W[fit_idx]=weights_for(all_y[fit_idx],fit_idx)
    models={k:SGDClassifier(loss='log_loss',alpha=8e-6,average=True,random_state=SEED+j) for j,k in enumerate(TASKS)}
    for ep in range(EPOCHS):
        for j in np.random.default_rng(SEED+ep).permutation(len(shards)):
            p,ii=shards[j]; ft=sp.load_npz(p); labels=all_y[ii]
            for k,cols in TASKS.items():
                sel=allowed[ii]&np.isin(labels,cols)
                if sel.any():models[k].partial_fit(ft[sel],labels[sel],classes=cols,sample_weight=W[ii[sel]])
        print(tag,'lexical epoch',ep+1,flush=True)
    return models

def neural_tensor(a):return torch.as_tensor(np.clip(emb_scaler.transform(a.astype(np.float32)),-8,8),device=DEVICE,dtype=torch.float32)

def train_neural(ii,tag):
    # A supervised linear head per task. All heads reuse cached multi-layer representations.
    models={k:torch.nn.Linear(EMB_DIM,len(cols)).to(DEVICE) for k,cols in TASKS.items()}
    torch.manual_seed(SEED)
    for m in models.values():m.reset_parameters()
    opts={k:torch.optim.AdamW(m.parameters(),lr=0.002,weight_decay=.02) for k,m in models.items()}
    w=weights_for(all_y[ii],ii); w_lookup=np.zeros(len(all_y),np.float32); w_lookup[ii]=w
    for ep in range(NEURAL_EPOCHS):
        order=np.random.default_rng(SEED+ep).permutation(ii)
        for st in range(0,len(order),1024):
            ix=order[st:st+1024]; z=neural_tensor(ALL_EMB[ix]); lab=all_y[ix]
            for k,cols in TASKS.items():
                mask=np.isin(lab,cols)
                if not mask.any():continue
                sel=torch.as_tensor(mask,device=DEVICE); target=torch.as_tensor(np.searchsorted(cols,lab[mask]),device=DEVICE,dtype=torch.long)
                ww=torch.as_tensor(w_lookup[ix[mask]],device=DEVICE); opt=opts[k];opt.zero_grad(set_to_none=True)
                loss=(torch.nn.functional.cross_entropy(models[k](z[sel]),target,reduction='none')*ww).mean();loss.backward();opt.step()
        print(tag,'neural epoch',ep+1,flush=True)
    return {k:{n:v.detach().cpu().numpy() for n,v in m.state_dict().items()} for k,m in models.items()}

# Blind local-neighbor residuals: only within the relevant partition; no quota and no true prompt IDs.
# Train this optional view only on official rows, and make it independently rejectable by calibration.
def relative_features(E,S):
    E=E.astype(np.float32); Z=E[:,-HIDDEN_SIZE:]; Z=normalize(Z)
    out=np.zeros_like(E); rstyle=np.zeros_like(S); confidence=np.zeros((len(E),1),np.float32)
    if len(E)>1:
        z=torch.from_numpy(Z).to(DEVICE); k=min(5,len(E)-1)
        for st in range(0,len(E),256):
            end=min(st+256,len(E)); sim=z[st:end]@z.T;sim[torch.arange(end-st,device=DEVICE),torch.arange(st,end,device=DEVICE)]=-2
            v,j=sim.topk(k,dim=1); v=v.cpu().numpy(); j=j.cpu().numpy()
            for i in range(end-st):
                use=v[i]>=.93
                if use.sum()>=2:
                    near=j[i,use]; out[st+i]=E[st+i]-E[near].mean(0);rstyle[st+i]=S[st+i]-S[near].mean(0);confidence[st+i]=v[i,use].mean()
        del z
    return np.hstack([E,out,S,rstyle,confidence]).astype(np.float32)

def fit_new(official_idx,tag):
    ii=np.r_[np.arange(N_EXT),N_EXT+official_idx]; lex=train_lex(official_idx,tag); neural=train_neural(ii,tag)
    cat=CatBoostClassifier(iterations=CAT_ITER,depth=6,learning_rate=.12,loss_function='MultiClass',task_type='GPU',devices='0',random_seed=SEED,verbose=100,allow_writing_files=False)
    cat.fit(ALL_STYLE[ii],all_y[ii],sample_weight=weights_for(all_y[ii],ii)); assert np.array_equal(cat.classes_.astype(int),TASKS['main'])
    relative=None
    if USE_RELATIVE:
        from sklearn.pipeline import make_pipeline
        rel=relative_features(ALL_EMB[N_EXT+official_idx],ALL_STYLE[N_EXT+official_idx]); relative=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000))
        relative.fit(rel,all_y[N_EXT+official_idx]);assert np.array_equal(relative.classes_,TASKS['main'])
    return dict(lex=lex,neural=neural,cat=cat,relative=relative)

@torch.inference_mode()
def predict_new(model,texts,E=None,S=None):
    if E is None:E,S=extract_dense(texts,'predict')
    pred={k:np.empty((len(texts),len(cols)),np.float32) for k,cols in TASKS.items()}; neu={k:np.empty_like(a) for k,a in pred.items()}
    params={k:(torch.as_tensor(m['weight'],device=DEVICE),torch.as_tensor(m['bias'],device=DEVICE)) for k,m in model['neural'].items()}
    for st in range(0,len(texts),BATCH):
        sl=slice(st,min(st+BATCH,len(texts))); ft=lexical(texts[sl]); z=neural_tensor(E[sl])
        for k in TASKS:
            pred[k][sl]=model['lex'][k].predict_proba(ft)
            w,b=params[k];neu[k][sl]=torch.softmax(z@w.T+b,dim=1).cpu().numpy()
    cat=model['cat'].predict_proba(S).astype(np.float32)
    rel=model['relative'].predict_proba(relative_features(E,S)).astype(np.float32) if model['relative'] is not None else np.zeros_like(cat)
    return {'lex':pred,'neural':neu,'cat':cat,'relative':rel}

# ---- [10] code
# Adaptive probability fusion; preserves exact incumbent when all new weights are zero.
def unit(P):
    P=np.maximum(P,1e-9);return P/P.sum(1,keepdims=True)
def incumbent(p31,p36,s36):return refined_predictions(.5*p31+.5*p36,s36,.25)

def compose(inc,d,pol):
    # Primary 18-class engine: family-specific interpolation, followed by normalization.
    main=unit((1-pol['neural']-pol['cat']-pol['relative'])*d['lex']['main']+pol['neural']*d['neural']['main']+pol['cat']*d['cat']+pol['relative']*d['relative'])
    P=inc.copy()
    for f,cols in family_cols.items():
        a=pol['beta'][f];P[:,cols]=(1-a)*inc[:,cols]+a*main[:,cols]
    P=unit(P)
    # Within-family experts preserve family mass. Pair corrections preserve subset mass.
    for k in TASKS:
        if k=='main':continue
        cols=TASKS[k]; a=pol['alpha'].get(k,0.)
        if a==0:continue
        mass=P[:,cols].sum(1,keepdims=True);cond=unit(P[:,cols]); q=unit((1-pol['neural_specialist'])*d['lex'][k]+pol['neural_specialist']*d['neural'][k])
        # Only intervene if the candidate subset is plausible; stronger correction on uncertain decisions.
        top=np.sort(cond,axis=1); gap=top[:,-1]-top[:,-2];gate=(mass[:,0]>=.15)*np.clip(1-gap,0,1)
        w=(a*gate)[:,None];P[:,cols]=mass*((1-w)*cond+w*q)
    return unit(P)

def default_policy(beta=0.):return dict(neural=.35,cat=.15,relative=0.,neural_specialist=.5,beta={f:beta for f in FAMILIES},alpha={k:0. for k in TASKS if k!='main'})

def select_policy(inc,d,truth,idx):
    import copy
    # Predeclared low-dimensional global candidates; then bounded coordinate search with shrinkage.
    D={k:({j:a[idx] for j,a in v.items()} if isinstance(v,dict) else v[idx]) for k,v in d.items()}; I=inc[idx]; T=truth[idx]
    def score(p):
        pp=compose(I,D,p); ba=balanced_accuracy_score(T,pp.argmax(1));
        # Penalize departure from global beta/zero correction, stabilize on small development set.
        b=np.array(list(p['beta'].values())); a=np.array(list(p['alpha'].values())); return ba-.006*np.mean((b-b.mean())**2)-.003*np.mean(a*a)
    choices=[]
    for beta in (0.,.25,.5,.75,1.):
        for n,c,r in [(0.,0.,0.),(.35,.15,0.),(.65,.10,0.),(.35,.15,.15)]:
            if r and not USE_RELATIVE:continue
            p=default_policy(beta);p.update(neural=n,cat=c,relative=r);choices.append(p)
    best=max(choices,key=score); val=score(best)
    for name,keys,grid in [('beta',list(FAMILIES),(0.,.25,.5,.75,1.)),('alpha',list(best['alpha']),(0.,.25,.5))]:
        for k in keys:
            for a in grid:
                p=copy.deepcopy(best);p[name][k]=a;v=score(p)
                if v>val+1e-6:best,val=p,v
    return best

def write_submission(P):
    assert P.shape==(len(test_df),18) and np.isfinite(P).all() and np.allclose(P.sum(1),1,atol=1e-3)
    df=pd.DataFrame({'id':test_df.id.to_numpy(),'model':classes[P.argmax(1)]});assert df.id.is_unique and df.notna().all().all()
    if (comp/'sample_submission.parquet').exists():assert list(df.columns)==list(pd.read_parquet(comp/'sample_submission.parquet').columns)
    df.to_parquet('/kaggle/working/submission.parquet',index=False);print('SUBMISSION:',len(df),'rows',flush=True)

def unique_input(name):
    hits=sorted(ROOT.rglob(name));assert len(hits)==1,f'Attach exactly one {name}: {hits}';return hits[0]

def corpus_digest():
    h=hashlib.sha256()
    for a,b in zip(external.text,external.model):h.update((hashlib.sha256(str(a).encode()).hexdigest()+'|'+str(b)+'\n').encode())
    for a,b,c in zip(train_df.id,y,X):h.update((str(a)+'|'+str(b)+'|'+hashlib.sha256(str(c).encode()).hexdigest()+'\n').encode())
    return h.hexdigest()

# ---- [11] code
# Original final-fit V3.7 inference. Do not write a submission until all three C1T passes complete.
assert MODE=='INFERENCE' and classes.tolist()==labels38
bundle=joblib.load(bundle_path38)  # only your original trusted final-training output
meta=bundle['meta']
assert meta==policy38, 'Final bundle metadata differs from B5 research policy; stop and inspect.'
assert meta['feature_version']==FEATURE_VERSION
assert meta['classes']==classes.tolist() and meta['encoder_sha']==ENC_SHA and meta['max_tokens']==MAX_TOKENS and meta['layers']==LAYERS
assert meta['relative']==USE_RELATIVE and meta['epochs']==EPOCHS and meta['neural_epochs']==NEURAL_EPOCHS and meta['cat_iter']==CAT_ITER and meta['batch']==BATCH and meta['seed']==SEED
pol=meta['policy']; test_text=test_df.text.fillna('').astype(str).to_numpy()
assert len(test_text)>0 and test_df.id.is_unique and test_df.id.notna().all()
old=bundle['old'];main=bundle['main'];spec=bundle['spec'];model=bundle['new'];style_scaler=bundle['style_scaler'];emb_scaler=bundle['emb_scaler']
p=predict_v31(old,test_text);q,r=predict_system(main,spec,test_text);I=incumbent(p,q,r);D=predict_new(model,test_text);P37=compose(I,D,pol)
def valid38(p,n):
    p=np.asarray(p,dtype=np.float64)
    assert p.shape==(n,18) and np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-3)
    return p/p.sum(1,keepdims=True)
P37=valid38(P37,len(test_df))
print('V3.7 INFERENCE COMPLETE:',len(P37),'rows',flush=True)
del bundle,old,main,spec,model,p,q,r,I,D
release_encoder();gc.collect();torch.cuda.empty_cache()

# ---- [12] code
# Exact C1T native LoRA architecture from successful SPMD training.
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, __version__ as tv
TARGETS = ('q_proj','k_proj','v_proj','o_proj')

class NativeLoRALinear(nn.Module):
    def __init__(self, base, rank, alpha, dropout=0.05):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
    def forward(self, x):
        # BF16 matmuls, FP32 master adapter parameters and optimizer state.
        y = self.base(x)
        z = F.linear(self.dropout(x).to(y.dtype), self.lora_A.to(y.dtype))
        z = F.linear(z, self.lora_B.to(y.dtype))
        return y + z * self.scale

class Classifier(nn.Module):
    def __init__(self, backbone, rank, classes, seed):
        super().__init__()
        self.backbone = backbone.requires_grad_(False)
        torch.manual_seed(seed)
        selected = [(n,m) for n,m in backbone.named_modules()
                    if n.rsplit('.',1)[-1] in TARGETS and isinstance(m, nn.Linear)]
        assert len(selected) == 4 * backbone.config.num_hidden_layers == 144
        for n,m in selected:
            parent,_,leaf = n.rpartition('.')
            setattr(backbone.get_submodule(parent),leaf,NativeLoRALinear(m,rank,2*rank))
        self.score = nn.Linear(backbone.config.hidden_size, classes, bias=False, dtype=torch.float32)
        nn.init.normal_(self.score.weight, mean=0.0, std=backbone.config.initializer_range)
        self.backbone.config.use_cache = False
    def forward(self, ids, mask, positions, causal):
        # Right padding cannot influence earlier real tokens under causal attention.
        # Explicit 4D mask bypasses dynamic 2D-mask construction in Transformers.
        h = self.backbone(input_ids=ids, attention_mask=causal, position_ids=positions,
                          use_cache=False, return_dict=True).last_hidden_state
        last = mask.sum(-1).long().clamp(min=1)-1
        pooled = torch.gather(h,1,last[:,None,None].expand(-1,1,h.shape[-1])).squeeze(1)
        return self.score(pooled.float())


# T4 does not have native BF16 tensor cores. Use FP16 on T4 and verify parity against TPU.
# On an Ampere-or-newer GPU use BF16, matching training precision.
DTYPE38=torch.bfloat16 if torch.cuda.get_device_capability(0)[0]>=8 else torch.float16
kw38=dict(local_files_only=True,trust_remote_code=False,attn_implementation='eager',low_cpu_mem_usage=True)
kw38['dtype' if int(tv.split('.')[0])>=5 else 'torch_dtype']=DTYPE38
base38=AutoModel.from_pretrained(str(BASE_DIR),**kw38)
assert base38.config.model_type=='qwen3' and base38.config.num_hidden_layers==36
assert not getattr(base38.config,'use_sliding_window',False)
model38=Classifier(base38,16,18,3803).to(DEVICE).eval(); del base38
named38={k:p for k,p in model38.named_parameters() if p.requires_grad}
assert len(named38)==289 and sum(p.numel() for p in named38.values())==11842560
assert all(p.dtype==torch.float32 for p in named38.values())
tok38=AutoTokenizer.from_pretrained(str(BASE_DIR),local_files_only=True,trust_remote_code=False)
tok38.padding_side='right';tok38.truncation_side='right'
if tok38.pad_token_id is None:tok38.pad_token=tok38.eos_token
seq38=192; pos38=torch.arange(seq38,device=DEVICE).unsqueeze(0)
causal38=torch.zeros((seq38,seq38),dtype=DTYPE38,device=DEVICE).masked_fill(torch.arange(seq38,device=DEVICE)[None,:]>torch.arange(seq38,device=DEVICE)[:,None],torch.finfo(DTYPE38).min)[None,None,:,:]
@torch.inference_mode()
def load_adapter38(path):
    state=torch.load(path,map_location='cpu',weights_only=True)
    assert set(state)==set(named38)
    for k,p in named38.items():
        assert state[k].shape==p.shape and state[k].dtype==p.dtype and torch.isfinite(state[k]).all().item(),k
        p.copy_(state[k])
    del state
@torch.inference_mode()
def predict38(texts):
    out=np.empty((len(texts),18),np.float32);start=0;bs=8
    while start<len(texts):
        end=min(start+bs,len(texts))
        try:
            t=tok38(list(map(str,texts[start:end])),padding='max_length',truncation=True,max_length=seq38,add_special_tokens=False,return_tensors='pt')
            ids=t['input_ids'].to(DEVICE);mask=t['attention_mask'].to(DEVICE)
            assert ids.shape==mask.shape==(end-start,seq38) and (mask.sum(1)>0).all().item()
            assert not (mask[:,1:]>mask[:,:-1]).any().item()
            logits=model38(ids,mask,pos38,causal38)
            assert torch.isfinite(logits).all().item(), 'Nonfinite GPU logits; do not submit.'
            out[start:end]=logits.float().softmax(-1).cpu().numpy();start=end
            if start==len(texts) or start%512==0:print('C1T scored',start,'/',len(texts),flush=True)
            del t,ids,mask,logits
        except torch.cuda.OutOfMemoryError:
            if bs<=1:raise
            t=ids=mask=logits=None;gc.collect();torch.cuda.empty_cache();bs=max(1,bs//2)
            print('Reduced C1T inference batch to',bs,flush=True)
    return valid38(out,len(texts))
# Fixed engineering tolerances, not tuned using the leaderboard. Check each entire saved fold.
# These are cross-device reproduction diagnostics, not independent evaluation of the final-fit ensemble.
parity38=[]; PC1T=np.zeros_like(P37,dtype=np.float64)
for f in range(3):
    run=runs38[f]; assert sha38(run['path'])==run['adapter_sha256']
    load_adapter38(run['path'])
    print('GPU parity for fold',f,'dtype',DTYPE38,flush=True)
    gpu=predict38(run['ref'].text.to_numpy()); cpu=run['prob']
    agree=float(np.mean(gpu.argmax(1)==cpu.argmax(1))); mae=float(np.abs(gpu-cpu).mean())
    ba=float(balanced_accuracy_score(run['ref'].label,np.asarray(labels38)[gpu.argmax(1)]))
    row=dict(fold=f,top1_agreement=agree,mean_absolute_probability_error=mae,gpu_BA=ba,tpu_BA=EXPECTED_BA[f],adapter_sha256=run['adapter_sha256'])
    print('GPU PARITY',row,flush=True);parity38.append(row)
    assert agree>=.95 and mae<=.01 and abs(ba-EXPECTED_BA[f])<=.02, ('Cross-device parity failed; inspect before submitting',row)
    PC1T+=predict38(test_text)/3
PC1T=valid38(PC1T,len(test_df))
print('ALL THREE C1T ADAPTERS SCORED',len(PC1T),'rows',flush=True)
del model38,named38;gc.collect();torch.cuda.empty_cache()

# ---- [13] code
# Frozen deployment weights. No optimization on test rows, no holdout score.
P38=valid38(.7*P37+.3*PC1T,len(test_df))
sub=pd.DataFrame({'id':test_df.id.to_numpy(),'model':np.asarray(labels38)[P38.argmax(1)]})
assert list(sub.columns)==['id','model'] and len(sub)==len(test_df)
assert sub.id.is_unique and sub.notna().all().all() and set(sub.model)<=set(labels38)
assert np.array_equal(sub.id.to_numpy(),test_df.id.to_numpy())
if (comp/'sample_submission.parquet').exists():
    sample=pd.read_parquet(comp/'sample_submission.parquet')
    assert list(sample.columns)==list(sub.columns)
    # The visible Kaggle sample can be replaced during hidden rerun; check IDs if same size.
    if len(sample)==len(sub):
        assert sample.id.is_unique and set(sample.id)==set(sub.id)
        sub=sub.set_index('id').loc[sample.id].reset_index()
    else: print('Sample row count differs from actual test; using actual test IDs.',flush=True)
report38=dict(stage='v38_core_inference',rows=len(sub),weights={'v37':.7,'c1t_fold0':.1,'c1t_fold1':.1,'c1t_fold2':.1},base_sha256=EXPECTED_BASE,policy_sha256=EXPECTED_POLICY,plan_sha256=sha38(plan_path),gpu_dtype=str(DTYPE38),gpu_parity=parity38,protected_evaluated=False,independent_final_validation=False,development_oof_reference=plan38['development_pooled_BA'])
# Write diagnostics first, submission last. Never silently fall back to V3.7.
(OUT38/'inference_report.json').write_text(json.dumps(report38,indent=2))
path38=Path('/kaggle/working/submission.parquet');tmp38=path38.with_name('submission.tmp.parquet')
sub.to_parquet(tmp38,index=False); pd.testing.assert_frame_equal(pd.read_parquet(tmp38),sub)
tmp38.replace(path38)
print('V3.8 SUBMISSION READY:',len(sub),'rows',path38,flush=True)
print('GPU parity passed for all three adapters. No protected evaluation claimed.',flush=True)

