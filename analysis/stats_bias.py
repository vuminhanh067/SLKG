import os
OUTDIR=os.environ.get("OUT_DIR","../results")+"/"
import numpy as np, json
import os
D=os.environ.get('KG4SL_DATA','../KG4SL/data')+'/'
kg=np.load(D+'kg2id.npy').astype(np.int64); sl=np.load(D+'sl2id.npy').astype(np.int64)
n=int(max(kg[:,0].max(),kg[:,2].max())+1)
deg=np.bincount(np.concatenate([kg[:,0],kg[:,2]]),minlength=n)
GO={0,1,6,8}
m=np.isin(kg[:,1],list(GO)); godeg=np.bincount(kg[m,0],minlength=n)
pos=sl[sl[:,2]==1]; neg=sl[sl[:,2]==0]
o={}
for nm,arr in [('pos',pos),('neg',neg)]:
    a,b=arr[:,0],arr[:,1]
    o[nm]={'kg_deg_pairmean':float(np.mean((deg[a]+deg[b])/2)),'kg_deg_median':float(np.median((deg[a]+deg[b])/2)),
           'go_terms_pairmean':float(np.mean((godeg[a]+godeg[b])/2)),'go_terms_median':float(np.median((godeg[a]+godeg[b])/2))}
from sklearn.metrics import roc_auc_score
y=sl[:,2]; s=godeg[sl[:,0]]+godeg[sl[:,1]]; s2=deg[sl[:,0]]+deg[sl[:,1]]
o['AUC_go_count_only']=float(roc_auc_score(y,s)); o['AUC_kg_degree_only']=float(roc_auc_score(y,s2))
# entity count of full triplet file
import pandas as pd
t=pd.read_csv(D+'kg_triplet.csv'); t.columns=['a','r','b']
o['entities_full_kg']=int(len(set(t.a)|set(t.b)))
o['entities_kg2id']=n
print(json.dumps(o,indent=1)); json.dump(o,open(OUTDIR+'bias_stats.json','w'))
