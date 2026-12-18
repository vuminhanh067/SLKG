import os
OUTDIR=os.environ.get("OUT_DIR","../results")+"/"
import numpy as np, pandas as pd, json, sys
from collections import Counter
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
import os
D=os.environ.get('KG4SL_DATA','../KG4SL/data')+'/'
out={}
kgt=pd.read_csv(D+'kg_triplet.csv')
kgt.columns=['a','r','b']
rc=kgt['r'].value_counts()
out['kg_triplet_total']=int(len(kgt)); out['kg_rel_counts']=rc.to_dict()
sl=np.load(D+'sl2id.npy').astype(int)
ent=pd.read_csv(D+'entity2id.txt',sep='\t')  # a=orig, b=new
new2orig=dict(zip(ent['b'],ent['a']))
names=pd.read_csv(D+'dbid2name.csv')
orig2name=dict(zip(names['_id'],names['name']))
def nm(i): return str(orig2name.get(new2orig.get(i),i))
pos=sl[sl[:,2]==1]; neg=sl[sl[:,2]==0]
out['pos']=len(pos); out['neg']=len(neg)
genes=np.unique(sl[:,:2]); out['genes_all']=len(genes)
out['genes_pos']=len(np.unique(pos[:,:2])); out['genes_neg']=len(np.unique(neg[:,:2]))
dp=Counter(pos[:,0].tolist()+pos[:,1].tolist()); dn=Counter(neg[:,0].tolist()+neg[:,1].tolist())
d=np.array(list(dp.values()))
out['pos_deg']={'max':int(d.max()),'median':float(np.median(d)),'mean':float(d.mean()),'deg1_frac':float((d==1).mean()),'top10pct_share':float(np.sort(d)[::-1][:len(d)//10].sum()/d.sum())}
out['top_hubs']=[(nm(g),c) for g,c in dp.most_common(10)]
dnv=np.array(list(dn.values())); out['neg_deg']={'max':int(dnv.max()),'median':float(np.median(dnv)),'mean':float(dnv.mean())}
# dup pairs / symmetric
pp=set(map(tuple,np.sort(pos[:,:2],1))); out['pos_unique_unordered']=len(pp)
nn=set(map(tuple,np.sort(neg[:,:2],1))); out['neg_unique_unordered']=len(nn); out['pos_neg_overlap']=len(pp&nn)
# split like notebook
idx=np.arange(len(sl)); dev,test=next(ShuffleSplit(1,test_size=0.2,random_state=43).split(idx))
devp=sl[dev]; tr,va=train_test_split(np.arange(len(devp)),test_size=0.2,random_state=43,stratify=devp[:,2])
train=devp[tr]; testp=sl[test]
tg=set(np.unique(train[:,:2])); 
both=np.mean([(a in tg) and (b in tg) for a,b in testp[:,:2]])
out['test_pairs_both_genes_in_train']=float(both)
# degree baseline: score = deg_pos_train(a)+deg_pos_train(b)
dtr=Counter(train[train[:,2]==1][:,0].tolist()+train[train[:,2]==1][:,1].tolist())
s=np.array([dtr.get(a,0)+dtr.get(b,0) for a,b in testp[:,:2]])
s2=np.array([np.log1p(dtr.get(a,0))*np.log1p(dtr.get(b,0)) for a,b in testp[:,:2]])
out['degree_baseline_test']={'AUC_sum':float(roc_auc_score(testp[:,2],s)),'AP_sum':float(average_precision_score(testp[:,2],s)),'AUC_prod':float(roc_auc_score(testp[:,2],s2))}
# also negative-degree aware
dtn=Counter(train[train[:,2]==0][:,0].tolist()+train[train[:,2]==0][:,1].tolist())
s3=np.array([ (dtr.get(a,0)-dtn.get(a,0))+(dtr.get(b,0)-dtn.get(b,0)) for a,b in testp[:,:2]])
out['degree_baseline_test']['AUC_posminusneg']=float(roc_auc_score(testp[:,2],s3))
# gene-level: fraction of genes that appear only in pos / only neg
gp=set(np.unique(pos[:,:2])); gn=set(np.unique(neg[:,:2]))
out['genes_only_pos']=len(gp-gn); out['genes_only_neg']=len(gn-gp)
# name set for overlap
out['_gene_names']=sorted({nm(g) for g in genes})
out['_pos_pairs_names']=sorted({tuple(sorted((nm(a),nm(b)))) for a,b in pos[:,:2]})
json.dump(out,open(OUTDIR+"kg4sl_stats.json",'w'),default=str)
for k,v in out.items():
    if not k.startswith('_'): print(k,':',v)
