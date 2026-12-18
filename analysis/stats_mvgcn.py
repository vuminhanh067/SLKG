import os
OUTDIR=os.environ.get("OUT_DIR","../results")+"/"
import numpy as np, pandas as pd, json
from collections import Counter
D=os.environ.get('MVGCN_DATA','../MVGCNiSL_AUG/MVGCNiSL/data')+'/'
out={}
kg=json.load(open(OUTDIR+"kg4sl_stats.json"))
kg_genes=set(kg['_gene_names']); kg_pos=set(tuple(x) for x in kg['_pos_pairs_names'])
bg=pd.read_csv(D+'BIOGRID-9606.csv',index_col=0)
out['biogrid_total']=len(bg); out['biogrid_types']=bg['Experimental System Type'].value_counts().to_dict()
phys=bg[bg['Experimental System Type']=='physical']; gen=bg[bg['Experimental System Type']!='physical']
ce=pd.read_csv(D+'coexpression_exp_0.5.csv'); cs=pd.read_csv(D+'coexpression_ess_0.2.csv')
out['coexp_edges']=len(ce); out['coess_edges']=len(cs)
def und(df,a,b):
    s=set(); 
    for x,y in zip(df[a],df[b]):
        if x!=y: s.add(tuple(sorted((x,y))))
    return s
G={'PPI-physical':und(phys,'Official Symbol Interactor A','Official Symbol Interactor B'),
   'PPI-genetic':und(gen,'Official Symbol Interactor A','Official Symbol Interactor B'),
   'co-exp':und(ce,'gene1','gene2'),'co-ess':und(cs,'gene1','gene2')}
res={}
for cell in ['K562','Jurkat']:
    r={}
    df=pd.read_csv(D+f'{cell}_GI_scores.csv')
    genes=set(df.gene1)|set(df.gene2)
    r['genes']=len(genes); r['pairs']=len(df)
    r['gi_desc']={k:float(v) for k,v in df.GI_scores.describe(percentiles=[.01,.05,.5,.95]).items()}
    for t in [-2,-3,-4,-5]: r[f'SL_le_{t}']=int((df.GI_scores<=t).sum())
    r['nan']=int(df.GI_scores.isna().sum())
    pos=df[df.GI_scores<=-3]
    r['pos_rate']=len(pos)/len(df)
    dp=Counter(list(pos.gene1)+list(pos.gene2))
    d=np.array([dp.get(g,0) for g in genes])
    r['sl_deg']={'genes_with_SL':int((d>0).sum()),'max':int(d.max()),'median_nonzero':float(np.median(d[d>0])),'zero_frac':float((d==0).mean())}
    r['top_hubs']=dp.most_common(8)
    pp={tuple(sorted(x)) for x in zip(pos.gene1,pos.gene2)}
    r['_pp']=pp; r['_genes']=genes
    r['genes_in_kg4sl']=len(genes&kg_genes)
    r['sl_pairs_in_synlethdb']=len(pp&kg_pos)
    allp={tuple(sorted(x)) for x in zip(df.gene1,df.gene2)}
    r['all_pairs_in_synlethdb_pos']=len(allp&kg_pos)
    # expressed genes filter
    ex=pd.read_table(D+f'cellline_feats/{cell}_exp.txt',names=['gene','value'],sep=' ')
    kept=set(ex[ex.value>0].gene)
    r['expressed_genes_total']=len(kept); r['screen_genes_expressed']=len(genes&kept)
    gstats={}
    nodes=set(genes)
    for name,E in G.items():
        Ek={e for e in E if e[0] in kept and e[1] in kept}
        if name=='PPI-genetic':
            Ek=Ek-{tuple(sorted(x)) for x in pp}
        nodes|={g for e in Ek for g in e}
        cov=len({g for e in Ek for g in e}&genes)
        within=len({e for e in Ek if e[0] in genes and e[1] in genes})
        sl_overlap=len(Ek & pp)
        gstats[name]={'edges_after_filter':len(Ek),'screen_genes_covered':cov,'edges_within_screen':within,'SLpos_pairs_also_edge':sl_overlap}
    r['graphs']=gstats; r['total_nodes']=len(nodes)
    # omics coverage
    om={}
    for f in ['exp','mut','cnv','ess']:
        t=pd.read_table(D+f'cellline_feats/{cell}_{f}.txt',names=['gene','value'],sep=' ')
        om[f]={'rows':len(t),'screen_cov':len(set(t.gene)&genes)}
    r['omics']=om
    # transE coverage
    p={'K562':'TransEdata/kg_embed/common_genes_K562_MVGCNiSL_embeding.csv','Jurkat':'TransEdata/Jurkat/common_genes_Jurkat_MVGCNiSL_embeding.csv'}[cell]
    tg=set(pd.read_csv(D+p).unique_genes); r['transE_genes']=len(tg); r['transE_cov_screen']=len(tg&genes)
    # split like code
    np.random.seed(5959); idx=list(range(len(df))); np.random.shuffle(idx)
    n=len(idx); tr=idx[:int(n*.7)]; va=idx[int(n*.7):int(n*.8)]; te=idx[int(n*.8):]
    lab=(df.GI_scores<=-3).values
    r['split']={'train':len(tr),'val':len(va),'test':len(te),'pos_train':int(lab[tr].sum()),'pos_val':int(lab[va].sum()),'pos_test':int(lab[te].sum())}
    res[cell]=r
k,j=res['K562'],res['Jurkat']
out['shared_genes']=len(k['_genes']&j['_genes']); out['shared_SL_pairs']=len(k['_pp']&j['_pp'])
for c in res:
    for kk in ['_pp','_genes']: res[c].pop(kk)
out['cells']=res
json.dump(out,open(OUTDIR+'mvgcn_stats.json','w'),indent=1,default=str)
print(json.dumps(out,indent=1,default=str))
