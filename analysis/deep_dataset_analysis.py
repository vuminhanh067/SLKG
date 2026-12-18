"""Phân tích sâu dataset của 4 mô hình: KG4SL, KG4SL mở rộng, MVGCN-iSL, T-MGSLP.
Biến môi trường: KG4SL_DATA, MVGCN_DATA, OUT_DIR (mặc định ../results)."""
import os, json, itertools
import numpy as np, pandas as pd, networkx as nx
from collections import Counter, defaultdict
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import roc_auc_score
from sklearn.decomposition import PCA
from sklearn.model_selection import ShuffleSplit, train_test_split

KD = os.environ.get("KG4SL_DATA", "../KG4SL/data") + "/"
MD = os.environ.get("MVGCN_DATA", "../MVGCNiSL_AUG/MVGCNiSL/data") + "/"
OUT = os.environ.get("OUT_DIR", "../results") + "/"
R = {}

# =========================== A. KG4SL ===========================
A = {}
kgt = pd.read_csv(KD + "kg_triplet.csv"); kgt.columns = ["a", "r", "b"]
TYPES = {"G": "Gen", "BP": "Quá trình sinh học", "CC": "Thành phần tế bào", "MF": "Chức năng phân tử", "PW": "Pathway",
         "D": "Bệnh", "S": "Triệu chứng", "A": "Mô giải phẫu", "C": "Hợp chất", "SE": "Tác dụng phụ", "PC": "Nhóm dược lý"}
REL = {"GpBP": ("G", "BP"), "GiG": ("G", "G"), "GpCC": ("G", "CC"), "GpMF": ("G", "MF"), "GpPW": ("G", "PW"), "GrG": ("G", "G"),
       "GsG": ("G", "G"), "GcG": ("G", "G"), "GsrG": ("G", "G"), "DaG": ("D", "G"), "DpS": ("D", "S"), "DlA": ("D", "A"),
       "DrD": ("D", "D"), "CcSE": ("C", "SE"), "CbG": ("C", "G"), "CuG": ("C", "G"), "CdG": ("C", "G"), "CrC": ("C", "C"),
       "CtD": ("C", "D"), "PCiC": ("PC", "C"), "AeG": ("A", "G"), "GnsG": ("G", "G"), "CpD": ("C", "D"), "AdG": ("A", "G"),
       "AuG": ("A", "G"), "DuG": ("D", "G"), "DdG": ("D", "G")}
ents = defaultdict(set)
for rname, g in kgt.groupby("r"):
    ht, tt = REL[rname.split("_")[1]]
    ents[ht].update(g.a.values); ents[tt].update(g.b.values)
A["entities_by_type"] = {TYPES[k]: len(v) for k, v in sorted(ents.items(), key=lambda x: -len(x[1]))}

kg = np.load(KD + "kg2id.npy").astype(np.int64); sl = np.load(KD + "sl2id.npy").astype(np.int64)
n = int(max(kg[:, 0].max(), kg[:, 2].max(), sl[:, :2].max()) + 1)
rc = Counter(kg[:, 1].tolist()); assert rc[1] == 619712, "relation id 1 must be GpBP"

# map new ids -> names (old ids sorted, minus 1, 14, 24)
old = [i for i in range(27) if i not in (1, 14, 24)]
rel_old = pd.read_csv(KD + "relation2id.csv").set_index("id")["type"].to_dict()
NEW = {new: rel_old[o].split("_")[1] for new, o in enumerate(old)}
ID = {v: k for k, v in NEW.items()}
pos = sl[sl[:, 2] == 1]; neg = sl[sl[:, 2] == 0]
genes = np.unique(sl[:, :2])

# gene sets per relation
def sets_for(rid, head_is_gene=True):
    m = kg[:, 1] == rid; s = defaultdict(set)
    if head_is_gene:
        for h, t in kg[m][:, [0, 2]]: s[h].add(t)
    else:
        for h, t in kg[m][:, [0, 2]]: s[t].add(h)
    return s
GO = {k: sets_for(ID["Gp" + k]) for k in ["CC", "BP", "MF", "PW"]}
ppi = defaultdict(set)
for h, t in kg[kg[:, 1] == ID["GiG"]][:, [0, 2]]:
    if h != t: ppi[h].add(t); ppi[t].add(h)
expr = {k: sets_for(ID[k], head_is_gene=False) for k in ["AeG", "AuG", "AdG", "DuG", "DdG"]}

# SL graph structure (positives)
G = nx.Graph(); G.add_edges_from(map(tuple, pos[:, :2]))
comps = sorted(nx.connected_components(G), key=len, reverse=True)
dp = Counter(pos[:, :2].ravel().tolist())
top10 = set(g for g, _ in dp.most_common(10)); TOP1 = set(g for g, _ in dp.most_common(len(dp) // 100))
A["sl_graph"] = {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "components": len(comps),
                 "largest_component": len(comps[0]), "avg_clustering": round(nx.average_clustering(G), 4),
                 "pairs_touching_top10_genes": round(float(np.mean([(a in top10) or (b in top10) for a, b in pos[:, :2]])), 4),
                 "pairs_touching_top1pct_genes": round(float(np.mean([(a in TOP1) or (b in TOP1) for a, b in pos[:, :2]])), 4)}

# split C1/C2/C3 (same split as notebook)
idx = np.arange(len(sl)); dev, test = next(ShuffleSplit(1, test_size=0.2, random_state=43).split(idx))
devp = sl[dev]; tr, va = train_test_split(np.arange(len(devp)), test_size=0.2, random_state=43, stratify=devp[:, 2])
train = devp[tr]; testp = sl[test]
tg = set(np.unique(train[:, :2]))
seen = np.array([(a in tg) + (b in tg) for a, b in testp[:, :2]])
A["test_scenarios"] = {"C1_both_seen": int((seen == 2).sum()), "C2_one_seen": int((seen == 1).sum()), "C3_none_seen": int((seen == 0).sum())}
tpg = set(np.unique(train[train[:, 2] == 1][:, :2]))
seenp = np.array([(a in tpg) + (b in tpg) for a, b in testp[:, :2]])
A["test_positive_genes_seen_as_SL_in_train"] = {"both": int((seenp == 2).sum()), "one": int((seenp == 1).sum()), "none": int((seenp == 0).sum())}

# coverage + bias correlation
kgdeg = np.bincount(np.concatenate([kg[:, 0], kg[:, 2]]), minlength=n)
gl = list(dp.keys())
A["spearman_KGdegree_vs_SLdegree"] = round(spearmanr([kgdeg[g] for g in gl], [dp[g] for g in gl]).correlation, 3)
A["spearman_GOterms_vs_SLdegree"] = round(spearmanr([sum(len(GO[k].get(g, ())) for k in GO) for g in gl], [dp[g] for g in gl]).correlation, 3)
A["genes_no_kg_edge"] = int(sum(kgdeg[g] == 0 for g in genes))

# single-feature AUC (whole labelled set; features use no labels)
def jac(s1, s2):
    u = len(s1 | s2); return len(s1 & s2) / u if u else 0.0
y = sl[:, 2]; P = sl[:, :2]
feat = {}
for k in GO:
    feat[f"Jaccard GO-{k}"] = [jac(GO[k].get(a, set()), GO[k].get(b, set())) for a, b in P]
    feat[f"Số term {k} chung"] = [len(GO[k].get(a, set()) & GO[k].get(b, set())) for a, b in P]
feat["Cạnh PPI trực tiếp"] = [float(b in ppi.get(a, ())) for a, b in P]
feat["Jaccard hàng xóm PPI"] = [jac(ppi.get(a, set()), ppi.get(b, set())) for a, b in P]
def evec(g):
    return set(("e", t) for t in expr["AeG"].get(g, ())) | set(("u", t) for t in expr["AuG"].get(g, ())) | set(("d", t) for t in expr["AdG"].get(g, ())) \
        | set(("du", t) for t in expr["DuG"].get(g, ())) | set(("dd", t) for t in expr["DdG"].get(g, ()))
EV = {g: evec(g) for g in genes}
feat["Jaccard expression"] = [jac(EV[a], EV[b]) for a, b in P]
feat["Tổng số term GO của 2 gen"] = [sum(len(GO[k].get(a, ())) + len(GO[k].get(b, ())) for k in GO) for a, b in P]
feat["Tổng bậc PPI của 2 gen"] = [len(ppi.get(a, ())) + len(ppi.get(b, ())) for a, b in P]
A["single_feature_AUC"] = {k: round(roc_auc_score(y, v), 4) for k, v in feat.items()}

# B. inputs of the extension (derived from KG)
Bx = {}
sg = set(genes.tolist())
pdeg = np.array([len(ppi.get(g, ())) for g in genes])
Bx["ppi"] = {"genes_with_edge": int((pdeg > 0).sum()), "median_degree": float(np.median(pdeg[pdeg > 0])), "max_degree": int(pdeg.max()),
             "share_neighbors_truncated_at_32": round(float((pdeg > 32).mean()), 4)}
Bx["go_terms_per_gene"] = {k: {"median": float(np.median([len(GO[k].get(g, ())) for g in genes])), "genes_zero": int(sum(len(GO[k].get(g, ())) == 0 for g in genes))} for k in GO}
kgn = np.array([kgdeg[g] for g in genes])
Bx["kg_neighbors_truncated_at_64"] = round(float((kgn > 64).mean()), 4)
Bx["kg_degree_median_SL_genes"] = float(np.median(kgn))
ev = np.array([len(EV[g]) for g in genes])
Bx["expression_nonzero_of_530"] = {"median": float(np.median(ev)), "zero_genes": int((ev == 0).sum())}
R["A_kg4sl"] = A; R["B_extension"] = Bx

# =========================== C. MVGCN-iSL ===========================
Cc = {}
gi = {c: pd.read_csv(MD + f"{c}_GI_scores.csv") for c in ["K562", "Jurkat"]}
def key(df): return {tuple(sorted(x)): v for x, v in zip(zip(df.gene1, df.gene2), df.GI_scores)}
kk, jj = key(gi["K562"]), key(gi["Jurkat"])
shared = sorted(set(kk) & set(jj))
a = np.array([kk[p] for p in shared]); b = np.array([jj[p] for p in shared])
Cc["shared_pairs"] = len(shared)
Cc["GI_corr_K562_Jurkat"] = {"pearson": round(pearsonr(a, b)[0], 3), "spearman": round(spearmanr(a, b).correlation, 3)}
Cc["SL_agreement_shared_pairs"] = {"both": int(((a <= -3) & (b <= -3)).sum()), "only_K562": int(((a <= -3) & (b > -3)).sum()), "only_Jurkat": int(((a > -3) & (b <= -3)).sum())}

bg = pd.read_csv(MD + "BIOGRID-9606.csv", index_col=0)
def edges(df, c1, c2): return {tuple(sorted(x)) for x in zip(df[c1], df[c2]) if x[0] != x[1]}
EG = {"PPI vật lý": edges(bg[bg["Experimental System Type"] == "physical"], "Official Symbol Interactor A", "Official Symbol Interactor B"),
      "Tương tác di truyền": edges(bg[bg["Experimental System Type"] != "physical"], "Official Symbol Interactor A", "Official Symbol Interactor B"),
      "Đồng biểu hiện": edges(pd.read_csv(MD + "coexpression_exp_0.5.csv"), "gene1", "gene2"),
      "Đồng thiết yếu": edges(pd.read_csv(MD + "coexpression_ess_0.2.csv"), "gene1", "gene2")}
for cell, df in gi.items():
    r = {}
    ex = pd.read_table(MD + f"cellline_feats/{cell}_exp.txt", names=["gene", "value"], sep=" "); kept = set(ex[ex.value > 0].gene)
    pairs = [tuple(sorted(x)) for x in zip(df.gene1, df.gene2)]; yl = (df.GI_scores <= -3).values
    enr = {}
    for name, E in EG.items():
        Ek = {e for e in E if e[0] in kept and e[1] in kept}
        has = np.array([p in Ek for p in pairs])
        n1 = has.sum(); rate_in = yl[has].mean() if n1 else 0; rate_out = yl[~has].mean()
        enr[name] = {"library_pairs_with_edge": int(n1), "SL_rate_with_edge": round(float(rate_in), 4), "SL_rate_without": round(float(rate_out), 4),
                     "enrichment": round(float(rate_in / rate_out), 2) if rate_out else None, "AUC_edge_only": round(roc_auc_score(yl, has.astype(float)), 4)}
    r["graph_edge_enrichment"] = enr
    PS = set(pairs); sets = {k: E & PS for k, E in EG.items()}
    names = list(sets); jm = {}
    for x, z in itertools.combinations(names, 2):
        u = len(sets[x] | sets[z]); jm[f"{x} ~ {z}"] = round(len(sets[x] & sets[z]) / u, 3) if u else 0
    r["graph_overlap_jaccard_library_pairs"] = jm
    sld = Counter(); [sld.update(p) for p, l in zip(pairs, yl) if l]
    lib = sorted(set(df.gene1) | set(df.gene2))
    om = {}
    for f in ["exp", "cnv", "ess"]:
        t = pd.read_table(MD + f"cellline_feats/{cell}_{f}.txt", names=["gene", "value"], sep=" ").drop_duplicates("gene").set_index("gene")["value"]
        gs = [g for g in lib if g in t.index]
        om[f] = round(spearmanr([t[g] for g in gs], [sld.get(g, 0) for g in gs]).correlation, 3)
    r["spearman_omics_vs_SLdegree"] = om
    # split scenario (code: novel_pair, seed 5959)
    np.random.seed(5959); idx = list(range(len(df))); np.random.shuffle(idx)
    nn = len(idx); trn = idx[:int(nn * .7)]; tst = idx[int(nn * .8):]
    tpos = Counter(); [tpos.update(pairs[i]) for i in trn if yl[i]]
    tp = [pairs[i] for i in tst if yl[i]]
    r["test_SL_pairs_genes_with_train_SL"] = {"both": sum((tpos[a] > 0) and (tpos[b] > 0) for a, b in tp), "one": sum((tpos[a] > 0) != (tpos[b] > 0) for a, b in tp), "none": sum((tpos[a] == 0) and (tpos[b] == 0) for a, b in tp)}
    Cc[cell] = r
R["C_mvgcn"] = Cc

# =========================== D. T-MGSLP ===========================
Dd = {}
E400 = np.load(MD + "TransEdata/kg_embed/kg_TransE_l2_entity.npy")
Dd["transe_shape"] = list(E400.shape)
for cell, gfile, efile in [("K562", "TransEdata/kg_embed/common_genes_K562_MVGCNiSL_embeding.csv", "TransEdata/kg_embed/embeding_sort/common_genes_embedding_128_sorted.npy"),
                           ("Jurkat", "TransEdata/Jurkat/common_genes_Jurkat_MVGCNiSL_embeding.csv", "TransEdata/Jurkat/common_genes_embedding_128_sorted.npy")]:
    r = {}
    gl_ = sorted(pd.read_csv(MD + gfile).unique_genes)
    emb = np.load(MD + efile); r["genes"] = len(gl_); assert emb.shape[0] == len(gl_)
    df = gi[cell]; yl = (df.GI_scores <= -3).values
    ix = {g: i for i, g in enumerate(gl_)}
    m = np.array([(a in ix) and (b in ix) for a, b in zip(df.gene1, df.gene2)])
    r["labelled_pairs_with_both_embeddings"] = {"pairs": int(m.sum()), "of": len(df), "SL_covered": int(yl[m].sum()), "SL_total": int(yl.sum())}
    def cos_auc(Em):
        nrm = Em / (np.linalg.norm(Em, axis=1, keepdims=True) + 1e-9)
        s = np.array([nrm[ix[a]] @ nrm[ix[b]] for a, b in zip(df.gene1[m], df.gene2[m])])
        return round(roc_auc_score(yl[m], s), 4)
    r["AUC_cosine_raw"] = cos_auc(emb)
    rng = np.random.default_rng(0); mu = emb.mean(0)
    for rate in [0.4, 0.8, 1.0]:
        aug = emb.copy(); k = int(rate * emb.shape[1])
        for i in range(len(aug)):
            d_ = rng.choice(emb.shape[1], k, replace=False); aug[i, d_] = mu[d_]
        r[f"AUC_cosine_aug{int(rate * 100)}"] = cos_auc(aug) if rate < 1 else 0.5
    # nodes with features vs total
    r["nodes_total"] = R.get("_nodes", {}).get(cell)
    Dd[cell] = r
# PCA variance (Jurkat genes, re-fit from 400-d)
ent = pd.read_csv(MD + "TransEdata/kg_embed/entities.tsv", sep="\t", header=None, names=["idx", "kgid"])
idm = pd.read_csv(MD + "TransEdata/kg_embed/id_mapping.csv")
Dd["entities_tsv_columns"] = list(idm.columns)
# KG popularity vs cell-line SL hubs
kgname = pd.read_csv(KD + "dbid2name.csv"); e2 = pd.read_csv(KD + "entity2id.txt", sep="\t")
name2new = {}
orig2name = dict(zip(kgname["_id"], kgname["name"]))
for o_, nw in zip(e2["a"], e2["b"]):
    nm = orig2name.get(o_)
    if isinstance(nm, str): name2new.setdefault(nm, nw)
for cell, df in gi.items():
    yl = (df.GI_scores <= -3).values; sld = Counter(); [sld.update((a, b)) for a, b, l in zip(df.gene1, df.gene2, yl) if l]
    lib = sorted(set(df.gene1) | set(df.gene2)); gs = [g for g in lib if g in name2new and name2new[g] < len(kgdeg)]
    Dd[cell]["spearman_KGdegree_vs_cellSLdegree"] = round(spearmanr([kgdeg[name2new[g]] for g in gs], [sld.get(g, 0) for g in gs]).correlation, 3)
    gl2 = [g for g in gs if name2new[g] in dp]
    Dd[cell]["spearman_SynLethDBdegree_vs_cellSLdegree"] = round(spearmanr([dp.get(name2new[g], 0) for g in gs], [sld.get(g, 0) for g in gs]).correlation, 3)
R["D_tmgslp"] = Dd
json.dump(R, open(OUT + "deep_dataset_analysis.json", "w"), ensure_ascii=False, indent=1, default=int)
print(json.dumps(R, ensure_ascii=False, indent=1, default=int))
