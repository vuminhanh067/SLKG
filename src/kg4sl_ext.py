#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KG4SL mở rộng (PyTorch): KG + PPI + Gene expression + Gene Ontology + đặc trưng cặp SL×GO + fusion 2 tầng.

Script này được tách từ notebook KG4SL_PyTorch_PPI_Expr_GO_Fusion.ipynb (chạy trên Colab) để chạy được
bằng dòng lệnh. Logic mô hình, dữ liệu và split giữ nguyên notebook.

Ví dụ:
    python src/kg4sl_ext.py --project-dir ./KG4SL                 # mô hình đầy đủ
    python src/kg4sl_ext.py --project-dir ./KG4SL --ablations     # + 6 cấu hình ablation
    python src/kg4sl_ext.py --project-dir ./KG4SL --smoke         # chạy thử nhanh trên CPU (1 epoch, dữ liệu nhỏ)
"""
import argparse
import matplotlib
matplotlib.use("Agg")

_parser = argparse.ArgumentParser(description="KG4SL mở rộng – huấn luyện và ablation")
_parser.add_argument("--project-dir", default="./KG4SL", help="thư mục chứa repo KG4SL gốc (tự clone nếu chưa có)")
_parser.add_argument("--epochs", type=int, default=30)
_parser.add_argument("--ablations", action="store_true", help="chạy thêm 6 cấu hình ablation")
_parser.add_argument("--smoke", action="store_true", help="chạy thử: 1 epoch, 3.000/600/600 cặp train/val/test")
_parser.add_argument("--fusion", choices=["mlp", "dot"], default="mlp")
for _flag in ["ppi", "expression", "go", "pair-features"]:
    _parser.add_argument(f"--no-{_flag}", action="store_true", help=f"tắt nhánh {_flag}")
ARGS = _parser.parse_args()

# ===== CELL 2 =====
import os, sys, json, time, math, random, hashlib, shutil, subprocess, warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.metrics import roc_auc_score, f1_score, average_precision_score
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)

SEED = 555
def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
set_seed()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Python:", sys.version.split()[0], "| PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

CONFIG = {
    # --- phần gốc KG4SL ---
    "embedding_dim": 256,
    "neighbor_sample_size": 64,
    "n_hop": 1,
    "batch_size": 512,
    "epochs": ARGS.epochs,
    "learning_rate": 2e-3,
    "l2_weight": 0.0039,
    "dropout": 0.0,                 # dropout trong SumAggregator (giữ như bản gốc)
    "early_stopping_patience": 5,
    "threshold": 0.5,
    "num_workers": 0,
    "quick_run": ARGS.smoke,        # True = chạy 1 epoch để thử nhanh
    # --- phần mở rộng ---
    "use_kg": True,                 # nhánh KG attention (bản gốc)
    "use_ppi": not ARGS.no_ppi,                # nhánh đồ thị PPI
    "use_expression": not ARGS.no_expression,         # biểu diễn gen (expression)
    "use_go": not ARGS.no_go,                 # embedding GO
    "use_pair_features": not ARGS.no_pair_features,      # đặc trưng cặp gen SL x GO / PPI / expression
    "fusion": ARGS.fusion,                # "mlp" = fusion nâng cao, "dot" = tích vô hướng như bản gốc
    "fusion_residual_dot": True,    # cộng thêm tích vô hướng vào logit của MLP
    "gene_graph_relations": ["GiG"],# quan hệ dùng làm mạng gen-gen: GiG = PPI; thêm "GrG","GcG" nếu muốn
    "ppi_neighbor_sample_size": 32,
    "go_dim": 64,
    "expr_hidden": 256,
    "fusion_hidden": 512,
    "fusion_dropout": 0.3,
    "weight_decay": 1e-5,           # chỉ áp dụng cho các module mới
    "external_expression_csv": None # ví dụ "/content/expression.csv" (xem Bước 7)
}
if CONFIG["quick_run"]:
    CONFIG["epochs"] = 1
print(json.dumps(CONFIG, indent=2))

# ===== CELL 4 =====
PROJECT_DIR = Path(ARGS.project_dir).resolve()
TEMP_REPO_DIR = PROJECT_DIR.parent / (PROJECT_DIR.name + "_temp")
PYTORCH_DIR = PROJECT_DIR / "pytorch_version"
REPO_URL = "https://github.com/JieZheng-ShanghaiTech/KG4SL.git"

repo_ready = (PROJECT_DIR / "src").is_dir() and (PROJECT_DIR / "data").is_dir()
if not repo_ready:
    if TEMP_REPO_DIR.exists():
        shutil.rmtree(TEMP_REPO_DIR)
    print("Cloning original KG4SL repository...")
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(TEMP_REPO_DIR)], check=True)
    PROJECT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copytree(TEMP_REPO_DIR, PROJECT_DIR, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".git"))
    shutil.rmtree(TEMP_REPO_DIR, ignore_errors=True)
else:
    print("Original repository found; skip cloning.")

for folder in ["models", "checkpoints", "outputs", "cache", "logs"]:
    (PYTORCH_DIR / folder).mkdir(parents=True, exist_ok=True)
print("Project:", PROJECT_DIR)
print("PyTorch workspace:", PYTORCH_DIR)

# ===== CELL 6 =====
DATA_DIR = PROJECT_DIR / "data"
required_files = ["kg2id.npy", "sl2id.npy", "entity2id.txt", "dbid2name.csv", "relation2id.csv"]
for name in required_files:
    p = DATA_DIR / name
    print(("FOUND  " if p.exists() else "MISSING"), p)
missing = [n for n in required_files if not (DATA_DIR / n).exists()]
assert not missing, "Thiếu file: " + ", ".join(missing)
print("Dataset check: PASSED")

# ===== CELL 8 =====
kg = np.load(DATA_DIR / "kg2id.npy").astype(np.int64)
sl = np.load(DATA_DIR / "sl2id.npy").astype(np.int64)
assert kg.ndim == 2 and kg.shape[1] == 3 and sl.ndim == 2 and sl.shape[1] == 3

n_entity = int(max(kg[:, 0].max(), kg[:, 2].max()) + 1)
n_relation = int(kg[:, 1].max() + 1)
assert sl[:, :2].max() < n_entity and set(np.unique(sl[:, 2])).issubset({0, 1})

# ID quan hệ trong kg2id.npy -> viết tắt kiểu Hetionet
KG_REL = {"GpCC": 0, "GpBP": 1, "AeG": 2, "GrG": 3, "GiG": 4, "DaG": 5, "GpMF": 6,
          "GcG": 7, "GpPW": 8, "DuG": 9, "AuG": 12, "DdG": 17, "AdG": 23}
EXPECTED = {"GpCC": 97652, "GpBP": 619712, "AeG": 617175, "GrG": 267302, "GiG": 147638,
            "GpMF": 110042, "GpPW": 57441, "DuG": 7730, "AuG": 26, "DdG": 7616, "AdG": 31}
rel_counts = np.bincount(kg[:, 1], minlength=n_relation)
for k, expected in EXPECTED.items():
    assert rel_counts[KG_REL[k]] == expected, f"Ánh xạ quan hệ {k} không khớp dữ liệu: {rel_counts[KG_REL[k]]} != {expected}"

print("KG:", kg.shape, "| SL pairs:", sl.shape)
print("Entities:", n_entity, "| Relations:", n_relation)
print("Labels:", dict(zip(*np.unique(sl[:, 2], return_counts=True))))
print("Triple theo loại quan hệ dùng trong notebook:")
for k, rid in KG_REL.items():
    print(f"  {k:5s} (id {rid:2d}): {rel_counts[rid]:7d}")
print("Data validation: PASSED")

# ===== CELL 10 =====
CACHE_DIR = PYTORCH_DIR / "cache"
ADJ_ENTITY_PATH = CACHE_DIR / "adj_entity.npy"
ADJ_RELATION_PATH = CACHE_DIR / "adj_relation.npy"
CACHE_META_PATH = CACHE_DIR / "adjacency_metadata.json"
NEIGHBORS = CONFIG["neighbor_sample_size"]

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

cache_meta = {"kg_sha256": sha256_file(DATA_DIR / "kg2id.npy"), "n_entity": n_entity,
              "n_relation": n_relation, "neighbor_sample_size": NEIGHBORS,
              "seed": SEED, "graph_direction": "undirected"}

def valid_adjacency_cache():
    if not all(p.exists() for p in [ADJ_ENTITY_PATH, ADJ_RELATION_PATH, CACHE_META_PATH]):
        return False
    try:
        if json.loads(CACHE_META_PATH.read_text()) != cache_meta:
            return False
        ae = np.load(ADJ_ENTITY_PATH, mmap_mode="r"); ar = np.load(ADJ_RELATION_PATH, mmap_mode="r")
        return ae.shape == (n_entity, NEIGHBORS) and ar.shape == (n_entity, NEIGHBORS)
    except Exception:
        return False

if valid_adjacency_cache():
    print("Loading valid adjacency cache...")
    adj_entity_np = np.load(ADJ_ENTITY_PATH); adj_relation_np = np.load(ADJ_RELATION_PATH)
else:
    print("Building adjacency from KG triples...")
    kg_dict = {i: [] for i in range(n_entity)}
    for h, r, t in kg:
        kg_dict[int(h)].append((int(t), int(r)))
        kg_dict[int(t)].append((int(h), int(r)))
    adj_entity_np = np.zeros((n_entity, NEIGHBORS), dtype=np.int64)
    adj_relation_np = np.zeros((n_entity, NEIGHBORS), dtype=np.int64)
    np.random.seed(SEED)
    for entity_id in range(n_entity):
        neighbors = kg_dict[entity_id]
        if not neighbors:
            raise ValueError(f"Entity {entity_id} has no neighbors.")
        chosen = np.random.choice(len(neighbors), size=NEIGHBORS, replace=len(neighbors) < NEIGHBORS)
        sampled = [neighbors[i] for i in chosen]
        adj_entity_np[entity_id] = [x[0] for x in sampled]
        adj_relation_np[entity_id] = [x[1] for x in sampled]
    tmp_e, tmp_r = str(ADJ_ENTITY_PATH) + ".tmp.npy", str(ADJ_RELATION_PATH) + ".tmp.npy"
    np.save(tmp_e, adj_entity_np); np.save(tmp_r, adj_relation_np)
    os.replace(tmp_e, ADJ_ENTITY_PATH); os.replace(tmp_r, ADJ_RELATION_PATH)
    CACHE_META_PATH.write_text(json.dumps(cache_meta, indent=2))
    del kg_dict                                   # giải phóng RAM
    print("Adjacency cache saved.")

assert adj_entity_np.max() < n_entity and adj_relation_np.max() < n_relation
adj_entity = torch.from_numpy(adj_entity_np.copy()).long()
adj_relation = torch.from_numpy(adj_relation_np.copy()).long()
sl_tensor = torch.from_numpy(sl).long()
print("adj_entity:", tuple(adj_entity.shape), "| adj_relation:", tuple(adj_relation.shape))

# ===== CELL 12 =====
graph_rel_ids = [KG_REL[k] for k in CONFIG["gene_graph_relations"]]
edges = kg[np.isin(kg[:, 1], graph_rel_ids)][:, [0, 2]]
und = np.concatenate([edges, edges[:, ::-1]], axis=0)
und = und[und[:, 0] != und[:, 1]]
und = np.unique(und, axis=0)

PPI_CSR = sp.csr_matrix((np.ones(len(und), dtype=np.float32), (und[:, 0], und[:, 1])), shape=(n_entity, n_entity))
PPI_CSR.data[:] = 1.0
ppi_degree = np.diff(PPI_CSR.indptr)

K_PPI = CONFIG["ppi_neighbor_sample_size"]
rng = np.random.RandomState(SEED)
ppi_adj_np = np.zeros((n_entity, K_PPI), dtype=np.int64)
for i in range(n_entity):
    nb = PPI_CSR.indices[PPI_CSR.indptr[i]:PPI_CSR.indptr[i + 1]]
    if len(nb) == 0:
        ppi_adj_np[i] = i                                   # self-loop
    else:
        ppi_adj_np[i] = rng.choice(nb, size=K_PPI, replace=len(nb) < K_PPI)
ppi_adj = torch.from_numpy(ppi_adj_np).long()

sl_genes = np.unique(sl[:, :2])
print("Gene graph relations:", CONFIG["gene_graph_relations"])
print("Undirected edges:", len(und) // 2, "| entities with edges:", int((ppi_degree > 0).sum()))
print("SL genes có cạnh PPI:", int((ppi_degree[sl_genes] > 0).sum()), "/", len(sl_genes))
print("ppi_adj:", tuple(ppi_adj.shape))

# ===== CELL 14 =====
def head_tail(rel_key):
    rows = kg[kg[:, 1] == KG_REL[rel_key]]
    return rows[:, 0], rows[:, 2]

anat_ids = np.unique(np.concatenate([head_tail("AeG")[0], head_tail("AuG")[0], head_tail("AdG")[0]]))
dis_ids = np.unique(np.concatenate([head_tail("DuG")[0], head_tail("DdG")[0]]))
anat_index = {int(x): i for i, x in enumerate(anat_ids)}
dis_index = {int(x): i for i, x in enumerate(dis_ids)}
A, Dn = len(anat_ids), len(dis_ids)

expr_np = np.zeros((n_entity, 2 * A + Dn), dtype=np.float32)
def fill(rel_key, block, index, value):
    h, t = head_tail(rel_key)
    cols = np.array([index[int(x)] for x in h]) + block
    expr_np[t, cols] = value
fill("AeG", 0, anat_index, 1.0)
fill("AuG", A, anat_index, 1.0);  fill("AdG", A, anat_index, -1.0)
fill("DuG", 2 * A, dis_index, 1.0); fill("DdG", 2 * A, dis_index, -1.0)
print(f"KG expression features: anatomy={A}, disease={Dn}, dim={expr_np.shape[1]}")

ext_path = CONFIG["external_expression_csv"]
if ext_path:
    ent_map = pd.read_csv(DATA_DIR / "entity2id.txt", sep="\t")
    orig2ent = dict(zip(ent_map["a"], ent_map["b"]))
    names = pd.read_csv(DATA_DIR / "dbid2name.csv")
    name2ents = {}
    for orig_id, nm in zip(names["_id"], names["name"]):
        if orig_id in orig2ent:
            name2ents.setdefault(str(nm).upper(), []).append(int(orig2ent[orig_id]))
    ext = pd.read_csv(ext_path, index_col=0)
    ext.index = ext.index.astype(str).str.upper()
    ext = ((ext - ext.mean()) / (ext.std() + 1e-6)).fillna(0.0)
    ext_np = np.zeros((n_entity, ext.shape[1]), dtype=np.float32)
    matched = 0
    for symbol, row in zip(ext.index, ext.values):
        for e in name2ents.get(symbol, []):
            ext_np[e] = row; matched += 1
    expr_np = np.concatenate([expr_np, ext_np], axis=1)
    print(f"External expression: {ext.shape[1]} cột, khớp {matched} entity | tổng dim = {expr_np.shape[1]}")

expr_matrix = torch.from_numpy(expr_np)
print("Gene có expression khác 0 (trong các gen SL):", int((np.abs(expr_np[sl_genes]).sum(1) > 0).sum()), "/", len(sl_genes))

# ===== CELL 16 =====
GO_GROUPS = [("CC", "GpCC"), ("BP", "GpBP"), ("MF", "GpMF"), ("PW", "GpPW")]
go_csr, go_idx, go_off, go_sizes = {}, [], [], []
for name, key in GO_GROUPS:
    heads, terms = head_tail(key)
    uniq, inv = np.unique(terms, return_inverse=True)
    M = sp.csr_matrix((np.ones(len(heads), dtype=np.float32), (heads, inv)), shape=(n_entity, len(uniq)))
    M.data[:] = 1.0
    M.sum_duplicates(); M.data[:] = 1.0
    go_csr[name] = M
    go_idx.append(torch.from_numpy(M.indices.astype(np.int64)))
    go_off.append(torch.from_numpy(M.indptr[:-1].astype(np.int64)))
    go_sizes.append(len(uniq))
    genes_with = int((np.diff(M.indptr)[sl_genes] > 0).sum())
    print(f"{name}: {len(uniq):5d} term | {M.nnz:7d} liên kết | SL genes có term: {genes_with}/{len(sl_genes)}")

# ===== CELL 18 =====
indices = np.arange(len(sl))
dev_idx, test_idx = next(ShuffleSplit(n_splits=1, test_size=0.2, random_state=43).split(indices))
dev_pairs = sl[dev_idx]
tr_loc, va_loc = train_test_split(np.arange(len(dev_pairs)), test_size=0.2, random_state=43, stratify=dev_pairs[:, 2])
train_idx, val_idx = dev_idx[tr_loc], dev_idx[va_loc]
print("Train:", len(train_idx), "| Validation:", len(val_idx), "| Test:", len(test_idx))
if ARGS.smoke:   # chỉ để kiểm tra mã chạy được; số liệu không có ý nghĩa
    _rs = np.random.RandomState(0)
    train_idx = _rs.choice(train_idx, 3000, replace=False)
    val_idx = _rs.choice(val_idx, 600, replace=False)
    test_idx = _rs.choice(test_idx, 600, replace=False)
    print("[smoke] Train:", len(train_idx), "| Validation:", len(val_idx), "| Test:", len(test_idx))

pa, pb = sl[:, 0], sl[:, 1]

def overlap(M, a, b):
    inter = np.asarray(M[a].multiply(M[b]).sum(1)).ravel()
    deg = np.asarray(M.sum(1)).ravel()
    union = deg[a] + deg[b] - inter
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0), inter

feat_cols, feat_names = [], []
for name, _ in GO_GROUPS:
    jac, inter = overlap(go_csr[name], pa, pb)
    feat_cols += [jac, np.log1p(inter)]
    feat_names += [f"go_{name}_jaccard", f"go_{name}_log_shared"]
ppi_direct = np.asarray(PPI_CSR[pa, pb]).ravel()
ppi_jac, _ = overlap(PPI_CSR, pa, pb)
cos = np.zeros(len(sl))
for s in range(0, len(sl), 10000):
    xa, xb = expr_np[pa[s:s+10000]], expr_np[pb[s:s+10000]]
    cos[s:s+10000] = (xa * xb).sum(1) / (np.linalg.norm(xa, axis=1) * np.linalg.norm(xb, axis=1) + 1e-8)
feat_cols += [ppi_direct, ppi_jac, cos]
feat_names += ["ppi_direct", "ppi_shared_neighbor_jaccard", "expression_cosine"]

pair_raw = np.stack(feat_cols, axis=1).astype(np.float32)
mu, sd = pair_raw[train_idx].mean(0), pair_raw[train_idx].std(0)
pair_features = torch.from_numpy((pair_raw - mu) / np.maximum(sd, 1e-6))
print("Pair features:", tuple(pair_features.shape))
print(pd.DataFrame({"feature": feat_names, "mean(raw)": pair_raw.mean(0).round(4),
                    "mean(pos)": pair_raw[sl[:, 2] == 1].mean(0).round(4),
                    "mean(neg)": pair_raw[sl[:, 2] == 0].mean(0).round(4)}).to_string(index=False))

# ===== CELL 20 =====
def relation_attention(neighbor_vectors, neighbor_relations, query_embedding):
    query = query_embedding.unsqueeze(1)
    scores = torch.mean(query * neighbor_relations, dim=-1)
    weights = torch.softmax(scores, dim=-1)
    aggregated = torch.mean(weights.unsqueeze(-1) * neighbor_vectors, dim=1)
    return aggregated, weights

class SumAggregator(nn.Module):
    def __init__(self, dim, dropout=0.0, activation="tanh"):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim, dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        nn.init.xavier_uniform_(self.weight)
        self.dropout = nn.Dropout(dropout)
        self.activation = activation

    def forward(self, self_vectors, neighbor_vectors, neighbor_relations, query_embedding):
        neighbor_agg, attention = relation_attention(neighbor_vectors, neighbor_relations, query_embedding)
        out = torch.matmul(self.dropout(self_vectors + neighbor_agg), self.weight) + self.bias
        out = torch.tanh(out) if self.activation == "tanh" else (torch.relu(out) if self.activation == "relu" else out)
        return out, attention

B_, N_, D_ = 4, NEIGHBORS, CONFIG["embedding_dim"]
_o, _a = relation_attention(torch.randn(B_, N_, D_), torch.randn(B_, N_, D_), torch.randn(B_, D_))
assert _o.shape == (B_, D_) and torch.allclose(_a.sum(1), torch.ones(B_), atol=1e-5)
print("Relation attention + SumAggregator: PASSED")

# ===== CELL 22 =====
class PPIAggregator(nn.Module):
    def __init__(self, dim, dropout=0.0):
        super().__init__()
        self.key = nn.Linear(dim, dim, bias=False)
        self.out = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(dim)

    def forward(self, self_vec, neighbor_vecs, query):
        scores = (self.key(neighbor_vecs) * query.unsqueeze(1)).sum(-1) / self.scale   # [B,K]
        weights = torch.softmax(scores, dim=-1)
        agg = (weights.unsqueeze(-1) * neighbor_vecs).sum(1)
        return torch.tanh(self.out(self.dropout(self_vec + agg))), weights

_p = PPIAggregator(D_)
_po, _pw = _p(torch.randn(B_, D_), torch.randn(B_, CONFIG["ppi_neighbor_sample_size"], D_), torch.randn(B_, D_))
assert _po.shape == (B_, D_) and torch.allclose(_pw.sum(1), torch.ones(B_), atol=1e-5)
print("PPIAggregator: PASSED")

# ===== CELL 24 =====
class ExpressionEncoder(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, out_dim), nn.Tanh())
    def forward(self, x):
        return self.net(x)

class GOEncoder(nn.Module):
    def __init__(self, group_sizes, go_dim, out_dim, dropout):
        super().__init__()
        self.bags = nn.ModuleList([nn.EmbeddingBag(n, go_dim, mode="mean") for n in group_sizes])
        for bag in self.bags:
            nn.init.normal_(bag.weight, std=0.1)
        self.proj = nn.Sequential(nn.Linear(len(group_sizes) * go_dim, out_dim), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(out_dim, out_dim), nn.Tanh())
    def all_bags(self, idx_list, off_list):
        return torch.cat([bag(i, o) for bag, i, o in zip(self.bags, idx_list, off_list)], dim=-1)
    def forward(self, ids, all_bags):
        return self.proj(all_bags[ids])

_e = ExpressionEncoder(expr_matrix.shape[1], CONFIG["expr_hidden"], D_, 0.1)
assert _e(expr_matrix[:5]).shape == (5, D_)
_g = GOEncoder(go_sizes, CONFIG["go_dim"], D_, 0.1)
_all = _g.all_bags(go_idx, go_off)
assert _all.shape == (n_entity, len(go_sizes) * CONFIG["go_dim"]) and _g(torch.arange(5), _all).shape == (5, D_)
print("ExpressionEncoder + GOEncoder: PASSED")

# ===== CELL 26 =====
class ModalityFusion(nn.Module):
    def __init__(self, dim, n_modalities, dropout):
        super().__init__()
        self.gate = nn.Linear(n_modalities * dim, n_modalities * dim)
        self.proj = nn.Sequential(nn.Linear(n_modalities * dim, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(dropout))
    def forward(self, mods):
        cat = torch.cat(mods, dim=-1)
        return self.proj(cat * torch.sigmoid(self.gate(cat)))

class PairHead(nn.Module):
    def __init__(self, dim, pair_dim, hidden, dropout, residual_dot):
        super().__init__()
        self.pair_proj = nn.Sequential(nn.Linear(pair_dim, 64), nn.GELU()) if pair_dim > 0 else None
        in_dim = 3 * dim + (64 if pair_dim > 0 else 0)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.LayerNorm(hidden // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1))
        self.residual_dot = residual_dot
        self.dot_scale = nn.Parameter(torch.tensor(1.0 / math.sqrt(dim)))   # tránh logit quá lớn khi dim=256
    def forward(self, za, zb, pair_feats=None):
        parts = [za * zb, torch.abs(za - zb), za + zb]
        if self.pair_proj is not None:
            parts.append(self.pair_proj(pair_feats))
        logit = self.net(torch.cat(parts, dim=-1)).squeeze(-1)
        if self.residual_dot:
            logit = logit + self.dot_scale * torch.sum(za * zb, dim=-1)
        return logit

class KG4SLX(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg["n_hop"] != 1:
            raise NotImplementedError("Mới hỗ trợ n_hop = 1.")
        self.cfg = cfg
        dim = self.dim = cfg["embedding_dim"]
        self.use_kg, self.use_ppi = cfg["use_kg"], cfg["use_ppi"]
        self.use_expr, self.use_go = cfg["use_expression"], cfg["use_go"]
        self.fusion_mode = cfg["fusion"]
        self.use_pair = cfg["use_pair_features"] and self.fusion_mode == "mlp"

        self.register_buffer("adj_entity", adj_entity)
        self.register_buffer("adj_relation", adj_relation)
        self.register_buffer("ppi_adj", ppi_adj)
        self.register_buffer("expr_matrix", expr_matrix)
        self.register_buffer("pair_features", pair_features)
        for k, (i, o) in enumerate(zip(go_idx, go_off)):
            self.register_buffer(f"go_idx_{k}", i)
            self.register_buffer(f"go_off_{k}", o)

        self.entity_embedding = nn.Embedding(n_entity, dim)
        self.relation_embedding = nn.Embedding(n_relation, dim)
        nn.init.xavier_uniform_(self.entity_embedding.weight)
        nn.init.xavier_uniform_(self.relation_embedding.weight)
        self.aggregator_a = SumAggregator(dim, cfg["dropout"])
        self.aggregator_b = SumAggregator(dim, cfg["dropout"])

        n_mod = 0
        if self.use_kg:
            n_mod += 1
        if self.use_ppi:
            self.ppi_agg = PPIAggregator(dim, cfg["dropout"]); n_mod += 1
        if self.use_expr:
            self.expr_encoder = ExpressionEncoder(expr_matrix.shape[1], cfg["expr_hidden"], dim, cfg["fusion_dropout"]); n_mod += 1
        if self.use_go:
            self.go_encoder = GOEncoder(go_sizes, cfg["go_dim"], dim, cfg["fusion_dropout"]); n_mod += 1
        assert n_mod >= 1, "Cần bật ít nhất một nguồn đặc trưng."
        self.n_mod = n_mod
        self.modality_fusion = ModalityFusion(dim, n_mod, cfg["fusion_dropout"]) if n_mod > 1 else None
        if self.fusion_mode == "mlp":
            self.pair_head = PairHead(dim, pair_features.shape[1] if self.use_pair else 0,
                                      cfg["fusion_hidden"], cfg["fusion_dropout"], cfg["fusion_residual_dot"])

    def encode_kg(self, ids, query_emb, aggregator):
        seed = self.entity_embedding(ids)
        nb = self.entity_embedding(self.adj_entity[ids])
        rel = self.relation_embedding(self.adj_relation[ids])
        return aggregator(seed, nb, rel, query_emb)

    def encode_gene(self, ids, query_emb, aggregator, go_all):
        mods, attn = [], None
        if self.use_kg:
            v, attn = self.encode_kg(ids, query_emb, aggregator); mods.append(v)
        if self.use_ppi:
            v, _ = self.ppi_agg(self.entity_embedding(ids), self.entity_embedding(self.ppi_adj[ids]), query_emb); mods.append(v)
        if self.use_expr:
            mods.append(self.expr_encoder(self.expr_matrix[ids]))
        if self.use_go:
            mods.append(self.go_encoder(ids, go_all))
        z = mods[0] if len(mods) == 1 else self.modality_fusion(mods)
        return z, attn

    def forward(self, gene_a, gene_b, pair_idx=None, return_attention=False):
        a, b = gene_a.long(), gene_b.long()
        ea, eb = self.entity_embedding(a), self.entity_embedding(b)
        go_all = None
        if self.use_go:
            go_all = self.go_encoder.all_bags([getattr(self, f"go_idx_{k}") for k in range(len(go_sizes))],
                                              [getattr(self, f"go_off_{k}") for k in range(len(go_sizes))])
        za, attn_a = self.encode_gene(a, eb, self.aggregator_a, go_all)
        zb, attn_b = self.encode_gene(b, ea, self.aggregator_b, go_all)
        if self.fusion_mode == "dot":
            logits = torch.sum(za * zb, dim=-1)
        else:
            pf = self.pair_features[pair_idx.long()] if self.use_pair else None
            logits = self.pair_head(za, zb, pf)
        return (logits, attn_a, attn_b) if return_attention else logits

def build_model(cfg):
    return KG4SLX(cfg).to(DEVICE)

def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

_m = build_model(CONFIG)
_a = torch.tensor([2, 100, 500], device=DEVICE); _b = torch.tensor([3, 101, 501], device=DEVICE)
with torch.no_grad():
    _lg, _aa, _ab = _m(_a, _b, torch.tensor([0, 1, 2], device=DEVICE), return_attention=True)
assert _lg.shape == (3,) and _aa.shape == (3, NEIGHBORS) and torch.isfinite(_lg).all()
print("Forward OK | logits:", tuple(_lg.shape), "| trainable parameters:", f"{n_params(_m):,}")
del _m

# ===== CELL 28 =====
class SLPairsDataset(Dataset):
    def __init__(self, global_idx):
        self.idx = torch.as_tensor(global_idx, dtype=torch.long)
    def __len__(self):
        return len(self.idx)
    def __getitem__(self, i):
        j = self.idx[i]
        row = sl_tensor[j]
        return row[0], row[1], row[2].float(), j

def make_loader(global_idx, shuffle, cfg):
    return DataLoader(SLPairsDataset(global_idx), batch_size=cfg["batch_size"], shuffle=shuffle,
                      num_workers=cfg["num_workers"], pin_memory=(DEVICE.type == "cuda"))

train_loader = make_loader(train_idx, True, CONFIG)
val_loader = make_loader(val_idx, False, CONFIG)
test_loader = make_loader(test_idx, False, CONFIG)
print("Batches - train:", len(train_loader), "| val:", len(val_loader), "| test:", len(test_loader))

# ===== CELL 30 =====
def kg4sl_l2_penalty(model):
    tensors = [model.entity_embedding.weight, model.relation_embedding.weight,
               model.aggregator_a.weight, model.aggregator_b.weight]
    return sum(0.5 * torch.sum(x ** 2) for x in tensors)

def build_optimizer(model, cfg):
    kg_names = ("entity_embedding", "relation_embedding", "aggregator_a", "aggregator_b")
    kg_params = [p for n, p in model.named_parameters() if n.startswith(kg_names)]
    new_params = [p for n, p in model.named_parameters() if not n.startswith(kg_names)]
    groups = [{"params": kg_params, "weight_decay": 0.0}]
    if new_params:
        groups.append({"params": new_params, "weight_decay": cfg["weight_decay"]})
    return torch.optim.Adam(groups, lr=cfg["learning_rate"])

@torch.no_grad()
def evaluate(model, loader, threshold=0.5):
    model.eval()
    ys, ps = [], []
    for a, b, y, j in loader:
        logits = model(a.to(DEVICE), b.to(DEVICE), j.to(DEVICE))
        ys.append(y.numpy()); ps.append(torch.sigmoid(logits).cpu().numpy())
    y_true, y_prob = np.concatenate(ys), np.concatenate(ps)
    y_pred = (y_prob >= threshold).astype(np.int64)
    metrics = {"AUC": roc_auc_score(y_true, y_prob),
               "F1": f1_score(y_true, y_pred, zero_division=0),
               "AUPR_AP": average_precision_score(y_true, y_prob)}
    return metrics, y_true, y_prob

def aupr_trapezoid(y_true, y_prob):
    """AUPR kiểu trapezoid (giống cách tính của source gốc) để so sánh với bài báo."""
    from sklearn.metrics import precision_recall_curve, auc
    p, r, _ = precision_recall_curve(y_true, y_prob)
    return auc(r, p)

print("Loss, optimizer và evaluation: READY")

# ===== CELL 32 =====
def train_model(model, cfg, run_dir, loaders, verbose=True):
    tr_loader, va_loader = loaders
    criterion = nn.BCEWithLogitsLoss()
    optimizer = build_optimizer(model, cfg)
    best_path = run_dir / "best_model.pt"
    history, best_val, bad = [], -float("inf"), 0
    for epoch in range(cfg["epochs"]):
        t0 = time.time()
        model.train()
        losses = []
        for a, b, y, j in tr_loader:
            a, b, y, j = a.to(DEVICE), b.to(DEVICE), y.to(DEVICE), j.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(a, b, j), y) + cfg["l2_weight"] * kg4sl_l2_penalty(model)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        tr_m, _, _ = evaluate(model, tr_loader, cfg["threshold"])
        va_m, _, _ = evaluate(model, va_loader, cfg["threshold"])
        row = {"epoch": epoch + 1, "train_loss": float(np.mean(losses)),
               "train_auc": tr_m["AUC"], "train_f1": tr_m["F1"], "train_aupr_ap": tr_m["AUPR_AP"],
               "val_auc": va_m["AUC"], "val_f1": va_m["F1"], "val_aupr_ap": va_m["AUPR_AP"]}
        history.append(row)
        if verbose:
            print(f"Epoch {epoch+1:02d}/{cfg['epochs']} | loss={row['train_loss']:.4f} | "
                  f"train AUC={tr_m['AUC']:.4f} | val AUC={va_m['AUC']:.4f} | val F1={va_m['F1']:.4f} | "
                  f"val AP={va_m['AUPR_AP']:.4f} | {time.time()-t0:.0f}s")
        if np.isfinite(va_m["AUC"]) and va_m["AUC"] > best_val:
            best_val, bad = va_m["AUC"], 0
            torch.save({"epoch": epoch + 1, "model_state_dict": model.state_dict(), "config": cfg,
                        "best_val_auc": best_val}, best_path)
        else:
            bad += 1
        pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)
        if bad >= cfg["early_stopping_patience"]:
            if verbose: print("Early stopping triggered.")
            break
    assert best_path.exists(), "Không có checkpoint nào được lưu."
    return history, best_val, best_path

def run_experiment(name, overrides=None, verbose=True):
    cfg = {**CONFIG, **(overrides or {})}
    if cfg["quick_run"]:
        cfg["epochs"] = 1
    set_seed(SEED)
    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S") + f"_{name}"
    run_dir = PYTORCH_DIR / "outputs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    np.savez_compressed(run_dir / "data_split.npz", train_indices=train_idx, val_indices=val_idx, test_indices=test_idx)
    model = build_model(cfg)
    print(f"\n=== {name} | parameters: {n_params(model):,} | run: {run_id} ===")
    history, best_val, best_path = train_model(model, cfg, run_dir, (make_loader(train_idx, True, cfg), make_loader(val_idx, False, cfg)), verbose)
    ckpt = torch.load(best_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    test_m, y_true, y_prob = evaluate(model, make_loader(test_idx, False, cfg), cfg["threshold"])
    test_m["AUPR_trapezoid"] = aupr_trapezoid(y_true, y_prob)
    result = {"name": name, "cfg": cfg, "model": model, "history": history, "run_dir": run_dir,
              "best_path": best_path, "best_val_auc": best_val, "best_epoch": ckpt["epoch"], "test": test_m}
    (run_dir / "test_metrics.json").write_text(json.dumps({"best_val_auc": best_val, "best_epoch": ckpt["epoch"], **test_m}, indent=2))
    print(f"[{name}] best epoch {ckpt['epoch']} | val AUC {best_val:.4f} | TEST: " +
          " | ".join(f"{k}={v:.4f}" for k, v in test_m.items()))
    return result
print("Training functions: READY")

# ===== CELL 34 =====
main = run_experiment("full", {})
model, history, RUN_DIR = main["model"], main["history"], main["run_dir"]
BEST_CHECKPOINT = main["best_path"]

# ===== CELL 36 =====
BASELINE_PREV = {"AUC": 0.9461, "F1": 0.8847, "AUPR_AP": 0.9557}   # kết quả chạy trước (chỉ KG + tích vô hướng)
rows = [{"Mô hình": "KG4SL-PyTorch (lần chạy trước, chỉ KG)", **BASELINE_PREV},
        {"Mô hình": "KG4SL mở rộng (PPI+Expr+GO+Fusion)", **{k: main["test"][k] for k in BASELINE_PREV}}]
comparison = pd.DataFrame(rows).set_index("Mô hình")
comparison.loc["Chênh lệch"] = comparison.iloc[1] - comparison.iloc[0]
print(comparison.round(4).to_string())
print("\nAUPR (trapezoid, so với bài báo):", round(main["test"]["AUPR_trapezoid"], 4))
comparison.to_csv(RUN_DIR / "comparison_vs_previous.csv")

# ===== CELL 38 =====
history_df = pd.DataFrame(history)
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
axes[0].plot(history_df["epoch"], history_df["train_loss"]); axes[0].set_title("Training loss")
axes[1].plot(history_df["epoch"], history_df["train_auc"], label="Train")
axes[1].plot(history_df["epoch"], history_df["val_auc"], label="Validation"); axes[1].set_title("ROC-AUC"); axes[1].legend()
axes[2].plot(history_df["epoch"], history_df["train_aupr_ap"], label="Train")
axes[2].plot(history_df["epoch"], history_df["val_aupr_ap"], label="Validation"); axes[2].set_title("Average Precision"); axes[2].legend()
for ax in axes: ax.set_xlabel("Epoch")
fig.tight_layout()
fig.savefig(RUN_DIR / "training_curves.png", dpi=160, bbox_inches="tight")
plt.close(fig)
print("Saved:", RUN_DIR / "training_curves.png")

# ===== CELL 40 =====
reloaded = build_model(main["cfg"])
reloaded.load_state_dict(torch.load(BEST_CHECKPOINT, map_location=DEVICE, weights_only=False)["model_state_dict"])
reloaded.eval(); model.eval()
sel = test_idx[:256]
a_t, b_t = sl_tensor[sel, 0].to(DEVICE), sl_tensor[sel, 1].to(DEVICE)
j_t = torch.as_tensor(sel, dtype=torch.long, device=DEVICE)
with torch.no_grad():
    diff = (model(a_t, b_t, j_t) - reloaded(a_t, b_t, j_t)).abs().max().item()
print("Maximum prediction difference:", diff)
assert diff < 1e-5, "Checkpoint reload test failed!"
print("Checkpoint reload test PASSED!")

# ===== CELL 42 =====
RUN_ABLATIONS = ARGS.ablations

ABLATIONS = [
    ("baseline_kg_dot", dict(use_ppi=False, use_expression=False, use_go=False, use_pair_features=False, fusion="dot")),
    ("kg_plus_mlp_fusion", dict(use_ppi=False, use_expression=False, use_go=False, use_pair_features=False)),
    ("kg_ppi", dict(use_expression=False, use_go=False, use_pair_features=False)),
    ("kg_expression", dict(use_ppi=False, use_go=False, use_pair_features=False)),
    ("kg_go_sl_x_go", dict(use_ppi=False, use_expression=False)),
    ("full_no_pair_features", dict(use_pair_features=False)),
]
if RUN_ABLATIONS:
    results = []
    for name, ov in ABLATIONS:
        r = run_experiment(name, ov, verbose=False)
        results.append({"experiment": name, "best_epoch": r["best_epoch"], "val_AUC": r["best_val_auc"], **r["test"]})
        del r["model"]; torch.cuda.empty_cache() if torch.cuda.is_available() else None
    results.append({"experiment": "full", "best_epoch": main["best_epoch"], "val_AUC": main["best_val_auc"], **main["test"]})
    ablation_df = pd.DataFrame(results).set_index("experiment")
    print(ablation_df.round(4).to_string())
    ablation_df.to_csv(RUN_DIR / "ablation_results.csv")
else:
    print("Bỏ qua ablation (RUN_ABLATIONS = False).")

