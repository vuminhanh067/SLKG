import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family": "DejaVu Sans"})
K = 1.3  # hệ số phóng chữ
import os
OUT = os.environ.get("FIG_DIR", "../results/figures") + "/"
INK = "#14233F"; BLUE = "#1F6FEB"; LBLUE = "#DCE8FA"; OR = "#E8730C"; LOR = "#FFE8D2"
TEAL = "#0E9F8E"; LTEAL = "#D5F2EE"; GRAY = "#5B6B82"; LGRAY = "#EEF1F6"; WHITE = "#FFFFFF"

class D:
    def __init__(self, w, h, title):
        self.fig, self.ax = plt.subplots(figsize=(w, h)); self.ax.set_position([0,0,1,1])
        self.ax.set_xlim(0, w); self.ax.set_ylim(0, h); self.ax.axis("off")
        self.ax.text(0.2, h - 0.35, title, fontsize=17*K, fontweight="bold", color=INK, va="top")
    def box(self, x, y, w, h, title, sub=None, fc=LBLUE, tc=INK, fs=11.5*K, sfs=9.5*K, bold=True):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec="none"))
        if sub:
            self.ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", color=tc)
            self.ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=sfs, color=tc, linespacing=1.25)
        else:
            self.ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", color=tc, linespacing=1.25)
        return (x, y, w, h)
    def group(self, x, y, w, h, label, ec=GRAY):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc="none", ec=ec, lw=1.4, ls=(0, (4, 3))))
        self.ax.text(x + 0.12, y + h - 0.08, label, ha="left", va="top", fontsize=10*K, color=ec, fontweight="bold")
    def arr(self, p1, p2, label=None, color=GRAY, rad=0.0, lfs=9):
        a = FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=14, color=color, lw=1.6, connectionstyle=f"arc3,rad={rad}")
        self.ax.add_patch(a)
        if label:
            self.ax.text((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 + 0.13, label, ha="center", va="bottom", fontsize=lfs*K, color=GRAY)
    def note(self, x, y, t, fs=9.5*K, color=GRAY, ha="left"):
        self.ax.text(x, y, t, fontsize=fs, color=color, ha=ha, va="top", linespacing=1.3)
    def save(self, name):
        self.fig.subplots_adjust(0,0,1,1); self.fig.savefig(OUT + name, dpi=170); plt.close(self.fig)

R = lambda b: (b[0] + b[2], b[1] + b[3] / 2)
L = lambda b: (b[0], b[1] + b[3] / 2)
T = lambda b: (b[0] + b[2] / 2, b[1] + b[3])
B = lambda b: (b[0] + b[2] / 2, b[1])

# ---------------- 1. KG4SL gốc ----------------
d = D(16.8, 7.4, "KG4SL (bản gốc): GNN trên đồ thị tri thức + tích vô hướng")
inp = d.box(0.2, 3.1, 1.7, 1.1, "Cặp gen", "(a, b)", fc=INK, tc=WHITE)
emb = d.box(2.4, 4.6, 2.6, 1.2, "Entity embedding", "54.012 × 256", fc=LBLUE)
remb = d.box(2.4, 1.5, 2.6, 1.2, "Relation embedding", "24 × 256", fc=LBLUE)
d.arr(R(inp), L(emb)); d.arr(R(inp), L(remb))
kg = d.box(5.6, 3.05, 2.7, 1.2, "Lấy mẫu hàng xóm", "64 hàng xóm / gen\n(đồ thị KG vô hướng)", fc=LGRAY)
d.arr(B(emb), (6.95, 4.25), rad=0.0); d.arr(T(remb), (6.95, 3.05))
d.group(8.75, 1.0, 4.4, 5.3, "Bộ mã hoá gen a (gen b đối xứng)")
att = d.box(9.0, 4.0, 3.9, 1.45, "Relation attention", "π = softmax( mean(e_b ⊙ r_n) )\nagg = mean( π · e_n )", fc=LBLUE)
sa = d.box(9.0, 1.4, 3.9, 1.6, "SumAggregator", "z_a = tanh( W·(e_a + agg) + b )\nW: 256 × 256", fc=LBLUE)
d.arr(R(kg), L(att)); d.arr(B(att), T(sa))
dot = d.box(13.55, 3.2, 1.35, 1.0, "z_a · z_b", fc=OR, tc=WHITE, fs=11*K)
d.arr(R(sa), (13.55, 3.5))
d.note(13.35, 3.0, "z_a, z_b ∈ R^256", fs=9*K)
out = d.box(15.2, 3.2, 1.45, 1.0, "σ → P(SL)", fc=LOR, tc="#A94D08", fs=10.5*K)
d.arr(R(dot), L(out))
d.note(0.2, 0.85, "Loss = BCE + 0.0039 · ½Σ‖θ‖² (embedding + aggregator)  ·  Adam lr 0.002, batch 512  ·  n_hop = 1, dim = 256\nKG: 2.231.921 triple, 24 quan hệ (đã loại SL/SR/NONSL)", fs=10*K)
d.save("a1_kg4sl.png")

# ---------------- 2. KG4SL mở rộng ----------------
d = D(19.4, 9.6, "KG4SL mở rộng (đề tài): 4 nhánh biểu diễn gen → gated fusion → pair head")
inp = d.box(0.2, 4.3, 1.5, 1.1, "Cặp gen", "(a, b)", fc=INK, tc=WHITE)
d.group(2.2, 1.0, 5.4, 7.6, "Bộ mã hoá mỗi gen (dùng chung cho a và b)")
br = [
    ("Nhánh KG (bản gốc)", "64 hàng xóm · relation attention\nSumAggregator → 256", LBLUE),
    ("Nhánh PPI", "đồ thị GiG 147.638 cạnh · 32 hàng xóm\nα = softmax((W_k·n)·q/√256)\ntanh(Linear(e + Σα·n)) → 256", LBLUE),
    ("Nhánh Expression", "vector 530 = 242 mô + 242 tăng/giảm + 46 bệnh\nLinear 530→256, GELU, Dropout\nLinear 256→256, tanh", LBLUE),
    ("Nhánh GO", "EmbeddingBag(mean) 64 chiều × 4 nhóm\nCC 1.670 · BP 12.703 · MF 3.203 · PW 2.069\nconcat 256 → Linear, GELU → Linear, tanh → 256", LOR),
]
bb = []
for i, (t, s, c) in enumerate(br):
    y = 6.55 - i * 1.78
    b = d.box(2.45, y, 4.9, 1.6, t, s, fc=c, sfs=9*K)
    bb.append(b); d.arr(R(inp), L(b))
gate = d.box(8.1, 3.55, 3.4, 2.6, "Gated modality fusion", "h = [z_KG, z_PPI, z_Expr, z_GO] (1024)\ng = σ(Linear 1024→1024)\nz = GELU(LN(Linear(h ⊙ g)))\n→ 256, Dropout 0.3", fc=BLUE, tc=WHITE, sfs=9*K)
for b in bb: d.arr(R(b), L(gate))
pf = d.box(8.1, 1.0, 3.4, 1.9, "11 đặc trưng cặp", "tính trực tiếp từ cặp (a, b)\nJaccard + log(#chung) × 4 nhóm GO\ncạnh PPI, Jaccard PPI, cosine expr", fc=LOR, sfs=8.8*K)
comb = d.box(12.05, 3.55, 3.0, 2.6, "Ghép cặp", "[z_a⊙z_b, |z_a−z_b|, z_a+z_b]\n768 chiều\n+ Linear 11→64, GELU\n→ 832 chiều", fc=LBLUE, sfs=9*K)
d.arr(R(gate), L(comb))
d.arr(R(pf), (13.55, 3.55), rad=-0.2)
mlp = d.box(15.6, 3.25, 2.2, 3.2, "MLP 3 tầng", "832 → 512\nLN, GELU, Drop\n512 → 256\nLN, GELU, Drop\n256 → 1", fc=INK, tc=WHITE, sfs=9.2*K)
d.arr(R(comb), L(mlp))
res = d.box(15.6, 1.3, 2.2, 1.2, "+ s · (z_a · z_b)", "residual dot,\ns học được", fc=LBLUE, sfs=8.8*K, fs=10.5*K)
d.arr(T(res), B(mlp))
out = d.box(18.15, 4.3, 1.1, 1.1, "σ →\nP(SL)", fc=LOR, tc="#A94D08", fs=10.5*K)
d.arr(R(mlp), L(out))
d.note(0.2, 0.75, "Tổng 17,56 triệu tham số  ·  Adam lr 0.002, weight decay 1e-5 cho module mới, L2 0.0039 cho phần KG\nTắt cả 4 phần mới + fusion = \"dot\" → đúng KG4SL gốc", fs=10*K)
d.save("a2_kg4sl_ext.png")

# ---------------- 3/4. MVGCN-iSL and T-MGSLP ----------------
def mvgcn(name, title, feat_box, feat_note, in_dim, extra=None):
    d = D(19.6, 9.4, title)
    fb = feat_box(d)
    d.group(4.9, 1.15, 7.0, 7.4, "5 đồ thị, GCN 2 tầng dùng chung trọng số")
    graphs = [("Đồ thị SL", "cặp dương tập train", LOR),
              ("PPI vật lý", "BioGRID, lọc gen có biểu hiện", LBLUE),
              ("Tương tác di truyền", "BioGRID, bỏ cặp trùng SL", LBLUE),
              ("Đồng biểu hiện", "CCLE / DepMap", LBLUE),
              ("Đồng thiết yếu", "DepMap CRISPR", LBLUE)]
    gb = []
    for i, (t, s, c) in enumerate(graphs):
        y = 6.8 - i * 1.3
        g = d.box(5.15, y, 3.0, 1.1, t, s, fc=c, sfs=8.2*K, fs=10.5*K)
        gb.append(g)
        z = d.box(8.55, y, 3.1, 1.1, f"GCN: {in_dim}→128, ReLU", "128→64  ⇒  Z_" + str(i + 1) + " (N × 64)", fc=BLUE, tc=WHITE, sfs=8.6*K, fs=10*K)
        d.arr(R(g), L(z))
        d.arr(R(fb), L(g), rad=0.0)
    mp = d.box(12.4, 3.45, 2.3, 2.4, "Max pooling", "theo từng chiều\nZ = max(Z_1..Z_5)\nN × 64", fc=INK, tc=WHITE, sfs=9.2*K)
    for i in range(5):
        y = 6.8 - i * 1.3 + 0.55
        d.arr((11.65, y), L(mp))
    pair = d.box(15.1, 3.8, 1.9, 1.7, "Ghép cặp", "[z_a, z_b]\n128 chiều", fc=LBLUE, sfs=9.2*K)
    d.arr(R(mp), L(pair))
    mlp = d.box(17.4, 3.1, 1.95, 3.1, "MLP", "128→64\nReLU, Drop 0.5\n64→32\n32→16\n16→1", fc=INK, tc=WHITE, sfs=9*K)
    d.arr(R(pair), L(mlp))
    d.box(17.35, 1.4, 2.05, 1.0, "σ → P(SL)", fc=LOR, tc="#A94D08", fs=10*K)
    d.arr(B(mlp), (18.37, 2.4))
    d.note(0.2, 0.95, feat_note, fs=10*K)
    d.save(name)

def feat_omics(d):
    d.group(0.2, 2.2, 4.4, 4.6, "Đặc trưng nút X (N × 4)")
    for i, (t, s) in enumerate([("Biểu hiện", "CCLE"), ("Số bản sao (CNV)", "CCLE"), ("Đột biến", "CCLE, 0/1"), ("Mức thiết yếu", "DepMap")]):
        d.box(0.45, 5.55 - i * 0.95, 3.9, 0.8, t, s, fc=LTEAL, sfs=8.5*K, fs=10*K)
    return (0.2, 2.2, 4.4, 4.6)
mvgcn("a3_mvgcn.png", "MVGCN-iSL: GCN đa khung nhìn cho SL đặc thù dòng tế bào (K562, Jurkat)", feat_omics,
      "N ≈ 17 nghìn nút (gen thư viện + gen của các đồ thị); đặc trưng 4 omics chuẩn hoá z-score\nAdamW lr 1e-4, batch 512, tối đa 1.500 epoch, early stopping patience 250; mỗi epoch lấy lại mẫu âm cân bằng 1:1", 4)

def feat_transe(d):
    d.group(0.2, 1.15, 4.4, 7.4, "Đặc trưng nút X (N × 128)")
    a = d.box(0.45, 6.95, 3.9, 0.95, "KG của KG4SL", "54.012 thực thể, 24 quan hệ", fc=INK, tc=WHITE, sfs=8.5*K, fs=10*K)
    b = d.box(0.45, 5.65, 3.9, 0.95, "TransE (DGL-KE)", "h + r ≈ t  ·  54.012 × 400", fc=BLUE, tc=WHITE, sfs=8.5*K, fs=10*K)
    c = d.box(0.45, 4.35, 3.9, 0.95, "Chọn gen thư viện + PCA", "407 (K562) / 352 (Jurkat) · 400→128", fc=LBLUE, sfs=8.5*K, fs=10*K)
    e = d.box(0.45, 3.05, 3.9, 0.95, "Tăng cường r = 40/80%", "thay ⌊r·128⌋ chiều = trung bình", fc=LOR, sfs=8.5*K, fs=10*K)
    d.box(0.45, 1.85, 3.9, 0.85, "Nút khác: vector 0", fc=LGRAY, fs=9.5*K)
    d.arr(B(a), T(b)); d.arr(B(b), T(c)); d.arr(B(c), T(e))
    return (0.2, 1.15, 4.4, 7.4)
mvgcn("a4_tmgslp.png", "T-MGSLP (repo MVGCNiSL_AUG): MVGCN-iSL + TransE từ KG của KG4SL + tăng cường", feat_transe,
      "Theo mã nguồn: embedding TransE thay hoàn toàn 4 đặc trưng omics; tăng cường làm một lần khi nạp dữ liệu,\ntrung bình tính trên mọi gen có embedding; phần GCN, max pooling, MLP giữ nguyên MVGCN-iSL", 128)
print("ok")
