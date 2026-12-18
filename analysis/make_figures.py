import os
OUTDIR=os.environ.get("OUT_DIR","../results")+"/"
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":13})
BLUE="#1F6FEB"; OR="#E8730C"; INK="#1B2A44"; MUTE="#5B6B82"; GRID="#E3E9F2"
def style(ax):
    for s in ["top","right"]: ax.spines[s].set_visible(False)
    for s in ["left","bottom"]: ax.spines[s].set_color("#B8C4D6")
    ax.tick_params(colors=MUTE); ax.grid(axis="y",color=GRID); ax.set_axisbelow(True)
OUT=os.environ.get("FIG_DIR","../results/figures")+"/"
# ---------- F1 KG4SL degree
import os
D=os.environ.get('KG4SL_DATA','../KG4SL/data')+'/'
sl=np.load(D+'sl2id.npy').astype(int)
pos=sl[sl[:,2]==1]; neg=sl[sl[:,2]==0]
dp=np.bincount(pos[:,:2].ravel()); dn=np.bincount(neg[:,:2].ravel())
dp=dp[dp>0]; dn=dn[dn>0]
kg=json.load(open(OUTDIR+"kg4sl_stats.json"))
fig,ax=plt.subplots(1,2,figsize=(13,4.8),gridspec_kw={"width_ratios":[1,1.15]})
h=kg['top_hubs'][:10][::-1]
ax[0].barh([x[0] for x in h],[x[1] for x in h],color=BLUE,height=0.65)
for i,(g,c) in enumerate(h): ax[0].text(c+30,i,f"{c:,}".replace(",","."),va="center",color=INK,fontsize=11)
ax[0].set_title("10 gen có nhiều cặp SL dương nhất",loc="left",color=INK); style(ax[0]); ax[0].grid(False); ax[0].set_xlim(0,2900)
bins=np.logspace(0,np.log10(2500),30)
ax[1].hist(dp,bins=bins,color=BLUE,alpha=0.85,label="Cặp dương (SL)")
ax[1].hist(dn,bins=bins,color=OR,alpha=0.75,label="Cặp âm (ngẫu nhiên)")
ax[1].set_xscale("log"); ax[1].set_yscale("log")
ax[1].set_xlabel("Số cặp mà một gen tham gia (bậc)",color=MUTE); ax[1].set_ylabel("Số gen",color=MUTE)
ax[1].set_title("Phân bố bậc của gen",loc="left",color=INK); ax[1].legend(frameon=False); style(ax[1])
fig.tight_layout(); fig.savefig(OUT+"f1_kg4sl_degree.png",dpi=170); plt.close()
# ---------- F2 Horlbeck GI
M=os.environ.get('MVGCN_DATA','../MVGCNiSL_AUG/MVGCNiSL/data')+'/'
fig,ax=plt.subplots(1,2,figsize=(13,4.4),sharey=True)
for a,(cell,col) in zip(ax,[("K562",BLUE),("Jurkat",OR)]):
    df=pd.read_csv(M+f"{cell}_GI_scores.csv"); g=df.GI_scores.values
    a.hist(np.clip(g,-10,8),bins=120,color=col,alpha=0.9); a.set_yscale("log")
    a.axvline(-3,color=INK,lw=2,ls="--"); n=(g<=-3).sum()
    a.text(-3.3,a.get_ylim()[1]*0.3 if a.get_ylim()[1]>1 else 1000,f"ngưỡng −3\n{n:,} cặp SL".replace(",","."),ha="right",color=INK,fontsize=12)
    a.set_title(f"{cell}: {len(g):,} cặp gen".replace(",","."),loc="left",color=INK); a.set_xlabel("Điểm tương tác di truyền (GI score)",color=MUTE); style(a)
ax[0].set_ylabel("Số cặp (thang log)",color=MUTE)
fig.tight_layout(); fig.savefig(OUT+"f2_horlbeck_gi.png",dpi=170); plt.close()
# ---------- F3 ablation my extension (dot plot)
rows=[("KG + tích vô hướng (gốc)",.9444,INK),("KG + MLP fusion",.9359,BLUE),("KG + PPI",.9382,BLUE),("KG + Expression",.9401,BLUE),
      ("KG + GO + SL×GO",.9454,OR),("Đầy đủ, bỏ đặc trưng cặp",.9442,BLUE),("Đầy đủ (tất cả nguồn)",.9457,OR)][::-1]
fig,ax=plt.subplots(figsize=(11,4.8))
ax.axvline(.9444,color="#9AA8BD",lw=2,zorder=0)
for i,(l,v,c) in enumerate(rows):
    ax.plot([.930,v],[i,i],color=GRID,lw=2,zorder=1); ax.scatter(v,i,s=180,color=c,zorder=3,edgecolor="white",linewidth=2)
    ax.text(v+0.0004,i+0.25,f"{v:.4f}",fontsize=11,color=INK)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows],color=INK)
ax.set_xlim(.930,.950); ax.set_xlabel("ROC-AUC trên tập test (14.561 cặp)",color=MUTE)
ax.text(.9446,len(rows)-0.4,"KG gốc 0.9444",color=MUTE,fontsize=11)
style(ax); ax.grid(axis="x",color=GRID); ax.grid(axis="y",visible=False)
fig.tight_layout(); fig.savefig(OUT+"f3_ablation.png",dpi=170); plt.close()
# ---------- F4 GraOmicSLP / MVGCN-AUG results (dot plot, axis not from zero)
cfg=["MVGCN-iSL\n(omics)","TransE","TransE\nAUG-40","TransE\nAUG-80","TransE\nAUG-100"]
K=[(.8289,.0039),(.8394,.0017),(.8428,.0021),(.8405,.0021),(.7582,.0040)]
J=[(.7889,.0059),(.8038,.0061),(.8248,.0024),(.8259,.0014),(.7564,.0008)]
x=np.arange(len(cfg))
fig,ax=plt.subplots(figsize=(11,4.6))
for vals,col,lab,dx,mk in [(K,BLUE,"K562",-0.1,"o"),(J,OR,"Jurkat",0.1,"s")]:
    ax.errorbar(x+dx,[v[0] for v in vals],yerr=[v[1] for v in vals],fmt=mk,color=col,ms=11,capsize=5,lw=2,label=lab)
    ax.plot(x+dx,[v[0] for v in vals],color=col,lw=1,alpha=0.4)
    for xi,(v,sd) in zip(x+dx,vals): ax.text(xi+(0.08 if dx>0 else -0.08),v,f"{v:.3f}",ha="left" if dx>0 else "right",va="center",fontsize=10,color=INK)
ax.set_xticks(x); ax.set_xticklabels(cfg,color=INK); ax.set_ylim(0.74,0.86); ax.set_xlim(-0.5,4.6)
ax.set_ylabel("ROC-AUC (TB ± ĐLC, 4 lần chạy)",color=MUTE)
ax.legend(frameon=False,ncol=2,loc="lower left"); style(ax)
fig.tight_layout(); fig.savefig(OUT+"f4_graomic.png",dpi=170); plt.close()
# ---------- F5 architecture
fig,ax=plt.subplots(figsize=(13,5.2)); ax.set_xlim(0,13); ax.set_ylim(0,5.2); ax.axis("off")
def box(x,y,w,h,t,fc,tc="white",fs=12):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.15",fc=fc,ec="none"))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",color=tc,fontsize=fs)
def arr(x1,y1,x2,y2): ax.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle="-|>",color=MUTE,lw=1.8))
box(0.1,2.1,1.5,1.0,"Cặp gen\n(a, b)",INK)
br=[("KG · relation attention\n64 hàng xóm",BLUE),("PPI · GNN attention\n32 hàng xóm",BLUE),("Expression · MLP\n530 chiều",BLUE),("GO · EmbeddingBag\nCC, BP, MF, PW",OR)]
for i,(t,c) in enumerate(br):
    y=4.0-i*1.2; box(2.3,y,3.0,0.95,t,c,fs=11); arr(1.6,2.6,2.3,y+0.47)
    arr(5.3,y+0.47,6.0,2.6)
box(6.0,2.0,2.1,1.2,"Gated fusion\n(cổng sigmoid)\n→ z ∈ R²⁵⁶",BLUE,fs=11)
box(8.8,2.0,2.4,1.2,"Pair head\n[za⊙zb, |za−zb|, za+zb]\nMLP 512→256→1 + dot",INK,fs=10.5)
box(8.8,0.3,2.4,1.0,"11 đặc trưng cặp\nSL×GO, PPI, expression",OR,fs=10.5)
arr(8.1,2.6,8.8,2.6); arr(10.0,1.3,10.0,2.0)
box(11.8,2.1,1.1,1.0,"P(SL)","#FFE8D2",tc="#A94D08",fs=13)
arr(11.2,2.6,11.8,2.6)
fig.tight_layout(); fig.savefig(OUT+"f5_arch.png",dpi=170); plt.close()
print("ok")
