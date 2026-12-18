import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":13})
BLUE="#1F6FEB"; OR="#E8730C"; INK="#1B2A44"; MUTE="#5B6B82"; GRID="#E3E9F2"; GRAY="#9AA8BD"
import os
R=json.load(open(os.environ.get('OUT_DIR','../results')+'/deep_dataset_analysis.json'))
def style(ax):
    for s in ["top","right"]: ax.spines[s].set_visible(False)
    for s in ["left","bottom"]: ax.spines[s].set_color("#B8C4D6")
    ax.tick_params(colors=MUTE)
# F7 single feature AUC
f=R["A_kg4sl"]["single_feature_AUC"]
keep=["Tổng số term GO của 2 gen","Tổng bậc PPI của 2 gen","Số term BP chung","Jaccard GO-BP","Jaccard expression","Jaccard hàng xóm PPI","Số term MF chung","Số term PW chung","Số term CC chung","Cạnh PPI trực tiếp"]
items=sorted([(k,f[k]) for k in keep],key=lambda x:x[1])
pop={"Tổng số term GO của 2 gen","Tổng bậc PPI của 2 gen"}
fig,ax=plt.subplots(figsize=(11,5.4))
ax.barh([k for k,_ in items],[v-0.5 for _,v in items],left=0.5,color=[OR if k in pop else BLUE for k,_ in items],height=0.62)
for i,(k,v) in enumerate(items): ax.text(v+0.004,i,f"{v:.3f}",va="center",fontsize=11,color=INK)
ax.axvline(0.5,color=GRAY,lw=1.5); ax.set_xlim(0.48,0.76); ax.set_xlabel("ROC-AUC khi chỉ dùng một đặc trưng (72.804 cặp KG4SL)",color=MUTE)
ax.tick_params(axis="y",colors=INK); style(ax); ax.grid(axis="x",color=GRID); ax.set_axisbelow(True)
import matplotlib.patches as mp
ax.legend(handles=[mp.Patch(color=OR,label="Độ “nổi tiếng” của gen (không xét cặp)"),mp.Patch(color=BLUE,label="Mức chồng lấp giữa hai gen")],frameon=False,loc="lower right")
fig.tight_layout(); fig.savefig(os.environ.get('FIG_DIR','../results/figures')+'/f7_single_feature.png',dpi=170); plt.close()
# F8 graph enrichment
C=R["C_mvgcn"]; gs=["Tương tác di truyền","PPI vật lý","Đồng biểu hiện","Đồng thiết yếu"]
fig,ax=plt.subplots(figsize=(11,4.6))
y=np.arange(len(gs))
for cell,col,dy,mk in [("K562",BLUE,-0.15,"o"),("Jurkat",OR,0.15,"s")]:
    v=[C[cell]["graph_edge_enrichment"][g]["enrichment"] for g in gs]
    ax.scatter(v,y+dy,color=col,s=130,marker=mk,label=cell,zorder=3)
    for vi,yi in zip(v,y+dy): ax.text(vi*1.12,yi,(f"{vi:,.0f}".replace(",",".") if vi>100 else f"{vi:.1f}".replace(".",","))+"×",va="center",fontsize=11,color=INK)
    for vi,yi in zip(v,y+dy): ax.plot([1,vi],[yi,yi],color=col,lw=2,alpha=0.35)
ax.set_xscale("log"); ax.axvline(1,color=GRAY,lw=1.5); ax.set_xlim(0.8,4000)
ax.set_yticks(y); ax.set_yticklabels(gs,color=INK); ax.invert_yaxis()
ax.set_xlabel("Tỉ lệ SL khi cặp gen có cạnh ÷ khi không có cạnh (thang log, trước khi xoá cặp SL)",color=MUTE)
style(ax); ax.grid(axis="x",color=GRID,which="both"); ax.set_axisbelow(True); ax.legend(frameon=False,loc="lower right")
fig.tight_layout(); fig.savefig(os.environ.get('FIG_DIR','../results/figures')+'/f8_graph_enrichment.png',dpi=170); plt.close()
print("ok")
