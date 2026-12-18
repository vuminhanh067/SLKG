# KG4SL mở rộng: PPI, Gene Expression, Gene Ontology và Fusion

Mã nguồn Project 1 (MSSV 202416419, GVHD Nguyễn Thị Thu Giang): dự đoán cặp gen gây chết tổng hợp (synthetic lethality, SL) bằng đồ thị tri thức, và phân tích dataset của KG4SL, MVGCN-iSL và T-MGSLP.

## Dữ liệu

Dữ liệu gốc (~300 MB) không nằm trong kho này. Tải bằng:

```bash
bash data/download_data.sh
```

Chi tiết từng tệp: xem `data/README.md`.

## Nội dung thư mục

```
.
├── README.md
├── requirements.txt
├── data/                     # dữ liệu gốc — chạy `bash data/download_data.sh` để tải (xem data/README.md)
├── notebooks/
│   ├── KG4SL_PyTorch_PPI_Expr_GO_Fusion_ablation.ipynb   # bản chính: mô hình đầy đủ + 6 cấu hình ablation (đã chạy, có output)
│   └── KG4SL_PyTorch_PPI_Expr_GO_Fusion_full_run.ipynb   # lần chạy mô hình đầy đủ, không ablation
├── src/
│   └── kg4sl_ext.py          # notebook tách thành script dòng lệnh (cùng logic, cùng split)
├── analysis/                 # script phân tích dataset trong Chương 4–5 của báo cáo
│   ├── stats_kg4sl.py        # thống kê dataset KG4SL, phân bố bậc, baseline bậc
│   ├── stats_bias.py         # thiên lệch số GO term / bậc KG giữa cặp dương và âm
│   ├── stats_mvgcn.py        # thống kê dữ liệu Horlbeck (K562, Jurkat), đồ thị, omics, TransE, split
│   ├── degree_baseline.py    # baseline bậc trên K562 và Jurkat
│   ├── make_figures.py       # vẽ biểu đồ dữ liệu và kết quả của báo cáo
│   ├── deep_dataset_analysis.py   # phân tích sâu dataset 4 mô hình (mục 4.1–4.5 báo cáo)
│   ├── make_figures_deep.py       # vẽ hình tín hiệu đơn lẻ và mức làm giàu đồ thị
│   └── make_architecture_figures.py  # vẽ 4 sơ đồ kiến trúc (KG4SL, KG4SL mở rộng, MVGCN-iSL, T-MGSLP)
└── results/
    ├── ablation_results.csv  # kết quả ablation trên tập test (lấy từ notebook)
    ├── kg4sl_stats.json, bias_stats.json, mvgcn_stats.json
    └── figures/              # hình dùng trong báo cáo và slide
```

## 1. Chạy nhanh trên Google Colab (khuyến nghị)

1. Mở `notebooks/KG4SL_PyTorch_PPI_Expr_GO_Fusion_ablation.ipynb` trên Colab (File → Upload notebook).
2. `Runtime → Change runtime type → T4 GPU`, rồi `Runtime → Run all`.
3. Notebook tự clone repo gốc KG4SL vào `/content/KG4SL`, kiểm tra dữ liệu, huấn luyện mô hình đầy đủ (~1 phút trên T4) và lưu kết quả vào `/content/KG4SL/pytorch_version/outputs/run_*`.
4. Ablation: đặt `RUN_ABLATIONS = True` ở Bước 21 (thêm khoảng 15 phút).
5. Ô cuối cùng sao lưu kết quả sang Google Drive; bỏ qua nếu không cần.

## 2. Chạy bằng dòng lệnh (máy cá nhân hoặc server)

```bash
# 1) Môi trường
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2) Chạy thử nhanh trên CPU (1 epoch, dữ liệu nhỏ; chỉ để kiểm tra mã chạy được, khoảng 30 giây)
python src/kg4sl_ext.py --project-dir ./KG4SL --smoke

# 3) Mô hình đầy đủ (nên dùng GPU)
python src/kg4sl_ext.py --project-dir ./KG4SL

# 4) Mô hình đầy đủ + 6 cấu hình ablation
python src/kg4sl_ext.py --project-dir ./KG4SL --ablations
```

Nếu thư mục `--project-dir` chưa có repo KG4SL, script tự chạy `git clone https://github.com/JieZheng-ShanghaiTech/KG4SL.git` (cần `git` và mạng; repo khoảng 150 MB).

Tham số chính:

| Tham số | Ý nghĩa |
|---|---|
| `--project-dir` | Thư mục chứa repo KG4SL gốc; kết quả lưu ở `<project-dir>/pytorch_version/outputs/` |
| `--epochs` | Số epoch tối đa (mặc định 30, dừng sớm theo val AUC, patience 5) |
| `--ablations` | Chạy thêm 6 cấu hình ablation |
| `--smoke` | Chạy thử: 1 epoch, 3.000/600/600 cặp |
| `--fusion mlp\|dot` | Fusion MLP 2 tầng hoặc tích vô hướng như bản gốc |
| `--no-ppi`, `--no-expression`, `--no-go`, `--no-pair-features` | Tắt từng nhánh |

`--fusion dot --no-ppi --no-expression --no-go --no-pair-features` cho đúng mô hình KG4SL gốc.

Mỗi lần chạy tạo thư mục `run_<thời gian>_<tên>` gồm: `best_model.pt`, `config.json`, `data_split.npz`, `training_history.csv`, `test_metrics.json`, `training_curves.png`, và `ablation_results.csv` nếu có ablation.

## 3. Tái lập phần phân tích dataset

Cần hai repo dữ liệu:

```bash
git clone --depth 1 https://github.com/JieZheng-ShanghaiTech/KG4SL.git
git clone --depth 1 https://github.com/quocanh0810/MVGCNiSL_AUG.git
```

Sau đó, từ thư mục `analysis/`:

```bash
export KG4SL_DATA=/đường/dẫn/KG4SL/data
export MVGCN_DATA=/đường/dẫn/MVGCNiSL_AUG/MVGCNiSL/data
python stats_kg4sl.py      # phải chạy trước stats_mvgcn.py và make_figures.py
python stats_bias.py
python stats_mvgcn.py
python degree_baseline.py
python make_figures.py     # hình lưu vào ../results/figures
python deep_dataset_analysis.py   # cần networkx; ghi ../results/deep_dataset_analysis.json
python make_figures_deep.py
```

Có thể đổi thư mục kết quả bằng biến `OUT_DIR` và `FIG_DIR`.

## 4. Kết quả chính (tập test 14.561 cặp, split seed 43)

| Cấu hình | AUC | F1 | AUPR |
|---|---|---|---|
| KG + tích vô hướng (KG4SL gốc) | 0.9444 | 0.8770 | 0.9548 |
| KG + MLP fusion | 0.9359 | 0.8778 | 0.9488 |
| KG + PPI | 0.9382 | 0.8629 | 0.9490 |
| KG + Expression | 0.9401 | 0.8783 | 0.9490 |
| **KG + GO + SL×GO** | **0.9454** | **0.8837** | 0.9540 |
| Đầy đủ, bỏ đặc trưng cặp | 0.9442 | 0.8808 | 0.9533 |
| Đầy đủ | 0.9457 | 0.8802 | 0.9543 |

Trong các nguồn thêm vào, chỉ GO cải thiện kết quả. Baseline bậc (không học) đạt AUC 0.927 trên cùng tập test; xem báo cáo, mục 4.1.4 và 5.4.

## Ghi chú

- Seed: 555 cho mô hình và lấy mẫu hàng xóm, 43 cho chia dữ liệu (giống bản KG4SL-PyTorch trước).
- Kết quả trên GPU có thể lệch nhẹ giữa các lần chạy do phép toán CUDA không tất định.
- Dữ liệu KG4SL thuộc tác giả bài báo KG4SL (SynLethDB, Hetionet); dữ liệu MVGCN-iSL/T-MGSLP thuộc repo tương ứng. Thư mục này không chép lại dữ liệu gốc.
