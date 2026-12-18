# Dữ liệu

Thư mục này cố ý để trống trên GitHub vì dữ liệu gốc nặng khoảng 300 MB
(riêng `kg_triplet.csv` 62 MB, `kg_TransE_l2_entity.npy` 87 MB), vượt giới hạn
100 MB một file của GitHub và không nên đưa vào kho mã nguồn.

## Cách lấy dữ liệu

```bash
bash data/download_data.sh
```

Script sẽ clone hai kho gốc và chép phần dữ liệu cần dùng vào đây:

```
data/
├── KG4SL/              # từ JieZheng-ShanghaiTech/KG4SL
│   ├── sl_data                 # 36.402 cặp SL dương (SynLethDB)
│   ├── sl2id.txt / sl2id.npy   # cặp SL đã ánh xạ chỉ số
│   ├── kg2id.txt / kg2id.npy   # 2.231.921 triple của SynLethKG
│   ├── kg_triplet.csv          # triple dạng gốc
│   ├── entity2id.txt           # 54.012 thực thể
│   ├── relation2id.csv         # 24 quan hệ
│   └── dbid2name.csv           # ánh xạ mã thực thể sang tên
└── MVGCNiSL_AUG/       # từ quocanh0810/MVGCNiSL_AUG
    ├── K562_GI_scores.csv      # điểm GI 100.128 cặp (Horlbeck 2018)
    ├── Jurkat_GI_scores.csv    # điểm GI 74.691 cặp
    ├── BIOGRID-9606.csv        # tương tác di truyền và PPI người
    ├── coexpression_exp_0.5.csv / coexpression_ess_0.2.csv
    ├── cellline_feats/         # 4 đặc trưng omics (CCLE, DepMap)
    └── TransEdata/             # embedding TransE 54.012 × 400 và PCA 128
```

Nếu không chạy được script, tải tay tại:

- KG4SL: https://github.com/JieZheng-ShanghaiTech/KG4SL
- MVGCNiSL_AUG: https://github.com/quocanh0810/MVGCNiSL_AUG
