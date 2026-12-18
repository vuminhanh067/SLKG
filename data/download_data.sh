#!/usr/bin/env bash
# Tải dữ liệu gốc cho đồ án. Chạy: bash data/download_data.sh
set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "[1/2] KG4SL ..."
git clone --depth 1 https://github.com/JieZheng-ShanghaiTech/KG4SL.git "$TMP/KG4SL"
mkdir -p "$DIR/KG4SL"
cp -r "$TMP/KG4SL/data/." "$DIR/KG4SL/"

echo "[2/2] MVGCNiSL_AUG ..."
git clone --depth 1 https://github.com/quocanh0810/MVGCNiSL_AUG.git "$TMP/MVG"
mkdir -p "$DIR/MVGCNiSL_AUG"
cp -r "$TMP/MVG/MVGCNiSL/data/." "$DIR/MVGCNiSL_AUG/"
cp "$TMP/MVG/MVGSL_K562_Jurkat2.xlsx" "$DIR/MVGCNiSL_AUG/" 2>/dev/null || true

echo "Xong. Dung lượng:"
du -sh "$DIR/KG4SL" "$DIR/MVGCNiSL_AUG"
