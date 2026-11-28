#!/usr/bin/env bash
# Tai lap chuoi 6 giai doan da dung cho model nop bai (qat_da4).
#   STAGE=6 bash 02_training/detect/run_chain.sh        # chi chay giai doan 6
#   bash 02_training/detect/run_chain.sh               # chay ca chuoi 1->6
# Moi giai doan goi train_detect.sh voi tham so y het lich su huan luyen
# (xem 02_training/runs_args/<run>/args.yaml).
set -euo pipefail
PKG="$(cd "$(dirname "$0")/../.." && pwd)"
D="$PKG/02_training/detect"
M="$PKG/02_training/models"
DS="$PKG/01_dataset"
STAGE="${STAGE:-all}"

run_stage () {
  case "$1" in
    1) MODEL="$D/relu6_init.pt" DATA="$DS/data_ds_local.yaml" EPOCHS=120 LR0=0.006 BATCH=32 SEED=2024 NAME=qatsup        OUT="$M/qat_sup.pt" ;;
    2) MODEL="$M/qat_sup.pt"    DATA="$DS/data_da2.yaml"      EPOCHS=40  LR0=0.003 BATCH=32 SEED=2025 NAME=qatsup_coco2   OUT="$M/qat_sup_coco2.pt" ;;
    3) MODEL="$M/qat_sup_coco2.pt" DATA="$DS/data_ds_local.yaml" EPOCHS=8 LR0=0.0005 BATCH=48 SEED=2026 NAME=qatsup_coco3_rec OUT="$M/qat_sup_coco3_rec.pt" ;;
    4) MODEL="$M/qat_sup_coco3_rec.pt" DATA="$DS/data_da2.yaml" EPOCHS=30 LR0=0.0015 BATCH=48 SEED=2027 NAME=qatsup_coco5 OUT="$M/qat_sup_coco5.pt" ;;
    5) MODEL="$M/qat_sup_coco5.pt" DATA="$DS/data_ds_local.yaml" EPOCHS=3 LR0=0.0001 BATCH=48 SEED=2028 NAME=qatsup_coco5_rec2 OUT="$M/qat_sup_coco5_rec2.pt" ;;
    6) MODEL="$M/qat_sup_coco5_rec2.pt" DATA="$DS/data_da2.yaml" EPOCHS=8 LR0=0.002 BATCH=48 SEED=779  NAME=q_da4 OUT="$M/qat_da4.pt" ;;
    *) echo "STAGE khong hop le: $1"; exit 1 ;;
  esac
  export MODEL DATA EPOCHS LR0 BATCH SEED NAME OUT
  export DIS=2.0 DISCLS=2.0 DISP2=0.5 IMGSZ=320
  echo "=========== STAGE $1 -> $OUT ==========="
  bash "$D/train_detect.sh"
}

if [ "$STAGE" = "all" ]; then for s in 1 2 3 4 5 6; do run_stage $s; done
else run_stage "$STAGE"; fi
