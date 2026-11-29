#!/usr/bin/env bash
# P0-4 (D396) 보정: 입력량 보존 좌우 교차 섞기 GF s1~s5를 기존과 **같은 규칙**으로
# 보정한다 (dev 적합 + 합동 캡처에서 FA <= 0.10이 되는 가장 낮은 임계 + 확정 2). CPU만.
set -u
cd .
PY="env -u PYTHONPATH .venv/bin/python"
STATE="runs/p0_4/state.log"
READOUTS="circuit_gfio_gf_s1,circuit_gfio_gf_s2,circuit_gfio_gf_s3,circuit_gfio_gf_s4,circuit_gfio_gf_s5"
OUT="reports/p0/f3_readouts_gfio.json"
mkdir -p runs/p0_4/logs
if [ -f "$OUT" ]; then
  echo "$(date -Is) P0-4 보정 건너뜀 - $OUT 이미 있다" | tee -a "$STATE"; exit 0
fi
echo "$(date -Is) P0-4 보정 시작 - 판독 5개 · dev 432편 + 합동 1,536편 · FA<=0.10" | tee -a "$STATE"
$PY scripts/f3_gf_specificity.py \
    --readouts "$READOUTS" \
    --capture-dir data/derived/f3_capture_v5c_pooled --speed 10 \
    --main-fa-ceiling 0.10 \
    --out "$OUT" \
    > runs/p0_4/logs/calibrate.log 2>&1 || {
      echo "$(date -Is) P0-4 보정 실패" | tee -a "$STATE"; exit 1; }
tail -8 runs/p0_4/logs/calibrate.log | tee -a "$STATE"
echo "$(date -Is) P0-4 보정 끝" | tee -a "$STATE"
