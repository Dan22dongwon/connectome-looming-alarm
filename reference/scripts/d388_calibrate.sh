#!/usr/bin/env bash
# D388 보정: 가중치 보존 전역 섞기 GF s1~s5를 기존과 **같은 규칙**으로 보정한다
# (dev 적합 + 합동 캡처에서 FA <= 0.10이 되는 가장 낮은 임계 + 확정 프레임 2). CPU만.
set -u
cd .
PY="env -u PYTHONPATH .venv/bin/python"
STATE="runs/d388/state.log"
READOUTS="circuit_keepw_gf_s1,circuit_keepw_gf_s2,circuit_keepw_gf_s3,circuit_keepw_gf_s4,circuit_keepw_gf_s5"
OUT="reports/f3_gf_readouts_d388.json"
mkdir -p runs/d388/logs
if [ -f "$OUT" ]; then
  echo "$(date -Is) D388 보정 건너뜀 - $OUT 이미 있다" | tee -a "$STATE"; exit 0
fi
echo "$(date -Is) D388 보정 시작 - 판독 5개 · dev 432편 + 합동 1,536편 · FA<=0.10" | tee -a "$STATE"
$PY scripts/f3_gf_specificity.py \
    --readouts "$READOUTS" \
    --capture-dir data/derived/f3_capture_v5c_pooled --speed 10 \
    --main-fa-ceiling 0.10 \
    --out "$OUT" \
    > runs/d388/logs/calibrate.log 2>&1 || {
      echo "$(date -Is) D388 보정 실패" | tee -a "$STATE"; exit 1; }
tail -8 runs/d388/logs/calibrate.log | tee -a "$STATE"
echo "$(date -Is) D388 보정 끝" | tee -a "$STATE"
