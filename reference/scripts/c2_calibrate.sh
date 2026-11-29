#!/usr/bin/env bash
# C2 (D376 · D379) 보정: 반구 보존 s1·s4·s5를 1차와 같은 dev 적합으로 만들고 임계만
# 2차 합동 캡처에서 FA <= 0.10으로 보정한다 (D327과 같은 작동점·같은 규칙). CPU만.
set -u
cd .
PY="env -u PYTHONPATH .venv/bin/python"
STATE="runs/d376/state.log"
READOUTS="circuit_hemi_gf_s1,circuit_hemi_gf_s4,circuit_hemi_gf_s5"
OUT="reports/f3_gf_readouts_d376.json"
mkdir -p runs/d376/logs
if [ -f "$OUT" ]; then
  echo "$(date -Is) C2 보정 건너뜀 - $OUT 이미 있다" | tee -a "$STATE"; exit 0
fi
echo "$(date -Is) C2 보정 시작 - 판독 3개 · dev 432편 + 합동 1,536편 · FA<=0.10" | tee -a "$STATE"
$PY scripts/f3_gf_specificity.py \
    --readouts "$READOUTS" \
    --capture-dir data/derived/f3_capture_v5c_pooled --speed 10 \
    --main-fa-ceiling 0.10 \
    --out "$OUT" \
    > runs/d376/logs/calibrate.log 2>&1 || {
      echo "$(date -Is) C2 보정 실패" | tee -a "$STATE"; exit 1; }
tail -8 runs/d376/logs/calibrate.log | tee -a "$STATE"
echo "$(date -Is) C2 보정 끝" | tee -a "$STATE"
