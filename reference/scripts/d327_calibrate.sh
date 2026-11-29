#!/usr/bin/env bash
# D327 (ㄱ): 판독 7개를 **1차와 같은 dev 적합**으로 만들고, 임계만 2차 합동 캡처에서
# **FA <= 0.10**으로 다시 보정한다 (D292·D310과 같은 작동점). GPU 0 · CPU만.
set -u
cd .
PY="env -u PYTHONPATH .venv/bin/python"
STATE="runs/d327/state.log"
READOUTS="circuit_shuffled_gf_s1,circuit_shuffled_gf_s2,circuit_shuffled_gf_s3,circuit_shuffled_gf_s4,circuit_shuffled_gf_s5,circuit_hemi_gf_s3,circuit_hemi_gf_s2"
OUT="reports/f3_gf_readouts_v5c.json"
mkdir -p runs/d327/logs
if [ -f "$OUT" ]; then
  echo "$(date -Is) (ㄱ) 건너뜀 - $OUT 이미 있다" | tee -a "$STATE"; exit 0
fi
echo "$(date -Is) (ㄱ) 보정 시작 - 판독 7개 · dev 432편 + 합동 1,536편 · FA<=0.10" | tee -a "$STATE"
$PY scripts/f3_gf_specificity.py \
    --readouts "$READOUTS" \
    --capture-dir data/derived/f3_capture_v5c_pooled --speed 10 \
    --main-fa-ceiling 0.10 \
    --out "$OUT" \
    > runs/d327/logs/calibrate.log 2>&1 || {
      echo "$(date -Is) (ㄱ) 실패" | tee -a "$STATE"; exit 1; }
tail -16 runs/d327/logs/calibrate.log | tee -a "$STATE"
echo "$(date -Is) (ㄱ) 보정 끝" | tee -a "$STATE"
