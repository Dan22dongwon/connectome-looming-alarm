#!/usr/bin/env bash
# D327 (ㄷ): 보조 판독용 **로봇 적합 해독기** + D296 품질 관문. GPU 0 · CPU만.
# 주 판독(dev 적합)은 건드리지 않는다.
set -u
cd .
PY="env -u PYTHONPATH .venv/bin/python"
STATE="runs/d327/state.log"
READOUTS="circuit_shuffled_gf_s1,circuit_shuffled_gf_s2,circuit_shuffled_gf_s3,circuit_shuffled_gf_s4,circuit_shuffled_gf_s5,circuit_hemi_gf_s3,circuit_hemi_gf_s2"
OUT="reports/f3_gf_readouts_v5c_robot.json"
mkdir -p runs/d327/logs
if [ -f "$OUT" ]; then
  echo "$(date -Is) (ㄷ) 건너뜀 - $OUT 이미 있다" | tee -a "$STATE"; exit 0
fi
echo "$(date -Is) (ㄷ) 로봇 적합 시작 - 판독 7개 · 합동 1,536편" | tee -a "$STATE"
$PY scripts/f3_fit_robot_decoder.py \
    --capture-dir data/derived/f3_capture_v5c_pooled --speed 10 \
    --detectors "$READOUTS" \
    --out-alarm reports/f3_alarm_decoders_robot_v5c_d327.json \
    --out-direction reports/f3_decoders_robot_v5c_d327.json \
    --out reports/f3_robot_decoder_fit_d327.json \
    --out-readouts "$OUT" \
    > runs/d327/logs/robotfit.log 2>&1 || {
      echo "$(date -Is) (ㄷ) 실패" | tee -a "$STATE"; exit 1; }
tail -14 runs/d327/logs/robotfit.log | tee -a "$STATE"
echo "$(date -Is) (ㄷ) 로봇 적합 끝" | tee -a "$STATE"
