#!/usr/bin/env bash
# D273·D274·D275 0단계 뒷부분:
#   (1) 네 거리 캡처를 합쳐 **경보 임계를 감지기당 하나로** 적합 (주)
#   (2) 거리별 임계는 **진단으로만** 따로 기록
#   (3) 해독기 적용 (dev 적합 해독기를 캡처에 적용 - 재적합은 하지 않는다, D274)
set -u
cd .
PY=".venv/bin/python"
STATE="runs/d273_recal/state.log"
DETS="engineered,circuit_gf,circuit_pattern,circuit_shuffled,ttc_integrator"
DIRS="data/derived/f3_capture_v5_d4p4,data/derived/f3_capture_v5_d5p4,data/derived/f3_capture_v5_d6p4,data/derived/f3_capture_v5_d7p4"
POOL="data/derived/f3_capture_v5_pooled"

echo "$(date -Is) manifest 합치기" | tee -a "$STATE"
env -u PYTHONPATH "$PY" scripts/f3_pool_capture.py --speed 10 --dirs "$DIRS" --out "$POOL" \
    > runs/d273_recal/logs/pool.log 2>&1 || {
      echo "$(date -Is) 실패 합치기" | tee -a "$STATE"; exit 1; }

echo "$(date -Is) 합동 경보 보정 (주)" | tee -a "$STATE"
env -u PYTHONPATH "$PY" scripts/f3_alarm_timing.py --datasets capture --speed 10 \
    --detectors "$DETS" --capture-dir "$POOL" \
    --out reports/f3_alarm_timing_v5_pooled.json \
    > runs/d273_recal/logs/alarm_pooled.log 2>&1 || {
      echo "$(date -Is) 실패 합동 보정" | tee -a "$STATE"; exit 1; }

echo "$(date -Is) 해독기 적용 (합동)" | tee -a "$STATE"
env -u PYTHONPATH "$PY" scripts/f3_decoder_apply.py --speeds 10 \
    --capture-dir "$POOL" --out reports/f3_decoder_applied_v5_pooled.json \
    > runs/d273_recal/logs/apply_pooled.log 2>&1 || {
      echo "$(date -Is) 실패 해독기 적용" | tee -a "$STATE"; exit 1; }

for d in 4.4 5.4 6.4 7.4; do
  tag="v5_d${d/./p}"
  echo "$(date -Is) 거리별 진단 임계 ${d} m" | tee -a "$STATE"
  env -u PYTHONPATH "$PY" scripts/f3_alarm_timing.py --datasets capture --speed 10 \
      --detectors "$DETS" --capture-dir "data/derived/f3_capture_${tag}" \
      --out "reports/f3_alarm_timing_${tag}.json" \
      > "runs/d273_recal/logs/alarm_${tag}.log" 2>&1 || {
        echo "$(date -Is) 실패 진단 ${d}" | tee -a "$STATE"; exit 1; }
done
echo "$(date -Is) 0단계 끝 (합동 임계 + 거리별 진단)" | tee -a "$STATE"
