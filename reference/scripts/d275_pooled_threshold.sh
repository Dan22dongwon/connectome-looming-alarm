#!/usr/bin/env bash
# D275: 네 층 거리(4.4·5.4·6.4·7.4) 캡처를 합쳐 **감지기당 임계 하나**를 적합한다.
# 확인용 6.0 m은 층이 아니므로 넣지 않는다. 거리별 임계는 진단으로 따로 낸다.
set -u
cd .
PY=".venv/bin/python"
STATE="runs/d275_pool/state.log"
DETS="engineered,circuit_gf,circuit_pattern,circuit_shuffled,ttc_integrator"
DIRS="data/derived/f3_capture_v5c_d4p4,data/derived/f3_capture_v5c_d5p4,data/derived/f3_capture_v5c_d6p4,data/derived/f3_capture_v5c_d7p4"
POOL="data/derived/f3_capture_v5c_pooled"

echo "$(date -Is) manifest 합치기" | tee -a "$STATE"
env -u PYTHONPATH "$PY" scripts/f3_pool_capture.py --speed 10 --dirs "$DIRS" --out "$POOL" \
    > runs/d275_pool/logs/pool.log 2>&1 || {
      echo "$(date -Is) 실패 합치기" | tee -a "$STATE"; exit 1; }
cat runs/d275_pool/logs/pool.log | tail -1 | tee -a "$STATE"

echo "$(date -Is) 합동 경보 임계 적합 (주)" | tee -a "$STATE"
env -u PYTHONPATH "$PY" scripts/f3_alarm_timing.py --datasets capture --speed 10 \
    --detectors "$DETS" --capture-dir "$POOL" \
    --out reports/f3_alarm_timing_v5c_pooled.json \
    > runs/d275_pool/logs/alarm_pooled.log 2>&1 || {
      echo "$(date -Is) 실패 합동 적합" | tee -a "$STATE"; exit 1; }

echo "$(date -Is) 해독기 적용 (합동)" | tee -a "$STATE"
env -u PYTHONPATH "$PY" scripts/f3_decoder_apply.py --speeds 10 \
    --capture-dir "$POOL" --out reports/f3_decoder_applied_v5c_pooled.json \
    > runs/d275_pool/logs/apply_pooled.log 2>&1 || {
      echo "$(date -Is) 실패 해독기 적용" | tee -a "$STATE"; exit 1; }

for d in 4.4 5.4 6.4 7.4; do
  tag="v5c_d${d/./p}"
  out="reports/f3_alarm_timing_${tag}.json"
  [ -f "$out" ] && { echo "$(date -Is) 건너뜀 진단 ${d}" | tee -a "$STATE"; continue; }
  echo "$(date -Is) 거리별 진단 임계 ${d} m" | tee -a "$STATE"
  env -u PYTHONPATH "$PY" scripts/f3_alarm_timing.py --datasets capture --speed 10 \
      --detectors "$DETS" --capture-dir "data/derived/f3_capture_${tag}" --out "$out" \
      > "runs/d275_pool/logs/alarm_${tag}.log" 2>&1 || {
        echo "$(date -Is) 실패 진단 ${d}" | tee -a "$STATE"; exit 1; }
done
echo "$(date -Is) 합동 임계 + 진단 끝" | tee -a "$STATE"
