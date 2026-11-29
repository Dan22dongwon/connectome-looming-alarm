#!/usr/bin/env bash
# D295 보조 판독의 경보 임계: **로봇 적합 해독기**로 합동 캡처를 FA <= 0.10에서 보정한다.
# 주 판독(dev 적합) 산출물은 덮지 않는다 - 파일 이름이 다르다.
set -u
cd .
PY=".venv/bin/python"
STATE="runs/d313_sec_timing/state.log"
DETS="engineered,circuit_gf,circuit_pattern,circuit_shuffled,ttc_integrator"
mkdir -p runs/d313_sec_timing
echo "$(date -Is) 보조 판독 경보 임계 시작 (로봇 적합 · FA<=0.10 · 1,536편)" | tee -a "$STATE"
env -u PYTHONPATH "$PY" scripts/f3_alarm_timing.py --datasets capture --speed 10 \
    --detectors "$DETS" --capture-dir data/derived/f3_capture_v5c_pooled \
    --alarm-decoders reports/f3_alarm_decoders_robot_v5c.json \
    --decoders reports/f3_decoders_robot_v5c.json \
    --main-fa-ceiling 0.10 --by-source \
    --dump-clips reports/f3_clip_records_v5c_robot_fa010.json \
    --out reports/f3_alarm_timing_v5c_robot_fa010.json \
    > runs/d313_sec_timing/run.log 2>&1 || {
      echo "$(date -Is) 실패" | tee -a "$STATE"; exit 1; }
echo "$(date -Is) 끝" | tee -a "$STATE"
