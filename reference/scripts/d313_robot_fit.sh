#!/usr/bin/env bash
# D295·D296: 보조 판독용 **로봇 적합 해독기**를 2차 보정 캡처(합동 1,536편, 시드
# 20271101)로 적합하고 층 떼기 품질 검사를 낸다. 주 판독(dev 적합)은 건드리지 않는다.
set -u
cd .
PY=".venv/bin/python"
STATE="runs/d313_robotfit/state.log"
mkdir -p runs/d313_robotfit
echo "$(date -Is) 로봇 적합 해독기 시작 (1,536편 · 다섯 감지기)" | tee -a "$STATE"
env -u PYTHONPATH "$PY" scripts/f3_fit_robot_decoder.py \
    --capture-dir data/derived/f3_capture_v5c_pooled --speed 10 \
    --out-alarm reports/f3_alarm_decoders_robot_v5c.json \
    --out-direction reports/f3_decoders_robot_v5c.json \
    --out reports/f3_robot_decoder_fit.json \
    > runs/d313_robotfit/run.log 2>&1 || {
      echo "$(date -Is) 실패" | tee -a "$STATE"; exit 1; }
tail -8 runs/d313_robotfit/run.log | tee -a "$STATE"
echo "$(date -Is) 끝" | tee -a "$STATE"
