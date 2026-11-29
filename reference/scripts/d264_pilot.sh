#!/usr/bin/env bash
# D264 시범: 10 m/s · 4.40 m에서 감지기가 정상 동작하는지 (학습 없음).
# 캡처 → 감지기 경보 시각. 바닥 효과(D104의 4 m 0.000)가 4.40 m에서도 남는지 본다.
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
STATE="runs/d264_pilot/state.log"
CAP="data/derived/f3_capture_d440"
if [ ! -f "${CAP}/manifest_10ms.json" ]; then
  echo "$(date -Is) 캡처 10 m/s · 4.40 m" | tee -a "$STATE"
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_capture.py \
      --speed 10 --distance 4.40 --num_envs 32 --episodes 4 --out-dir "$CAP" \
      > runs/d264_pilot/logs/capture.log 2>&1 || {
        echo "$(date -Is) 실패 캡처" | tee -a "$STATE"; exit 1; }
fi
echo "$(date -Is) 감지기 (engineered · circuit_gf · circuit_pattern)" | tee -a "$STATE"
env -u PYTHONPATH .venv/bin/python scripts/f3_detect.py \
    --speeds 10 --detectors engineered,circuit_gf,circuit_pattern \
    --capture-dir "$CAP" --out reports/f3_detect_d440.json \
    > runs/d264_pilot/logs/detect.log 2>&1 || {
      echo "$(date -Is) 실패 감지기" | tee -a "$STATE"; exit 1; }
echo "$(date -Is) 시범 끝" | tee -a "$STATE"
