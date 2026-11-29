#!/usr/bin/env bash
# D310: 합동 캡처를 **FA ≤ 0.10 작동점**으로 돌려 층별 성적 + 클립별 남은 시간을 낸다.
# 실험 C의 주 판독이 FA ≤ 0.10이므로(D292) 판별력 계산도 같은 작동점에서 해야 한다.
set -u
cd .
PY=".venv/bin/python"
STATE="runs/d310_pool10/state.log"
DETS="engineered,circuit_gf,circuit_pattern,circuit_shuffled,ttc_integrator"
mkdir -p runs/d310_pool10
echo "$(date -Is) 합동 FA0.10 층별 + 클립 기록 시작" | tee -a "$STATE"
env -u PYTHONPATH "$PY" scripts/f3_alarm_timing.py --datasets capture --speed 10 \
    --detectors "$DETS" --capture-dir data/derived/f3_capture_v5c_pooled \
    --main-fa-ceiling 0.10 --by-source \
    --dump-clips reports/f3_clip_records_v5c_pooled_fa010.json \
    --out reports/f3_alarm_timing_v5c_pooled_fa010.json \
    > runs/d310_pool10/run.log 2>&1 || {
      echo "$(date -Is) 실패" | tee -a "$STATE"; exit 1; }
echo "$(date -Is) 끝" | tee -a "$STATE"
