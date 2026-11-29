#!/usr/bin/env bash
# D292 (ㄱ): 합동 캡처에 **네 FA 기준점 쓸기 + 합동 임계 층별 성적**을 한 실행으로.
# 주 작동점은 바뀌지 않는다 - fa_sweeps·by_source_rows가 더 붙을 뿐이다.
set -u
cd .
PY=".venv/bin/python"
STATE="runs/d292_pool/state.log"
DETS="engineered,circuit_gf,circuit_pattern,circuit_shuffled,ttc_integrator"
mkdir -p runs/d292_pool/logs
echo "$(date -Is) 합동 쓸기 + 층별 (1536편)" | tee -a "$STATE"
env -u PYTHONPATH "$PY" scripts/f3_alarm_timing.py --datasets capture --speed 10 \
    --detectors "$DETS" --capture-dir data/derived/f3_capture_v5c_pooled \
    --fa-levels 0.0,0.05,0.10,0.20 --by-source \
    --dump-clips reports/f3_clip_records_v5c_pooled.json \
    --out reports/f3_alarm_timing_v5c_pooled_sweep.json \
    > runs/d292_pool/logs/sweep.log 2>&1 || {
      echo "$(date -Is) 실패 합동 쓸기" | tee -a "$STATE"; exit 1; }
echo "$(date -Is) D292 합동 끝" | tee -a "$STATE"
