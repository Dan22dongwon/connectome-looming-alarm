#!/usr/bin/env bash
# D283: 1차를 **v1 + 보정 +8.2°(설정) + 일치 결합**으로 다시 찍어 등록 보정을 재적합하고
# 그 임계로 **1차 사람 규칙 표**를 다시 낸다. 재고 기하 산출물은 지우지 않는다.
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
PY=".venv/bin/python"
STATE="runs/d283_first/state.log"
DETS="engineered,circuit_gf,circuit_pattern,circuit_shuffled,ttc_integrator"
CAP="data/derived/f3_capture_v1c"
mkdir -p runs/d283_first/logs

if [ ! -f "${CAP}/manifest_10ms.json" ]; then
  echo "$(date -Is) 캡처 (v1 · 보정 설정값 · 일치 결합)" | tee -a "$STATE"
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_capture.py \
      --speed 10 --distance 6.0 --num_envs 32 --episodes 2 \
      --controller v1 --coupling coincide --out-dir "$CAP" \
      > runs/d283_first/logs/capture.log 2>&1 || {
        echo "$(date -Is) 실패 캡처" | tee -a "$STATE"; exit 1; }
fi
echo "$(date -Is) 감지기" | tee -a "$STATE"
env -u PYTHONPATH "$PY" scripts/f3_detect.py --speeds 10 --detectors "$DETS" \
    --capture-dir "$CAP" --out reports/f3_detect_v1c.json \
    > runs/d283_first/logs/detect.log 2>&1 || {
      echo "$(date -Is) 실패 감지기" | tee -a "$STATE"; exit 1; }
echo "$(date -Is) 해독기 적용" | tee -a "$STATE"
env -u PYTHONPATH "$PY" scripts/f3_decoder_apply.py --speeds 10 \
    --capture-dir "$CAP" --out reports/f3_decoder_applied_v1c.json \
    > runs/d283_first/logs/apply.log 2>&1 || {
      echo "$(date -Is) 실패 해독기 적용" | tee -a "$STATE"; exit 1; }
echo "$(date -Is) 경보 재적합 (등록 보정)" | tee -a "$STATE"
env -u PYTHONPATH "$PY" scripts/f3_alarm_timing.py --datasets capture --speed 10 \
    --detectors "$DETS" --capture-dir "$CAP" \
    --dump-clips reports/f3_clip_records_v1c.json \
    --out reports/f3_alarm_timing_v1c.json \
    > runs/d283_first/logs/alarm.log 2>&1 || {
      echo "$(date -Is) 실패 경보 재적합" | tee -a "$STATE"; exit 1; }
echo "$(date -Is) 규칙 표 재생성 (같은 공·같은 방식·시드 20271101)" | tee -a "$STATE"
OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_rule_gate.py \
    --detectors "$DETS" --num_envs 32 --episodes 32 --seed 20271101 \
    --timing reports/f3_alarm_timing_v1c.json \
    --clip-records reports/f3_clip_records_v1c.json \
    --dump-closed-loop reports/f3_closed_loop_records_v1c.json \
    --out reports/f3_rule_gate_v1c.json \
    > runs/d283_first/logs/rule_gate.log 2>&1 || {
      echo "$(date -Is) 실패 규칙 표" | tee -a "$STATE"; exit 1; }
echo "$(date -Is) D283 끝" | tee -a "$STATE"
