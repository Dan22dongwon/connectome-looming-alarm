#!/usr/bin/env bash
# D292 (ㄴ): 1차 재촬영 캡처에 같은 쓸기 → FA ≤ 0.10 임계로 **1차 폐루프를 다시**.
# 예산은 1차 등록 표와 같은 `--episodes 16`이다 (D288의 어긋남을 되풀이하지 않는다).
set -u
cd .
PY=".venv/bin/python"
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
STATE="runs/d292_first/state.log"
DETS="engineered,circuit_gf,circuit_pattern,circuit_shuffled,ttc_integrator"
mkdir -p runs/d292_first/logs
echo "$(date -Is) 1차 쓸기 (192편)" | tee -a "$STATE"
env -u PYTHONPATH "$PY" scripts/f3_alarm_timing.py --datasets capture --speed 10 \
    --detectors "$DETS" --capture-dir data/derived/f3_capture_v1c \
    --fa-levels 0.0,0.05,0.10,0.20 \
    --out reports/f3_alarm_timing_v1c_sweep.json \
    > runs/d292_first/logs/sweep.log 2>&1 || {
      echo "$(date -Is) 실패 1차 쓸기" | tee -a "$STATE"; exit 1; }
echo "$(date -Is) FA 0.10 임계 파일 만들기" | tee -a "$STATE"
env -u PYTHONPATH "$PY" scripts/f3_fa_timing.py \
    --sweep reports/f3_alarm_timing_v1c_sweep.json --fa-level 0.10 \
    --out reports/f3_alarm_timing_v1c_fa010.json \
    > runs/d292_first/logs/pick.log 2>&1 || {
      echo "$(date -Is) 실패 임계 파일" | tee -a "$STATE"; exit 1; }
echo "$(date -Is) 1차 폐루프 (FA<=0.10, 16편 예산)" | tee -a "$STATE"
OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_rule_gate.py \
    --detectors "$DETS" --num_envs 32 --episodes 16 --seed 20271101 \
    --timing reports/f3_alarm_timing_v1c_fa010.json \
    --dump-closed-loop reports/f3_closed_loop_records_v1c_fa010.json \
    --out reports/f3_rule_gate_v1c_fa010.json \
    > runs/d292_first/logs/rule_gate.log 2>&1 || {
      echo "$(date -Is) 실패 폐루프" | tee -a "$STATE"; exit 1; }
echo "$(date -Is) D292 1차 끝" | tee -a "$STATE"
