#!/usr/bin/env bash
# D306 재측정: 선행 0.7 s × 두 조건 2칸. 고친 축(xyzw)으로 비움·T90·분해를 다시 낸다.
set -u
cd .
STATE="runs/expA_t90/state.log"
mkdir -p runs/expA_t90
echo "$(date -Is) T90 2칸 재측정 시작" | tee -a "$STATE"
OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH \
    <LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python scripts/f3_expA.py \
    --num_envs 32 --episodes 20 --seed 20281101 --distance 7.4 \
    --aim-offsets 0.15,0.0 --leads 0.7 \
    --dump-episodes reports/f3_expA_episodes_t90.json \
    --out reports/f3_expA_t90.json > runs/expA_t90/run.log 2>&1 || {
      echo "$(date -Is) 실패 재측정" | tee -a "$STATE"; exit 1; }
echo "$(date -Is) 재측정 끝" | tee -a "$STATE"
