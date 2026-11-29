#!/usr/bin/env bash
# D303 확정: 선행 0.42~0.58 s(0.02 간격) × 두 조건. 0.50은 앞 회와 겹쳐 대조로 쓴다.
set -u
cd .
STATE="runs/expA_fine/state.log"
mkdir -p runs/expA_fine
echo "$(date -Is) 세밀 격자 시작 (18칸 · 0.42~0.58)" | tee -a "$STATE"
OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH \
    <LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python scripts/f3_expA.py \
    --num_envs 32 --episodes 20 --seed 20281101 --distance 7.4 \
    --aim-offsets 0.15,0.0 \
    --leads 0.42,0.44,0.46,0.48,0.50,0.52,0.54,0.56,0.58 \
    --dump-episodes reports/f3_expA_episodes_fine.json \
    --out reports/f3_expA_fine.json > runs/expA_fine/run.log 2>&1 || {
      echo "$(date -Is) 실패 세밀 격자" | tee -a "$STATE"; exit 1; }
echo "$(date -Is) 세밀 격자 끝" | tee -a "$STATE"
