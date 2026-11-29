#!/usr/bin/env bash
# D263 시범 한 바퀴: v5 · 짝 모드 · 2차 시간표(L=1.8 · 창 2.0)로 비용을 잰다.
# 설정은 1차 한 바퀴와 **같은 깃발**(관문 8차, D154 조건 3)이고 신호는 ① 정답이다.
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
V5="./runs/f1_v5_seed20250615/rsl_rl/model_4999.pt"
STATE="runs/d263_lap/state.log"
echo "$(date -Is) 시작 (v5 · paired · L=1.8/창 2.0)" | tee -a "$STATE"
OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_train.py \
    --signal oracle --seed 20271101 --controller v5 --paired --checkpoint "$V5" \
    --iterations 600 --steps_per_env 160 --num_envs 256 \
    --action-mode discrete3 --shaping on --imitate on --entropy-coef 0.002 \
    --out reports/f3_lap_v5_paired_seed20271101.json \
    --log-suffix d263_lap \
    > runs/d263_lap/logs/train.log 2>&1
code=$?
echo "$(date -Is) 끝 exit=${code}" | tee -a "$STATE"
exit $code
