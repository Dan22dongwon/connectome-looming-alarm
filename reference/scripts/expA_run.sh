#!/usr/bin/env bash
# 실험 A (D272·D299): 10칸. 예산 20 = 칸당 공 약 580개 (시범 측정: 예산 2 → 58공).
set -u
cd .
STATE="runs/expA/state.log"
mkdir -p runs/expA
echo "$(date -Is) 실험 A 시작 (10칸 · 예산 20 · 시드 20281101 · 7.4 m)" | tee -a "$STATE"
OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH \
    <LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python scripts/f3_expA.py \
    --num_envs 32 --episodes 20 --seed 20281101 --distance 7.4 \
    --out reports/f3_expA.json > runs/expA/run.log 2>&1 || {
      echo "$(date -Is) 실패 실험 A" | tee -a "$STATE"; exit 1; }
echo "$(date -Is) 실험 A 끝" | tee -a "$STATE"
