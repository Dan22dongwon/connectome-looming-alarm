#!/usr/bin/env bash
# D300·D301: 같은 시드(20281101)·같은 예산으로 **에피소드별 기록**을 남긴다.
# 결정적이므로 칸 요약은 reports/f3_expA.json과 같아야 한다 (대조로 확인한다).
set -u
cd .
STATE="runs/expA_dump/state.log"
mkdir -p runs/expA_dump
echo "$(date -Is) 실험 A 기록 회 시작" | tee -a "$STATE"
OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH \
    <LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python scripts/f3_expA.py \
    --num_envs 32 --episodes 20 --seed 20281101 --distance 7.4 \
    --dump-episodes reports/f3_expA_episodes.json \
    --out reports/f3_expA_rerun.json > runs/expA_dump/run.log 2>&1 || {
      echo "$(date -Is) 실패 기록 회" | tee -a "$STATE"; exit 1; }
echo "$(date -Is) 기록 회 끝" | tee -a "$STATE"
