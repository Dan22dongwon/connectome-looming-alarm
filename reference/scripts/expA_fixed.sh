#!/usr/bin/env bash
# D302 재실행 + D303 세밀 격자: 조준 **오프셋** {0.15, 0.0} × 선행 아홉 칸 = 18칸.
# 필요 변위는 등록 대응표에서 유도된다(0.15 → 0.22 · 0 → 0.37). 기록 덤프 포함.
set -u
cd .
STATE="runs/expA_fixed/state.log"
mkdir -p runs/expA_fixed
echo "$(date -Is) 실험 A 재실행 시작 (18칸 · 오프셋 0.15/0.0)" | tee -a "$STATE"
OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH \
    <LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python scripts/f3_expA.py \
    --num_envs 32 --episodes 20 --seed 20281101 --distance 7.4 \
    --aim-offsets 0.15,0.0 \
    --dump-episodes reports/f3_expA_episodes_fixed.json \
    --out reports/f3_expA_fixed.json > runs/expA_fixed/run.log 2>&1 || {
      echo "$(date -Is) 실패 재실행" | tee -a "$STATE"; exit 1; }
echo "$(date -Is) 재실행 끝" | tee -a "$STATE"
