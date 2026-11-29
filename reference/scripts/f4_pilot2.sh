#!/usr/bin/env bash
# 파일럿 2차 P0~P5 (D412 §5). 여섯 조건이 **같은** 출발 체크포인트·환경·예산을 쓴다.
# P0는 기존 수치를 복사하는 것이 아니라 같은 예산의 추가 학습 효과를 통제하는 조건이다.
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
STATE="runs/f4_pilot2_state.log"
REG="reports/f4/f4_pilot2_registration.json"
read_reg() { env -u PYTHONPATH python3 -c "
import json;d=json.load(open('$REG'));print($1)"; }
SEED=$(read_reg "d['scope']['train_seed']")
ENVS=$(read_reg "d['scope']['num_envs']")
ITERS=$(read_reg "d['scope']['iterations']")
note() { echo "$(date -Is) $*" | tee -a "$STATE"; }

note "파일럿 2차 시작 (시드 ${SEED} · ${ENVS}환경 × ${ITERS}반복 · 여섯 조건)"
for arm in P0 P1 P2 P3 P4 P5; do
  run_id="f4_pilot2_${arm}_seed${SEED}"
  if [ -f "runs/${run_id}/train.json" ]; then
    note "건너뜀 ${arm} (이미 돌았다)"; continue
  fi
  note "학습 ${arm} (${run_id})"
  start=$(date +%s)
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f4_train.py \
      --phase 3 --arm "$arm" --seed "$SEED" --num_envs "$ENVS" \
      --iterations "$ITERS" --resume v5 --run_id "$run_id" \
      > "runs/${run_id}_train.log" 2>&1 || {
        note "실패 ${arm} - 멈춘다. 실패한 결과도 남긴다"
        tail -25 "runs/${run_id}_train.log"; exit 1; }
  note "학습 완료 ${arm} ($(( ($(date +%s)-start)/60 ))분 $(( ($(date +%s)-start)%60 ))초)"
done
note "여섯 조건 끝 - 검증 평가로 넘어간다 (scripts/f4_pilot2_eval.sh)"
