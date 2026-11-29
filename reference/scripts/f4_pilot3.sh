#!/usr/bin/env bash
# 파일럿 3차 학습 (D416). 기본은 **1단계(R0·R1)**만 돈다.
#   bash scripts/f4_pilot3.sh            # R0 R1
#   bash scripts/f4_pilot3.sh R2 R3 R4 R5
# 조건은 reports/f4/f4_pilot3_registration.json에서 읽는다 - 여기서 손으로 적지 않는다.
set -euo pipefail
cd "$(dirname "$0")/.."
ISAAC="$HOME/miniforge3/envs/isaac_env/bin/python"
REG="reports/f4/f4_pilot3_registration.json"
[ -f "$REG" ] || { echo "등록 파일이 없다: $REG"; exit 1; }
SEED=$(env -u PYTHONPATH .venv/bin/python -c "import json;print(json.load(open('$REG'))['scope']['train_seed'])")
ENVS=$(env -u PYTHONPATH .venv/bin/python -c "import json;print(json.load(open('$REG'))['scope']['num_envs'])")
ITERS=$(env -u PYTHONPATH .venv/bin/python -c "import json;print(json.load(open('$REG'))['scope']['iterations'])")
STATE="runs/f4_pilot3_state.log"
ARMS=("$@"); [ ${#ARMS[@]} -gt 0 ] || ARMS=(R0 R1)
note() { echo "$(date -Is) $*" | tee -a "$STATE"; }

note "파일럿 3차 시작 (시드 ${SEED} · ${ENVS}환경 × ${ITERS}반복 · 조건 ${ARMS[*]})"
for arm in "${ARMS[@]}"; do
  run_id="f4_pilot3_${arm}_seed${SEED}"
  if [ -f "runs/${run_id}/train.json" ]; then note "건너뜀 ${arm} (이미 돌았다)"; continue; fi
  note "학습 ${arm} (${run_id})"
  start=$(date +%s)
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f4_train.py \
      --phase 3 --arm "$arm" --seed "$SEED" --num_envs "$ENVS" \
      --iterations "$ITERS" --resume v5 --run_id "$run_id" \
      > "runs/${run_id}_train.log" 2>&1 || {
        note "실패 ${arm} - 멈춘다. 실패한 기록도 남긴다"
        exit 1
      }
  note "학습 완료 ${arm} ($(( ($(date +%s) - start) / 60 ))분 $(( ($(date +%s) - start) % 60 ))초)"
done
note "조건 ${ARMS[*]} 끝 - 평가로 넘어간다 (scripts/f4_pilot3_eval.sh)"
