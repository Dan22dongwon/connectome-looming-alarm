#!/usr/bin/env bash
# 파일럿 3차 평가 (D416 §1·§5). 정지·회피 512환경 + 목표각 제한 사슬 감사.
#   bash scripts/f4_pilot3_eval.sh            # R0 R1
set -euo pipefail
cd "$(dirname "$0")/.."
ISAAC="$HOME/miniforge3/envs/isaac_env/bin/python"
REG="reports/f4/f4_pilot3_registration.json"
read -r SEED VAL ENVS CLIPENVS <<< "$(env -u PYTHONPATH .venv/bin/python -c "
import json; d=json.load(open('$REG'))
print(d['scope']['train_seed'], d['evaluation']['seed'],
      d['evaluation']['standing_envs'], 128)")"
STATE="runs/f4_pilot3_eval_state.log"
ARMS=("$@"); [ ${#ARMS[@]} -gt 0 ] || ARMS=(R0 R1)
note() { echo "$(date -Is) $*" | tee -a "$STATE"; }

note "평가 시작 (검증 시드 ${VAL} · 구간 ${ENVS}환경 · 사슬 감사 ${CLIPENVS}환경 · ${ARMS[*]})"
for arm in "${ARMS[@]}"; do
  ck="runs/f4_pilot3_${arm}_seed${SEED}/rsl_rl/model_5998.pt"
  [ -f "$ck" ] || { note "체크포인트가 없다: $ck"; exit 1; }
  out="reports/f4_stand_dodge_${arm}_val${VAL}.json"
  if [ ! -f "$out" ]; then
    note "구간 평가 ${arm} (${ENVS}환경)"
    OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f4_stand_dodge_eval.py \
      --label "${arm}_val${VAL}" --checkpoint "$ck" --max_vy 2.0 --seed "$VAL" \
      --num_envs "$ENVS" --stages settle,stand30,dodge,reversal \
      > "runs/f4_pilot3_eval_${arm}.log" 2>&1 || {
        note "실패 ${arm} 구간 평가 - 멈춘다"; tail -20 "runs/f4_pilot3_eval_${arm}.log"; exit 1; }
  else note "건너뜀 ${arm} 구간 평가"; fi
  out2="reports/f4_clip_audit_${arm}_s${VAL}.json"
  if [ ! -f "$out2" ]; then
    note "사슬 감사 ${arm} (det + stoch)"
    OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f4_clip_audit.py \
      --label "$arm" --checkpoint "$ck" --seed "$VAL" --num_envs "$CLIPENVS" \
      > "runs/f4_pilot3_clip_${arm}.log" 2>&1 || {
        note "실패 ${arm} 사슬 감사 - 멈춘다"; tail -20 "runs/f4_pilot3_clip_${arm}.log"; exit 1; }
  else note "건너뜀 ${arm} 사슬 감사"; fi
done
note "평가 끝 - 판정으로 넘어간다 (scripts/f4_pilot3_verdict.py)"
