#!/usr/bin/env bash
# 파일럿 2차 검증 평가 (D412 §6). **검증 시드만** 쓴다 - 최종 평가 시드는 선정 뒤 한 번.
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
STATE="runs/f4_pilot2_eval_state.log"
REG="reports/f4/f4_pilot2_registration.json"
read_reg() { env -u PYTHONPATH python3 -c "
import json;d=json.load(open('$REG'));print($1)"; }
VAL=$(read_reg "d['evaluation']['validation_seed']")
SEED=$(read_reg "d['scope']['train_seed']")
note() { echo "$(date -Is) $*" | tee -a "$STATE"; }

for arm in P0 P1 P2 P3 P4 P5; do
  run="runs/f4_pilot2_${arm}_seed${SEED}/rsl_rl"
  ck=$(ls -1 "$run"/model_*.pt 2>/dev/null | sed 's/.*model_\([0-9]*\)\.pt/\1 &/' \
       | sort -n | tail -1 | cut -d' ' -f2)
  [ -n "$ck" ] || { note "체크포인트가 없다 ${arm} - 멈춘다"; exit 1; }
  note "조건 ${arm} 마지막 체크포인트: $ck"
  out="reports/f4_stand_dodge_${arm}_val${VAL}.json"
  if [ ! -f "$out" ]; then
    note "구간 평가 ${arm} (검증 시드 ${VAL})"
    OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f4_stand_dodge_eval.py \
      --label "${arm}_val${VAL}" --checkpoint "$ck" --max_vy 2.0 --seed "$VAL" \
      --num_envs 256 --stages settle,stand30,dodge,reversal \
      > "runs/f4_pilot2_valeval_${arm}.log" 2>&1 || {
        note "실패 ${arm} 구간 평가 - 멈춘다"; tail -20 "runs/f4_pilot2_valeval_${arm}.log"; exit 1; }
  else note "건너뜀 ${arm} 구간 평가"; fi
  aout="reports/f4_safety_audit_${arm}_val${VAL}.json"
  if [ ! -f "$aout" ]; then
    note "관절 감사 ${arm} (검증 시드 ${VAL})"
    OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f4_safety_audit.py \
      --label "${arm}_val${VAL}" --checkpoint "$ck" --num_envs 64 --seed "$VAL" \
      > "runs/f4_pilot2_valaudit_${arm}.log" 2>&1 || {
        note "실패 ${arm} 관절 감사 - 멈춘다"; tail -20 "runs/f4_pilot2_valaudit_${arm}.log"; exit 1; }
  else note "건너뜀 ${arm} 관절 감사"; fi
done
note "검증 평가 끝 - 관문 적용과 선정으로 넘어간다"
