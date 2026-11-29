#!/usr/bin/env bash
# 실험 C 보조 판독 (D295 · D296 · D304): 6.4 · 7.4 m × 두 조준 = 4칸.
# 해독기 = **로봇 보정 캡처 적합**(D313), 작동점 = FA <= 0.10(같은 캡처에서 보정).
# 장면·시드·짝·에피소드는 주 판독과 **같다** - 같은 공이 두 판독에 나온다.
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
STATE="runs/expC_secondary/state.log"
DETS="engineered,circuit_gf,circuit_pattern,circuit_shuffled,ttc_integrator"
TIMING="reports/f3_alarm_timing_v5c_robot_fa010.json"
CLIPS="reports/f3_clip_records_v5c_robot_fa010.json"
ALARM_DEC="reports/f3_alarm_decoders_robot_v5c.json"
DIR_DEC="reports/f3_decoders_robot_v5c.json"
SEED=20291101
mkdir -p runs/expC_secondary/logs
for f in "$TIMING" "$ALARM_DEC" "$DIR_DEC"; do
  [ -f "$f" ] || { echo "$(date -Is) 실패 - 없는 파일 $f" | tee -a "$STATE"; exit 1; }
done
CELLS=(
  "6.4 0.15 20"
  "7.4 0.15 20"
  "6.4 0.00 20"
  "7.4 0.00 20"
)
echo "$(date -Is) 실험 C 보조 판독 4칸 시작 (로봇 적합 · FA<=0.10 · 짝 · 시드 ${SEED})" | tee -a "$STATE"
for cell in "${CELLS[@]}"; do
  set -- $cell
  d="$1"; aim="$2"; eps="$3"
  tag="d${d/./p}_off${aim/./p}"
  OUT="reports/f3_expC_sec_${tag}.json"
  if [ -f "$OUT" ]; then
    echo "$(date -Is) 건너뜀 ${tag} (이미 있다)" | tee -a "$STATE"; continue
  fi
  echo "$(date -Is) 칸 ${d} m · 조준 ${aim} · ${eps}에피소드 시작" | tee -a "$STATE"
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_rule_gate.py \
      --detectors "$DETS" --num_envs 32 --episodes "$eps" --seed "$SEED" \
      --surrogate off \
      --speed 10 --distance "$d" --fixed-aim "$aim" --paired \
      --timing "$TIMING" --clip-records "$CLIPS" \
      --alarm-decoders "$ALARM_DEC" --decoders "$DIR_DEC" \
      --dump-closed-loop "reports/f3_expC_sec_records_${tag}.json" \
      --out "$OUT" \
      > "runs/expC_secondary/logs/${tag}.log" 2>&1 || {
        echo "$(date -Is) 실패 ${tag}" | tee -a "$STATE"; exit 1; }
  echo "$(date -Is) 칸 ${tag} 끝" | tee -a "$STATE"
done
echo "$(date -Is) 실험 C 보조 판독 끝" | tee -a "$STATE"
