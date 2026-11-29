#!/usr/bin/env bash
# C1 (D375 · D379): 바닥선·천장선 세 팔을 실험 C 8칸에서 돌린다. 감지기·보정·학습 없음.
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
STATE="runs/d375/state.log"
SEED=20291101
mkdir -p runs/d375/logs
CELLS=(
  "4.4 0.15 20" "5.4 0.15 20" "6.4 0.15 20" "7.4 0.15 20"
  "4.4 0.00 7"  "5.4 0.00 20" "6.4 0.00 20" "7.4 0.00 20"
)
echo "$(date -Is) C1 시작 - 팔 셋(⑤a·⑤b·①) × 8칸 · 선행 0.54 s · 시드 $SEED" | tee -a "$STATE"
for cell in "${CELLS[@]}"; do
  set -- $cell
  d="$1"; aim="$2"; eps="$3"
  tag="d${d/./p}_off${aim/./p}"
  out="reports/f3_c1_${tag}.json"
  if [ -f "$out" ]; then
    echo "$(date -Is) C1 건너뜀 ${tag} (이미 있다)" | tee -a "$STATE"; continue
  fi
  echo "$(date -Is) C1 칸 ${d} m · 조준 ${aim} 시작" | tee -a "$STATE"
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/c1_floor_ceiling.py \
      --num_envs 32 --episodes "$eps" --seed "$SEED" \
      --distance "$d" --fixed-aim "$aim" --oracle-lead 0.54 \
      --plan-start "runs/d375/plan_start_main_${tag}.json" \
      --out "$out" \
      > "runs/d375/logs/${tag}.log" 2>&1 || {
        echo "$(date -Is) C1 실패 ${tag}" | tee -a "$STATE"; exit 1; }
  grep -E "^\[(constant|oracle)" "runs/d375/logs/${tag}.log" | tee -a "$STATE"
  echo "$(date -Is) C1 칸 ${tag} 끝" | tee -a "$STATE"
done
echo "$(date -Is) C1 끝" | tee -a "$STATE"
