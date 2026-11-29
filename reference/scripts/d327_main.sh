#!/usr/bin/env bash
# D327 (ㄴ): 주 판독 폐루프 **8칸 실행**(판정 7칸). 실험 C 주 판독과 같은 칸·시드·
# 에피소드이고, 판독마다 **⑥의 계획 번호 묶음**에서 시작한다(--plan-start).
# 전역 섞기 5개를 **먼저** 돌고 반구 보존 2개를 잇는다 - (다)의 열이 먼저 완성된다.
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
STATE="runs/d327/state.log"
RO="reports/f3_gf_readouts_v5c.json"
SEED=20291101
mkdir -p runs/d327/logs
[ -f "$RO" ] || { echo "$(date -Is) (ㄴ) 실패 - $RO 없다" | tee -a "$STATE"; exit 1; }
CELLS=(
  "4.4 0.15 20" "5.4 0.15 20" "6.4 0.15 20" "7.4 0.15 20"
  "4.4 0.00 7"  "5.4 0.00 20" "6.4 0.00 20" "7.4 0.00 20"
)
GLOBAL="circuit_shuffled_gf_s1,circuit_shuffled_gf_s2,circuit_shuffled_gf_s3,circuit_shuffled_gf_s4,circuit_shuffled_gf_s5"
HEMI="circuit_hemi_gf_s3,circuit_hemi_gf_s2"
run_group () {
  local dets="$1" label="$2"
  for cell in "${CELLS[@]}"; do
    set -- $cell
    local d="$1" aim="$2" eps="$3"
    local tag="d${d/./p}_off${aim/./p}"
    local out="reports/f3_d327_${label}_${tag}.json"
    if [ -f "$out" ]; then
      echo "$(date -Is) (ㄴ) 건너뜀 ${label} ${tag}" | tee -a "$STATE"; continue
    fi
    echo "$(date -Is) (ㄴ) ${label} 칸 ${d} m · 조준 ${aim} 시작" | tee -a "$STATE"
    OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_rule_gate.py \
        --detectors "$dets" --num_envs 32 --episodes "$eps" --seed "$SEED" \
        --surrogate off --speed 10 --distance "$d" --fixed-aim "$aim" --paired \
        --readout-report "$RO" \
        --plan-start "runs/d327/plan_start_main_${tag}.json" \
        --dump-closed-loop "reports/f3_d327_${label}_records_${tag}.json" \
        --out "$out" \
        > "runs/d327/logs/main_${label}_${tag}.log" 2>&1 || {
          echo "$(date -Is) (ㄴ) 실패 ${label} ${tag}" | tee -a "$STATE"; exit 1; }
    echo "$(date -Is) (ㄴ) ${label} ${tag} 끝" | tee -a "$STATE"
  done
}
echo "$(date -Is) (ㄴ) 주 판독 시작 - 전역 5개 먼저" | tee -a "$STATE"
run_group "$GLOBAL" global
echo "$(date -Is) (ㄴ) 전역 끝 → 반구 보존 2개" | tee -a "$STATE"
run_group "$HEMI" hemi
echo "$(date -Is) (ㄴ) 주 판독 끝" | tee -a "$STATE"
