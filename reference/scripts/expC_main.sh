#!/usr/bin/env bash
# 실험 C 주 판독 (D270 · D292 · D311): 네 층 × 두 조준 = **8칸 실행**.
# 판독 = 해독기 확률, 작동점 = **FA ≤ 0.10**(합동 임계, D292). 학습 없음.
# 바닥 칸(중앙 조준 × 4.4 m, D287)도 **돌린다** - H2 합동 판정에서만 뺀다(규칙 5).
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
STATE="runs/expC_main/state.log"
DETS="engineered,circuit_gf,circuit_pattern,circuit_shuffled,ttc_integrator"
TIMING="reports/f3_alarm_timing_v5c_pooled_fa010.json"
CLIPS="reports/f3_clip_records_v5c_pooled_fa010.json"
SEED=20291101
mkdir -p runs/expC_main/logs

# 칸: 거리 조준오프셋 에피소드.
# `--episodes`는 **걸음 예산**(episodes × max_episode_length)이고 조기 종료(D142) 때문에
# 장면이 더 들어간다. 실측(32환경 · 7.4 m · 2에피소드 → 공 55~65)으로 **에피소드당 공
# 약 29.5개**다 → 575공은 20에피소드, 192공은 7에피소드. 실현 공 수는 표에 적는다.
CELLS=(
  "4.4 0.15 20"   # 공 ≈ 590
  "5.4 0.15 20"
  "6.4 0.15 20"
  "7.4 0.15 20"
  "4.4 0.00 7"    # 제외(바닥) - 공 ≈ 207 (D311)
  "5.4 0.00 20"
  "6.4 0.00 20"
  "7.4 0.00 20"
)
echo "$(date -Is) 실험 C 주 판독 8칸 시작 (FA<=0.10 · 짝 에피소드 · 시드 ${SEED})" | tee -a "$STATE"
for cell in "${CELLS[@]}"; do
  set -- $cell
  d="$1"; aim="$2"; eps="$3"
  tag="d${d/./p}_off${aim/./p}"
  OUT="reports/f3_expC_main_${tag}.json"
  if [ -f "$OUT" ]; then
    echo "$(date -Is) 건너뜀 ${tag} (이미 있다)" | tee -a "$STATE"; continue
  fi
  echo "$(date -Is) 칸 ${d} m · 조준 ${aim} · ${eps}에피소드 시작" | tee -a "$STATE"
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_rule_gate.py \
      --detectors "$DETS" --num_envs 32 --episodes "$eps" --seed "$SEED" \
      --surrogate off \
      --speed 10 --distance "$d" --fixed-aim "$aim" --paired \
      --timing "$TIMING" --clip-records "$CLIPS" \
      --dump-closed-loop "reports/f3_expC_records_${tag}.json" \
      --out "$OUT" \
      > "runs/expC_main/logs/${tag}.log" 2>&1 || {
        echo "$(date -Is) 실패 ${tag}" | tee -a "$STATE"; exit 1; }
  echo "$(date -Is) 칸 ${tag} 끝" | tee -a "$STATE"
done
echo "$(date -Is) 실험 C 주 판독 끝" | tee -a "$STATE"
