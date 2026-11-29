#!/usr/bin/env bash
# 학습된 정책의 **폐루프 평가** 25회 (D196 사전 등록 · D178 간격 · D193 선행 시간).
#
# 한 회가 ⓐ 대리와 ⓑ 폐루프를 **같은 정책으로** 재고
# `reports/f3_loop_<신호>_seed<시드>.json`과 폐루프 기록을 남긴다.
#
# 묶음 순서는 **시드 우선**이다 (D156과 같은 이유): 중간에 끊겨도 모든 입력이 같은
# 시드 수를 갖는다. 출력이 이미 있는 회는 **건너뛴다** - 끊겨도 이어서 돈다.
# 한 회라도 exit≠0이면 **멈춘다** (실패를 묻지 않는다, 규칙 5).
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
LOGDIR="runs/f3_loop/logs"
STATE="runs/f3_loop/state.log"
mkdir -p "$LOGDIR"

SIGNALS="surrogate_circuit_gf surrogate_circuit_pattern surrogate_engineered surrogate_circuit_shuffled surrogate_ttc_integrator"
SEEDS="20271101 20261019 20250615 20240312 20230907"

say() { echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$STATE"; }

say "폐루프 평가 배치 착수 (25회, D196). 32환경 × 18칸 = 시드당 공 약 576건"
done_n=0
skip_n=0
for seed in $SEEDS; do
  for sig in $SIGNALS; do
    out="reports/f3_loop_${sig}_seed${seed}.json"
    rec="reports/f3_loop_records_${sig}_seed${seed}.json"
    log="${LOGDIR}/${sig}_seed${seed}.log"
    if [ -f "$out" ]; then
      skip_n=$((skip_n+1)); say "건너뜀 (출력 있음) ${sig} 시드 ${seed}"; continue
    fi
    say "착수 ${sig} 시드 ${seed}"
    start=$(date +%s)
    OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_policy_loop.py \
        --signal "$sig" --seed "$seed" \
        --num_envs 32 \
        --out "$out" --dump-closed-loop "$rec" \
        > "$log" 2>&1
    code=$?
    mins=$(( ($(date +%s) - start) / 60 ))
    if [ "$code" -ne 0 ]; then
      say "실패 ${sig} 시드 ${seed} exit=${code} (${mins}분) - 배치를 멈춘다. 기록: ${log}"
      exit "$code"
    fi
    grep -E "^\[(대리|폐루프|간격)\]" "$log" | sed 's/^/    /' | tee -a "$STATE"
    done_n=$((done_n+1))
    say "완료 ${sig} 시드 ${seed} (${mins}분)"
  done
done
say "배치 끝 - 새로 돈 회 ${done_n} · 건너뛴 회 ${skip_n}"
