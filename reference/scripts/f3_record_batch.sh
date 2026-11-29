#!/usr/bin/env bash
# D179 녹화 2회: **학습된 정책**의 ⑥ GF 단독과 ④ 공학식을 **같은 공**으로 나란히.
#
# 같은 공 `[추정]`: 시드·환경 수·칸 수를 같게 두면 공 발사 난수 흐름이 같다 - 감지기는
# 공 생성에 끼어들지 않는다. 확인은 녹화 기록의 `bearing_deg` 열을 맞춰 본다.
#
# 걸으며 생기는 자기운동 헛경보 장면은 **정책이 스스로 움직일 때** 잡힌다
# (`f3_record.cell_of`가 이동 상태로 칸을 가른다, D179).
# 대리(ⓐ)는 끈다 - 녹화는 폐루프 장면만 본다.
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
LOGDIR="runs/f3_loop/logs"
STATE="runs/f3_loop/record.log"
mkdir -p "$LOGDIR" reports/video/f3
SEED=20271101
say() { echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$STATE"; }

say "D179 녹화 착수 (⑥·④, 시드 ${SEED}, 8환경 × 6칸)"
for sig in surrogate_circuit_gf surrogate_engineered; do
  out="reports/f3_record_${sig}_seed${SEED}.json"
  log="${LOGDIR}/record_${sig}_seed${SEED}.log"
  if [ -f "$out" ]; then say "건너뜀 (출력 있음) ${sig}"; continue; fi
  say "착수 ${sig}"
  start=$(date +%s)
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_policy_loop.py \
      --signal "$sig" --seed "$SEED" --num_envs 8 --episodes 6 \
      --surrogate off --closed-loop on \
      --record on --record-envs 4 --record-dir reports/video/f3 \
      --out "$out" --dump-closed-loop "reports/f3_record_records_${sig}_seed${SEED}.json" \
      > "$log" 2>&1
  code=$?
  mins=$(( ($(date +%s) - start) / 60 ))
  if [ "$code" -ne 0 ]; then
    say "실패 ${sig} exit=${code} (${mins}분) - 멈춘다. 기록: ${log}"; exit "$code"
  fi
  say "완료 ${sig} (${mins}분)"
done
say "녹화 끝"
