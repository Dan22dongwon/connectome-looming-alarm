#!/usr/bin/env bash
# "GF가 특별한가" **1단계** — 사람 규칙 폐루프를 판독마다 돌린다 (D200, 학습 없음).
#
# 한 판독이 한 프로세스다 `[확실]`: `f3_rule_gate.py`는 모든 감지기를 **끝에서 한 번**
# 기록하므로 한 프로세스에 17개를 넣으면 중간에 끊길 때 전부 잃는다. 판독마다 따로
# 돌리면 출력이 있는 판독은 **건너뛰고** 이어 돈다. 한 회라도 exit≠0이면 **멈춘다**.
#
# 설정은 D160과 같다: 32환경 × 32칸 · 같은 하위 제어기 · 규칙 정책 · 대리 없음
# (새 판독에는 클립 표가 없고, 1단계가 재는 것은 **폐루프**다).
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
# 이 묶음이 쓴 보정은 **재촬영 전**이다 (D206). 적지 않으면 가드가 멈추므로
# **적어서** 준다 - 앞선 결과를 재현하는 스크립트이고, 결과는
# "재촬영 전 보정 하의 결과"로 보존한다. 등록 보정으로 다시 재는 길은
# scripts/f3_spec_coincide_batch.sh (D208)다.
TIMING="reports/f3_alarm_timing.json"
OUTDIR="reports/f3_spec"
LOGDIR="runs/f3_spec/logs"
STATE="runs/f3_spec/state.log"
mkdir -p "$OUTDIR" "$LOGDIR" "$(dirname "$STATE")"

# ⑥을 **먼저** 둔다 - 짝 비교의 기준이고 같은 실행에서 다시 재는 값이다.
READOUTS="circuit_gf circuit_dn_DNp01 circuit_dn_DNg40 circuit_dn_DNp02 \
circuit_dn_DNp04 circuit_dn_DNp05 circuit_dn_DNp06 circuit_dn_DNp09 \
circuit_dn_DNp103 circuit_dn_DNp11 circuit_dn_DNp35 circuit_dn_DNp55 \
circuit_dn_DNp71 circuit_dn_DNpe025 circuit_dn_DNpe056 \
circuit_shuffled_gf circuit_pattern_hemi2"
SEED=20271101

say() { echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$STATE"; }

if [ ! -f reports/f3_gf_readouts.json ]; then
  say "멈춤 - reports/f3_gf_readouts.json이 없다 (scripts/f3_gf_specificity.py를 먼저 돌린다)"
  exit 2
fi

n=$(echo $READOUTS | wc -w)
say "1단계 폐루프 배치 착수 (${n}개 판독, D200). 32환경 × 32칸 · 시드 ${SEED}"
done_n=0
skip_n=0
for name in $READOUTS; do
  out="${OUTDIR}/f3_spec_${name}.json"
  rec="${OUTDIR}/records_${name}.json"
  log="${LOGDIR}/${name}.log"
  if [ -f "$out" ]; then
    skip_n=$((skip_n+1)); say "건너뜀 (출력 있음) ${name}"; continue
  fi
  # 적합할 수 없는 판독은 **돌릴 수 없다** (D200): 경보 해독기가 없으면 작업자가
  # 거부한다(기본값으로 메우지 않는다). 배치를 멈추지 말고 **건너뛰고** 적는다 -
  # 표는 이 판독을 `적합 불가 - <사유>`로 분모에 남긴다(규칙 5).
  why=$(env -u PYTHONPATH .venv/bin/python - "$name" <<'EOF'
import json, sys
row = json.load(open("reports/f3_gf_readouts.json"))["readouts"].get(sys.argv[1]) or {}
print("" if row.get("alarm") is not None else (row.get("alarm_status") or "적합 불가"))
EOF
)
  if [ -n "$why" ]; then
    skip_n=$((skip_n+1)); say "건너뜀 (적합 불가) ${name} - ${why}"; continue
  fi
  say "착수 ${name}"
  start=$(date +%s)
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_rule_gate.py \
      --detectors "$name" --num_envs 32 --episodes 32 --seed "$SEED" \
      --surrogate off \
      --timing "$TIMING" \
      --out "$out" --dump-closed-loop "$rec" \
      > "$log" 2>&1
  code=$?
  mins=$(( ($(date +%s) - start) / 60 ))
  if [ "$code" -ne 0 ]; then
    say "실패 ${name} exit=${code} (${mins}분) - 배치를 멈춘다. 기록: ${log}"
    exit "$code"
  fi
  grep -E "^\[${name}\]" "$log" | sed 's/^/    /' | tee -a "$STATE"
  done_n=$((done_n+1))
  say "완료 ${name} (${mins}분)"
done
say "배치 끝 - 새로 돈 판독 ${done_n} · 건너뛴 판독 ${skip_n}"
