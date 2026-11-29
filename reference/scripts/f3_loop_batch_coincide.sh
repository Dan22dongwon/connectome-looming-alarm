#!/usr/bin/env bash
# 학습된 정책의 **폐루프 평가 25회를 등록 보정으로 다시 돈다** (D207, D206 확정 뒤).
#
# 무엇이 다른가 `[확실]`: `--timing reports/f3_alarm_timing_coincide.json`을 **적어서**
# 준다. 앞선 묶음(`f3_loop_*`)은 보정을 적지 않아 재촬영 전 파일로 떨어졌고, 그래서
# 대리 쪽(클립 표 = coincide 캡처)과 폐루프 쪽(재촬영 전 임계)이 **다른 자**였다
# (D203·D206). 앞선 결과는 지우지 않는다 - 머리를 `f3_loopc_`로 바꿔 나란히 둔다.
#
# 묶음 순서는 시드 우선, 출력이 있으면 건너뛰고, 한 회라도 exit≠0이면 멈춘다(규칙 5).
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
TIMING="reports/f3_alarm_timing_coincide.json"
# 대리 표는 **앞선 묶음과 같은 것**을 쓴다 (D209의 고침): `f3_policy_loop.py`의
# 기본값이자 2단계 학습이 베낀 표다. 보정만 바꾸는 비교이므로 이것을 바꾸면
# 안 된다 - 캡처 클립 표(f3_clip_records.json)로 바꿨던 1회차는 버렸다.
CLIPS="reports/f3_closed_loop_records.json"
# 그 표를 뜬 실행(관문 녹화)이 **등록 보정**이었는지 점검에서 확인한다
CLIPS_SOURCE="reports/f3_rule_gate_record.json"
PREFIX="f3_loopc_"
LOGDIR="runs/f3_loopc/logs"
STATE="runs/f3_loopc/state.log"
mkdir -p "$LOGDIR" "$(dirname "$STATE")"

SIGNALS="surrogate_circuit_gf surrogate_circuit_pattern surrogate_engineered surrogate_circuit_shuffled surrogate_ttc_integrator"
SEEDS="20271101 20261019 20250615 20240312 20230907"

say() { echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$STATE"; }

# ---- 실행 전 점검: 두 쪽이 **같은 자**인가 (D206) ----
check=$(env -u PYTHONPATH .venv/bin/python - "$TIMING" "$CLIPS" "$CLIPS_SOURCE" <<'EOF'
import json, sys
from pathlib import Path
timing, clips, clips_source = sys.argv[1], sys.argv[2], sys.argv[3]
want = ["circuit_gf", "circuit_pattern", "engineered", "circuit_shuffled",
        "ttc_integrator"]
problems = []

# (1) 등록 보정에 다섯 감지기 **전부의 해독기 확률 줄**이 있는가 (⑦이 1e-06으로
#     돈 길을 막는다, D206)
rows = json.load(open(timing))["rows"]
have = {r["detector"] for r in rows
        if r.get("dataset") == "capture" and r.get("reading") == "해독기 확률"}
missing = [d for d in want if d not in have]
if missing:
    problems.append(f"등록 보정에 해독기 확률 줄이 없는 감지기: {missing}")

# (2) 대리 표가 **앞선 묶음과 같은 표**인가 - 보정만 바꾸는 비교다 (D209)
if Path(clips).name != "f3_closed_loop_records.json":
    problems.append(f"대리 표가 앞선 묶음과 다르다: {clips} - 보정만 바꿔야 한다")
table = json.load(open(clips))
if table.get("stage") != "f3_closed_loop_records":
    problems.append(f"대리 표의 단계가 다르다: {table.get('stage')}")
if len(table.get("rows", [])) < 5000:
    problems.append(f"대리 표 줄 수가 적다: {len(table.get('rows', []))}")

# (3) 그 표를 뜬 실행이 **등록 보정**이었는가 (표 자신은 보정을 적지 않는다)
sources = set()
def walk(node, depth=0):
    if depth > 8:
        return
    if isinstance(node, dict):
        cal = node.get("calibration")
        if isinstance(cal, dict) and cal.get("source"):
            sources.add(Path(cal["source"]).name)
        for value in node.values():
            walk(value, depth + 1)
    elif isinstance(node, list):
        for value in node[:64]:
            walk(value, depth + 1)
walk(json.load(open(clips_source)))
if sources != {"f3_alarm_timing_coincide.json"}:
    problems.append(f"대리 표를 뜬 실행의 보정이 등록이 아니다: {sorted(sources)}")
print(" / ".join(problems))
EOF
)
if [ -n "$check" ]; then say "멈춤 - ${check}"; exit 2; fi
say "점검 통과 - 보정 ${TIMING} · 대리 표 ${CLIPS}(앞선 묶음과 같은 표, 출처 ${CLIPS_SOURCE}는 등록 보정) - 바뀌는 것은 보정 하나다"

say "폐루프 평가 재실행 착수 (25회, D207). 32환경 · 시드당 공 약 576건"
done_n=0
skip_n=0
for seed in $SEEDS; do
  for sig in $SIGNALS; do
    out="reports/${PREFIX}${sig}_seed${seed}.json"
    rec="reports/${PREFIX}records_${sig}_seed${seed}.json"
    log="${LOGDIR}/${sig}_seed${seed}.log"
    if [ -f "$out" ]; then
      skip_n=$((skip_n+1)); say "건너뜀 (출력 있음) ${sig} 시드 ${seed}"; continue
    fi
    say "착수 ${sig} 시드 ${seed}"
    start=$(date +%s)
    OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_policy_loop.py \
        --signal "$sig" --seed "$seed" \
        --num_envs 32 \
        --timing "$TIMING" --clip-records "$CLIPS" \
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
