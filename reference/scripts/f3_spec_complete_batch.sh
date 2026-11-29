#!/usr/bin/env bash
# (b) GF 특이성 **완결** - 등록 보정으로 아직 안 잰 판독을 같은 절차로 (D215).
#
# 학습 없음·사람 규칙. 두 단계다 `[확실]`:
#   1단계 적합: 새 판독 16개의 해독기·임계값을 **등록 캡처**에서 만든다 (--append)
#   2단계 폐루프: 새 판독 16회 + 퍼짐 재측정 7회 = 23회
#
# 퍼짐 재측정 `[확실]`: D202와 **같은 7판독**을 두 번째로 돌려 등록 보정 묶음의
# 실행 간 퍼짐을 직접 구한다. 두 번째 실행은 `repeat/`에 쓰고
# `f3_spec_table.run_to_run_spread(repeat_dir=...)`가 같은 이름끼리 짝짓는다.
#
# 적합 불가 3개(DNp09·DNp55·DNpe056)는 **돌리지 않는다** - 두 보정 모두 특징이
# 상수여서 판독 자체가 불가다. 분모에는 남는다 (규칙 5).
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
VENV=".venv/bin/python"
TIMING="reports/f3_alarm_timing_coincide.json"
READOUTS_REPORT="reports/f3_gf_readouts_coincide.json"
CAPTURE="data/derived/f3_capture_coincide"
OUTDIR="reports/f3_spec_coincide"
REPEATDIR="${OUTDIR}/repeat"
LOGDIR="runs/f3_spec_complete/logs"
STATE="runs/f3_spec_complete/state.log"
mkdir -p "$OUTDIR" "$REPEATDIR" "$LOGDIR" "$(dirname "$STATE")"
SEED=20271101

# D215가 등록한 새 판독 16 (Q1 9 · Q2 섞기 4 · Q3 섞기 3)
NEW="circuit_dn_DNg40 circuit_dn_DNp01 circuit_dn_DNp02 circuit_dn_DNp05 circuit_dn_DNp06 circuit_dn_DNp103 circuit_dn_DNp35 circuit_dn_DNp71 circuit_dn_DNpe025 circuit_shuffled_gf circuit_shuffled_gf_s1 circuit_shuffled_gf_s2 circuit_shuffled_gf_s4 circuit_pattern_hemi2_s1 circuit_pattern_hemi2_s4 circuit_pattern_hemi2_s5"
# 퍼짐 재측정 7 - D202와 같은 판독
REPEATS="circuit_dn_DNg40 circuit_dn_DNp01 circuit_dn_DNp02 circuit_dn_DNp04 circuit_dn_DNp05 circuit_dn_DNp06 circuit_gf"

say() { echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$STATE"; }

# ---- 1단계: 적합 (등록 캡처) ----
need=$(env -u PYTHONPATH $VENV - "$READOUTS_REPORT" "$NEW" <<'EOF'
import json, sys
report, names = sys.argv[1], sys.argv[2].split()
try:
    fits = json.load(open(report))["readouts"]
except (OSError, ValueError):
    fits = {}
print(" ".join(n for n in names if n not in fits))
EOF
)
if [ -n "$need" ]; then
  n_need=$(echo "$need" | wc -w)
  say "적합 착수 - 등록 캡처에 없는 판독 ${n_need}개"
  start=$(date +%s)
  # `--readouts`는 **쉼표**로 나눈다 (`f3_gf_specificity.py:207`)
  need_csv=$(echo "$need" | tr ' ' ',')
  env -u PYTHONPATH "$VENV" scripts/f3_gf_specificity.py \
      --readouts "$need_csv" --capture-dir "$CAPTURE" \
      --out "$READOUTS_REPORT" --append \
      > "${LOGDIR}/fit.log" 2>&1
  if [ $? -ne 0 ]; then say "멈춤 - 적합 실패 (${LOGDIR}/fit.log)"; exit 2; fi
  say "적합 완료 ($(( ($(date +%s) - start) / 60 ))분)"
else
  say "적합 건너뜀 - 16개 전부 이미 있다"
fi

# ---- 실행 전 점검 ----
check=$(env -u PYTHONPATH $VENV - "$TIMING" "$READOUTS_REPORT" "$NEW $REPEATS" <<'EOF'
import json, sys
timing, report, names = sys.argv[1], sys.argv[2], sys.argv[3].split()
problems = []
rows = json.load(open(timing))["rows"]
if not any(r.get("dataset") == "capture" and r.get("reading") == "해독기 확률"
           and r["detector"] == "circuit_gf" for r in rows):
    problems.append(f"{timing}에 ⑥의 해독기 확률 줄이 없다")
payload = json.load(open(report))
capture = str(payload.get("capture_dir", ""))
if not capture.endswith("f3_capture_coincide"):
    problems.append(f"적합이 등록 캡처가 아니다: {capture}")
fits = payload["readouts"]
missing = [n for n in set(names) if n != "circuit_gf" and n not in fits]
if missing:
    problems.append(f"적합에 없는 판독: {sorted(missing)}")
unfit = [n for n in set(names) if n in fits and fits[n].get("alarm") is None]
if unfit:
    problems.append(f"경보 해독기를 만들 수 없는 판독: {sorted(unfit)}")
print(" / ".join(problems))
EOF
)
if [ -n "$check" ]; then say "멈춤 - ${check}"; exit 2; fi
say "점검 통과 - 보정 ${TIMING} · 적합 ${READOUTS_REPORT}(등록 캡처)"

run_one() {  # $1 = 판독 이름, $2 = 나갈 폴더, $3 = 꼬리표
  local name="$1" dir="$2" tag="$3"
  local out="${dir}/f3_spec_${name}.json"
  local rec="${dir}/records_${name}.json"
  local log="${LOGDIR}/${tag}${name}.log"
  if [ -f "$out" ]; then skip_n=$((skip_n+1)); say "건너뜀 (출력 있음) ${tag}${name}"; return; fi
  say "착수 ${tag}${name}"
  local start=$(date +%s)
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_rule_gate.py \
      --detectors "$name" --num_envs 32 --episodes 32 --seed "$SEED" \
      --surrogate off \
      --timing "$TIMING" --readout-report "$READOUTS_REPORT" \
      --out "$out" --dump-closed-loop "$rec" \
      > "$log" 2>&1
  local code=$?
  local mins=$(( ($(date +%s) - start) / 60 ))
  if [ $code -ne 0 ] || [ ! -f "$out" ]; then
    say "실패 ${tag}${name} (exit ${code}, ${mins}분) - ${log}"; fail_n=$((fail_n+1)); return
  fi
  env -u PYTHONPATH $VENV - "$out" <<'EOF'
import json, sys
p = json.load(open(sys.argv[1]))
row = next((r for r in p.get("rows", []) if r.get("signal") == "폐루프 (실제 감지기)"), None)
if row:
    print(f"    [{p.get('detectors', ['?'])[0]}] 폐루프 규칙 회피 {row['avoid_rate']} "
          f"{row.get('ci95')} (공 {row.get('n_ball')})")
EOF
  done_n=$((done_n+1)); say "완료 ${tag}${name} (${mins}분)"
}

say "(b) GF 특이성 완결 배치 착수 - 새 판독 16 + 퍼짐 재측정 7 (D215). 32환경 × 32칸 · 시드 ${SEED}"
done_n=0; skip_n=0; fail_n=0
for name in $NEW; do run_one "$name" "$OUTDIR" ""; done

# ---- 퍼짐 재측정: 첫 회를 **탐침**으로 쓴다 ----
# 왜 `[확실]`: 같은 시드 재실행이 **비트 동일**하면 두 값의 차는 늘 0이고 그것은
# 실행 간 퍼짐이 아니라 결정성이다. D202의 퍼짐은 두 실행 **사이에 코드가 바뀐**
# 덕에 재어진 값이다. 그래서 첫 재측정이 정확히 0으로 나오면 나머지 6회를 돌려
# 2시간을 쓰지 않고 **멈추고 보고**한다 - 0을 퍼짐으로 적으면 "구별된다"는 말이
# 무엇이든 통과시킨다.
probe_done=0
for name in $REPEATS; do
  run_one "$name" "$REPEATDIR" "재측정 "
  if [ "$probe_done" -eq 0 ] && [ -f "${REPEATDIR}/f3_spec_${name}.json" ]; then
    probe_done=1
    same=$(env -u PYTHONPATH $VENV - "${OUTDIR}/f3_spec_${name}.json" \
                                     "${REPEATDIR}/f3_spec_${name}.json" <<'EOF'
import json, sys
def rate(path):
    p = json.load(open(path))
    row = next((r for r in p.get("rows", []) if r.get("signal") == "폐루프 (실제 감지기)"), None)
    return None if row is None else row.get("avoid_rate")
a, b = rate(sys.argv[1]), rate(sys.argv[2])
print("" if a is None or b is None or a != b else f"{a}")
EOF
)
    if [ -n "$same" ]; then
      say "멈춤 (퍼짐 재측정) - 같은 시드 재실행이 **같은 값 ${same}**을 냈다. 결정적이라 이 길로는 퍼짐을 잴 수 없다 - 나머지 6회를 돌리지 않는다"
      say "배치 끝 - 새로 돈 회 ${done_n} · 건너뛴 회 ${skip_n} · 실패 ${fail_n} (퍼짐 재측정 보류)"
      exit 3
    fi
    say "탐침 통과 - 같은 시드 재실행이 다른 값을 낸다 (퍼짐을 잴 수 있다)"
  fi
done
say "배치 끝 - 새로 돈 회 ${done_n} · 건너뛴 회 ${skip_n} · 실패 ${fail_n}"
