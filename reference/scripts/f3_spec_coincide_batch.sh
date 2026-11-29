#!/usr/bin/env bash
# 보정 민감도 - 판독 **8개**를 등록 보정으로 다시 잰다 (D208, 학습 없음).
#
# 왜 `[확실]`: 1단계와 D204는 **재촬영 전** 보정으로 쟀다(D206). 그 안에서는 서로
# 같은 자여서 비교가 일관되지만, 결론이 **등록 보정에서도 같은지**는 재 봐야 안다.
# 고르는 규칙은 D208이 결과 보기 전에 적었다(⑥ · Q3 · 좁은 판독 둘 · 섞기 가족마다
# 극단 둘).
#
# 보정이 오는 길은 판독에 따라 다르다 `[확실]`: 등록된 다섯(⑥ 포함)은 `--timing`에서,
# D200 판독은 `--readout-report`에서 온다. 그래서 **둘 다** 적어서 준다.
#
# 5번(RL 대조군)이 베낄 대리 표가 되도록 `--dump-closed-loop`를 함께 뜬다.
# GPU는 D207 재실행과 **겹치지 않게** 돈다 - 이 스크립트는 그것이 끝난 뒤 돌린다.
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
TIMING="reports/f3_alarm_timing_coincide.json"
READOUTS_REPORT="reports/f3_gf_readouts_coincide.json"
OUTDIR="reports/f3_spec_coincide"
LOGDIR="runs/f3_spec_coincide/logs"
STATE="runs/f3_spec_coincide/state.log"
mkdir -p "$OUTDIR" "$LOGDIR" "$(dirname "$STATE")"
SEED=20271101

# D208이 등록한 8개 (순서는 비용이 아니라 등록 순서다)
NAMES="circuit_gf circuit_pattern_hemi2 circuit_dn_DNp11 circuit_dn_DNp04 circuit_shuffled_gf_s3 circuit_shuffled_gf_s5 circuit_pattern_hemi2_s2 circuit_pattern_hemi2_s3"

say() { echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$STATE"; }

# ---- 실행 전 점검 ----
check=$(env -u PYTHONPATH .venv/bin/python - "$TIMING" "$READOUTS_REPORT" "$NAMES" <<'EOF'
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
missing = [n for n in names if n != "circuit_gf" and n not in fits]
if missing:
    problems.append(f"적합에 없는 판독: {missing}")
unfit = [n for n in names if n in fits and fits[n].get("alarm") is None]
if unfit:
    problems.append(f"경보 해독기를 만들 수 없는 판독(결측으로 남긴다): {unfit}")
print(" / ".join(problems))
EOF
)
if [ -n "$check" ]; then say "멈춤 - ${check}"; exit 2; fi
say "점검 통과 - 보정 ${TIMING} · 적합 ${READOUTS_REPORT}(등록 캡처)"

say "보정 민감도 배치 착수 (8회, D208). 32환경 × 32칸 · 시드 ${SEED}"
done_n=0
skip_n=0
for name in $NAMES; do
  out="${OUTDIR}/f3_spec_${name}.json"
  rec="${OUTDIR}/records_${name}.json"
  log="${LOGDIR}/${name}.log"
  if [ -f "$out" ]; then
    skip_n=$((skip_n+1)); say "건너뜀 (출력 있음) ${name}"; continue
  fi
  say "착수 ${name}"
  start=$(date +%s)
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_rule_gate.py \
      --detectors "$name" --num_envs 32 --episodes 32 --seed "$SEED" \
      --surrogate off \
      --timing "$TIMING" --readout-report "$READOUTS_REPORT" \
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
