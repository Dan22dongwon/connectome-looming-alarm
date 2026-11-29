#!/usr/bin/env bash
# Q3 판독(`circuit_pattern_hemi2`)의 **배선 대조**를 돈다 (D204, 학습 없음).
#
# 왜 `[확실]`: 1단계에서 Q3가 ⑥보다 높았고(0.6460 대 0.5727) 판정 (나)가 깨졌으므로
# "좁아서 좋다"는 설명이 남지 않았다. 남은 설명은 **무엇을 합치는가**이고, 그것이
# 간선 구조에서 오는지는 ⑥에 대해서만 쟀다(판정 (다)). 같은 질문을 Q3에 묻는다.
#
# 보정은 1단계와 **같은 파일·같은 규칙**(`reports/f3_gf_readouts.json`)이다 - 섞기와
# 진짜를 같은 자로 잰다(D203의 보정 문제를 1단계 안에서 같게 유지한다).
#
# GPU를 강화학습과 **겹치지 않게** 돈다.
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
SEED=20271101

say() { echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$STATE"; }

READOUTS=$(env -u PYTHONPATH .venv/bin/python - <<'EOF'
from scripts import f3_readouts as ro
print(" ".join(ro.hemi2_shuffle_names()))
EOF
)
if [ -z "$READOUTS" ]; then say "멈춤 - 섞기 실현 이름을 얻지 못했다"; exit 2; fi

# 적합·보정이 이 판독들을 담고 있어야 한다 (해독기·임계값이 거기서 온다)
missing=$(env -u PYTHONPATH .venv/bin/python - "$READOUTS" <<'EOF'
import json, sys
rows = json.load(open("reports/f3_gf_readouts.json"))["readouts"]
print(" ".join(n for n in sys.argv[1].split() if n not in rows))
EOF
)
if [ -n "$missing" ]; then
  say "멈춤 - 적합·보정에 없는 판독: ${missing} (scripts/f3_gf_specificity.py를 먼저 돌린다)"
  exit 2
fi

n=$(echo $READOUTS | wc -w)
say "D204 Q3 섞기 대조 배치 착수 (${n}개). 32환경 × 32칸 · 시드 ${SEED}"
done_n=0; skip_n=0
for name in $READOUTS; do
  out="${OUTDIR}/f3_spec_${name}.json"
  rec="${OUTDIR}/records_${name}.json"
  log="${LOGDIR}/${name}.log"
  if [ -f "$out" ]; then
    skip_n=$((skip_n+1)); say "건너뜀 (출력 있음) ${name}"; continue
  fi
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
say "D204 배치 끝 - 새로 돈 실현 ${done_n} · 건너뛴 실현 ${skip_n}"
