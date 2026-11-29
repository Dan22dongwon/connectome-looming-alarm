#!/usr/bin/env bash
# (e) 반구 보존 섞기: 적합 10판독 + 폐루프 10회 (D218 · D229 · D231).
#
# 등록 산출물을 **건드리지 않는다** (D225): 적합은 새 파일
# `reports/f3_gf_readouts_hemi.json`에 쓴다 - `f3_gf_readouts_coincide.json`은
# 잠겨 있고, 열어서 덧붙이는 것보다 새 파일이 맞다.
set -u

cd . || exit 1
ISAAC=<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python
VENV=.venv/bin/python
TIMING=reports/f3_alarm_timing_coincide.json
CAPTURE=data/derived/f3_capture_coincide
READOUTS=reports/f3_gf_readouts_hemi.json
SEED=20271101
RUNS=runs/f3_hemi
OUTDIR=reports/f3_spec_hemi
STATE="$RUNS/state.log"
mkdir -p "$RUNS/logs" "$OUTDIR"

NAMES="circuit_hemi_gf_s1 circuit_hemi_gf_s2 circuit_hemi_gf_s3 circuit_hemi_gf_s4 circuit_hemi_gf_s5 circuit_hemi_hemi2_s1 circuit_hemi_hemi2_s2 circuit_hemi_hemi2_s3 circuit_hemi_hemi2_s4 circuit_hemi_hemi2_s5"

say() { echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$STATE"; }

say "(e) 반구 보존 섞기 착수 (D218) - 적합 10 + 폐루프 10회 · 등록 보정 · 시드 $SEED"

# ---------------------------------------------------------------- #
# 1. 적합 - 새 파일에 (등록 산출물은 잠겨 있고 건드리지 않는다)
# ---------------------------------------------------------------- #
if [ -f "$READOUTS" ]; then
  say "건너뜀 적합 (이미 있다: $READOUTS)"
else
  say "적합 착수 - 판독 10개 · 반구 보존 섞기 그래프 5개"
  need_csv=$(echo "$NAMES" | tr ' ' ',')
  env -u PYTHONPATH "$VENV" scripts/f3_gf_specificity.py \
      --readouts "$need_csv" --capture-dir "$CAPTURE" \
      --out "$READOUTS" > "$RUNS/logs/fit.log" 2>&1
  if [ $? -ne 0 ] || [ ! -f "$READOUTS" ]; then
    say "멈춤 - 적합 실패 ($RUNS/logs/fit.log)"
    exit 2
  fi
  grep -E "반구 보존|간선 변경|캡처:" "$RUNS/logs/fit.log" | tail -14 | tee -a "$STATE"
  say "적합 끝"
fi

# ---------------------------------------------------------------- #
# 2. 폐루프 10회
# ---------------------------------------------------------------- #
done_n=0; skip_n=0
for name in $NAMES; do
  out="$OUTDIR/f3_spec_${name}.json"
  rec="$OUTDIR/records_${name}.json"
  if [ -f "$out" ]; then
    say "건너뜀 $name (이미 있다)"; skip_n=$((skip_n+1)); continue
  fi
  say "착수 $name"
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_rule_gate.py \
      --detectors "$name" --num_envs 32 --episodes 32 --seed "$SEED" \
      --surrogate off --timing "$TIMING" --readout-report "$READOUTS" \
      --out "$out" --dump-closed-loop "$rec" \
      > "$RUNS/logs/${name}.log" 2>&1
  code=$?
  if [ $code -ne 0 ] || [ ! -f "$out" ]; then
    say "실패 $name (코드 $code · $RUNS/logs/${name}.log)"
    exit 1
  fi
  grep -E "폐루프 규칙 회피" "$RUNS/logs/${name}.log" | tail -1 | tee -a "$STATE"
  done_n=$((done_n+1))
  say "완료 $name"
done

say "배치 끝 - 새로 돈 판독 $done_n · 건너뛴 $skip_n"
