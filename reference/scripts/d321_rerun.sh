#!/usr/bin/env bash
# D317·D318·D321 재측정: ④·⑦만 다시 잰다(②·③·⑥은 다시 돌리지 않는다) + D318 퍼짐 한 칸.
# CPU(⑦ 재보정 셋)와 GPU(폐루프)를 나란히 돌리고, ⑦ 폐루프는 그 재보정이 끝난 뒤 돈다.
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
PY=".venv/bin/python"
R="runs/d321_rerun"; STATE="$R/state.log"
mkdir -p "$R/logs"
SEED=20291101
POOL="data/derived/f3_capture_v5c_pooled"
log() { echo "$(date -Is) $*" | tee -a "$STATE"; }

# ---------------- CPU: ⑦ 재보정 (클립 이름 고친 뒤) ----------------
(
  log "J1 시작: 합동 캡처 ④·⑦ FA<=0.10 (dev 적합)"
  env -u PYTHONPATH "$PY" scripts/f3_alarm_timing.py --datasets capture --speed 10 \
      --detectors engineered,ttc_integrator --capture-dir "$POOL" \
      --main-fa-ceiling 0.10 --by-source \
      --dump-clips reports/f3_clip_records_v5c_pooled_fa010_d321.json \
      --out reports/f3_alarm_timing_v5c_pooled_fa010_d321.json \
      > "$R/logs/J1.log" 2>&1 && log "J1 끝" || log "J1 실패"
) &
(
  log "J2 시작: 로봇 적합 ④·⑦ 다시 적합"
  env -u PYTHONPATH "$PY" scripts/f3_fit_robot_decoder.py --capture-dir "$POOL" --speed 10 \
      --detectors engineered,ttc_integrator \
      --out-alarm reports/f3_alarm_decoders_robot_v5c_d321.json \
      --out-direction reports/f3_decoders_robot_v5c_d321.json \
      --out reports/f3_robot_decoder_fit_d321.json > "$R/logs/J2a.log" 2>&1 || { log "J2 실패 (적합)"; exit 1; }
  log "J2 적합 끝 → 보조 임계"
  env -u PYTHONPATH "$PY" scripts/f3_alarm_timing.py --datasets capture --speed 10 \
      --detectors engineered,ttc_integrator --capture-dir "$POOL" \
      --alarm-decoders reports/f3_alarm_decoders_robot_v5c_d321.json \
      --decoders reports/f3_decoders_robot_v5c_d321.json \
      --main-fa-ceiling 0.10 --by-source \
      --dump-clips reports/f3_clip_records_v5c_robot_fa010_d321.json \
      --out reports/f3_alarm_timing_v5c_robot_fa010_d321.json \
      > "$R/logs/J2b.log" 2>&1 && log "J2 끝" || log "J2 실패 (임계)"
) &
(
  log "J3 시작: 1차 등록 캡처(coincide) ④·⑦ 재보정"
  env -u PYTHONPATH "$PY" scripts/f3_alarm_timing.py --datasets capture --speed 10 \
      --detectors engineered,ttc_integrator --capture-dir data/derived/f3_capture_coincide \
      --out reports/f3_alarm_timing_coincide_d321.json \
      > "$R/logs/J3.log" 2>&1 && log "J3 끝" || log "J3 실패"
) &

wait_for() {   # $1 = 작업 이름
  until grep -q "$1 끝\|$1 실패" "$STATE"; do sleep 60; done
  grep -q "$1 실패" "$STATE" && { log "$1 실패라 멈춘다"; exit 1; }
}
gate() {        # 폐루프 한 번: 감지기 · 거리 · 조준 · 에피소드 · 출력 꼬리 · 덧붙일 인자...
  local dets="$1" d="$2" aim="$3" eps="$4" tag="$5"; shift 5
  local out="reports/f3_expC_d321_${tag}.json"
  [ -f "$out" ] && { log "건너뜀 $tag"; return 0; }
  log "폐루프 $tag 시작 ($dets · ${d} m · 조준 ${aim} · ${eps}에피소드)"
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_rule_gate.py \
      --detectors "$dets" --num_envs 32 --episodes "$eps" --seed "$SEED" \
      --surrogate off --speed 10 --distance "$d" --fixed-aim "$aim" --paired \
      --dump-closed-loop "reports/f3_expC_d321_records_${tag}.json" --out "$out" "$@" \
      > "$R/logs/${tag}.log" 2>&1 || { log "실패 $tag"; exit 1; }
  log "폐루프 $tag 끝"
}
CELLS=("4.4 0.15 20" "5.4 0.15 20" "6.4 0.15 20" "7.4 0.15 20"
       "4.4 0.00 7" "5.4 0.00 20" "6.4 0.00 20" "7.4 0.00 20")
MAIN_OLD="reports/f3_alarm_timing_v5c_pooled_fa010.json"
CLIPS_OLD="reports/f3_clip_records_v5c_pooled_fa010.json"

# ---------------- GPU G1: 주 판독 ④ 8칸 (④ 임계는 결함과 무관 - 등록 파일 그대로) ----------------
for c in "${CELLS[@]}"; do set -- $c
  gate engineered "$1" "$2" "$3" "main_eng_d${1/./p}_off${2/./p}" \
       --timing "$MAIN_OLD" --clip-records "$CLIPS_OLD"
done
# ---------------- GPU G2: D318 퍼짐 - ②·③을 원 실행의 계획 번호 묶음으로 ----------------
gate circuit_pattern,circuit_shuffled 6.4 0.15 20 "d318_spread_d6p4_off0p15" \
     --timing "$MAIN_OLD" --clip-records "$CLIPS_OLD" \
     --plan-start runs/d318_spread/plan_start_d6p4_off0p15.json
# ---------------- GPU G3: 주 판독 ⑦ 8칸 (재보정 임계) ----------------
wait_for J1
for c in "${CELLS[@]}"; do set -- $c
  gate ttc_integrator "$1" "$2" "$3" "main_ttc_d${1/./p}_off${2/./p}" \
       --timing reports/f3_alarm_timing_v5c_pooled_fa010_d321.json \
       --clip-records reports/f3_clip_records_v5c_pooled_fa010_d321.json
done
# ---------------- GPU G4: 보조 판독 ④·⑦ 4칸 ----------------
wait_for J2
for c in "6.4 0.15 20" "7.4 0.15 20" "6.4 0.00 20" "7.4 0.00 20"; do set -- $c
  gate engineered,ttc_integrator "$1" "$2" "$3" "sec_d${1/./p}_off${2/./p}" \
       --timing reports/f3_alarm_timing_v5c_robot_fa010_d321.json \
       --clip-records reports/f3_clip_records_v5c_robot_fa010_d321.json \
       --alarm-decoders reports/f3_alarm_decoders_robot_v5c_d321.json \
       --decoders reports/f3_decoders_robot_v5c_d321.json
done
# ---------------- GPU G5: 1차 규칙 표 ④·⑦ (1차 설정 그대로: 짝 아님 · 16에피소드) ----------------
wait_for J3
OUT1="reports/f3_rule_gate_d321_first.json"
if [ ! -f "$OUT1" ]; then
  log "폐루프 1차 ④·⑦ 시작"
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_rule_gate.py \
      --detectors engineered,ttc_integrator --num_envs 32 --episodes 16 --seed 20271101 \
      --surrogate off \
      --checkpoint <LOCAL_HOME>/isaacsim/IsaacLab/logs/rsl_rl/g1_rough/2026-10-20_13-34-40/model_4999.pt \
      --timing reports/f3_alarm_timing_coincide_d321.json \
      --dump-closed-loop reports/f3_rule_gate_d321_first_records.json --out "$OUT1" \
      > "$R/logs/first.log" 2>&1 || { log "실패 1차"; exit 1; }
  log "폐루프 1차 끝"
fi
log "D321 재측정 끝"
