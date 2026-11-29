#!/usr/bin/env bash
# D336 2차 영상 세 실행 — **장면 선택 규칙은 D336에 등록했고 코드가 그대로 집행한다**:
# 칸 = 감지기 × 결과 × 방위 쪽, 각 칸의 **앞 두 개**를 녹화 전용 난수(seed+20000)에서
# 집는다(`f3_record.SceneBook`). 사람이 결과를 보고 고르지 않는다.
#
# 같은 공 짝 `[확실]`: `--plan-start`를 **주지 않으면** 감지기마다 계획 번호가 0부터
# 시작하므로 한 실행 안의 감지기들이 **같은 공 계획**을 본다(D314·D322).
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
STATE="runs/d336_video/state.log"
TIMING="reports/f3_alarm_timing_v5c_pooled_fa010.json"
CLIPS="reports/f3_clip_records_v5c_pooled_fa010.json"
RO="reports/f3_gf_readouts_v5c.json"
VIDEO="reports/video/f3_v2"
SEED=20291101
mkdir -p runs/d336_video/logs "$VIDEO"

run () {                       # 이름 거리 조준 감지기 [판독보고서]
  local label="$1" d="$2" aim="$3" dets="$4" ro="${5:-}"
  local out="reports/f3_d336_video_${label}.json"
  if [ -f "$out" ]; then
    echo "$(date -Is) 건너뜀 ${label} (출력 있음)" | tee -a "$STATE"; return 0
  fi
  echo "$(date -Is) 착수 ${label} - ${d} m · 조준 ${aim} · ${dets}" | tee -a "$STATE"
  local extra=()
  [ -n "$ro" ] && extra=(--readout-report "$ro")
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_rule_gate.py \
      --detectors "$dets" --num_envs 8 --episodes 4 --seed "$SEED" \
      --surrogate off --speed 10 --distance "$d" --fixed-aim "$aim" --paired \
      --timing "$TIMING" --clip-records "$CLIPS" "${extra[@]}" \
      --record on --record-envs 2 --record-dir "$VIDEO" \
      --dump-closed-loop "reports/f3_d336_video_records_${label}.json" \
      --out "$out" \
      > "runs/d336_video/logs/${label}.log" 2>&1 || {
        echo "$(date -Is) **실패** ${label}" | tee -a "$STATE"; exit 1; }
  echo "$(date -Is) 끝 ${label}" | tee -a "$STATE"
}

echo "$(date -Is) D336 영상 세 실행 시작 (시드 ${SEED})" | tee -a "$STATE"
# ① 배선: ⑥ 대 전역 섞기 s3(주 판독 차 **최대**)·s5(**최소**) - 둘 다 싣는다
run wiring_d6p4 6.4 0.15 "circuit_gf,circuit_shuffled_gf_s3,circuit_shuffled_gf_s5" "$RO"
# ② 가까운 칸: ⑥이 앞서는 자리
run near_d5p4   5.4 0.15 "circuit_gf,engineered"
# ③ 먼 칸: 부호가 뒤집혀 ④가 앞서는 자리
run far_d7p4    7.4 0.15 "circuit_gf,engineered"
echo "$(date -Is) D336 영상 세 실행 끝" | tee -a "$STATE"
