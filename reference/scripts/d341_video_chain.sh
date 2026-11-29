#!/usr/bin/env bash
# D341 정면 띠 재촬영 — **D336의 세 실행을 `--record-envs 8`로만 바꿔** 다시 찍는다.
#
# 등록(D341) `[확실]`: 바꾸는 것은 녹화 환경 수 **하나**다. 거리·조준·감지기·시드·
# 장면 난수(`scene_seed` = 시드 + 20000 = 20311101, 다시 뽑지 않는다)·칸당 앞 두 개·
# `--plan-start` 없음(같은 공 짝)·임계와 판독 파일은 d336_video.sh와 **같다**.
# 환경을 골라 담지 않는다 — 기록상 정면 띠가 있는 환경은 2·5·6·7이지만 그 번호로
# 고르면 '결과를 보고 고른 조건'이 되므로 **전부** 녹화한다.
#
# 옛 묶음(`reports/video/f3_v2`, D337의 37편)은 **손대지 않는다**: 라벨과 디렉터리가
# 다르고, 녹화기 자체에도 '영상 있는 폴더에 쓰지 않는다'는 장치가 있다(D230).
# 단계는 산출물이 있으면 건너뛰므로 다시 걸 수 있다.
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
STATE="runs/d341_video/state.log"
TIMING="reports/f3_alarm_timing_v5c_pooled_fa010.json"
CLIPS="reports/f3_clip_records_v5c_pooled_fa010.json"
RO="reports/f3_gf_readouts_v5c.json"
VIDEO="reports/video/f3_v2_env8"
SEED=20291101
mkdir -p runs/d341_video/logs "$VIDEO"

run () {                       # 이름 거리 조준 감지기 [판독보고서]
  local label="$1" d="$2" aim="$3" dets="$4" ro="${5:-}"
  local out="reports/f3_d341_video_${label}.json"
  if [ -f "$out" ]; then
    echo "$(date -Is) 건너뜀 ${label} (출력 있음)" | tee -a "$STATE"; return 0
  fi
  echo "$(date -Is) 착수 ${label} - ${d} m · 조준 ${aim} · 녹화 환경 8 · ${dets}" | tee -a "$STATE"
  local extra=()
  [ -n "$ro" ] && extra=(--readout-report "$ro")
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f3_rule_gate.py \
      --detectors "$dets" --num_envs 8 --episodes 4 --seed "$SEED" \
      --surrogate off --speed 10 --distance "$d" --fixed-aim "$aim" --paired \
      --timing "$TIMING" --clip-records "$CLIPS" "${extra[@]}" \
      --record on --record-envs 8 --record-dir "$VIDEO" \
      --dump-closed-loop "reports/f3_d341_video_records_${label}.json" \
      --out "$out" \
      > "runs/d341_video/logs/${label}.log" 2>&1 || {
        echo "$(date -Is) **실패** ${label}" | tee -a "$STATE"; exit 1; }
  echo "$(date -Is) 끝 ${label}" | tee -a "$STATE"
}

echo "$(date -Is) D341 정면 띠 재촬영 시작 (시드 ${SEED} · 녹화 환경 8)" | tee -a "$STATE"
run wiring_d6p4_env8 6.4 0.15 "circuit_gf,circuit_shuffled_gf_s3,circuit_shuffled_gf_s5" "$RO"
run near_d5p4_env8   5.4 0.15 "circuit_gf,engineered"
run far_d7p4_env8    7.4 0.15 "circuit_gf,engineered"

echo "$(date -Is) 0.25배속 판 시작" | tee -a "$STATE"
env -u PYTHONPATH .venv/bin/python scripts/d336_slowmo.py --dir "$VIDEO" \
    >> "runs/d341_video/logs/slowmo.log" 2>&1 || {
      echo "$(date -Is) **실패** 0.25배속" | tee -a "$STATE"; exit 1; }
echo "$(date -Is) 0.25배속 끝" | tee -a "$STATE"
echo "$(date -Is) D341 체인 전부 끝" | tee -a "$STATE"
