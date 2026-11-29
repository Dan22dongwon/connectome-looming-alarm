#!/usr/bin/env bash
# v5 저수준 제어기 학습 묶음 (D249). 시드마다 **한 프로세스**다.
#
# 한 회라도 exit≠0이면 **멈춘다**. 이미 `train.json`이 있는 실행은 **건너뛴다**
# (f1_retrain_v2.py가 덮기를 거부하므로 이어 돌리기가 안전하다).
#
# 주 설정 3시드(횡 ±2.0) · 반복 **5,000**(1차와 같게) · 4096환경 · 학습 dt 0.005.
# **탐색 ±3.0은 접었다** - v2에서 실현 최대 0.042 m/s로 걷지 못함을 이미 확인했다(D242).
# 보상은 `--rewards v4`: 정지 발 이동(v2) + 공중 벌점 · 무릎 · 몸높이 · 출발 가속.
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
STATE="runs/f1_v5/state.log"
mkdir -p runs/f1_v5

run_one() {         # $1 = run_id · 나머지 = 인자
  local run_id="$1"; shift
  local dir="runs/${run_id}"
  if [ -f "${dir}/train.json" ]; then
    echo "$(date -Is) 건너뜀 ${run_id} (이미 돌았다)" | tee -a "$STATE"
    return 0
  fi
  mkdir -p "$dir"
  local start; start=$(date +%s)
  echo "$(date -Is) 시작 ${run_id} ($*)" | tee -a "$STATE"
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f1_retrain_v2.py \
      --run_id "$run_id" "$@" > "${dir}/train.log" 2>&1
  local code=$?
  local mins=$(( ($(date +%s) - start) / 60 ))
  if [ "$code" -ne 0 ]; then
    echo "$(date -Is) 실패 ${run_id} exit=${code} (${mins}분) - 멈춘다" | tee -a "$STATE"
    exit "$code"
  fi
  echo "$(date -Is) 완료 ${run_id} (${mins}분)" | tee -a "$STATE"
}

for seed in 20271101 20240312 20250615; do
  run_one "f1_v5_seed${seed}" --seed "$seed" --num_envs 4096 --rewards v4 --resampling 1.0,3.0
done
echo "$(date -Is) 묶음 끝" | tee -a "$STATE"
