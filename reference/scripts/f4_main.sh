#!/usr/bin/env bash
# F4 Phase 3 **본학습** (D408, 사용자 승인 2026-11-18). 시드마다 한 프로세스다.
#
# 규모 `[확실]`: 4096환경 × 5000반복 × 세 시드, v5에서 이어서. 등록 상한을 넘으므로
# `--approved-full`에 승인 근거를 적어 통과시키고, 그 문장은 `train.json`에 남는다.
#
# 한 회라도 exit≠0이면 **멈추고** 그 로그를 남긴다 (실패한 결과도 보존한다).
# 이미 `train.json`이 있는 실행은 건너뛴다.
set -u
cd .
ISAAC="<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
STATE="runs/f4_main_state.log"
APPROVAL="사용자 지시서 2026-11-18 'F4 Phase 3 PPO 본학습 승인' (기준 커밋 177aa89) · 등록 D408"
mkdir -p runs

note() { echo "$(date -Is) $*" | tee -a "$STATE"; }

if [ ! -f reports/f4/f4_main_registration.json ]; then
  note "등록 파일이 없다 - scripts/f4_main_register.py --write를 먼저 돌린다"
  exit 1
fi

for seed in 20271101 20240312 20250615; do
  run_id="f4_main_phase3_seed${seed}"
  if [ -f "runs/${run_id}/train.json" ]; then
    note "건너뜀 ${run_id} (이미 돌았다)"
    continue
  fi
  note "학습 시작 ${run_id} (4096환경 × 5000반복 · 이어서 v5)"
  start=$(date +%s)
  OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH "$ISAAC" scripts/f4_train.py \
      --phase 3 --seed "$seed" --num_envs 4096 --iterations 5000 --resume v5 \
      --run_id "$run_id" \
      --approved-full "$APPROVAL" > "runs/${run_id}_train.log" 2>&1
  code=$?
  mins=$(( ($(date +%s) - start) / 60 ))
  if [ "$code" -ne 0 ]; then
    note "실패 ${run_id} exit=${code} (${mins}분) - 멈춘다. 로그는 runs/${run_id}_train.log에 남는다"
    tail -30 "runs/${run_id}_train.log" | tee -a "$STATE"
    exit "$code"
  fi
  note "학습 완료 ${run_id} (${mins}분)"
done
note "본학습 세 시드 끝 - 검증 평가로 넘어간다 (scripts/f4_main_eval.sh)"
