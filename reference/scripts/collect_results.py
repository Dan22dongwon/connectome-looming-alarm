"""논문에 쓰는 **작은 결과 파일**을 `results/<단계>/`로 모아 git 추적 대상에 넣는다.

`reports/`는 git 제외(.gitignore)라서 결과 원본이 이 PC에만 있다. 논문 문장이 가리키는
숫자는 **저장소에 남아야** 하므로, 작은 요약 파일만 골라 `results/`로 복사하고 출처를
적는다. 영상·체크포인트·parquet·프레임은 **계속 제외**한다.

규칙:
- **재계산하지 않는다**: 원본을 복사하고, 큰 파일은 **에피소드 단위 기록만 떼어낸다**
  (어떤 키를 뗐는지 manifest에 적는다).
- 모든 JSON에 `_provenance`를 심는다: 출처 경로·스크립트·run_id·생성 시점·추정 커밋·
  원본 sha256. CSV는 그 정보를 manifest에만 적는다(파일 형식을 건드리지 않는다).
- `results/MANIFEST.csv`가 한 줄에 한 파일씩 같은 정보를 담는다.

    python scripts/collect_results.py            # 목록·용량만 (기본, 적용 안 함)
    python scripts/collect_results.py --apply    # results/ 에 복사
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS = PROJECT_ROOT / "reports"
RESULTS = PROJECT_ROOT / "results"

#: 에피소드 단위 기록처럼 **문장이 가리키지 않는 큰 배열**은 떼어낸다.
TRIM_KEYS = ("episodes", "rows_per_episode", "curve_records")
#: ROC 곡선 한 점에 **클립별 경보 시각 전체**(23 KB)가 붙어 있어 파일이 11 MB다.
#: 그림이 쓰는 칸만 남긴다 - 값을 **재계산하지 않고 고르기만** 한다.
CURVE_POINT_KEEP = ("params", "false_alarm_rate", "hit_rate", "n_hit", "n_approach",
                    "n_false_alarm", "n_non_approach", "lead_median_s",
                    "n_lead_defined", "n_late_trigger")
THIN_FILES = {"roc_dev.json": ("curves",), "ttc_lif_legacy_roc_dev.json": ("curves",)}


def thin_curves(payload: dict, keys) -> tuple[dict, dict]:
    """곡선 점에서 **그림이 쓰는 칸만** 남긴다 (점 수는 그대로, 값도 그대로)."""
    out = dict(payload)
    record = {}
    for key in keys:
        block = payload.get(key)
        if not isinstance(block, dict):
            continue
        thinned = {}
        for model, curve in block.items():
            if isinstance(curve, list) and curve and isinstance(curve[0], dict):
                dropped = sorted(set(curve[0]) - set(CURVE_POINT_KEEP))
                thinned[model] = [{k: pt[k] for k in CURVE_POINT_KEEP if k in pt}
                                  for pt in curve]
                record[f"{key}.{model}"] = {"points": len(curve),
                                            "dropped_fields": dropped}
            else:
                thinned[model] = curve
        out[key] = thinned
    return out, record

#: 기본 출처는 reports/ 이고, 다른 곳에서 가져오는 항목은 이 표에 적는다.
#: D179 녹화 장면의 타임라인 (그림 ⑧). ⑥과 ④를 **같은 시드·같은 공**으로 돌렸고
#: 같은 칸의 프레임 수가 맞는다 - 같은 공임을 그렇게 확인한다 `[확실]`
RECORD_TIMELINES = [
    "circuit_gf_avoid_bearing_plus_1_timeline.json",
    "circuit_gf_hit_bearing_minus_1_timeline.json",
    "engineered_avoid_bearing_plus_1_timeline.json",
    "engineered_hit_bearing_minus_1_timeline.json",
]

#: 2차(08 묶음) 배선 실행의 장면 파일 - **이름이 1차 녹화와 겹치므로**
#: `(단계, 이름)` 키로 적는다 (D369).
V2_FRAME_DIR = Path("reports/video/f3_v2/20261105T143553Z_seed20291101")
#: D370 그림 ⑮의 장면 - 5.4 m(near)와 7.4 m(far) 실행 폴더
V2_NEAR_DIR = Path("reports/video/f3_v2/20261105T144345Z_seed20291101")
V2_FAR_DIR = Path("reports/video/f3_v2/20261105T144730Z_seed20291101")
ALT_SOURCES = {
    ("f3_v2_frames", "circuit_gf_hit_bearing_minus_1_timeline.json"): V2_NEAR_DIR,
    ("f3_v2_frames", "engineered_avoid_bearing_minus_1_timeline.json"): V2_NEAR_DIR,
    ("f3_v2_frames", "circuit_gf_avoid_bearing_minus_2_timeline.json"): V2_FAR_DIR,
    ("f3_v2_frames", "engineered_avoid_bearing_minus_2_timeline.json"): V2_FAR_DIR,
    ("f3_v2_frames", "circuit_gf_avoid_bearing_plus_1_timeline.json"): V2_FRAME_DIR,
    ("f3_v2_frames", "circuit_shuffled_gf_s3_hit_bearing_plus_1_timeline.json"): V2_FRAME_DIR,
    "graph_manifest.json": Path("data/derived/v0.3.0"),
    **{name: Path("reports/video/f3") for name in RECORD_TIMELINES},
    #: P0 감사·추가 실험(2026-11-16 심사)의 파일은 `reports/p0/`에 있다
    **{name: Path("reports/p0") for name in (
        "paired_reanalysis.json", "paired_vs_independent.json", "family_stats.json",
        "readout_audit.json", "gfio_graph_check.json", "reproduce_check.json",
        "f3_readouts_camera_side.json", "f3_readouts_gfio.json",
        "new_arms_table.json", "plan_verify.json", "launch_geometry.json",
        "comparison_table.json", "p0_5_factorial.json",
        "realization_analysis.json", "condition_audit.json")},
    #: f4(Stand-to-Dodge, D404~D406) 비교표는 `reports/f4/`에 있다
    "f4_comparison.json": Path("reports/f4"),
    "f4_reward_check.json": Path("reports/f4"),
    #: 본학습(D408)의 등록·선택·요약·판정도 `reports/f4/`에 있다
    "f4_main_registration.json": Path("reports/f4"),
    "f4_selection.json": Path("reports/f4"),
    "f4_seed_summary.json": Path("reports/f4"),
    "f4_main_verdict.json": Path("reports/f4"),
    #: D409~D413의 판정·요약·등록도 모두 `reports/f4/`에 있다
    **{name: Path("reports/f4") for name in (
        "f4_main_curves.json", "f4_main_lastckpt_verdict.json",
        "f4_lastckpt_summary.json", "f4_main_comparison.json",
        "f4_pilot2_registration.json", "f4_pilot2_selection_rule.json",
        "f4_pilot2_selection.json", "f4_pilot2_summary.json",
        "f4_pilot2_curves.json", "f4_pilot2_reward_magnitude.json",
        "f4_reward_check2.json",
        #: D414 파일럿 사후 감사 (분석 전용)
        "f4_a1_audit.json", "f4_runaway_audit.json", "f4_policy_std.json",
        "f4_gates3_proposal.json",
        #: D415 제어 사슬 검증과 파일럿 3차 설계안 (분석 전용)
        "f4_pilot3_plan.json",
        #: D416 파일럿 3차 등록·측정·판정
        "f4_pilot3_registration.json", "f4_pilot3_verdict.json",
        "f4_pilot3_summary.json",
        #: D418 관절 한계 정밀도와 원인 분리 (분석 전용)
        "f4_joint_limits.json", "f4_pilot3_cause.json",
        #: D419·D420 셀 ②·③ 평가 · D421 기준 정책과 GF 통합 설계
        "f4_pilot3b_registration.json", "f4_pilot3b_prerun.json",
        "f4_pilot3b_comparison.json", "f4_baseline_policy.json",
        "f4_gf_integration.json",
        #: D423 초기 정지 엄격 검증 (분석·설계 전용)
        "f4_stand_strict.json",
        #: D424 초기 STAND 계측과 미끄러짐 원인 분석
        "f4_stand_audit_registration.json", "f4_stand_audit_report.json",
        #: D425 초기 STAND 과도응답 진단 (E-1·E-2) - 등록·비용 사전 확인·보고
        "f4_stand_e1_registration.json", "f4_stand_e1_cost_precheck.json",
        "f4_stand_e1_cost_actual.json", "f4_stand_e1_report.json",
        #: D426 초기 자세 보정 E-3 - 등록·CPU 사전검증·단일 자세·보고
        "f4_init_pose_registration.json", "f4_init_pose_precheck.json",
        "f4_init_pose_single.json", "f4_init_pose_report.json",
        #: D427 pose1 (`single_reset`) - 등록·자세 파일
        "f4_init_pose_d427_registration.json", "f4_init_pose_single_reset.json",
        "f4_init_pose_d427_report.json",
        #: D428 킥 × 초기 기구학적 상태 2 × 2 - 등록·보고
        "f4_e3_kick_registration.json", "f4_e3_kick_report.json",
        #: D429 독립 시드 - 등록·보고
        "f4_e3_indep_registration.json", "f4_e3_indep_report.json",
        #: D430 STAND → DODGE → STAND - 등록·보고
        "f4_sds_registration.json", "f4_sds_report.json")},
    "threshold_sensitivity.csv": Path("data/derived/v0.3.0"),
    "neuron_ids.csv": Path("data/derived/v0.3.0"),
}

#: (단계, 파일 이름, 만든 스크립트, 설명). 여기 적힌 것만 추적한다.
#: 논문 문장이 실제로 가리키는 숫자가 있는 파일만 고른다.
CATALOGUE: list[tuple[str, str, str, str]] = [
    # ---- E0 (합성 자극, 경로 B) ----
    ("e0", "e0_pathB_dev_summary.json", "src/eval/e0.py", "E0 경로 B dev 요약"),
    ("e0", "model_comparison_dev.csv", "src/eval/compare.py", "모델 비교표 (dev)"),
    ("e0", "model_comparison_dev.json", "src/eval/compare.py", "모델 비교 상세"),
    ("e0", "fixed_fa_dev.csv", "src/eval/compare.py", "고정 헛경보 작동점"),
    ("e0", "ablations_dev.csv", "src/eval/ablations.py", "제거 실험 (LC4·LPLC2·대조)"),
    ("e0", "ablations_dev.json", "src/eval/ablations.py", "제거 실험 상세"),
    ("e0", "ego_factor_dev.csv", "src/eval/ego_factor.py", "자기움직임 보정 4모드"),
    ("e0", "val_check_val.json", "src/eval/val_check.py", "val 확인 (사전 등록 판정)"),
    ("e0", "leakage_check_dev.json", "src/eval/leakage.py", "자극 누설 점검"),
    ("e0", "translating_false_alarms_dev.json", "src/eval/translating_analysis.py",
     "횡단 오경보 분해"),
    ("e0", "roc_dev.json", "src/eval/compare.py", "ROC 곡선 (그림 ③ 입력)"),
    # ---- F-1 (오라클 회피 한계) ----
    ("f1", "f1_dir_headframe.json", "scripts/f1_dodge.py", "방향별 회피 (머리 기준)"),
    ("f1", "f1_dir_6m.json", "scripts/f1_dodge.py", "6 m 방향별 회피"),
    ("f1", "retrain_verdict.json", "scripts/f1_retrain_check.py", "횡걸음 재학습 판정"),
    ("f1", "f1_geometry.json", "scripts/f1_dodge.py", "조준 기하 점검"),
    ("f1", "f1_clear_need.json", "scripts/f1_clear_need.py",
     "필요 회피 거리 실측 (D236 ④ · 전신 경계 0.37 m)"),
    ("f1", "f1_controller_eval_v1.json", "scripts/f1_controller_eval.py",
     "v1 제어기 기준선 (비우는 시간·실현 횡속도·자세)"),
    ("f1", "f1_controller_eval_v1_fast.json", "scripts/f1_controller_eval.py",
     "v1 명령 2.5 (방향 전환 넘어짐 0.2461 - 기준 ④가 막는다)"),
    ("f1", "f1_controller_eval_v1_cmd20.json", "scripts/f1_controller_eval.py",
     "v1 명령 2.0 (0.341 s지만 방향 전환 0.0273)"),
    ("f1", "f1_settle_length_v1.json", "scripts/f1_settle_length.py",
     "정지 명령만 준 6초 · 환경 256에서 **정지 판정 네 조건**을 v1으로 잰 것 "
     "(도달 0/256 - 안정화 길이 L의 근거이자 D403 한계의 근거)"),
    ("f1", "f1_settle_length_v5.json", "scripts/f1_settle_length.py",
     "같은 측정의 v5 (도달 256/256 · 95분위 1.76 s → L = 1.8 s, D261·D262)"),
    ("f1", "f1_v2_verdict.json", "scripts/f1_v2_check.py",
     "v2 합격 판정 (기준 ①~⑤)과 고른 시드"),
    ("f1", "f1_v3_verdict.json", "scripts/f1_v2_check.py",
     "v3 합격 판정 (기준 ①~⑥, 자세 포함)과 고른 시드"),
    ("f1", "f1_v4_verdict.json", "scripts/f1_v2_check.py",
     "v4 합격 판정 (자세 벌점에 정지 게이트)과 고른 시드"),
    ("f1", "f1_v5_verdict.json", "scripts/f1_v2_check.py",
     "v5 합격 판정 (급전환을 학습 분포에 넣었다)과 고른 시드"),
    ("f1", "f1_forward_check_v1_fwd.json", "scripts/f1_controller_eval.py",
     "전진 명령 1.0 실측 (v1, D250)"),
    ("f1", "f1_forward_check_v3_fwd.json", "scripts/f1_controller_eval.py",
     "전진 명령 1.0 실측 (v3 - 얼어붙었다, D250)"),
    ("f1", "f1_forward_check_v4_fwd.json", "scripts/f1_controller_eval.py",
     "전진 명령 1.0 실측 (v4 - 전진이 돌아왔다, D250)"),
    ("f1", "f1_controller_eval_v4_seed20250615_cmd10.json",
     "scripts/f1_controller_eval.py",
     "v4를 명령 1.0으로 쓰는 안 (측정으로 탈락, D251)"),
    ("f1", "f1_controller_eval_v2_seed20271101.json", "scripts/f1_controller_eval.py",
     "v2 시드 20271101 평가"),
    ("f1", "f1_controller_eval_v2_seed20240312.json", "scripts/f1_controller_eval.py",
     "v2 시드 20240312 평가"),
    ("f1", "f1_controller_eval_v2_seed20250615.json", "scripts/f1_controller_eval.py",
     "v2 시드 20250615 평가"),
    ("f1", "f1_controller_eval_v2_seed20271101_explore.json",
     "scripts/f1_controller_eval.py", "v2 탐색 시드 (횡 ±3.0, 선택 대상 아님)"),
    # ---- F-2 (DN 표적) ----
    ("f2", "f2_dn_targets.json", "scripts/f2_dn_extract.py", "LC4·LPLC2 → DN 31개"),
    ("f2", "graph_manifest.json", "src/connectome/extract.py", "v0.3.0 그래프 manifest"),
    ("f2", "threshold_sensitivity.csv", "src/connectome/extract.py", "임계값 민감도"),
    ("f2", "neuron_ids.csv", "src/connectome/extract.py", "뉴런 ID·유형·반구 목록"),
    # ---- F-3 설계·사전 점검 ----
    ("f3_design", "p4_select.json", "scripts/p4_oracle.py", "P-4 선택 단계 (시드 A)"),
    ("f3_design", "p4_judge.json", "scripts/p4_oracle.py", "P-4 판정 단계 (시드 B, 부정적)"),
    ("f3_design", "p4_explore.json", "scripts/p4_oracle.py", "P-4 탐색 (약한 외력)"),
    ("f3_design", "f3_p1_fine.json", "scripts/f3_link_geometry.py", "P1 기하 판정 대조"),
    ("f3_design", "f3_reward_scale.json", "scripts/f3_reward_scale.py", "보상 규모 계산"),
    ("f3_design", "f3_camera_check.json", "scripts/f3_camera_check.py", "링크 카메라 점검"),
    ("f3_design", "f3_camera_manual.json", "scripts/f3_camera_manual.py", "수동 포즈 카메라"),
    ("f3_design", "f3_circuit_cost.json", "scripts/f3_circuit_cost.py", "회로 계산 비용"),
    ("f3_design", "f3_eval_time.json", "scripts/f3_eval_time.py", "폐루프 평가 시간 환산 (카메라 입력 4종)"),
    ("f3_design", "f3_lead_check.json", "scripts/f3_lead_check.py", "선행 조준 고정 정책"),
    ("f3_design", "f3_rule_baseline.json", "scripts/f3_lead_check.py", "사람 규칙 기준점"),
    ("f3_design", "f3_direction_coupling.json", "scripts/f3_direction_value.py",
     "방향 가치 (결합 모드별)"),
    # ---- F-3 감지기 측정 ----
    ("f3_detect", "f3_detect.json", "scripts/f3_detect.py", "감지기 성격 + 공정성 곡선"),
    ("f3_detect", "f3_detection_breakdown.json", "scripts/f3_detection_breakdown.py",
     "검출 손실 분해"),
    ("f3_detect", "f3_decoders.json", "scripts/f3_fit_decoder.py", "방향 해독기 (dev)"),
    ("f3_detect", "f3_decoder_applied.json", "scripts/f3_decoder_apply.py",
     "해독기 캡처 적용"),
    ("f3_detect", "f3_alarm_decoders.json", "scripts/f3_fit_alarm.py", "경보 해독기"),
    ("f3_detect", "f3_engineered_tuning.json", "scripts/f3_engineered_tuning.py",
     "공학식 조정 (D126)"),
    ("f3_detect", "f3_obs_check.json", "scripts/f3_obs_check.py", "관측 건전성 S4"),
    ("f3_main", "f3_main_oracle_seed20271101.json", "scripts/f3_train.py",
     "본 학습 1회차 ① (D169: 중간 관문 ⓐ 미달로 멈춤)"),
    ("f3_spec", "f3_gf_readouts.json", "scripts/f3_gf_specificity.py",
     "D200·D201 판독 22개의 해독기·임계값 (dev 적합 -> 로봇 캡처 보정, 학습 없음)"),
    ("f3_spec", "f3_spec_table.json", "scripts/f3_spec_table.py",
     "GF 특이성 1단계 표·판정 셋·순위표 (D200·D201·D202)"),
    ("f3_spec", "f3_q3_wiring.json", "scripts/f3_q3_wiring.py",
     "Q3 집단 판독의 배선 대조 판정 (D204·D205, 학습 없음) - "
     "재촬영 전 보정 하의 결과 (D203)"),
    ("f3_spec", "f3_gf_readouts_coincide.json", "scripts/f3_gf_specificity.py",
     "판독 24개의 해독기·임계값 - **등록 보정** 캡처에서 (D206·D215, 학습 없음)"),
    ("f3_spec", "f3_spec_table_coincide.json", "scripts/f3_spec_table.py",
     "GF 특이성 **완결** 표·판정 셋 - 등록 보정 (D215). "
     "`f3_spec_table.json`은 재촬영 전 보정 하의 결과로 `[탐색]` 보존"),
    ("f3_spec", "f3_q3_wiring_coincide.json", "scripts/f3_q3_wiring.py",
     "Q3 배선 대조 **재판정** - 등록 보정 (D215). "
     "`f3_q3_wiring.json`은 재촬영 전 보정 하의 결과로 보존"),
    ("f3_spec", "f3_cause_cells.json", "scripts/f3_cause_cells.py",
     "(c)1 원인 분해 - 판독별 4칸(이른 × 맞음)과 섞기 6개의 동측 비율 "
     "(D216, 등록 보정, GPU 0). `f3_cause_cells_pre.json`은 재촬영 전"),
    ("f3_spec", "f3_cause_cells_pre.json", "scripts/f3_cause_cells.py",
     "(c)1 4칸 분해 - **재촬영 전 보정** 하의 결과 (D216)"),
    ("f3_spec", "f3_input_groups.json", "scripts/f3_input_groups.py",
     "Q1 판독을 입력 유형(혼합 / LC4 전용 / LPLC2 전용)으로 묶어 비교 `[탐색]` "
     "(D221, 분류는 v0.3.0 추출값만, GPU 0, 두 보정 나란히)"),
    ("f3_spec", "f3_hemi_table.json", "scripts/f3_hemi_table.py",
     "(e) 반구 보존 섞기 판정표 (D218·D234) - 전역 섞기와 나란히, 실현별 입력 합 "
     "비율 포함 (D231)"),
    ("f3_spec", "f3_gf_readouts_hemi.json", "scripts/f3_gf_specificity.py",
     "(e) 판독 10개의 해독기·임계값 - 반구 보존 섞기 그래프, 등록 보정 (D218)"),
    ("f3_spec", "f3_hemi_check.json", "scripts/f3_hemi_check.py",
     "(e) 반구 보존 섞기의 **식별 가능성 점검** - 폐루프 전 관문 (D218·D229, GPU 0). "
     "기존 전역 섞기와 나란히"),
    ("f3_spec", "f3_dn_profile.json", "scripts/f3_dn_profile.py",
     "DNp04·DNp01(GF)의 v783 추출 프로필 - 세포 정보·입력·출력 (D226, 실험 없음). "
     "**뇌 안만**이다 - VNC 표적은 이 표에 없다"),
    ("f3_spec", "f3_swap_table.json", "scripts/f3_swap_table.py",
     "(c)2 신호 바꿔치기 팔 A·B·C 비교와 가설 판정 (D216·D224) - 정답을 쓴 "
     "**대조군**이고 성능 제안이 아니다"),
    ("f3_spec", "f3_calibration_audit.json", "scripts/f3_calibration_audit.py",
     "실행마다 어느 경보 보정을 썼는지의 계보 점검 (D206) - 등록 보정은 "
     "`f3_alarm_timing_coincide.json`"),
    ("f3_spec", "f3_calibration_sensitivity.json",
     "scripts/f3_calibration_sensitivity.py",
     "보정 민감도 `[탐색]` - 판독 8개를 두 보정에서 재서 (다)·D204·(나) 일부가 "
     "같은지 (D208·D212, 학습 없음)"),
    ("f3_main", "f3_loopc_table.json", "scripts/f3_loop_table.py",
     "주 폐루프 25회 표 - **등록 보정**으로 다시 돈 묶음 (D207). "
     "`f3_loop_table.json`은 재촬영 전 보정 하의 결과로 보존한다"),
    ("f3_main", "f3_rule_pairs.json", "scripts/f3_rule_pairs.py",
     "1차 **사람 규칙** 표의 짝 차이와 필요 공 수 (D269, 실행 없음) - 2차 H2 판정을 "
     "규칙 대 규칙으로 두는 근거"),
    ("f3_main", "f3_main_table.json", "scripts/f3_main_table.py",
     "(a) 주 결과표 + H2 재판정 (D214) - **두 보정을 나란히** 담는다. 논문 3.7.0b는 "
     "등록 보정 쪽을, 3.7.0c는 재촬영 전 쪽을 인용한다"),
    ("f3_main", "f3_gap_rejudge.json", "scripts/f3_gap_rejudge.py",
     "D178 간격 재판정 (D211) - 두 보정의 입력별 대리·폐루프·간격. "
     "D199 발동은 '보정 불일치 하의 판정'으로 보존"),
    ("f3_main", "f3_closed_loop_records.json", "scripts/f3_rule_gate.py",
     "폐루프에서 경보가 켜진 순간의 에피소드별 기록 - 반응을 포함한 대리 표의 재료"),
    ("f3_main", "f3_rule_gate.json", "scripts/f3_rule_gate.py",
     "감지기 학습 전 관문 (D160) - 사람 규칙을 폐루프로 + 대리 신호 충실도"),
    ("f3_main", "f3_rule_gate_v1c.json", "scripts/f3_rule_gate.py",
     "1차 **재촬영**(v1 · 보정 +8.2° · 일치 결합) 임계로 다시 낸 사람 규칙 표 (D283·D288). "
     "`f3_rule_gate.json`은 **재고 기하 민감도**로 보존한다"),
    ("f3_main", "f3_rule_subset_v1c.json", "scripts/f3_rule_subset.py",
     "재촬영 회의 **같은 예산 부분표 · 경보 분해 · 짝 가능성** (D288, 실행 없음). "
     "원본 에피소드 기록(`reports/f3_closed_loop_records_v1c.json`, 4.5 MB)은 "
     "4 MB 상한 때문에 추적하지 않고 이 파생본만 둔다"),
    ("f3_main", "f3_rule_pairs_v1c.json", "scripts/f3_rule_pairs.py",
     "재촬영 표의 짝 차이와 필요 공 수 (D288, 실행 없음) - 구간은 독립 근사 `[추정]`"),
    ("f3_main", "f3_rule_gate_v1c_fa010.json", "scripts/f3_rule_gate.py",
     "같은 재촬영을 **헛경보 기준 FA ≤ 0.10**에서 다시 낸 사람 규칙 표 (D289 등록 절차 · "
     "D297) - D116이 2026-10-20에 등록한 '같은 헛경보에서 비교한 뒤에만 우위를 적는다'의 "
     "적용이다. 천장 0.20 표(`f3_rule_gate_v1c.json`)와 **나란히** 읽는다"),
    ("f3_main", "f3_rule_pairs_v1c_fa010.json", "scripts/f3_rule_pairs.py",
     "그 FA ≤ 0.10 표의 짝 차이 (D297, 실행 없음) - ②−③의 부호 역전이 **사라진다**. "
     "구간은 독립 근사 `[추정]`"),
    ("f3_main", "f3_rule_pairs_stock.json", "scripts/f3_rule_pairs.py",
     "같은 계산을 **재고 기하** 표(`f3_rule_gate.json`)에 돌린 것 - 재촬영 전후를 "
     "나란히 보려고 둔다 (D288, 재고 기하 민감도)"),
    ("f3_main", "f3_bearing_sides.json", "scripts/f3_bearing_sides.py",
     "방위 부호별 회피율·균형 판정 (관문 8차 ① 대 본 학습 1회차 ①)"),
    ("f3_detect", "f3_detect_coincide.json", "scripts/f3_detect.py",
     "감지기 성격 - **일치 결합 재촬영** 캡처 (D121·D170)"),
    ("f3_detect", "f3_alarm_timing_v1c.json", "scripts/f3_alarm_timing.py",
     "1차 재촬영 캡처의 경보 임계 재적합 (D283) - `f3_rule_gate_v1c.json`이 쓴 임계"),
    ("f3_detect", "f3_clip_records_v1c.json", "scripts/f3_alarm_timing.py",
     "같은 적합의 클립별 기록 (D283) - 경보·남은 시간·방향"),
    ("f3_detect", "f3_detect_v1c.json", "scripts/f3_detect.py",
     "1차 재촬영 캡처의 감지기 성격 + **D116 헛경보 기준 곡선**(`sweeps`). "
     "⑦ 줄은 ②와 겹친 값이다 (D290 결함, 고치기 전)"),
    ("f3_detect", "f3_decoder_applied_v1c.json", "scripts/f3_decoder_apply.py",
     "방향 해독기 적용 - 1차 재촬영 캡처 (D283)"),
    ("f3_detect", "f3_decoder_applied_coincide.json", "scripts/f3_decoder_apply.py",
     "방향 해독기 적용 - 일치 결합 재촬영 캡처"),
    ("f3_detect", "f3_alarm_timing_coincide.json", "scripts/f3_alarm_timing.py",
     "자료 × 판독 - 일치 결합 재촬영 캡처 (⑦ 포함)"),
    ("f3_detect", "f3_clip_records.json", "scripts/f3_alarm_timing.py",
     "클립별 기록 - 대리 분포(D164)의 재료, 인과·클립 최댓값 병기"),
    ("f3_detect", "f3_dimension_probe.json", "scripts/f3_dimension_probe.py",
     "[탐색] 해독기 차원과 자료 전이 손실 (D162)"),
    ("f3_detect", "f3_alarm_decoders_ttc.json", "scripts/f3_fit_alarm.py",
     "⑦ 단순 적분의 경보 해독기 (dev, D163)"),
    ("f3_detect", "f3_alarm_timing.json", "scripts/f3_alarm_timing.py",
     "경보 시점 - 자료(dev 합성 / 로봇 캡처) × 판독(보정 임계 / 해독기) + ⑦ 후보"),
    ("f3_design", "f3_ttc_integrator_cost.json", "scripts/f3_circuit_cost.py",
     "⑦ 후보(단순 적분)의 프레임당 비용 - 같은 부하에서 DN 그래프와 함께"),
    # ---- F-3 관문 (학습) ----
    ("f3_gate", "f3_train_oracle.json", "scripts/f3_train.py", "관문 1차 ①"),
    ("f3_gate", "f3_train_constant_alarm.json", "scripts/f3_train.py", "관문 1차 ⑤a"),
    ("f3_gate", "f3_train_constant_silent.json", "scripts/f3_train.py", "관문 1차 ⑤b"),
    ("f3_gate", "f3_gate2_oracle.json", "scripts/f3_train.py", "관문 2차 ①"),
    ("f3_gate", "f3_gate2_constant_alarm.json", "scripts/f3_train.py", "관문 2차 ⑤a"),
    ("f3_gate", "f3_gate2_constant_silent.json", "scripts/f3_train.py", "관문 2차 ⑤b"),
    ("f3_gate", "f3_gate3_oracle.json", "scripts/f3_train.py", "관문 3차 ①"),
    ("f3_gate", "f3_gate3_constant_alarm.json", "scripts/f3_train.py", "관문 3차 ⑤a"),
    ("f3_gate", "f3_gate3_constant_silent.json", "scripts/f3_train.py", "관문 3차 ⑤b"),
    ("f3_gate", "f3_gate4_oracle.json", "scripts/f3_train.py", "관문 4차 ① (이산)"),
    ("f3_gate", "f3_gate4_constant_alarm.json", "scripts/f3_train.py", "관문 4차 ⑤a"),
    ("f3_gate", "f3_gate4_constant_silent.json", "scripts/f3_train.py", "관문 4차 ⑤b"),
    ("f3_gate", "f3_gate5_oracle.json", "scripts/f3_train.py", "관문 5차 ① (ε)"),
    ("f3_gate", "f3_gate6_oracle.json", "scripts/f3_train.py", "관문 6차 ① (shaping)"),
    ("f3_gate", "f3_gate6_constant_alarm.json", "scripts/f3_train.py", "관문 6차 ⑤a"),
    ("f3_gate", "f3_gate6_constant_silent.json", "scripts/f3_train.py", "관문 6차 ⑤b"),
    ("f3_gate", "f3_gate7_oracle.json", "scripts/f3_train.py", "관문 7차 ① (600 it)"),
    ("f3_gate", "f3_gate8_oracle.json", "scripts/f3_train.py", "관문 8차 ① (모방+미세조정)"),
    ("f3_gate", "f3_gate8_constant_alarm.json", "scripts/f3_train.py", "관문 8차 ⑤a (모방+미세조정)"),
    ("f3_gate", "f3_gate8_constant_silent.json", "scripts/f3_train.py", "관문 8차 ⑤b (모방+미세조정)"),
    ("f3_gate", "f3_ent_oracle_0.002.json", "scripts/f3_train.py", "entropy 쓸기 ①"),
    ("f3_gate", "f3_ent_oracle_0.005.json", "scripts/f3_train.py", "entropy 쓸기 ①"),
    ("f3_gate", "f3_ent_alarm_0.002.json", "scripts/f3_train.py", "entropy 쓸기 ⑤a"),
    ("f3_gate", "f3_imitate.json", "scripts/f3_imitate.py", "모방 진단 (후보 3)"),
    # ---- F-3 건전성 시험 ----
    ("f3_sanity", "f3_sanity_s1s2.json", "scripts/f3_sanity.py", "S1·S2"),
    ("f3_sanity", "f3_sanity_smoke.json", "scripts/f3_sanity.py", "S3"),
    ("f3_sanity", "f3_sanity_fixed.json", "scripts/f3_sanity.py", "S3·S1 (init_std 0.3)"),
    ("f3_sanity", "f3_sanity_s1_long.json", "scripts/f3_sanity.py", "S1 180 it"),
    ("f3_sanity", "f3_sanity_ent_60.json", "scripts/f3_sanity.py", "S1 (entropy 0.0005)"),
    ("f3_sanity", "f3_sanity_ent_180.json", "scripts/f3_sanity.py", "S1 180 it"),
    ("f3_sanity", "f3_sanity_perstep.json", "scripts/f3_sanity.py", "S1 (per_step)"),
    ("f3_sanity", "f3_sanity_s1_e0.002.json", "scripts/f3_sanity.py", "S1 (entropy 0.002)"),
    ("f3_sanity", "f3_sanity_s1_e0.005.json", "scripts/f3_sanity.py", "S1 (entropy 0.005)"),
    # 대칭 손실 가중치 쓸기 - **KL 꼴**(D171)은 기록용이다(D182로 교체됐다)
    ("f3_sweep_kl", "f3_sweep_oracle_w0.01_seed20271101.json", "scripts/f3_train.py",
     "[기록] KL 꼴 쓸기 가중치 0.01 (회피 0.9119, 고른 it 100) - 본 결과 아님, D182"),
    ("f3_sweep_kl", "f3_sweep_oracle_w0.1_seed20271101.json", "scripts/f3_train.py",
     "[기록] KL 꼴 쓸기 가중치 0.1 (회피 0.0009 - 양쪽 다 안 피한다, D183)"),
    ("f3_sweep_kl", "f3_sweep_oracle_w1_seed20271101.json", "scripts/f3_train.py",
     "[기록] KL 꼴 쓸기 가중치 1.0 (회피 0.8725, 고른 it 600)"),
    ("f3_sweep_kl", "f3_weight_choice_sweep.json", "scripts/f3_pick_weight.py",
     "[기록] KL 꼴 쓸기에 선택 규칙을 적용한 결과 (D183) - 본 결과 아님"),
    # ---- F-4 (Stand-to-Dodge 반사 정책, D404~D406) ----
    #: **새 연구**다 - D403까지의 결과와 섞지 않는다 (지시서 10절).
    ("f4", "f4_stand_dodge_v1.json", "scripts/f4_stand_dodge_eval.py",
     "v1 기준선 (정지 도달 0/256 · 30 s 발 이동 2.709 m - 공개 측정 2.7078을 재현)"),
    ("f4", "f4_stand_dodge_v5.json", "scripts/f4_stand_dodge_eval.py",
     "v5 기준선 (정지 도달 256/256 · 0.22 m 0.389 s · 전환 재도달 1.11 s)"),
    ("f4", "f4_stand_dodge_a_v5stand_v1dodge.json", "scripts/f4_stand_dodge_eval.py",
     "A안 분리형 (정지 v5 → 회피 v1): 전환 불연속과 그 대가"),
    ("f4", "f4_stand_dodge_f4p1.json", "scripts/f4_stand_dodge_eval.py",
     "파일럿 phase1(정지만) 뒤 같은 평가 한 판"),
    ("f4", "f4_stand_dodge_f4p3.json", "scripts/f4_stand_dodge_eval.py",
     "파일럿 phase3(정지 + 회피) 뒤 같은 평가 한 판"),
    ("f4", "f4_comparison.json", "scripts/f4_compare.py",
     "f4 평가 보고들의 비교표와 퇴화 목록 (중앙값 기준)"),
    ("f4", "f4_reward_check.json", "scripts/f4_check_rewards.py",
     "새 보상 항 셋의 텐서 구현이 순수 규칙과 같은 값을 내는가 (9건 · pytest 없이 "
     "도는 맞대 보기 - .venv에 torch가, Isaac 환경에 pytest가 없다)"),
]
# --------------------------------------------------------------------------- #
#: F-4 **본학습**(D408)의 보고서. 후보 반복 번호는 미리 알 수 없으므로 **선택 파일이
#: 적어 둔 그 label들만** 펼친다 `[확실]` - 디스크를 훑어 넣으면 명부가 아니라 목록이
#: 되고, 빠뜨려도 조용히 지나간다.
F4_MAIN_FIXED: tuple[tuple[str, str, str], ...] = (
    ("f4_main_registration.json", "scripts/f4_main_register.py",
     "본학습 조건 등록 - 출발 해시·관측·행동 차원·보상 저울·시드·선택 규칙 (D408)"),
    ("f4_selection.json", "scripts/f4_select.py",
     "체크포인트 선택 - **검증 시드** 자료만 보고 관문 다섯과 점수로 고른 결과"),
    ("f4_seed_summary.json", "scripts/f4_seed_summary.py",
     "세 시드의 최종 평가 요약 (평균·표본 분산·실패율·실제 GPU 시간)"),
    ("f4_main_verdict.json", "scripts/f1_v2_check.py",
     "등록된 계측기로 낸 수용 기준 ①~④·⑥ 판정 (v2~v5와 같은 도구)"),
)
CATALOGUE += [("f4", name, script, why) for name, script, why in F4_MAIN_FIXED]


def _f4_main_rows() -> list[tuple[str, str, str, str]]:
    """선택 파일과 등록 파일이 가리키는 평가 보고서들."""
    rows: list[tuple[str, str, str, str]] = []
    registration = REPORTS / "f4" / "f4_main_registration.json"
    if not registration.is_file():
        return rows
    import json as _json

    reg = _json.loads(registration.read_text(encoding="utf-8"))
    validation = reg["evaluation"]["validation_seed"]
    final = reg["evaluation"]["final_seed"]
    rows.append(("f4", f"f4_stand_dodge_v5_val{validation}.json",
                 "scripts/f4_stand_dodge_eval.py",
                 f"검증 시드 {validation}의 v5 - 선택 점수의 분모"))
    rows.append(("f4", f"f4_stand_dodge_v5_final{final}.json",
                 "scripts/f4_stand_dodge_eval.py",
                 f"평가 시드 {final}의 v5 - 최종 비교의 기준선 (같은 초기 상태·명령 계획)"))
    for seed in reg["scope"]["seeds"]:
        rows.append(("f4", f"f4_stand_dodge_f4m_s{seed}_final.json",
                     "scripts/f4_stand_dodge_eval.py",
                     f"시드 {seed}이 고른 정책의 **최종** 평가 (평가 시드 {final})"))
        rows.append(("f4", f"f1_controller_eval_f4m_s{seed}.json",
                     "scripts/f1_controller_eval.py",
                     f"시드 {seed} 정책을 **등록된 계측기**로 잰 판 (기준 ②~④·⑥)"))
        for dt in ("0.005", "0.00125"):
            rows.append(("f4", f"f1_v2_t05_f4m_s{seed}_{dt}.json",
                         "scripts/p1_env_check.py",
                         f"시드 {seed} 정책의 T05 30초 서기 (물리 {dt}) - 기준 ①"))
    # D412·D413 파일럿 2차
    for name, why in (
        ("f4_pilot2_registration.json",
         "파일럿 2차 조건을 **새 데이터 수집 전에** 못박은 판 - 마진 1.10 · T3 절대 "
         "기준 · 시드 분리 (D412)"),
        ("f4_pilot2_selection_rule.json",
         "선정 규칙 - 파일럿 평가가 0건인 때 고정했다 (D412 §6)"),
        ("f4_pilot2_selection.json", "등록 규칙의 선정 결과 - **선택 없음** (D413 ㅂ)"),
        ("f4_pilot2_summary.json",
         "여섯 조건의 정지·회피·복귀·관절 안전 비교표. **검증 시드만** 쓴다 (D413)"),
        ("f4_pilot2_curves.json", "여섯 조건의 학습 곡선과 항별 값 (D413 ㄴ)"),
        ("f4_pilot2_reward_magnitude.json",
         "새 보상과 기존 보상의 상대 크기 - A1(−0.5)이 기존 가장 큰 벌점의 23배라는 "
         "**사전** 기록 (D412 §3)"),
        ("f4_reward_check2.json",
         "A1 커널을 순수 규칙과 맞댄 판 - 14건, 최대 차 2.9e-07 (D412 §3)"),
    ):
        rows.append(("f4", name, "scripts/f4_pilot2_*.py", why))
    # D414 파일럿 사후 감사 - 새 학습도 새 GPU 측정도 없다
    for name, script, why in (
        ("f4_a1_audit.json", "scripts/f4_a1_audit.py",
         "A1이 **단단한** 한계만 본다는 코드·수치 확인과 D413 (ㅁ)의 정정. "
         "저울-이탈량 모형이 측정과 5~10 % 안에서 맞는다 (D414 §1·§2·§5)"),
        ("f4_runaway_audit.json", "scripts/f4_runaway_audit.py",
         "폭주 환경 45개의 낱개 성질 - 겹침이 우연보다 크고 기준선에서 이미 "
         "머리 요동·발목각이 크다 (D414 §3)"),
        ("f4_policy_std.json", "scripts/f4_policy_std.py",
         "관절별 행동 표준편차 - A1이 **손과 발목에서만** σ를 줄였다 (D414 §3)"),
        ("f4_gates3_proposal.json", "scripts/f4_gates3.py",
         "S4를 대신할 절대 폭주 비율 기준안과 표본 수 - 등록 전 제안이다 (D414 §4)"),
        ("f4_pilot3_plan.json", "scripts/f4_pilot3_plan.py",
         "파일럿 3차 설계안 - R0~R5 조건·대조·사전 예측·멈출 조건 (D415 §5)"),
        ("f4_pilot3_registration.json", "scripts/f4_pilot3_register.py",
         "파일럿 3차 사전등록 - 조건·저울·체크포인트 SHA·시드·512환경 평가·관문 16개·"
         "멈출 조건을 **자료 수집 전에** 못박은 판 (D416 §1)"),
        ("f4_pilot3_verdict.json", "scripts/f4_pilot3_verdict.py",
         "등록 관문 16개를 R0 기준선으로 적용한 판정 (D416 §3)"),
        ("f4_pilot3_summary.json", "scripts/f4_pilot3_verdict.py",
         "R0·R1 비교표와 §5 추가 측정 요약 (D416 §7)"),
        ("f4_joint_limits.json", "scripts/f4_joint_limits.py",
         "USD에서 읽은 관절 한계의 **원본 값**과 고친 자르기 경계. D416이 둥근 "
         "값을 등록해 2.030e-06 rad이 남은 원인을 자리까지 적었다 (D418 §1)"),
        ("f4_pilot3b_registration.json", "scripts/f4_pilot3b_register.py",
         "셀 ②·③ 평가의 사전등록 - 2×2·고친 자르기 경계·측정 기반 자르기 판정 "
         "규칙·결과 경로를 **자료 수집 전에** 못박은 판 (D419 §3)"),
        ("f4_pilot3b_prerun.json", "scripts/f4_pilot3b_prerun.py",
         "실행 전 검증 - 등록한 손 토크 상한 73.6 N·m이 가동폭(41.89~88.00)과 "
         "감쇠항(최대 530 N·m)을 빠뜨려 타당하지 않음을 적었다. 기준은 바꾸지 "
         "않았다 (D419 §2)"),
        ("f4_pilot3b_comparison.json", "scripts/f4_pilot3b_compare.py",
         "네 조건 ①②③④ 비교와 A(자르기 자체)·B(재학습)·Q3(평가 조건 불일치) "
         "대조 (D420)"),
        ("f4_baseline_policy.json", "scripts/f4_baseline.py",
         "후속 운동 제어 연구의 **기준 정책**(R0 + 손 자르기 ON) - 체크포인트 "
         "SHA-256·관절 제한 경계 14개·평가 환경·측정값·실물 안전 한계·재현 명령 "
         "(D421 §2·§4)"),
        ("f4_gf_integration.json", "scripts/f4_gf_integration.py",
         "GF 회로와 운동 정책을 잇는 통합 구조 설계 - 신호 계약·다섯 층·세 단·"
         "추가 학습이 필요한 것과 아닌 것·로드맵. **설계만이고 아무것도 돌리지 "
         "않았다** (D421 §6·§7)"),
        ("f4_stand_audit_registration.json", "scripts/f4_stand_audit_report.py",
         "D424 사전등록 - STAND 단독 평가 1회·학습 0건·예산 0.07 GPU h, 접촉 "
         "판정(센서·임계값 1.0 N·측정 간격 0.00125 s), 계측 영향 검사 목록, "
         "0.5 s 창과 30 s 창의 60배 차이 단서. **자료를 보기 전에** 썼다"),
        ("f4_stand_audit_report.json", "scripts/f4_stand_audit_report.py",
         "D424 결과 - 발은 **실제로 미끄러진다**(구름 0.47 %)지만 **끝나지 않은 "
         "과도응답**이다(시간상수 약 145 s). 두 발이 사잇각 179.85°로 반대로 "
         "움직여 **보폭이 변한다**. 계측 영향은 **대조 실행으로** 면책(비 0.93~1.09)"),
        ("f4_stand_e1_registration.json", "scripts/f4_stand_e1_report.py",
         "D425 사전등록 - E-1·E-2만(PPO 재학습 불승인) · 창 0~3·3~33·30~60 s를 "
         "각자의 기준점으로 · A(초기부터)·B(안정화 뒤)·C(회피, **재지 않음**)를 "
         "따로 판정 · D423 문턱 그대로. **자료를 보기 전에** 썼다"),
        ("f4_stand_e1_cost_precheck.json", "scripts/f4_stand_e1_report.py",
         "D425 §4 실행 **전** 비용 확인 - 배선 확인 실행과 D424 본 평가의 두 점에서 "
         "시작 비용 8.82 s·초당 2.197 s를 풀어 60 s 실행을 140.6 s로 예측한 판"),
        ("f4_stand_e1_cost_actual.json", "scripts/f4_stand_e1_report.py",
         "D425 비용 실측 - 배선 26.18 + **폐기한 1차** 151.97 + 2차 151.78 s = "
         "0.0917 GPU h. 예측 대비 7.4 % 낮게 예측했고 기준 0.04 h을 넘은 까닭을 적었다"),
        ("f4_stand_e1_report.json", "scripts/f4_stand_e1_report.py",
         "D425 결과 - 시간상수 **143.65 s**(r² 0.999)로 D424의 145 s가 독립적으로 "
         "버티고, 발은 **바깥쪽으로 벌어진다**(모임 0/512 · 보폭 +0.108 m/60 s). "
         "**A·B 모두 미달**이고 C는 `[모름]`. 정상 상태 바닥값은 외삽이 음수라 `[모름]`"),
        ("f4_init_pose_registration.json", "scripts/f4_init_pose_report.py",
         "D426 사전등록 - '60초 관측 자세'(평형이라 적지 않는다) · 세 팔(기준선·"
         "진단용 복원·배치 가능한 단일 자세) · medoid 선택 규칙 · CPU 관문 9개 · "
         "멈출 조건. **자료를 보기 전에** 썼다"),
        ("f4_init_pose_precheck.json", "scripts/f4_init_pose_report.py",
         "D426 §3 CPU 사전검증 - 한계 여유·지면 관통·두 발 접촉·관절속도·몸통 "
         "속도·좌우 일관성·몸통 높이·조건 대조와 **리셋 속도 킥**의 분포. "
         "통과하지 못하면 자세 파일을 쓰지 않는다"),
        ("f4_init_pose_single.json", "scripts/f4_init_pose_report.py",
         "D426 단일 60초 관측 자세 - medoid 환경 하나의 **실현된** 관절각 37개와 "
         "몸통 높이·roll·pitch(yaw는 버린다). 배치 가능한 유일한 자세다"),
        ("f4_init_pose_report.json", "scripts/f4_init_pose_report.py",
         "D426 결과 - `base`·`restore` 두 팔의 W1 비교(`pose1`은 **돌리지 않았다**), "
         "멈춤 규칙의 두 조건, 복원 일관성(버퍼·시뮬레이터·접촉 센서·복원되지 "
         "않는 상태), 주장별 가설 판정, 킥과 W1의 상관, 팔마다 A·B·C(C는 `[모름]`)"),
        ("f4_init_pose_d427_registration.json", "scripts/f4_init_pose_report.py",
         "D427 사전등록 - pose1을 `single_reset`(리셋 뒤 쓰기 · 세계 z축 yaw)으로 다시 "
         "배선한 까닭(`init_state`가 행동 오프셋·관측 기준을 바꾸고, 몸체 z축 yaw가 "
         "428/512 환경의 발을 파고들게 한다)과 두 합성의 관통 셈 · 합격 기준 · 금지 문구. "
         "**자료를 보기 전에** 썼다"),
        ("f4_e3_kick_registration.json", "scripts/f4_init_pose_report.py",
         "D428 사전등록 - 리셋 킥 × 초기 기구학적 상태 2 × 2. 킥 OFF가 바꾸는 것(속도 범위만)과 "
         "그대로인 것 · 관문 · 판정(D427과 같다) · 효과 정의 · 후속 규칙. **자료 전에** 썼다"),
        ("f4_e3_kick_report.json", "scripts/f4_init_pose_report.py",
         "D428 결과 - 네 셀 비교 · 킥 효과 · 초기 기구학적 상태 효과 · 상호작용 · 환경 짝 들림 "
         "바뀜 · 실패 환경의 특징 · 등록 규칙에 따른 후속 판단"),
        ("f4_sds_registration.json", "scripts/f4_init_pose_report.py",
         "D430 사전등록 - STAND → DODGE → STAND R 대 P · 일정·창·네 묶음 합격 기준 · 참고 지표 · "
         "금지 문구. **자료 전에** 썼다"),
        ("f4_sds_report.json", "scripts/f4_init_pose_report.py",
         "D430 결과 - R·P 좌우 회피 · 초기 STAND · 첫 2 cm·0.22·0.37 m · 복귀·정지 유지 · 들림·"
         "미끄러짐·폭주·낙상 · 짝 차와 95 % 구간 · 통합 판정"),
        ("f4_e3_indep_registration.json", "scripts/f4_init_pose_report.py",
         "D429 사전등록 - 독립 시드 20261123의 선택 규칙 · 무작위화 범위 · 독립성 확인 · 합격 기준 · "
         "검증 시드에서 이미 본 질량 상관을 재현 예측으로. **자료 전에** 썼다"),
        ("f4_e3_indep_report.json", "scripts/f4_init_pose_report.py",
         "D429 결과 - 독립 시드 대 검증 시드: 다섯 기준 · 들림·미끄러짐·낙상 · 질량(관성) 민감도 · "
         "시작 직후 몸통 속도 · 60 s 보폭 변화 · 쓸 수 있는 초기 설정인지"),
        ("f4_init_pose_d427_report.json", "scripts/f4_init_pose_report.py",
         "D427 결과 - pose1(single_reset) 대 base·restore: 적용한 초기 상태 · 실행 뒤 조건 "
         "대조(등록한 오프셋 대조의 실패와 바로잡은 대조) · 세 창 지표 · 등록 합격 판정(미달) · "
         "restore 개선의 재현 몫 · 들림 원인 네 갈래"),
        ("f4_init_pose_single_reset.json", "scripts/f4_init_pose_report.py",
         "D427 대표 자세 파일 - env 384의 60초 관측 자세 + 발 높이 기준. `mode: "
         "single_reset`"),
        ("f4_stand_strict.json", "scripts/f4_stand_strict.py",
         "초기 정지의 **엄격한 정의** 여섯 조건과 R0clip 판정 - 발 변위가 창 시작 "
         "대비 변위임을 바로잡고, 양발 100 % 접촉 511/512에서 발 변위가 전부 "
         "**접촉 중 미끄러짐**임을 가렸다(중앙값 0.01927 m). 개선 방법 A~D·보탤 "
         "계측 M-1~M-4·검증 5단계·1단계 사전등록. **아무것도 돌리지 않았다** (D423)"),
        ("f4_pilot3_cause.json", "scripts/f4_pilot3_cause.py",
         "R0·R1 차이의 원인 분리 - 구간 평가가 자르기를 켜지 않았다는 발견, "
         "탐색 폭 불변, 정책 평균 이동, 꼬리·몸통 분해, 손 결합의 부호 검사, "
         "2×2 설계와 다음 순서 (D418 §2~§5)"),
    ):
        rows.append(("f4", name, script, why))
    for stem, why in (
        ("f4_audit_gates_prerun",
         "실행 **전** 관문 검증 - v5와 F4 세 정책을 새 관문으로 먼저 잰 판 (D412 §4)"),
        ("f4_audit_gates_pilot2",
         "파일럿 여섯 조건에 등록 관문을 적용한 판 (D413 ㅂ)"),
    ):
        rows.append(("f4", f"{stem}.json", "scripts/f4_audit_report.py", why))
    for arm in ("P0", "P1", "P2", "P3", "P4", "P5"):
        rows.append(("f4", f"f4_stand_dodge_{arm}_val20261119.json",
                     "scripts/f4_stand_dodge_eval.py",
                     f"조건 {arm}의 구간 평가 (검증 시드 20261119)"))
        rows.append(("f4", f"f4_safety_audit_{arm}_val20261119.json",
                     "scripts/f4_safety_audit.py",
                     f"조건 {arm}의 관절별 안전 감사 (검증 시드 20261119)"))
    # D417·D419 파일럿 3차 - 네 조건 2×2 (가중치 × 자르기).
    # **D417에서 이 줄이 빠져 측정 파일이 `results/`로 복사되지 않았다** - `reports/`는
    # git 제외이므로 되살릴 사본이 없었다. 여기서 메운다.
    for arm, what in (("R0", "셀 ① (R0 가중치 · 자르기 OFF)"),
                      ("R1", "셀 ④ (R1 가중치 · 자르기 OFF) - **D417이 실제로 본 칸**"),
                      ("R0clip", "셀 ② (R0 가중치 · 자르기 ON)"),
                      ("R1clip", "셀 ③ (R1 가중치 · 자르기 ON)")):
        rows.append(("f4", f"f4_stand_dodge_{arm}_val20261119.json",
                     "scripts/f4_stand_dodge_eval.py",
                     f"{what}의 구간 평가 (512환경 · 검증 시드 20261119)"))
    # D424 초기 STAND 계측 - 본 평가와 **대조 실행**(계측만 끔). 대조는 계측
    # 영향을 측정으로 가리는 자이므로 같이 보존한다.
    for label, what in (
            ("stand_audit", "M-1~M-4 계측을 켠 STAND 단독 평가 (512환경 · 안정화 "
                            "3 s + 창 30 s · 자르기 ON)"),
            ("stand_control", "**대조 실행** - 계측만 끈 같은 설정. 비결정성 "
                              "바닥을 재어 계측 영향을 가린다")):
        rows.append(("f4", f"f4_{label}_R0clip_val20261119.json",
                     "scripts/f4_stand_dodge_eval.py",
                     f"{what} (검증 시드 20261119 · D424)"))
    # D425 E-1·E-2 - 60 s 관찰 본 실행과 **배선 확인** 실행. 배선 확인은 등록 밖
    # 창(0~1·1~3·3~6 s)이므로 판정에 쓰지 않으나, 비용 모형의 점이고 폐기한
    # 측정도 남긴다는 규칙에 따라 함께 보존한다.
    rows.append(("f4", "f4_stand_e1b_R0clip_val20261119.json",
                 "scripts/f4_stand_dodge_eval.py",
                 "E-1·E-2 **2차(유효)** 60 s 정지 관찰 - 세 창(0~3·3~33·30~60 s)을 "
                 "각자의 기준점으로 잰 판 + 발별 세계 좌표 xy + 1 s 구간 시계열 "
                 "(512환경 · 검증 시드 20261119 · 자르기 ON · 에피소드 65 s · D425)"))
    rows.append(("f4", "f4_stand_e1_R0clip_val20261119.json",
                 "scripts/f4_stand_dodge_eval.py",
                 "E-1 **1차(폐기)** - 에피소드가 38 s여서 창 안 37.5 s에서 시간 "
                 "초과 리셋이 일어났다. W3은 판정에 쓰지 않고 W2는 유효하다. "
                 "**버리지 않고 증거로 보존한다** (D425 §6)"))
    rows.append(("f4", "f4_stand_e1_wiring_R0clip.json",
                 "scripts/f4_stand_dodge_eval.py",
                 "E-1 **배선 확인** 실행 (6 s · 등록 밖 창) - 판정에 쓰지 않고 "
                 "비용 모형의 점으로만 쓴다 (D425 §4)"))
    # D426 E-3 세 팔. `base`는 **스냅샷을 뜨는 실행**이자 기준선이다.
    for arm, what in (
            ("base", "기준선 - 자산 기본 자세 + 리셋 속도 킥. **60초 관측 자세 "
                     "스냅샷**(관절각·속도·몸통·발·목표각·이전 행동)을 함께 적었다"),
            ("restore", "**진단용 상한** - 환경별 60초 관측 자세를 그대로 복원"
                        "(속도까지). 환경마다 다른 상태이므로 **배치할 수 없다**"),
            ("pose1", "**배치 가능한** 단일 60초 관측 자세(env 384)를 리셋 **뒤에** "
                      "쓴다(`single_reset`, D427 - init_state를 건드리지 않고 yaw는 "
                      "세계 z축 둘레). 리셋 킥은 기준선과 같다")):
        rows.append(("f4", f"f4_e3_{arm}_R0clip_val20261119.json",
                     "scripts/f4_stand_dodge_eval.py",
                     f"E-3 {what} (512환경 · 검증 시드 20261119 · 자르기 ON · "
                     f"에피소드 65 s · D426)"))
    # D428 - 킥 OFF 두 셀
    for arm, what in (("base_nokick", "자산 기본 자세 + **리셋 킥 OFF**"),
                      ("pose1_nokick", "pose1(single_reset, env 384) + **리셋 킥 OFF**")):
        rows.append(("f4", f"f4_e3_{arm}_R0clip_val20261119.json",
                     "scripts/f4_stand_dodge_eval.py",
                     f"D428 {what} (512환경 · 검증 시드 20261119 · 자르기 ON · 60 s 정지 · "
                     f"속도 범위만 0, 다른 무작위화 그대로)"))
    for arm, what in (("R", "자산 기본 자세 + 리셋 킥 ON"),
                      ("P", "pose1(single_reset) + 리셋 킥 OFF")):
        rows.append(("f4", f"f4_sds_{arm}_val20261119.json",
                     "scripts/f4_stand_dodge_eval.py",
                     f"D430 STAND 3 s → DODGE 1.5 s(±2.0 m/s) → STAND 30 s, 좌·우 - {what} "
                     f"(512환경 · 검증 시드 20261119 · 자르기 ON)"))
    rows.append(("f4", "f4_e3_pose1_nokick_indep20261123.json",
                 "scripts/f4_stand_dodge_eval.py",
                 "D429 pose1 + 킥 OFF - **독립 시드 20261123** (512환경 · 60 s 정지 · 자르기 ON · "
                 "자세 재최적화 없음)"))
    rows.append(("f4", "f4_e3_wiring_R0clip.json",
                 "scripts/f4_stand_dodge_eval.py",
                 "E-3 **배선 확인** 실행 (32환경 · 6 s · 등록 밖 창) - 스냅샷·복원 "
                 "경로를 확인하는 판이고 판정에 쓰지 않는다 (D426 §6)"))
    for arm, what in (("R0", "셀 ① (자르기 OFF)"),
                      ("R1", "셀 ③의 사슬 감사 (자르기 ON · D416 둥근 경계)"),
                      ("R0clip", "셀 ② (자르기 ON · D418 고친 경계)")):
        rows.append(("f4", f"f4_clip_audit_{arm}_s20261119.json",
                     "scripts/f4_clip_audit.py",
                     (f"{what} - 날 행동·자르기 전/뒤 목표·자르기 비율·연속 시간·"
                      f"실제각·토크·행동 분산을 관절별로, 결정론·확률 두 동작점으로")))
    for label in ("v5", "f4mlast_s20271101", "f4mlast_s20240312", "f4mlast_s20250615"):
        rows.append(("f4", f"f4_stand_dodge_{label}_val20261119.json",
                     "scripts/f4_stand_dodge_eval.py",
                     f"{label}의 구간 평가 (실행 전 관문 검증, 검증 시드)"))
        rows.append(("f4", f"f4_safety_audit_{label}_val20261119.json",
                     "scripts/f4_safety_audit.py",
                     f"{label}의 관절별 감사 (실행 전 관문 검증, 검증 시드)"))
    # D410 감사 - 분석 전용 측정이고 D408·D409의 판정과 섞지 않는다
    for label in ("v5", "f4mlast_s20271101", "f4mlast_s20240312", "f4mlast_s20250615"):
        rows.append(("f4", f"f4_safety_audit_{label}.json",
                     "scripts/f4_safety_audit.py",
                     f"{label}의 **관절별** 토크 포화·연한 한계·목표 변화 (D410 §3)"))
    rows.append(("f4", "f4_audit_gates.json", "scripts/f4_audit_report.py",
                 "동작별 관문 **제안**을 v5와 세 시드에 적용한 표 - 기준선이 "
                 "통과하는 관문만 선정에 쓴다 (D410 §2)"))
    rows.append(("f4", "f4_main_curves.json", "학습 로그에서 뽑음",
                 "세 시드의 학습 곡선과 종료 시점 보상 항별 값 (D409 ㄱ)"))
    rows.append(("f4", "f4_main_lastckpt_verdict.json", "scripts/f1_v2_check.py",
                 "마지막 체크포인트 세 개의 **등록 수용 기준 ①~④·⑥ 판정** (D409 ㄴ)"))
    rows.append(("f4", "f4_lastckpt_summary.json", "scripts/f4_seed_summary.py",
                 "마지막 체크포인트의 평가 시드 요약 - 시드별·평균·표본분산, "
                 "발 이동은 평균·중앙값·p95를 따로 (D409 ㄹ)"))
    rows.append(("f4", "f4_main_comparison.json", "scripts/f4_compare.py",
                 "평가 시드에서 v5 대 마지막 체크포인트 셋의 비교표 (D409 ㄹ·ㅁ)"))
    # 등록 규칙이 아무것도 고르지 않았을 때의 **기술적** 측정 (D409 ㄹ).
    # 고른 정책이 아니라 사전에 고정된 "마지막 체크포인트"다.
    for seed in reg["scope"]["seeds"]:
        rows.append(("f4", f"f4_stand_dodge_f4mlast_s{seed}.json",
                     "scripts/f4_stand_dodge_eval.py",
                     f"시드 {seed} **마지막** 체크포인트(반복 9998)의 평가 시드 측정 "
                     "- 등록 규칙이 고른 것이 아니다 (D409)"))
        rows.append(("f4", f"f1_controller_eval_f4mlast_s{seed}.json",
                     "scripts/f1_controller_eval.py",
                     f"시드 {seed} 마지막 체크포인트를 **등록된 계측기**로 잰 판 "
                     "(기준 ②~④·⑥)"))
        for dt in ("0.005", "0.00125"):
            rows.append(("f4", f"f1_v2_t05_f4mlast_s{seed}_{dt}.json",
                         "scripts/p1_env_check.py",
                         f"시드 {seed} 마지막 체크포인트의 T05 30초 서기 "
                         f"(물리 {dt}) - 기준 ①"))
    selection = REPORTS / "f4" / "f4_selection.json"
    if selection.is_file():
        picked = _json.loads(selection.read_text(encoding="utf-8"))
        for seed, block in (picked.get("per_seed") or {}).items():
            for candidate in block.get("candidates") or []:
                label = candidate.get("label")
                if not label:
                    continue
                rows.append(("f4", f"f4_stand_dodge_{label}.json",
                             "scripts/f4_stand_dodge_eval.py",
                             f"시드 {seed} 후보 it{candidate.get('iteration')}의 "
                             "**검증** 평가 (선택에만 쓴다)"))
    return rows


CATALOGUE += _f4_main_rows()

#: 본 실험 2단계(D192)와 폐루프 평가(D196)의 회별 보고서.
#:
#: 회가 57개라 손으로 적지 않고 명부에서 펼친다 `[확실]`: 이름은 규칙으로 정해져
#: 있고(`f3_stage2_<신호>_seed<시드>.json` · `f3_loop_<신호>_seed<시드>.json`),
#: 목록을 손으로 적으면 한 줄 빠뜨려도 조용히 지나간다.
SURROGATE_SIGNALS = ("surrogate_circuit_gf", "surrogate_circuit_pattern",
                     "surrogate_engineered", "surrogate_circuit_shuffled",
                     "surrogate_ttc_integrator")
STAGE2_SEEDS = (20271101, 20261019, 20250615, 20240312, 20230907)
#: ①·⑤는 명부에 든 시드가 다르다 (나머지는 같은 설정으로 이미 돌아 규칙 4로 재사용)
STAGE2_EXTRA_RUNS = (("oracle", 20240312), ("oracle", 20230907),
                     ("constant_alarm", 20271101),
                     ("constant_silent", 20261019), ("constant_silent", 20250615),
                     ("constant_silent", 20240312), ("constant_silent", 20230907))
#: 2단계 표가 명부 **밖**에서 합친 회 (D191·D192, 같은 설정)
STAGE2_MERGED = (
    "f3_sweepmse_oracle_w0.01_seed20271101.json",
    "f3_rejudge_oracle_w0.01_seed20261019.json",
    "f3_rejudge_oracle_w0.01_seed20250615.json",
    "f3_rejudge_floor_w0.01.json",
)

CATALOGUE += [("f3_stage2", f"f3_stage2_{signal}_seed{seed}.json",
               "scripts/f3_train.py",
               f"본 실험 2단계 {signal} 시드 {seed} (D192)")
              for signal in SURROGATE_SIGNALS for seed in STAGE2_SEEDS]
CATALOGUE += [("f3_stage2", f"f3_stage2_{signal}_seed{seed}.json",
               "scripts/f3_train.py",
               f"본 실험 2단계 {signal} 시드 {seed} (D192)")
              for signal, seed in STAGE2_EXTRA_RUNS]
CATALOGUE += [("f3_stage2", name, "scripts/f3_train.py",
               "2단계 표가 합친 같은 설정의 회 (D191·D192)")
              for name in STAGE2_MERGED]
CATALOGUE += [("f3_stage2", "f3_stage2_table.json", "scripts/f3_stage2_table.py",
               "2단계 주 분석 표 - **대리 기준** (사전 등록 4·5항, D191·D192)")]
CATALOGUE += [("f3_loop", f"f3_loop_{signal}_seed{seed}.json",
               "scripts/f3_policy_loop.py",
               f"학습된 정책의 폐루프 평가 {signal} 시드 {seed} (D196)")
              for signal in SURROGATE_SIGNALS for seed in STAGE2_SEEDS]
CATALOGUE += [
    ("f3_loop", "f3_loop_table.json", "scripts/f3_loop_table.py",
     "폐루프 표 - **주 결과** (D196 · D178 간격 · D112 정면 띠)"),
    ("f3_loop", "f3_lead_table_policy.json", "scripts/f3_lead_table.py",
     "참경보 선행 시간 - **학습된 정책**의 폐루프 기록 (D193 재생성)"),
    ("f3_main", "f3_lead_table.json", "scripts/f3_lead_table.py",
     "참경보 선행 시간 - 사람 규칙 폐루프 (D193)"),
    ("f3_main", "f3_seed_table_oracle_w0.01.json", "scripts/f3_seed_table.py",
     "관문 목적 판정 (시드 단위, D191)"),
    ("f3_loop", "f3_gap_cause.json", "scripts/f3_gap_cause.py",
     "간격의 원인 가르기 - 대리 묶음·사람 규칙·학습된 정책 (D199, 학습 없음)"),
    *[("f3_record", f"f3_record_{signal}_seed20271101.json",
       "scripts/f3_policy_loop.py --record on",
       f"D179 녹화 회 보고서 ({signal})")
      for signal in ("surrogate_circuit_gf", "surrogate_engineered")],
    *[("f3_closed_loop", name, "scripts/f3_record.py",
       "녹화 장면의 스텝별 값 (그림 ⑧, D179)") for name in RECORD_TIMELINES],
]

#: 2차 (제어기 v5) - 실험 A·B·C와 D322의 ④·⑦ 재측정. 논문 3장 2차 절이 가리킨다
CATALOGUE += [
    ("f3_v2", "f3_expA_fine.json", "scripts/f3_expA.py",
     "실험 A 세밀 격자 18칸 - **피격 기준 몸 한계** 0.58 / 0.54 s (D308)"),
    ("f3_v2", "f3_expA_fixed.json", "scripts/f3_expA.py",
     "실험 A 거친 격자 - 바닥 칸(선행 0.6 s)과 조준별 곡선 (D303 · D308)"),
    ("f3_v2", "f3_expA_t90.json", "scripts/f3_expA.py",
     "실험 A 비움 T90 재측정 0.40 / 0.52 s (D309) - 보수적 동반값"),
    ("f3_v2", "f3_expB.json", "scripts/f3_expB.py",
     "실험 B 필요조건 표 + 속도별 실측 (D312). **⑦ 줄은 D321 결함** - 재계산 필요"),
    ("f3_v2", "f3_expB_d326.json", "scripts/f3_expB.py",
     "실험 B 재계산 - **⑦ 줄만** 고친 임계로 다시 냈다 (D326 ② · D328). 옛 표 "
     "`f3_expB.json`은 '재계산 전'으로 보존한다"),
    ("f3_v2", "f3_expC_table_main.json", "scripts/f3_expC_table.py",
     "실험 C 주 판독 표 - H2 판정 7칸 (D311 · D314 · D316)"),
    ("f3_v2", "f3_expC_table_sec.json", "scripts/f3_expC_table.py --prefix sec",
     "실험 C 보조 판독 표 - 로봇 적합 해독기 4칸 (D295 · D304 · D320)"),
    ("f3_v2", "f3_expC_pair_sensitivity.json", "scripts/f3_expC_pair_sensitivity.py",
     "실험 C 짝 민감도 - 판독(같은 4칸, D320) · 정면 띠(판정 7칸, D316). 새로 돌린 것 없음"),
    ("f3_v2", "f3_d321_tables.json", "scripts/f3_d321_tables.py",
     "D322 - 고친 ④·⑦ 재측정 (주 8칸 · 보조 4칸 · 1차 규칙 표 · D318 퍼짐)"),
    ("f3_v2", "f3_d321_pairs_main.json", "scripts/f3_d321_tables.py",
     "D322 - ④·⑦이 끼는 등록 짝 표 (D233 표 2, 독립 표본 부트스트랩)"),
    ("f3_v2", "f3_hypothesis_metric.json", "scripts/f3_hypothesis_metric.py",
     "D233 (ㄷ) 가설 지표 - 감지기 다섯 점의 Spearman, v1 · v2 `[탐색]`"),
    ("f3_v2", "f3_d331_cause_decomposition.json", "scripts/d331_cause_decomposition.py",
     "D331 보탬 - ⑥ 대 ④ **원인 분해** `[탐색]`: 실패 분해(경보 없음·늦음·방향·정면 띠·"
     "그 밖) · 남은 시간 분포 · 방향 정답률 (폐루프 8칸) + 각크기·검출 지연·확인 프레임 "
     "(캡처 수준). 가설 (가) 불명 · (나) 지지"),
    ("f3_v2", "f3_d331_gf_eng_distance.json", "scripts/d331_gf_eng_distance.py",
     "D331 ⑥ 대 ④ **거리별 분해** `[탐색]` - 등록 밖이고 판정에 쓰지 않는다. "
     "두 조준 모두 6.4 → 7.4 m에서 부호가 뒤집힌다"),
    ("f3_v2", "f3_d327_tables_sec.json", "scripts/d327_tables.py --reading sec",
     "D327 (ㄹ) 보조 판독(로봇 적합) 4칸 - (다) v2 성립 · (e) v2는 **주 판독과 부호가 "
     "갈린다**. 같은 4칸 주 판독 비교와 D296 관문 표시 포함 (D333)"),
    ("f1_ctrl", "f1_controller_eval_d259_v5_seed20250615_cmd20.json",
     "scripts/f1_controller_eval.py",
     "D259·D260 회피 명령 판정 - **v5 · 명령 2.0**의 거리별 비우는 시간(정지 출발 "
     "256환경 · 실패 0). 2차가 쓰는 명령이다"),
    ("f1_ctrl", "f1_controller_eval_d259_v5_seed20250615_cmd10.json",
     "scripts/f1_controller_eval.py",
     "D259·D260 - **v5 · 명령 1.0**(같은 제어기, 명령만 낮춘 대조)"),
    ("f1_ctrl", "f1_controller_eval_d259_v1_cmd10.json",
     "scripts/f1_controller_eval.py",
     "D259·D260 - **v1 · 명령 1.0**(1차 제어기). v5@2.0과 거리에 따라 뒤바뀐다"),
    ("f3_v2_frames", "circuit_gf_avoid_bearing_plus_1_timeline.json", "scripts/d336_video.sh",
     "D369 그림 ⑭의 장면(진짜 GF 배선이 **피한** 공 · 환경 0 · 계획 4 · 6.4 m)의 스텝별 "
     "기록 - 그림의 **컷 시각**이 여기서 나온다. 영상 자체는 `results/`에 넣지 않는다"
     "(영상·프레임 금지 규칙) - `media/08_second_study/01_wiring_6p4m/`에 있다"),
    ("f3_v2_frames", "circuit_shuffled_gf_s3_hit_bearing_plus_1_timeline.json",
     "scripts/d336_video.sh", "같은 공을 섞인 GF(s3)가 본 장면의 스텝별 기록(맞았다)"),
    ("f3_v2", "f3_video_coverage.json", "scripts/d372_video_coverage.py",
     "D372 영상 덮임 - `media` 브랜치의 원본 mp4를 섹션·비교 대상별로 센다. 영상이 "
     "없는 대상(전역 섞기 s1·s2·s4 · 반구 보존)은 **이유와 함께** 적는다"),
    ("f3_v2", "f3_d370_engineered_pairs.json", "scripts/d370_engineered_pairs.py",
     "D370 그림 ⑮의 짝 셈과 장면 선택 - 5.4 m·7.4 m에서 ④와 ⑥이 **같은 공**을 받은 "
     "짝의 결과 조합. 규칙은 프레임을 보기 전에 등록했다"),
    ("f3_v2_frames", "circuit_gf_hit_bearing_minus_1_timeline.json", "scripts/d336_video.sh",
     "D370 그림 ⑮ 5.4 m - ⑥이 **맞은** 장면(환경 1 · 계획 0)의 스텝별 기록"),
    ("f3_v2_frames", "engineered_avoid_bearing_minus_1_timeline.json", "scripts/d336_video.sh",
     "D370 그림 ⑮ 5.4 m - 같은 공을 ④가 **피한** 장면"),
    ("f3_v2_frames", "circuit_gf_avoid_bearing_minus_2_timeline.json", "scripts/d336_video.sh",
     "D370 그림 ⑮ 7.4 m - ⑥이 피한 장면(환경 0 · 계획 2 · 결과가 다른 짝이 없어 첫 짝)"),
    ("f3_v2_frames", "engineered_avoid_bearing_minus_2_timeline.json", "scripts/d336_video.sh",
     "D370 그림 ⑮ 7.4 m - 같은 공을 ④도 피한 장면"),
    ("f3_v2", "f3_gf_readouts_d388.json", "scripts/f3_gf_specificity.py",
     "D388 보정 - **가중치 보존** 전역 섞기 GF s1~s5의 해독기와 캡처 임계(FA <= 0.10). "
     "D391의 결함(보정이 가중치를 순열한 그래프를 썼다)을 고친 뒤의 회다 - 임계가 "
     "기존 전역 섞기와 **다르다**는 것이 확인점이다"),
    ("f3_v2", "f3_d388_tables.json", "scripts/d388_tables.py",
     "D388 (f) **좌우 분리만 깨는** 섞기 - ⑥ 대 가중치 보존 전역 섞기 s1~s5. 기존 전역 "
     "섞기(가중치도 순열)의 차와 **나란히** 두어 두 축의 몫을 가른다. 등록된 "
     "(ㄱ)·(ㄴ)·(ㄷ) 갈래로 판정한다"),
    # ---- P0 (2026-11-16 지도교수 1차 심사 지시) ----
    ("p0", "paired_reanalysis.json", "scripts/p0_paired_reanalysis.py",
     "P0-3 **짝 재분석** - 기록을 `(env_id, episode_index)`로 짝지어 같은 공에서 다시 "
     "센 칸 평균 차. 16개 비교 전부 계획 불일치 0건. 새 측정 없음"),
    ("p0", "paired_vs_independent.json", "scripts/p0_paired_table.py",
     "P0-3 짝 값과 논문에 실린 독립 표본 값의 대조표 - 판정이 바뀌는 비교가 있는지"),
    ("p0", "family_stats.json", "scripts/p0_family_stats.py",
     "P1-1·P1-2 계열 통계 - 실현을 표본으로 본 t 구간 · 다중 비교 · 필요 실현 수"),
    ("p0", "readout_audit.json", "scripts/p0_readout_audit.py",
     "P0-1 판독 고정 감사 - 팔 80개의 해독기 계수·표준화·임계값. 고정된 것은 형태와 "
     "절차이고 계수·임계값은 팔마다 다시 적합된다"),
    ("p0", "gfio_graph_check.json", "scripts/p0_4_graph_check.py",
     "P0-4 실행 전 그래프 검증 + **결함 A1 정정값** - 계열마다 자기 그래프로 다시 센 "
     "GF 입력합. 입력량 보존 교차 섞기의 불변식 검사 결과"),
    ("p0", "reproduce_check.json", "scripts/p0_reproduce_check.py",
     "재현성 - 원시 에피소드 기록에서 다시 센 칸 회피율이 논문 표와 같은지 (105칸)"),
    ("p0", "new_arms_table.json", "scripts/p0_new_arms_table.py",
     "P0-2·P0-4 결과 - ⑥ 대 ⑧ 대 (g)를 **같은 공**에서 네 축(회피율·방향 정확도·"
     "경보 선행·헛경보)으로 센 표. 아직 돌지 않은 팔은 PENDING으로 남는다"),
    ("p0", "comparison_table.json", "scripts/p0_comparison_table.py",
     "지시 8 **일곱 팔 비교표** - ⑥ · ⑧ · (g) · 전역/가중치 보존/반구 보존 섞기 · ④를 "
     "같은 공에서 네 축으로 맞댄 표와 팔마다 검증/미검증 한 줄. new_arms_table과 "
     "family_stats만 읽는 파생 표이고 새 측정은 없다"),
    ("p0", "p0_5_factorial.json", "scripts/p0_5_factorial.py",
     "P0-5 **경보 × 방향 2 × 2** - ⑥ · X2 · X3 · ⑧을 **같은 공**에서 재고 등록된 세 "
     "효과(경보 축 · 방향 축 · 상호작용)와 짝 부트스트랩 95 %를 낸 표. 사후로 더한 "
     "환경 군집 구간 · 경보 순간 방향 지표 · 집계 단위 · 시간 사슬 · 인과 범위도 "
     "같은 파일에 담았다(D399 · 사용자 지시 2026-11-17)"),
    ("p0", "condition_audit.json", "scripts/d403_condition_audit.py",
     "D403 **실제 실행 조건 감사** - 보고서 1,294개를 훑어 등록된 두 체크포인트 해시가 "
     "어느 실험 묶음에 들어 있는지 세고, 같은 6.0 m에서 찍힌 v1 기하·v5 기하 두 캡처의 "
     "경보율·선행·방향 정확도·헛경보를 맞댄 **사후** 비교를 담았다. 피치와 움직임이 "
     "함께 달라지므로 각각의 기여는 가르지 않는다(D403 · 사용자 지시 2026-11-18)"),
    ("p0", "realization_analysis.json", "scripts/p0_4_realization_analysis.py",
     "P0-4 **실현 다섯이 갈라지는 자리** - (g) s1~s5의 짝 칸 평균 · 그래프 불변식 · "
     "재적합된 판독 계수 · 폐루프 축을 한자리에 모은 표와 **탐색적** 상관(실현 5개 · "
     "자유도 3 - 확정이 아니다). 새 측정 없음"),
    ("p0", "plan_verify.json", "scripts/p0_plan_verify.py",
     "장면 동일성 확대 검증 - 실행에 **입력으로 준** plan_start로 계획 함수를 다시 "
     "돌려 `has_ball`·`bearing_deg`·`launch_step`·계획 길이와 칸 상수를 맞댔다"),
    ("p0", "launch_geometry.json", "scripts/p0_launch_geometry.py",
     "**계획 동일성**과 **실제 궤적 동일성**을 가른 표 - 머리 기준 발사 위치·속도·"
     "조준 설계값은 계획이 정하므로 두 팔이 같고, 투수 오차·선행 조준·세계 좌표는 "
     "계획 밖이라 같지 않다"),
    ("p0", "f3_readouts_camera_side.json", "scripts/p0_camera_side_calibrate.py",
     "P0-2 ⑧ 좌우 전용 기준선의 보정 - 각크기 임계(FA <= 0.10)와 방향 해독기. "
     "해독기 확률 판독은 가중치가 음수여서 경보율 0.0이었고 그 기록도 함께 남겼다"),
    ("f3_v2", "f3_d387_detector_table.json", "scripts/d387_detector_table.py",
     "D387 감지기·판독 **설정 표** - 임계 · 확정 프레임 · 캡처 실현 헛경보 · 판독 차원 · "
     "섞기별 바뀐 간선 수. 기록에서 **읽기만** 해서 모았다(새 측정 없음). ③(시드 101)의 "
     "바뀐 간선 수는 기록에 없어 `null`이다(규칙 5·6)"),
    ("f3_v2", "f3_c1_table.json", "scripts/c1_table.py",
     "D375 C1 바닥선·천장선 - ⑤a 항상 경보 · ⑤b 항상 침묵 · ① 정답 경보(선행 0.54 s)를 "
     "실험 C 8칸에서 돌린 표. **가설 판정에 쓰지 않는다**(D375) - 감지기 칸 값이 무엇 "
     "사이에 있는지만 보여 준다. 4.4 m 두 칸은 선행이 비행보다 길어 경보가 **발사 "
     "순간으로 깎였다**"),
    ("f3_v2", "f3_gf_readouts_d376.json", "scripts/f3_gf_specificity.py",
     "D376 C2 보정 - 반구 보존 GF s1·s4·s5의 해독기와 캡처 임계(FA <= 0.10, 기존 "
     "일곱 판독과 같은 규칙). 캡처 수준 값이다"),
    ("f3_v2", "f3_d376_tables.json", "scripts/d376_tables.py",
     "D376 (e) v2 **다섯 실현 전부** - ⑥ 대 반구 보존 GF s1~s5. 실현마다 '0 위 · 0 "
     "아래 · 0 포함'으로 분류한 뒤 등록된 (ㄱ)·(ㄴ)·(ㄷ) 갈래를 고른다(D379). "
     "(ㄱ)은 등록 시점에 이미 불가능했다(기존 s2·s3가 둘 다 '0 아래')"),
    ("f3_v2", "f3_d378_threshold.json", "scripts/d378_threshold.py",
     "D378 ⑥ 임계 교체 기록 - FA <= 0.03이 되는 가장 낮은 ⑥ 임계와 그때의 실현 "
     "헛경보·경보율·선행 비율. ④는 그대로다(한 줄만 고쳤음을 검사했다). 멈춤 조건"
     "(경보율 0.50)도 여기서 판정한다"),
    ("f3_v2", "f3_d378_tables.json", "scripts/d378_table.py",
     "D378 헛경보 맞춤 뒤의 ⑥ 대 ④ - **탐색**이고 기존 D331 판정을 바꾸지 않는다. "
     "⑥에 **가장 불리한** 한 방향 맞춤이므로 ⑥의 하한으로 읽는다"),
    ("f3_v2", "f3_d336_video_pair_counts.json", "scripts/d369_pair_counts.py",
     "D369 그림 ⑭의 짝 셈 - 08 묶음 배선 실행(6.4 m)에서 **같은 공**을 ⑥과 섞기 s3가 "
     "모두 본 짝 37개의 결과 조합. 그림의 장면 선택 규칙이 쓰는 값이다"),
    ("f3_v2", "f3_gf_readouts_v5c.json", "scripts/f3_gf_specificity.py",
     "D329 2차(v5) 판독 - ⑥·전역 섞기 GF 5개·반구 보존 2개의 해독기와 "
     "**캡처 수준 방향 정답률**(정면 띠 ±5° 제외, 판정 공 672개). 폐루프 판정이 "
     "아니라 **캡처 수준** 값이다(4장 한계 19)"),
    ("f3_v2", "f3_d327_tables_main.json", "scripts/d327_tables.py",
     "D327 (ㄴ) 2차 배선 비교 주 판독 - ⑥ 대 전역 섞기 GF 5개·반구 보존 2개, "
     "(다)·(e) v2 판정 (D330). 판독 고정 · 배선만 바뀐 유일한 짝"),
    ("f3_v2", "f3_d336_video_wiring_d6p4.json", "scripts/d336_video.sh",
     "D336 2차 영상 ① 배선 (6.4 m · 조준 0.15 · ⑥·섞기 s3·s5) - 녹화 환경 **2**의 "
     "실행 보고(D337). 영상 18편 · **정면 띠는 0편**이고 빈 칸 24개를 '없음'과 이유로 "
     "남겼다. 회피율은 **예시용 · 판정 아님**(판정은 `f3_d327_tables_main.json` · "
     "D330 · D331). 영상은 `media` 브랜치 `08_second_study/`에 있다 (D339). "
     "녹화 환경을 8로 늘려 다시 찍은 것이 `f3_d341_video_*_env8.json`이다 (D341)"),
    ("f3_v2", "f3_d336_video_near_d5p4.json", "scripts/d336_video.sh",
     "같은 묶음 ② 가까운 칸 (5.4 m · ⑥·④) - 영상 11편. 예시용"),
    ("f3_v2", "f3_d336_video_far_d7p4.json", "scripts/d336_video.sh",
     "같은 묶음 ③ 먼 칸 (7.4 m · ⑥·④) - 영상 8편. 예시용"),
    ("f3_v2", "f3_d336_video_records_wiring_d6p4.json", "scripts/d336_video.sh",
     "그 ①의 **폐루프 에피소드 기록** - 칸·방위·남은 시간·방향. `INDEX.md`의 칸 표와 "
     "짝 표를 만드는 재료다(`scripts/d336_video_index.py`). 칸을 다시 셀 때는 **경보가 "
     "없으면 방향을 '모름'으로** 읽어야 한다 (D342 결함 · D343) - D337이 적은 "
     "`s3 틀린방향·맞음 13/37 = 0.351`은 그 규약 전 값이고 맞추면 `12/37 = 0.324`다"),
    ("f3_v2", "f3_d336_video_records_near_d5p4.json", "scripts/d336_video.sh",
     "그 ②의 폐루프 에피소드 기록"),
    ("f3_v2", "f3_d336_video_records_far_d7p4.json", "scripts/d336_video.sh",
     "그 ③의 폐루프 에피소드 기록"),
    ("f3_v2", "f3_d341_video_wiring_d6p4_env8.json", "scripts/d341_video_chain.sh",
     "D341 정면 띠 재녹화 ① 배선 (6.4 m · 조준 0.15 · ⑥·섞기 s3·s5) - 녹화 환경 "
     "**8**(D336은 2)로 다시 찍은 실행 보고. 영상 32편 · 회피율은 **예시용 · 판정 "
     "아님**(칸당 공 37~38개, 판정은 `f3_d327_tables_main.json`·D330·D331). "
     "영상은 `media` 브랜치 `09_second_study_all_envs/`에 있다 (D342·D344)"),
    ("f3_v2", "f3_d341_video_near_d5p4_env8.json", "scripts/d341_video_chain.sh",
     "같은 재녹화 ② 가까운 칸 (5.4 m · ⑥·④) - 영상 24편. 예시용"),
    ("f3_v2", "f3_d341_video_far_d7p4_env8.json", "scripts/d341_video_chain.sh",
     "같은 재녹화 ③ 먼 칸 (7.4 m · ⑥·④) - 영상 17편. 예시용"),
    ("f3_v2", "f3_d341_video_records_wiring_d6p4_env8.json",
     "scripts/d341_video_chain.sh",
     "그 ①의 **폐루프 에피소드 기록** - 칸·방위·남은 시간·방향. `INDEX.md`의 칸 표와 "
     "짝 표를 만드는 재료다(`scripts/d336_video_index.py --bundle d341`). 칸을 다시 "
     "셀 때는 **경보가 없으면 방향을 '모름'으로** 읽어야 한다 (D342 결함 · D343)"),
    ("f3_v2", "f3_d341_video_records_near_d5p4_env8.json",
     "scripts/d341_video_chain.sh", "그 ②의 폐루프 에피소드 기록"),
    ("f3_v2", "f3_d341_video_records_far_d7p4_env8.json",
     "scripts/d341_video_chain.sh", "그 ③의 폐루프 에피소드 기록"),
]

#: 본 실험 뒤에 채울 자리 (아직 없는 파일). 목록에만 남겨 둔다.
PENDING = [
    ("f3_sweep", "f3_sweepmse_oracle_w<가중치>_seed20271101.json", "scripts/f3_train.py",
     "대칭 손실 쓸기 - **연속식 꼴**(D182, 실행 중) {0.01·0.1·1.0} - 결과 대기"),
    ("f3_sweep", "f3_weight_choice_sweepmse.json", "scripts/f3_pick_weight.py",
     "가중치 선택 (D171 규칙) - 결과 대기"),
    ("f3_main", "f3_fa_table.json", "scripts/f3_fa_table.py",
     "헛경보 대 폐루프 회피율 (D174) - 관문 재실행 뒤"),
]


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, text=True,
                              capture_output=True, check=True).stdout.strip()
    except Exception:
        return ""


def sha256_of(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inferred_commit(path: Path) -> str:
    """파일이 만들어진 시점에 HEAD였던 커밋 (생성 커밋의 추정값)."""
    stamp = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()
    return git("rev-list", "-1", f"--before={stamp}", "HEAD")[:12]


def run_id_of(payload: object, name: str) -> str:
    """보고서에서 읽을 수 있는 실행 식별자. 없으면 파일 이름 + 설정으로 만든다."""
    if isinstance(payload, dict):
        for key in ("run_id", "stage"):
            value = payload.get(key)
            if isinstance(value, str) and key == "run_id":
                return value
        signal, seed = payload.get("signal"), payload.get("seed")
        if signal and seed:
            iterations = payload.get("iterations")
            return f"f3_{signal}_seed{seed}" + (f"_it{iterations}" if iterations else "")
        stage = payload.get("stage")
        if isinstance(stage, str):
            return stage
    return Path(name).stem


def trim(payload: object) -> tuple[object, list[str]]:
    """큰 배열만 떼어낸다. 다른 값은 건드리지 않는다.

    **스칼라는 떼어내지 않는다** `[확실]`(D345 결함 고침): `episodes`는 어떤
    파일에서는 에피소드 기록 **배열**이고 어떤 파일에서는 '에피소드 몇 편'이라는
    **조건 하나**(`16` · `32` · `4`)다. 이름만 보고 지우면 `results/` 사본이
    **등록된 조건을 잃는다** - D288은 `--episodes`가 32인지 16인지가 결과를
    가르는 사고였으므로 그 칸은 사본에 남아야 한다.
    """
    if not isinstance(payload, dict):
        return payload, []
    removed = [k for k in TRIM_KEYS
               if k in payload and hasattr(payload[k], "__len__")]
    if not removed:
        return payload, []
    out = {k: v for k, v in payload.items() if k not in removed}
    out["_trimmed"] = {k: len(payload[k]) for k in removed}
    return out, removed


#: `[확실]` D425 E-1 측정 파일은 환경별 구간 시계열(512 × 60 × 7 ≈ 2.6 MB) 때문에
#: `results/`의 4 MB 상한을 넘는다. 그 원값의 **환경 중앙값 수열**은
#: `f4_stand_e1_report.json`(36 KB)에 남으므로 사본에서는 원값만 떼어낸다 -
#: 창별 환경 배열(E-2의 발 xy)은 **남긴다**.
THIN_STAND_E1 = "stand_e1.bins.values"


#: `[확실]` 들여쓰기 없이 쓰는 사본 (D426 E-3 - 환경별 상태 스냅샷이 크다)
COMPACT_PREFIXES = ("f4_e3_", "f4_sds_")
#: `[확실]` 시험 `test_the_results_folder_stays_small_and_textual`의 상한
RESULT_FILE_CAP_BYTES = 4 * 1024 * 1024


def fold_uniform_rows(payload: object) -> tuple[object, list[str]]:
    """스냅샷에서 **모든 환경이 같은** 행 배열을 한 행으로 접는다 - 정보 손실 없음.

    `stand_snapshot`의 각 블록에서 `[[...] * n_envs]` 꼴이고 행이 전부 같은 칸만
    `{"all_envs_identical": true, "n_envs": n, "row": [...]}`로 바꾼다. 상한을 넘는
    사본에만 쓴다(D427 pose1 - 쓰기 전 관절 상태는 전 환경에서 같다).
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("stand_snapshot"), dict):
        return payload, []
    out = dict(payload)
    snap = dict(payload["stand_snapshot"])
    folded: list[str] = []
    for block_name, block in snap.items():
        if not isinstance(block, dict):
            continue
        new_block = dict(block)
        for key, value in block.items():
            if (isinstance(value, list) and len(value) > 1
                    and all(isinstance(r, list) for r in value)
                    and all(r == value[0] for r in value)):
                new_block[key] = {"all_envs_identical": True, "n_envs": len(value),
                                  "row": value[0]}
                folded.append(f"stand_snapshot.{block_name}.{key}")
        snap[block_name] = new_block
    out["stand_snapshot"] = snap
    return out, folded


def thin_stand_e1(payload: object) -> tuple[object, list[str]]:
    """E-1 측정 파일에서 **환경별 구간 원값**만 떼어낸다."""
    if not isinstance(payload, dict):
        return payload, []
    block = payload.get("stand_e1")
    if not isinstance(block, dict):
        return payload, []
    bins = block.get("bins")
    if not isinstance(bins, dict) or "values" not in bins:
        return payload, []
    values = bins["values"]
    first = next(iter(values.values()), [])
    out = dict(payload)
    out["stand_e1"] = dict(block)
    out["stand_e1"]["bins"] = {k: v for k, v in bins.items() if k != "values"}
    out["stand_e1"]["bins"]["_dropped"] = (
        "환경별 원값은 `results/`의 4 MB 상한 때문에 뗐다 - 환경 **중앙값** "
        "수열은 `results/f4/f4_stand_e1_report.json`의 `bins`에 있다")
    out["_thinned"] = dict(payload.get("_thinned") or {})
    out["_thinned"][THIN_STAND_E1] = {
        "keys": len(values), "n_envs": len(first),
        "n_bins": (len(first[0]) if first and hasattr(first[0], "__len__")
                   else None),
    }
    return out, [THIN_STAND_E1]


#: D430 사본 - 이름이 이 접두사면 `thin_sds`를 쓴다
SDS_PREFIX = "f4_sds_"


def thin_sds(payload: object) -> tuple[object, list[str], dict | None]:
    """D430 측정 파일: 좌·우마다 ① 환경별 구간 원값(bins.values)을 떼고(E-1과 같은 규칙)
    ② 전 환경 같은 행을 접고(무손실) ③ 관찰 끝 스냅샷(`end`)은 **짝 파일로 옮긴다**(무손실).

    돌려주는 세 번째 값이 짝 파일의 내용이다 - `results/`의 4 MB 상한 때문이다.
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("sds"), dict):
        return payload, [], None
    out = dict(payload)
    sds = {}
    moved: dict = {}
    notes: list[str] = []
    for side, block in payload["sds"].items():
        block = dict(block or {})
        e1 = dict(block.get("e1") or {})
        bins = e1.get("bins")
        if isinstance(bins, dict) and "values" in bins:
            e1["bins"] = {k: v for k, v in bins.items() if k != "values"}
            e1["bins"]["_dropped"] = ("환경별 구간 원값은 4 MB 상한 때문에 뗐다 - 판정은 창 "
                                      "(`windows`)으로 한다")
            notes.append(f"sds.{side}.e1.bins.values")
        block["e1"] = e1
        snap = block.get("snapshot")
        if isinstance(snap, dict):
            folded, keys = fold_uniform_rows({"stand_snapshot": snap})
            snap = dict(folded["stand_snapshot"])
            notes += [k.replace("stand_snapshot", f"sds.{side}.snapshot") for k in keys]
            if snap.get("end") is not None:
                moved[side] = snap.pop("end")
                snap["end"] = {"moved_to_companion": True}
                notes.append(f"sds.{side}.snapshot.end→짝 파일")
            block["snapshot"] = snap
        sds[side] = block
    out["sds"] = sds
    return out, notes, (moved or None)


def source_path(stage: str, name: str) -> Path:
    """원본 경로. `(단계, 이름)` 항목이 먼저이고, 그다음 이름, 없으면 `reports/`다."""
    for key in ((stage, name), name):
        if key in ALT_SOURCES:
            return PROJECT_ROOT / ALT_SOURCES[key] / name
    return REPORTS / name


def plan() -> list[dict]:
    """복사 계획. 파일을 쓰지 않고 크기까지 계산한다."""
    head = git("rev-parse", "--short", "HEAD")
    rows = []
    for stage, name, script, note in CATALOGUE:
        source = source_path(stage, name)
        if not source.is_file():
            rows.append({"stage": stage, "name": name, "script": script, "note": note,
                         "status": "없음", "bytes": 0, "kept_bytes": 0, "trimmed": "",
                         "run_id": "", "commit": "", "sha256": ""})
            continue
        raw = source.read_bytes()
        kept_bytes, trimmed, run_id = len(raw), [], Path(name).stem
        if name.endswith(".json"):
            payload = json.loads(raw.decode("utf-8"))
            run_id = run_id_of(payload, name)
            kept, trimmed = trim(payload)
            if name.startswith(("f4_stand_e1", "f4_e3_")):
                kept, dropped_e1 = thin_stand_e1(kept)
                trimmed = list(trimmed) + dropped_e1
            if name in THIN_FILES and isinstance(kept, dict):
                kept, record = thin_curves(kept, THIN_FILES[name])
                if record:
                    trimmed = trimmed + [f"{k}.clip_trigger_time_s" for k in THIN_FILES[name]]
            kept_bytes = len(json.dumps(kept, ensure_ascii=False, default=str).encode())
        rows.append({"stage": stage, "name": name, "script": script, "note": note,
                     "status": "복사", "bytes": len(raw), "kept_bytes": kept_bytes,
                     "trimmed": ",".join(trimmed), "run_id": run_id,
                     "commit": inferred_commit(source), "sha256": sha256_of(source)[:12],
                     "head": head})
    return rows


def apply(rows: list[dict]) -> Path:
    head = git("rev-parse", "--short", "HEAD")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    RESULTS.mkdir(exist_ok=True)
    manifest = RESULTS / "MANIFEST.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "stage", "source", "script", "run_id",
                         "generating_commit_inferred", "collected_at_commit",
                         "collected_at", "source_sha256_12", "bytes", "trimmed_keys",
                         "note"])
        for row in rows:
            if row["status"] != "복사":
                continue
            target_dir = RESULTS / row["stage"]
            target_dir.mkdir(parents=True, exist_ok=True)
            target = target_dir / row["name"]
            source = source_path(row["stage"], row["name"])
            if row["name"].endswith(".json"):
                payload = json.loads(source.read_text(encoding="utf-8"))
                kept, _ = trim(payload)
                if row["name"].startswith(("f4_stand_e1", "f4_e3_")):
                    kept, _ = thin_stand_e1(kept)
                companion = None
                if row["name"].startswith(SDS_PREFIX):
                    kept, sds_notes, companion = thin_sds(kept)
                    if isinstance(kept, dict):
                        kept["_thinned_sds"] = sds_notes
                thin_record = {}
                if row["name"] in THIN_FILES and isinstance(kept, dict):
                    kept, thin_record = thin_curves(kept, THIN_FILES[row["name"]])
                    if thin_record:
                        kept["_thinned"] = {
                            "rule": "곡선 점마다 그림이 쓰는 칸만 남겼다(점 수·값은 "
                                    "그대로, 재계산 없음). 떼어낸 칸은 detail에 적었다",
                            "kept_fields": list(CURVE_POINT_KEEP),
                            "detail": thin_record}
                if isinstance(kept, dict):
                    kept["_provenance"] = {
                        "source": str(source.relative_to(PROJECT_ROOT)),
                        "script": row["script"],
                        "run_id": row["run_id"],
                        "generating_commit_inferred": row["commit"],
                        "collected_at_commit": head, "collected_at": now,
                        "source_sha256": sha256_of(source),
                        "trimmed_keys": row["trimmed"].split(",") if row["trimmed"] else [],
                        "note": "원본은 reports/(git 제외). 재계산하지 않고 복사했다",
                    }
                # D426 E-3 측정 파일은 512환경 × 37관절 스냅샷을 담는다. 들여쓰기만으로
                # 4 MB 상한을 넘으므로(`base` 5.0 MB) **값은 하나도 떼지 않고** 줄바꿈 없는
                # JSON으로 쓴다 - 다른 파일의 형식은 그대로다 `[확실]`
                compact = row["name"].startswith(COMPACT_PREFIXES)
                if compact and isinstance(kept, dict):
                    kept["_provenance"]["format"] = (
                        "compact JSON (들여쓰기 없음 - 4 MB 상한, 값은 원본과 같다)")
                text = json.dumps(kept, indent=None if compact else 1,
                                  ensure_ascii=False, default=str) + "\n"
                if compact and len(text.encode("utf-8")) > RESULT_FILE_CAP_BYTES:
                    kept, folded = fold_uniform_rows(kept)
                    if isinstance(kept, dict) and folded:
                        kept["_provenance"]["folded_uniform_rows"] = {
                            "keys": folded,
                            "rule": ("전 환경에서 같은 행 배열을 한 행으로 접었다 - 값은 "
                                     "그대로다 (4 MB 상한, D427)")}
                    text = json.dumps(kept, ensure_ascii=False, default=str) + "\n"
                target.write_text(text, encoding="utf-8")
                if companion:
                    comp = target.with_name(target.stem + "_end_snapshot.json")
                    comp.write_text(json.dumps(
                        {"what": "D430 좌·우 관찰 끝(34.5 s) 상태 스냅샷 - 본 사본에서 옮겼다",
                         "end": companion,
                         "_provenance": {
                             "source": str(source.relative_to(PROJECT_ROOT)),
                             "script": row["script"], "run_id": row["run_id"],
                             "generating_commit_inferred": row["commit"],
                             "collected_at_commit": head, "collected_at": now,
                             "source_sha256": sha256_of(source),
                             "companion_of": f"results/{row['stage']}/{row['name']}",
                             "note": ("원본은 reports/(git 제외). 4 MB 상한 때문에 본 사본에서 "
                                      "옮겼다 - 값은 그대로다")}},
                        ensure_ascii=False) + "\n", encoding="utf-8")
                    writer.writerow([f"results/{row['stage']}/{comp.name}", row["stage"],
                                     str(source.relative_to(PROJECT_ROOT)), row["script"],
                                     row["run_id"], row["commit"], head, now,
                                     row["sha256"], comp.stat().st_size, "",
                                     "D430 관찰 끝 스냅샷 (본 사본의 짝 파일)"])
            else:
                target.write_bytes(source.read_bytes())
            writer.writerow([f"results/{row['stage']}/{row['name']}", row["stage"],
                             str(source.relative_to(PROJECT_ROOT)), row["script"],
                             row["run_id"],
                             row["commit"], head, now, row["sha256"],
                             target.stat().st_size, row["trimmed"], row["note"]])
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="논문용 결과 파일 모으기")
    parser.add_argument("--apply", action="store_true", help="실제로 results/에 복사")
    args = parser.parse_args(argv)

    rows = plan()
    copied = [r for r in rows if r["status"] == "복사"]
    missing = [r for r in rows if r["status"] == "없음"]
    width = max(len(r["name"]) for r in rows)
    stage = None
    for row in sorted(rows, key=lambda r: (r["stage"], r["name"])):
        if row["stage"] != stage:
            stage = row["stage"]
            print(f"\n[{stage}]")
        if row["status"] == "없음":
            print(f"  {'(없음)':>9}  {row['name']:<{width}}  {row['note']}")
            continue
        trimmed = f" (−{row['trimmed']})" if row["trimmed"] else ""
        print(f"  {row['kept_bytes'] / 1024:7.1f} KB  {row['name']:<{width}}  "
              f"{row['note']}{trimmed}")
    total = sum(r["kept_bytes"] for r in copied)
    raw_total = sum(r["bytes"] for r in copied)
    print(f"\n파일 {len(copied)}개 · **추적 용량 {total / 1024 / 1024:.2f} MB**"
          f" (원본 {raw_total / 1024 / 1024:.2f} MB에서 에피소드 기록 제거)")
    if missing:
        print(f"없는 파일 {len(missing)}개: " + ", ".join(r["name"] for r in missing))
    print("\n[본 실험 뒤 채울 자리]")
    for stage_name, name, script, note in PENDING:
        print(f"  (결과 대기)  {stage_name}/{name}  {note}")

    if args.apply:
        manifest = apply(rows)
        print(f"\n복사 완료 -> {RESULTS} (manifest: {manifest.relative_to(PROJECT_ROOT)})")
    else:
        print("\n적용하지 않았다. 적용은 `python scripts/collect_results.py --apply`")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
