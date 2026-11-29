"""주 결과 기록 파일을 **읽기 전용(444)**으로 잠근다 (D225).

왜 권한인가 `[확실]`: `reports/f3_closed_loop_records.json`이 **두 번** 덮였다
(2026-10-22 · 2026-10-27). 두 번 다 경로 수비(`f3_rule_gate.guard_dump_path`)로
막으려 했고 두 번 다 빠져나갔다 - 첫 번째는 수비가 없었고, 두 번째는 수비가
"등록되지 않은 판독" 분기 **안에** 있었다. 파일 권한은 **수비 코드를 거치지
않으므로 빠져나갈 분기가 없다**: 쓰기를 열려는 쪽이 `PermissionError`로 죽는다.

**권한이 막지 못하는 것** `[확실]`: 444는 **제자리 덮어쓰기**를 막지만 **지우기**는
막지 않는다(지우기는 폴더 권한이다). 또 이 저장소의 `reports/`는 전부
git-ignore이므로(`.gitignore:31`) 되살릴 길은 `results/`의 git 사본뿐이다 -
그래서 `scripts/collect_results.py --apply`를 **계속** 돌려야 한다.

**절차**:

    python scripts/protect_results.py --status          # 무엇이 잠겼나
    python scripts/protect_results.py --lock            # 목록 전부 잠근다
    # 일부러 다시 만들 때만, **그 파일만**, 이유를 적고 연다:
    python scripts/protect_results.py --unlock reports/f3_closed_loop_records.json \
        --reason "D160 관문을 다섯 감지기로 다시 돈다"
    # 다시 만든 뒤 바로 잠그고 사본을 뜬다:
    python scripts/protect_results.py --lock && python scripts/collect_results.py --apply

한 번에 다 여는 길은 **두지 않았다** - 그런 길이 있으면 이 장치는 다시
빠져나갈 분기가 된다.
"""

from __future__ import annotations

import json
import os
import stat
import sys
import time
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
READ_ONLY = 0o444
WRITABLE = 0o644
LOG_PATH = Path("runs") / "protect" / "state.log"

#: 지키는 파일 (무늬, 왜, 다시 만드는 비용). 기준 `[확실]`:
#: (1) **GPU 시간**이 들어간 측정 결과이거나 (2) 모든 폐루프가 읽는 **보정·해독기**
#: 이거나 (3) 주 결과가 **그 값에 걸려 있는** 등록 산출물. 스크립트가 초 단위로
#: 다시 만드는 **파생 표**(`f3_main_table` · `f3_spec_table*` · `f3_swap_table` ·
#: `f3_cause_cells` · `f3_input_groups` 등)는 넣지 않았다 - 잠글 값이 아니다.
PROTECTED: tuple[tuple[str, str, str], ...] = (
    # --- 보정·해독기: 모든 폐루프가 읽는다 ---
    ("reports/f3_alarm_timing.json",
     "재촬영 전 경보 보정 (⑥ 0.191896) - 재촬영 전 결과 전부의 기준",
     "캡처 144편 재적합 (GPU 없음, 수십 분) + 그 보정으로 돈 실행 전부"),
    ("reports/f3_alarm_timing_coincide.json",
     "**등록 보정** (D206, ⑥ 0.234718) - 모든 주 결과의 기준",
     "같음 - 다시 만들면 주 결과 전부를 다시 재야 한다"),
    ("reports/f3_alarm_decoders.json",
     "등록된 다섯 감지기의 경보 해독기 - 폐루프가 매 실행 읽는다",
     "dev 적합 (수십 분)"),
    ("reports/f3_decoders.json",
     "방향 해독기 (D166) - 폐루프가 매 실행 읽는다",
     "dev 적합 (수십 분)"),
    ("reports/f3_gf_readouts.json",
     "판독 27개의 해독기·임계값 (재촬영 전 보정)",
     "적합 약 27분/16판독"),
    ("reports/f3_gf_readouts_coincide.json",
     "판독 24개의 해독기·임계값 (**등록 보정**) - (가)(나)(다)의 기준",
     "적합 약 27분/16판독"),
    # --- f4 Stand-to-Dodge 평가 (D404~D407): GPU 시간이 들어 있다 ---
    ("reports/f4_clip_audit_*.json",
     "D416 목표각 제한 사슬 감사 - 날 행동·자르기 전/뒤 목표·자르기 비율·실제각·"
     "토크를 관절별로 적은 판. 결정론·확률 두 동작점을 함께 쟀다",
     "한 판 약 2분 (128환경 · 두 동작점)"),
    ("reports/f4_safety_audit_*.json",
     "D410 관절별 안전 감사 - 토크 포화·연한 한계·목표 변화를 관절 이름까지 쪼갠 "
     "판. 관절 축으로 최대만 적는 `f4_stand_dodge`로는 어느 관절인지 알 수 없다",
     "한 판 약 70 s (64환경 · 세 구간)"),
    ("reports/f4_stand_audit_*.json",
     "D424 초기 STAND 계측 - 발별 접촉·들림, **접촉점 미끄러짐과 발 구름의 분리**, "
     "관절 진동, 몸통 각속도. `f4_stand_dodge`는 이 가운데 아무것도 적지 않는다",
     "한 판 약 99 s (512환경 · 안정화 3 s + 창 30 s)"),
    ("reports/f4_e3_*.json",
     "D426 E-3 초기 자세 보정 - 세 팔(기준선·진단용 복원·배치 가능한 단일 자세)의 "
     "세 창 측정과 **60초 관측 자세 스냅샷**(관절각·관절속도·몸통·발·목표각·"
     "이전 행동). 이 자세의 유일한 기록이다",
     "한 판 약 152 s (512환경 · 60 s 관찰)"),
    ("reports/f4_init_pose_per_env.json",
     "D426 환경별 복원에 쓴 스냅샷 묶음 - 복원 팔의 입력이므로 측정과 쌍으로만 "
     "뜻을 가진다",
     "만드는 데 GPU는 들지 않는다 (base 팔의 스냅샷에서 뽑는다)"),
    ("reports/f4_stand_e1*.json",
     "D425 E-1·E-2 초기 STAND 과도응답 진단 - 세 창(0~3·3~33·30~60 s)을 각자의 "
     "기준점으로 잰 판 + **발별 세계 좌표 xy** + 1 s 구간 시계열. 1차(폐기)도 "
     "리셋의 증거이므로 함께 잠근다",
     "한 판 약 152 s (512환경 · 60 s 관찰 · 에피소드 65 s)"),
    ("reports/f4_stand_control_*.json",
     "D424 대조 실행 - 계측만 끈 같은 설정. 계측 영향을 **측정으로** 가리는 "
     "비결정성 바닥이므로 본 평가와 쌍으로만 뜻을 가진다",
     "한 판 약 91 s (512환경)"),
    ("reports/f4_stand_dodge_*.json",
     "Stand-to-Dodge 평가 한 판 - 정지 네 조건·회피 도달·복귀의 출처. 파일럿 두 "
     "단계의 체크포인트는 `runs/f4_*`에만 있어 이 보고가 유일한 측정 기록이다",
     "한 판 약 106 s(256환경 · 네 단계) + 파일럿 학습 104 s/단계"),
    # --- 폐루프 측정 결과: GPU 시간이 들어 있다 ---
    ("reports/f3_closed_loop_records.json",
     "사람 규칙 폐루프 에피소드 기록 5,941줄(감지기 다섯) - 대리 표의 원본이고 "
     "2단계 학습·폐루프 ⓐ가 읽는다. **두 번 덮였다**",
     "관문 재실행 약 51분"),
    ("reports/f3_rule_gate.json",
     "감지기 학습 전 관문 (D160) - ④ 공학식의 등록 보정 출처",
     "관문 재실행 약 51분"),
    ("reports/f3_loop_surrogate_*.json",
     "주 폐루프 25회 (재촬영 전 보정) - 입력별 회피율의 출처",
     "25회 × 8분 ≈ 3.3시간"),
    ("reports/f3_loop_records_*.json",
     "그 25회의 에피소드 기록",
     "같음"),
    ("reports/f3_loopc_surrogate_*.json",
     "주 폐루프 25회 (**등록 보정**) - 주 결과표의 출처",
     "25회 × 8분 ≈ 3.3시간"),
    ("reports/f3_loopc_records_*.json",
     "그 25회의 에피소드 기록",
     "같음"),
    ("reports/f3_stage2_*.json",
     "2단계 대리 표 (① 정답·⑤ 하한 포함) - 회수율의 분모",
     "학습·평가 수 시간"),
    ("reports/f3_spec/*.json",
     "GF 특이성 1단계 19판독 폐루프 (재촬영 전 보정)",
     "19회 × 19분 ≈ 6시간"),
    ("reports/f3_spec_coincide/*.json",
     "GF 특이성 완결 24판독 폐루프 (**등록 보정**) - (가)(나)(다)·D204의 출처",
     "24회 × 19분 ≈ 7.6시간"),
    ("reports/f3_spec_coincide/repeat/*.json",
     "실행 간 퍼짐 재측정 7회 - 퍼짐 0.0273의 출처 (D220)",
     "7회 × 19분 ≈ 2.2시간"),
    ("reports/f3_swap/*.json",
     "(c)2 신호 바꿔치기 팔 A·B·C와 녹화 실행 (D216·D219)",
     "5회 × 19분 ≈ 1.6시간"),
    ("reports/f3_spec_hemi/*.json",
     "(e) 반구 보존 섞기 폐루프 10회 (D218·D234) - 주 시험 hemi2의 출처",
     "10회 × 19분 ≈ 3.2시간"),
    ("reports/f3_gf_readouts_hemi.json",
     "(e) 판독 10개의 해독기·임계값 (반구 보존 섞기 그래프, 등록 보정)",
     "적합 약 37분"),
    # --- 2차 제어기(v2) 측정: D236의 실측값 ---
    ("reports/f1_clear_need.json",
     "필요 회피 거리 실측 (D236 ④) - 전신 접촉 기준 경계 오프셋과 조준별 필요 변위",
     "22조건 × 256환경 약 0.2시간"),
    ("reports/f1_v2_t05_*.json",
     "v2 T05 (기준 ①) - 시드 × 두 물리 스텝. 다시 재려면 회당 1~3분이지만 판정의 "
     "한 칸이고, 덮이면 어느 체크포인트의 값인지 알 수 없다",
     "시드당 두 회 약 4분"),
    ("reports/f1_v5_verdict.json",
     "v5 합격 판정 (기준 ①~⑥) - 앞 판정들을 덮지 않는다",
     "모으기만 (측정 없음)"),
    ("reports/f1_v4_verdict.json",
     "v4 합격 판정 (기준 ①~⑥) - v3·v2 판정 파일을 덮지 않는다",
     "모으기만 (측정 없음)"),
    ("reports/f1_v3_verdict.json",
     "v3 합격 판정 (기준 ①~⑥) - v2 판정 파일을 덮지 않는다",
     "모으기만 (측정 없음)"),
    ("reports/f1_v2_verdict.json",
     "v2 합격 판정 (D235 기준 ①~⑤) - 고른 시드와 그 근거",
     "모으기만 (측정 없음)"),
    ("reports/f1_controller_eval_*.json",
     "제어기 평가 (D235 ②③④⑤ · D236 ③⑤⑥⑦) - v1 기준선과 v2 시드별 측정. "
     "기준 ②의 비교 기준이 여기서 나오므로 덮이면 판정의 기준선을 잃는다",
     "제어기당 18조건 × 256환경 약 0.25시간"),
    # --- 녹화: 영상은 파생물이 아니다 (D228 승인 → D230) ---
    ("reports/video/**/*.mp4",
     "녹화 영상 - 관문의 ⑥·④ 영상이 **뒤의 실행에 같은 이름으로 덮였다**(D228). "
     "폐루프가 결정적이지 않아 같은 장면이 다시 나오지 않는다(D220)",
     "회당 20분, 그리고 **같은 장면은 다시 안 나온다**"),
    ("reports/video/**/*_timeline.json",
     "그 장면의 스텝별 값 - 그림은 영상이 아니라 이 파일로 그린다",
     "같음"),
    # --- 2차 실험 (v5 제어기) 산출물: D333에서 더했다 ---
    # 기준은 1차와 같다: GPU 시간 · 모든 2차 폐루프가 읽는 보정·해독기 · 주 결과가
    # 그 값에 걸린 등록 산출물. **초 단위로 다시 만드는 파생 표는 넣지 않았다**
    # (`f3_d327_tables_*` · `f3_expC_table_*` · `f3_expB*` · `f3_d331_*`).
    ("reports/f3_gf_readouts_v5c.json",
     "2차 주 판독 7개의 해독기·임계 (D327 (ㄱ)) - (다)·(e) v2 판정의 작동점",
     "합동 캡처 1,536편 재적합 **7.1시간**"),
    ("reports/f3_gf_readouts_v5c_robot.json",
     "보조 판독 7개의 로봇 적합 해독기·임계 + D296 품질 관문 (D327 (ㄷ))",
     "같은 캡처 재적합 **4.3시간**"),
    ("reports/f3_alarm_timing_v5c_pooled_fa010*.json",
     "2차 **합동 보정**(⑥ 임계 0.210976, D310) - 2차 주 폐루프 전부의 기준",
     "캡처 1,536편 보정 (수십 분) + 그 보정으로 돈 폐루프 전부"),
    ("reports/f3_alarm_timing_v5c_robot_fa010*.json",
     "보조 판독 보정(⑥ 로봇 적합 임계 0.235066, D313) - 보조 폐루프 전부의 기준",
     "같음"),
    ("reports/f3_clip_records_v5c_pooled_fa010*.json",
     "그 보정의 클립별 원본 기록 - 임계·FA를 다시 세는 근거",
     "같음"),
    ("reports/f3_clip_records_v5c_robot_fa010*.json",
     "보조 보정의 클립별 원본 기록",
     "같음"),
    ("reports/f3_alarm_decoders_robot_v5c*.json",
     "보조 판독의 경보 해독기 - 보조 폐루프가 매 실행 읽는다",
     "로봇 적합 (시간 단위)"),
    ("reports/f3_decoders_robot_v5c*.json",
     "보조 판독의 방향 해독기 - 같은 이유",
     "같음"),
    ("reports/f3_robot_decoder_fit*.json",
     "로봇 적합의 적합 보고 (교차 검증·떼어 둔 층) - D296 관문의 근거",
     "같음"),
    ("reports/f3_expC_records_*.json",
     "2차 실험 C **주 판독** 폐루프 에피소드 기록 8칸 - H2·(다)·(e) 판정의 원본이고 "
     "⑥의 계획 번호 묶음을 되살리는 자료다(D315 계획 대조)",
     "8칸 폐루프 **약 7시간**(GPU)"),
    ("reports/f3_expC_sec_records_*.json",
     "2차 실험 C **보조 판독** 폐루프 기록 4칸 (D304·D320)",
     "4칸 폐루프 **4.9시간**(GPU)"),
    ("reports/f3_expC_d321_*.json",
     "D322의 고친 ④·⑦ 재측정 - 주 8칸 · 보조 4칸 · D318 퍼짐 (결함 전 값과 맞대는 자리)",
     "**4.0시간**(GPU)"),
    ("reports/f3_rule_gate_d321_first*.json",
     "D322의 1차 규칙 표 재측정 - ⑥ 대 ④ 판정이 쓰는 고친 값",
     "같은 4.0시간에 포함"),
    ("reports/f3_d327_global_*.json",
     "D327 (ㄴ) 전역 섞기 GF 5개 × 8칸 폐루프 - (다) v2 판정의 원본",
     "**16.0시간**(GPU, 반구 2개와 합친 시간)"),
    ("reports/f3_d327_hemi_*.json",
     "D327 (ㄴ) 반구 보존 GF 2개 × 8칸 폐루프 - (e) v2 판정의 원본",
     "같은 16.0시간에 포함"),
    ("reports/f3_d327_sec_*.json",
     "D327 (ㄹ) 보조 판독 7개 × 4칸 폐루프 - 판독 민감도(두 판독의 차)의 원본",
     "**8.9시간**(GPU)"),
    ("reports/f3_detect_v5c_*.json",
     "2차 캡처 수준 감지기 보고(거리별·속도별) - 실험 B 필요조건 표와 원인 분해"
     "(각크기·검출 지연)가 이 값에 걸려 있다",
     "거리당 약 9분 (CPU), 캡처 재촬영은 GPU"),
    ("reports/f3_detect_*_d326.json",
     "D328의 고친 ⑦ 재계산 보고 - 실험 B ⑦ 줄의 출처",
     "약 39분 (CPU)"),
    ("reports/f3_expA_episodes*.json",
     "실험 A 몸 한계 격자의 에피소드 기록 - 몸 한계 0.58/0.54 s(D308)의 원본",
     "세밀 격자 18칸 54.3분 + 거친 격자 (GPU)"),
)
PROCEDURE = (
    "① `--status`로 본다 → ② `--lock`으로 잠근다 → ③ 일부러 다시 만들 때만 "
    "`--unlock <그 파일> --reason \"<왜>\"`로 **그 파일만** 연다 → ④ 다시 만든 뒤 "
    "`--lock`하고 `scripts/collect_results.py --apply`로 사본을 뜬다. 한 번에 다 "
    "여는 길은 두지 않았다 (D225)"
)
LIMIT = (
    "444는 **제자리 덮어쓰기**를 막지만 **지우기**는 막지 않는다(지우기는 폴더 "
    "권한이다). `reports/`는 전부 git-ignore이므로 되살릴 길은 `results/`의 git "
    "사본뿐이다 - `collect_results.py --apply`를 계속 돌려야 한다"
)


def resolve(root=PROJECT_ROOT) -> list[dict]:
    """무늬마다 실제로 있는 파일. 없는 무늬는 **적어 두고 만들지 않는다**(규칙 5)."""
    root = Path(root)
    out = []
    for pattern, why, cost in PROTECTED:
        found = sorted(root.glob(pattern))
        out.append({"pattern": pattern, "why": why, "rebuild_cost": cost,
                    "paths": [p for p in found if p.is_file()]})
    return out


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _log(root: Path, action: str, paths: Sequence[Path], reason: str) -> None:
    log = Path(root) / LOG_PATH
    log.parent.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    for path in paths:
        try:
            shown = Path(path).resolve().relative_to(Path(root).resolve())
        except ValueError:
            shown = Path(path)
        with log.open("a", encoding="utf-8") as handle:
            handle.write(f"{stamp}\t{action}\t{shown}\t{reason}\n")


def status(*, root=PROJECT_ROOT) -> dict:
    """무엇이 잠겼고 무엇이 열려 있나. 없는 것은 **없다고** 적는다."""
    groups = resolve(root)
    locked, writable, present = [], [], 0
    for group in groups:
        for path in group["paths"]:
            present += 1
            rel = str(Path(path).resolve().relative_to(Path(root).resolve()))
            (locked if _mode(path) == READ_ONLY else writable).append(rel)
    missing = [g["pattern"] for g in groups if not g["paths"]]
    return {
        "stage": "protect_results", "registered": "D225",
        "n_patterns": len(groups), "n_present": present,
        "n_locked": len(locked), "n_writable": len(writable),
        "n_missing_patterns": len(missing),
        "all_locked": bool(present and not writable),
        "locked": locked, "writable": writable,
        "missing_patterns": missing,
        "why_missing": ("그 무늬에 맞는 파일이 아직 없다 - 만들지 않는다 (규칙 5)"),
        "procedure": PROCEDURE, "limit": LIMIT,
        "groups": [{k: v for k, v in g.items() if k != "paths"} for g in groups],
    }


def lock(*, root=PROJECT_ROOT, reason: str = "정기 잠금") -> dict:
    """목록 전부를 읽기 전용으로. **안전한 방향**이므로 이유 없이도 된다."""
    changed = []
    for group in resolve(root):
        for path in group["paths"]:
            if _mode(path) != READ_ONLY:
                os.chmod(path, READ_ONLY)
                changed.append(path)
    if changed:
        _log(Path(root), "잠금", changed, reason)
    return {"n_locked": len(changed),
            "paths": [str(p) for p in changed], "mode": oct(READ_ONLY)}


def unlock(paths: Sequence[str], *, reason: str, root=PROJECT_ROOT) -> dict:
    """**명시한 파일만** 쓰기 가능하게. 경로와 이유가 **둘 다** 있어야 한다.

    한 번에 다 여는 길은 두지 않았다 `[확실]`: 그런 길이 있으면 이 장치가 다시
    "빠져나갈 분기"가 된다 - 두 번 덮인 것이 바로 그 꼴이었다.
    """
    if not paths:
        raise SystemExit("열 파일을 **명시**해야 한다 - 한 번에 다 여는 길은 없다")
    if not str(reason or "").strip():
        raise SystemExit("--reason으로 **왜 여는지** 적어야 한다 (기록에 남는다)")
    allowed = {p.resolve() for group in resolve(root) for p in group["paths"]}
    picked = []
    for name in paths:
        path = Path(name)
        if not path.is_absolute():
            path = Path(root) / path
        path = path.resolve()
        if path not in allowed:
            raise SystemExit(f"지키는 목록에 없는 경로다: {name}\n"
                             f"  이 도구는 D225 목록만 다룬다 - 목록은 "
                             f"`--status`로 본다")
        picked.append(path)
    for path in picked:
        os.chmod(path, WRITABLE)
    _log(Path(root), "열기", picked, reason)
    return {"n_unlocked": len(picked), "paths": [str(p) for p in picked],
            "reason": reason, "mode": oct(WRITABLE),
            "remember": "다시 만든 뒤 `--lock`하고 `collect_results.py --apply`"}


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="주 결과 기록 파일 읽기 전용 잠금 (D225)")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--lock", action="store_true")
    parser.add_argument("--unlock", nargs="*", default=None,
                        help="열 파일 - **그 파일만**. 목록은 --status로 본다")
    parser.add_argument("--reason", default="",
                        help="왜 여는지 (기록에 남는다)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.unlock is not None:
        got = unlock(args.unlock, reason=args.reason)
        print(f"열었다 {got['n_unlocked']}개 ({got['mode']}) - {got['reason']}")
        for path in got["paths"]:
            print(f"  {path}")
        print(f"잊지 말 것: {got['remember']}")
        return 0
    if args.lock:
        got = lock()
        print(f"잠갔다 {got['n_locked']}개 ({got['mode']})")
    got = status()
    if args.json:
        print(json.dumps(got, indent=1, ensure_ascii=False, default=str))
        return 0
    print(f"무늬 {got['n_patterns']} · 있는 파일 {got['n_present']} · "
          f"잠김 {got['n_locked']} · 열림 {got['n_writable']} · "
          f"파일 없는 무늬 {got['n_missing_patterns']}")
    for rel in got["writable"][:20]:
        print(f"  [열림] {rel}")
    if len(got["writable"]) > 20:
        print(f"  … 그리고 {len(got['writable']) - 20}개 더")
    for pattern in got["missing_patterns"]:
        print(f"  [파일 없음] {pattern}")
    print(f"절차: {got['procedure']}")
    print(f"한계: {got['limit']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
