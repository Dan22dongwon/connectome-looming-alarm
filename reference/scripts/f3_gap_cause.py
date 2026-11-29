"""간격의 원인을 **이미 있는 기록으로** 가른다 (D178 판정에 붙이는 분석).

학습도 평가도 다시 돌리지 않는다 `[확실]`: 사람 규칙 폐루프(D160 관문 3차)와 학습된
정책 폐루프(D196)가 각각 남긴 **에피소드 기록**을 같은 자로 재서 나란히 적는다.

입력마다 네 축을 본다 (사용자 지시 2026-10-25):

1. **경보 시점** - 참경보율, 선행 시간 중앙값, 선행 ≥0.43 s 비율
2. **헛경보** - 공 없는 에피소드의 경보율, **이동 상태별로** 가른 값 (자기운동)
3. **쪽 뒤집힘** - 에피소드당 좌우 뒤집힘 수, 보고된 쪽의 정답률
4. **이동량** - 에피소드당 명령 합 (기록이 아니라 회 보고서에서 읽는다)

읽을 때 주의 `[확실]`: 사람 규칙 기록은 **시드 1개**(20271101)이고 학습된 정책 기록은
시드 5개를 **합동**한 것이다. 그래서 차이는 "방향과 크기"로만 읽고 구간을 붙이지
않는다. 규칙은 경보 전까지 정지하므로(D174) 규칙 쪽 이동 상태는 전부 `still`이다 -
자기운동 헛경보는 **학습된 정책에서만** 나타난다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from scripts import f3_policy_loop as pl
from scripts import f3_surrogate as sur
from scripts.f3_stage2_table import LABELS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS = PROJECT_ROOT / "reports"
OUT_PATH = REPORTS / "f3_gap_cause.json"
#: 선행 시간 경계 (D193)
LEAD_THRESHOLD_S = 0.43
#: 사람 규칙 폐루프 기록 (관문 3차) · 학습된 정책 폐루프 기록 (D196)
RULE_RECORDS = REPORTS / "f3_closed_loop_records.json"
POLICY_RECORDS = REPORTS / "f3_loop_records_all.json"
RULE_REPORT = REPORTS / "f3_rule_gate_record.json"
#: 대리가 **베껴 쓰는** 묶음. 2단계 학습 25회와 폐루프 25회가 **전부 이 파일**을 썼다
#: (`setup.surrogate.records` · `rows.surrogate.records`로 확인) - 곧 사람 규칙
#: 폐루프 기록이다. 그래서 대리 쪽 경보·선행·방향은 `rule` 칸과 같은 재료다 `[확실]`
CLIP_RECORDS = REPORTS / "f3_closed_loop_records.json"


def _share(k: int, n: int) -> float | None:
    return None if not n else round(k / n, 4)


def _median(values: Sequence[float]) -> float | None:
    xs = sorted(float(v) for v in values)
    if not xs:
        return None
    return round(xs[len(xs) // 2], 4)


def summarise(rows: Sequence[Mapping[str, Any]], *,
              threshold: float = LEAD_THRESHOLD_S) -> dict:
    """한 감지기의 폐루프 기록을 네 축으로 요약한다. 분모는 전부 적는다(규칙 5)."""
    ball = [r for r in rows if r.get("has_ball")]
    null = [r for r in rows if not r.get("has_ball")]
    alarmed_ball = [r for r in ball if r.get("alarmed")]
    leads = [float(r["remaining_s"]) for r in alarmed_ball
             if r.get("remaining_s") is not None]
    early = [v for v in leads if v >= float(threshold)]
    by_state: dict[str, dict] = {}
    for row in null:
        state = str(row.get("movement_state") or "모름")
        got = by_state.setdefault(state, {"n": 0, "n_alarmed": 0})
        got["n"] += 1
        got["n_alarmed"] += 1 if row.get("alarmed") else 0
    for state, got in by_state.items():
        got["false_alarm_rate"] = _share(got["n_alarmed"], got["n"])
    flips_ball = [float(r.get("side_flips") or 0) for r in ball]
    flips_null = [float(r.get("side_flips") or 0) for r in null]
    return {
        "n_episodes": len(rows), "n_ball": len(ball), "n_null": len(null),
        "avoid_rate": _share(sum(1 for r in ball if not r.get("hit")), len(ball)),
        "fall_rate": _share(sum(1 for r in rows if r.get("fell")), len(rows)),
        # 1. 경보 시점
        "true_alarm_rate": _share(len(alarmed_ball), len(ball)),
        "lead_median_s": _median(leads),
        "lead_share_at_or_above": _share(len(early), len(leads)),
        "n_lead_defined": len(leads),
        # 2. 헛경보
        "false_alarm_rate_per_episode": _share(
            sum(1 for r in null if r.get("alarmed")), len(null)),
        "false_alarm_by_movement": by_state,
        # 3. 쪽
        "direction_correct_share": _share(
            sum(1 for r in alarmed_ball if r.get("direction_correct")),
            len(alarmed_ball)),
        "side_flips_mean_ball": (None if not flips_ball else
                                 round(sum(flips_ball) / len(flips_ball), 4)),
        "side_flips_mean_null": (None if not flips_null else
                                 round(sum(flips_null) / len(flips_null), 4)),
        "episode_steps_mean_ball": (
            None if not ball else
            round(sum(float(r.get("episode_steps") or 0) for r in ball)
                  / len(ball), 2)),
    }


def clip_summary(path: Path | str = CLIP_RECORDS, *,
                 threshold: float = LEAD_THRESHOLD_S) -> dict:
    """클립 묶음을 **폐루프와 같은 자로** 잰다 (감지기별).

    왜 필요한가 `[확실]`: 대리 신호는 에피소드마다 이 클립 하나를 통째로 베껴 쓴다
    (D164 규칙 1). 그러니 대리 쪽 경보율·선행·방향·헛경보는 **이 표가 그대로**다 -
    간격의 원인을 가르려면 폐루프 요약과 같은 칸으로 적어야 한다.

    창 길이도 함께 적는다 `[확실]`: 클립은 0.9 s 창 하나이고 폐루프 에피소드는 그보다
    길다 - 두 분모가 다르다는 것을 숫자 옆에 남긴다.
    """
    rows = _load_rows(path)
    window_s = round(sur.FALSE_ALARM_WINDOW_FRAMES / 50.0, 2)
    out: dict[str, Any] = {}
    for detector in sorted({str(r.get("detector")) for r in rows
                            if r.get("detector")}):
        mine = [r for r in rows if r.get("detector") == detector]
        ball = [r for r in mine if r.get("has_ball")]
        null = [r for r in mine if not r.get("has_ball")]
        alarmed = [r for r in ball if r.get("alarmed")]
        leads = [float(r["remaining_s"]) for r in alarmed
                 if r.get("remaining_s") is not None]
        early = [v for v in leads if v >= float(threshold)]
        by_state: dict[str, dict] = {}
        for row in null:
            state = str(row.get("movement_state") or "모름")
            got = by_state.setdefault(state, {"n": 0, "n_alarmed": 0})
            got["n"] += 1
            got["n_alarmed"] += 1 if row.get("alarmed") else 0
        for state, got in by_state.items():
            got["false_alarm_share_per_window"] = _share(got["n_alarmed"],
                                                         got["n"])
        pool_states = {}
        for row in ball:
            state = str(row.get("movement_state") or "모름")
            pool_states[state] = pool_states.get(state, 0) + 1
        out[detector] = {
            "n_clips_ball": len(ball), "n_clips_null": len(null),
            "pool_states": pool_states,
            "alarm_share": _share(len(alarmed), len(ball)),
            "lead_median_s": _median(leads),
            "lead_share_at_or_above": _share(len(early), len(leads)),
            "n_lead_defined": len(leads),
            "direction_correct_share": _share(
                sum(1 for r in alarmed if r.get("direction_correct")),
                len(alarmed)),
            "false_alarm_share_by_movement": by_state,
            "window_s": window_s,
            "note": ("[확실] 분모는 클립이고 창은 "
                     f"{window_s} s다 - 폐루프의 에피소드 분모와 다르다"),
        }
    return out


def _load_rows(path: Path | str) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    return list(payload.get("rows") or [])


def movement_from_reports(reports_dir: Path | str = REPORTS,
                          prefix: str = "f3_loop_") -> dict:
    """이동량(명령 합)은 기록에 없다 - 회 보고서에서 읽는다 (4번째 축)."""
    out: dict[str, dict] = {}
    for path in sorted(Path(reports_dir).glob(f"{prefix}*.json")):
        if "_records_" in path.name or path.name.endswith(".partial.json"):
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("stage") != "f3_policy_loop":
            continue
        closed = ((payload.get("rows") or {}).get("closed_loop") or {})
        if closed.get("command_sum_mean") is None:
            continue
        got = out.setdefault(payload.get("signal"), {"per_seed": []})
        got["per_seed"].append({
            "seed": payload.get("seed"),
            "command_sum_mean": closed.get("command_sum_mean"),
            "command_sum_mean_null": closed.get("command_sum_mean_null")})
    for signal, got in out.items():
        values = [r["command_sum_mean"] for r in got["per_seed"]
                  if r["command_sum_mean"] is not None]
        nulls = [r["command_sum_mean_null"] for r in got["per_seed"]
                 if r["command_sum_mean_null"] is not None]
        got["command_sum_mean"] = (None if not values else
                                   round(sum(values) / len(values), 3))
        got["command_sum_mean_null"] = (None if not nulls else
                                        round(sum(nulls) / len(nulls), 3))
    return out


def rule_movement(path: Path | str = RULE_REPORT) -> dict:
    """사람 규칙 쪽 이동량 (관문 보고서의 폐루프 줄)."""
    path = Path(path)
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for row in payload.get("rows") or []:
        if str(row.get("signal", "")).startswith("폐루프"):
            out[row.get("detector")] = {
                "command_sum_mean": row.get("command_sum_mean"),
                "command_sum_mean_null": row.get("command_sum_mean_null")}
    return out


#: 차이로 적는 칸 (정책 − 규칙)
DELTA_KEYS = ("avoid_rate", "true_alarm_rate", "lead_median_s",
              "lead_share_at_or_above", "false_alarm_rate_per_episode",
              "direction_correct_share", "side_flips_mean_ball",
              "command_sum_mean")


#: 폐루프 요약의 칸 ← 클립 요약의 같은 뜻 칸 (대리 − 폐루프 차이를 적을 짝)
CLIP_KEY_OF = {"true_alarm_rate": "alarm_share",
               "lead_median_s": "lead_median_s",
               "lead_share_at_or_above": "lead_share_at_or_above",
               "direction_correct_share": "direction_correct_share"}


def build(*, rule_records: Path | str = RULE_RECORDS,
          policy_records: Path | str = POLICY_RECORDS,
          reports_dir: Path | str = REPORTS,
          rule_report: Path | str = RULE_REPORT,
          clip_records: Path | str = CLIP_RECORDS,
          threshold: float = LEAD_THRESHOLD_S) -> dict:
    rule_rows = _load_rows(rule_records)
    policy_rows = _load_rows(policy_records)
    moves = movement_from_reports(reports_dir)
    rule_moves = rule_movement(rule_report)
    clips = clip_summary(clip_records, threshold=threshold)

    per_input: dict[str, Any] = {}
    for signal, detector in sorted(pl.SIGNAL_TO_DETECTOR.items()):
        mine_rule = [r for r in rule_rows if r.get("detector") == detector]
        mine_policy = [r for r in policy_rows if r.get("detector") == detector]
        rule = summarise(mine_rule, threshold=threshold) if mine_rule else None
        policy = (summarise(mine_policy, threshold=threshold) if mine_policy
                  else None)
        if rule:
            rule["command_sum_mean"] = (rule_moves.get(detector) or {}).get(
                "command_sum_mean")
            rule["command_sum_mean_null"] = (rule_moves.get(detector) or {}).get(
                "command_sum_mean_null")
        if policy:
            policy["command_sum_mean"] = (moves.get(signal) or {}).get(
                "command_sum_mean")
            policy["command_sum_mean_null"] = (moves.get(signal) or {}).get(
                "command_sum_mean_null")
        delta = {}
        for key in DELTA_KEYS:
            a = (policy or {}).get(key)
            b = (rule or {}).get(key)
            delta[key] = (None if a is None or b is None
                          else round(float(a) - float(b), 4))
        clip = clips.get(detector)
        vs_surrogate = {}
        for key, clip_key in CLIP_KEY_OF.items():
            a = (policy or {}).get(key)
            b = (clip or {}).get(clip_key)
            vs_surrogate[key] = (None if a is None or b is None
                                 else round(float(a) - float(b), 4))
        per_input[signal] = {
            "label": LABELS.get(signal, signal), "detector": detector,
            "rule": rule, "policy": policy, "delta": delta,
            "surrogate_clip": clip, "vs_surrogate": vs_surrogate,
            "missing": [name for name, got in (("rule", rule),
                                               ("policy", policy),
                                               ("surrogate_clip", clip))
                        if got is None] or None,
        }
    self_motion = {
        signal: {state: got for state, got
                 in ((got_in["policy"] or {}).get("false_alarm_by_movement")
                     or {}).items() if state not in ("still", "모름")}
        for signal, got_in in per_input.items() if got_in.get("policy")}
    return {
        "stage": "f3_gap_cause",
        "registered": ("D178 간격 판정에 붙이는 원인 분석 - **학습·평가를 다시 "
                       "돌리지 않았다**"),
        "threshold_s": float(threshold),
        "axes": ["경보 시점", "헛경보 (이동 상태별)", "쪽 뒤집힘", "이동량"],
        "axes_note": ("두 비교를 나란히 적는다: `delta` = 학습된 정책 − 사람 규칙 "
                      "(둘 다 폐루프) · `vs_surrogate` = 학습된 정책 폐루프 − "
                      "**대리가 베껴 쓰는 클립 묶음** (D164 규칙 1)"),
        "per_input": per_input,
        "self_motion_false_alarms": self_motion,
        "sources": {"rule": str(rule_records), "policy": str(policy_records),
                    "surrogate_clip": str(clip_records),
                    "movement": "회 보고서의 command_sum_mean"},
        "limits": [
            ("[확실] 사람 규칙 기록은 **시드 1개**(20271101)이고 학습된 정책 기록은 "
             "**시드 5개 합동**이다 - 차이는 방향·크기로만 읽고 구간을 붙이지 않는다"),
            ("[확실] 규칙은 경보 전까지 정지하므로(D174) 규칙 쪽 이동 상태는 전부 "
             "`still`이다 - 자기운동 헛경보는 학습된 정책에서만 나타난다"),
            ("[확실] 이동량(명령 합)은 기록에 없어 회 보고서에서 읽었다 - 규칙 쪽은 "
             "관문 보고서의 폐루프 줄이다"),
            ("[확실] `vs_surrogate`의 두 분모는 다르다 - 클립은 0.9 s 창 하나이고 "
             "폐루프 에피소드는 그보다 길다. 경보는 켜지면 유지되므로(D129) 긴 쪽이 "
             "경보를 낼 기회가 더 많다"),
            ("[확실] 묶음은 **시드 구분이 없다**(측정 1회) - `vs_surrogate`에 "
             "구간을 붙이지 않는다. 구간이 붙은 간격 값은 폐루프 표의 짝 차이다"),
            ("[확실] 대리가 베껴 쓴 묶음은 **사람 규칙 폐루프 기록**이고 그 안의 "
             "이동 상태는 전부 `still`이다(`pool_states`) - 대리는 자기운동 "
             "헛경보를 **흉내 낼 재료가 없다**. 걸을 때 쓰는 묶음도 정지 묶음으로 "
             "되돌아간다(D164 규칙 1의 `state_fallback`)"),
            ("[추정] 이 표는 간격의 **후보**를 가르는 것이고, 어느 축이 간격을 "
             "만들었는지에 대한 인과 주장은 아니다"),
        ],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.
                                     RawDescriptionHelpFormatter)
    parser.add_argument("--rule-records", dest="rule_records",
                        default=str(RULE_RECORDS))
    parser.add_argument("--policy-records", dest="policy_records",
                        default=str(POLICY_RECORDS))
    parser.add_argument("--reports", default=str(REPORTS))
    parser.add_argument("--rule-report", dest="rule_report",
                        default=str(RULE_REPORT))
    parser.add_argument("--clip-records", dest="clip_records",
                        default=str(CLIP_RECORDS))
    parser.add_argument("--out", default=str(OUT_PATH))
    args = parser.parse_args(argv)
    out = build(rule_records=args.rule_records,
                policy_records=args.policy_records,
                reports_dir=args.reports, rule_report=args.rule_report,
                clip_records=args.clip_records)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False)
                              + "\n", encoding="utf-8")
    print(f"{len(out['per_input'])} 입력 → {args.out}")
    head = (f"{'입력':14}{'회피':>16}{'참경보율':>16}{'선행≥0.43':>16}"
            f"{'헛경보/ep':>16}{'쪽 뒤집힘':>14}{'이동량':>14}")
    print(head)
    for signal, got in out["per_input"].items():
        rule, policy = got.get("rule") or {}, got.get("policy") or {}
        def pair(key):
            return f"{rule.get(key)}→{policy.get(key)}"
        print(f"{got['label'][:12]:14}{pair('avoid_rate'):>16}"
              f"{pair('true_alarm_rate'):>16}"
              f"{pair('lead_share_at_or_above'):>16}"
              f"{pair('false_alarm_rate_per_episode'):>16}"
              f"{pair('side_flips_mean_ball'):>14}"
              f"{pair('command_sum_mean'):>14}")
    print("\n대리(클립 묶음) → 폐루프, 같은 정책:")
    print(f"{'입력':14}{'경보율':>18}{'선행중앙':>16}{'선행≥0.43':>18}"
          f"{'방향 정답':>18}{'헛경보 (정지창→ep)':>22}")
    for signal, got in out["per_input"].items():
        clip, policy = got.get("surrogate_clip") or {}, got.get("policy") or {}
        def across(clip_key, policy_key):
            return f"{clip.get(clip_key)}→{policy.get(policy_key)}"
        still = ((clip.get("false_alarm_share_by_movement") or {})
                 .get("still") or {}).get("false_alarm_share_per_window")
        print(f"{got['label'][:12]:14}"
              f"{across('alarm_share', 'true_alarm_rate'):>18}"
              f"{across('lead_median_s', 'lead_median_s'):>16}"
              f"{across('lead_share_at_or_above', 'lead_share_at_or_above'):>18}"
              f"{across('direction_correct_share', 'direction_correct_share'):>18}"
              f"{still}→{policy.get('false_alarm_rate_per_episode')}".rjust(22))
    for signal, states in out["self_motion_false_alarms"].items():
        if states:
            print(f"  자기운동 헛경보 {LABELS.get(signal, signal)}: {states}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
