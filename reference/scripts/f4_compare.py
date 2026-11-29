"""f4 평가 보고 여러 개를 **한 표**로 접고 퇴화 항목을 적는다 (D405 ㄹ · D406).

숫자를 손으로 적지 않는다 - `reports/f4_stand_dodge_<label>.json`에서 읽는다. 결과는
`reports/f4/f4_comparison.json`과 `.md`이고, `--apply`를 주면 `docs/f4_stand_to_dodge.md`의
`<!-- GENERATED:f4-comparison -->` 블록을 갈아 끼운다.

    env -u PYTHONPATH .venv/bin/python scripts/f4_compare.py \
        --labels v1,v5 --baseline v5 --apply
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f4_logic as f4            # noqa: E402

OUT_DIR = PROJECT_ROOT / "reports" / "f4"
#: `[확실]` "뚜렷한 퇴화"로 가르는 **상대** 변화량. 가른 뒤에도 작은 쪽을 다 적는다 -
#: 문턱은 읽기 편의이고 **숨기는 장치가 아니다**.
NOTABLE_REL = 0.02
DOC = PROJECT_ROOT / "docs" / "f4_stand_to_dodge.md"
BEGIN = "<!-- GENERATED:f4-comparison -->"
END = "<!-- /GENERATED:f4-comparison -->"
SWITCH_BEGIN = "<!-- GENERATED:f4-switch -->"
SWITCH_END = "<!-- /GENERATED:f4-switch -->"

#: `[확실]` 표에 싣는 칸과 읽는 법. (묶음, 지표, 낮을수록 좋은가, 단위)
TABLE_ROWS: tuple[tuple[str, str, bool, str], ...] = (
    ("정지", "standstill_reached_s", True, "s"),
    ("정지", "foot_contact_keep_rate", False, "비율"),
    ("정지", "foot_travel_m", True, "m"),
    ("자세", "base_speed_m_s", True, "m/s"),
    ("자세", "head_rate_rms_rad_s", True, "rad/s"),
    ("초기 이동", "first_command_to_2cm_s", True, "s"),
    ("회피", "clear_0p22_s", True, "s"),
    ("회피", "clear_0p37_s", True, "s"),
    ("균형", "fall_rate", True, "비율"),
    ("균형", "reversal_fall_rate", True, "비율"),
    ("균형", "reversal_clear_0p22_s", True, "s"),
    ("균형", "airborne_longest_ms", True, "ms"),
    ("복귀", "recovery_to_standstill_s", True, "s"),
    ("종합", "false_alarm_travel_m", True, "m"),
    ("종합", "coast_after_release_m", True, "m"),
    ("안전", "command_step_gap_legs_rad", True, "rad"),
    ("안전", "torque_abs_max_nm", True, "N·m"),
    ("안전", "knee_abs_max_rad", True, "rad"),
    ("안전", "ankle_abs_max_rad", True, "rad"),
    ("안전", "root_z_min_m", False, "m"),
    ("안전", "tilt_max_deg", True, "°"),
    ("안전", "soft_limit_violation_share", True, "비율"),
)


def load(label: str) -> dict:
    path = PROJECT_ROOT / "reports" / f"f4_stand_dodge_{label}.json"
    if not path.is_file():
        raise SystemExit(f"보고가 없다: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def cell(report: dict, group: str, name: str) -> dict | None:
    block = (report.get("metrics") or {}).get(group) or {}
    found = block.get(name)
    return found if isinstance(found, dict) else None


def fmt(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    return f"{round(float(value), digits):g}"


def build(labels: list[str], baseline: str) -> dict:
    reports = {label: load(label) for label in labels}
    table = []
    for group, name, lower_better, unit in TABLE_ROWS:
        row = {"group": group, "metric": name, "unit": unit,
               "lower_is_better": lower_better, "by_label": {}}
        for label in labels:
            found = cell(reports[label], group, name)
            row["by_label"][label] = (None if found is None else
                                      {k: found.get(k) for k in
                                       ("n", "n_fail", "fail_rate", "mean",
                                        "median", "p95", "max")})
        table.append(row)

    # 퇴화 목록: 중앙값으로 견준다 (평균은 꼬리에 끌린다)
    def medians(label):
        out = {}
        for group, name, _, _ in TABLE_ROWS:
            found = cell(reports[label], group, name)
            out[name] = None if found is None else found.get("median")
        return out

    base_medians = medians(baseline)
    lower = tuple(name for _, name, low, _ in TABLE_ROWS if low)
    higher = tuple(name for _, name, low, _ in TABLE_ROWS if not low)
    regressions = {label: f4.regression_problems(base_medians, medians(label),
                                                 lower_is_better=lower)
                   for label in labels if label != baseline}
    # 상대 변화량도 적는다 - **숨기지 않고** 큰 것과 사실상 같은 것을 갈라 읽기 위한 것이다
    sizes = {}
    for label in labels:
        if label == baseline:
            continue
        here = medians(label)
        sizes[label] = {}
        for name, before in base_medians.items():
            after = here.get(name)
            if before is None or after is None:
                sizes[label][name] = None
                continue
            scale = max(abs(float(before)), 1e-12)
            sizes[label][name] = abs(float(after) - float(before)) / scale
    return {
        "stage": "f4_comparison",
        "labels": labels,
        "baseline": baseline,
        "setup": {label: {k: reports[label]["setup"].get(k) for k in
                          ("checkpoint_sha256", "stand_checkpoint_sha256",
                           "architecture", "max_vy_m_s", "settle_s", "num_envs")}
                  for label in labels},
        "table": table,
        "metric_direction": {"lower_is_better": list(lower),
                             "higher_is_better": list(higher)},
        "regressions_vs_baseline": regressions,
        "relative_change_vs_baseline": sizes,
        "notable_threshold": NOTABLE_REL,
        "note": ("[확실] 퇴화는 **중앙값**으로 견준다 - 30 s 정지 창의 평균은 멀리 "
                 "걸어가 버린 환경 몇 개에 끌린다. 한쪽 값이 없으면 '견줄 수 없다'로 "
                 "적고 좋아진 것으로 세지 않는다 (규칙 5)"),
    }


def render(payload: dict) -> str:
    labels = payload["labels"]
    lines = [BEGIN, "", f"기준선: **{payload['baseline']}** · "
             f"생성: `scripts/f4_compare.py` (손으로 적은 숫자 없음)", ""]
    head = "| 묶음 | 지표 | 단위 | " + " | ".join(
        f"{label} 중앙값 (p95)" for label in labels) + " |"
    lines.append(head)
    lines.append("|---|---|---|" + "---|" * len(labels))
    for row in payload["table"]:
        cells = []
        for label in labels:
            got = row["by_label"].get(label)
            if not got or got.get("median") is None:
                failed = got and got.get("fail_rate") == 1.0
                cells.append("**전부 실패**" if failed else "—")
            else:
                cells.append(f"{fmt(got['median'])} ({fmt(got['p95'])})")
        arrow = "↓" if row["lower_is_better"] else "↑"
        lines.append(f"| {row['group']} | `{row['metric']}` {arrow} | {row['unit']} | "
                     + " | ".join(cells) + " |")
    lines.append("")
    lines.append("↓ = 낮을수록 좋다 · ↑ = 높을수록 좋다. "
                 "**전부 실패** = 그 지표에 도달한 환경이 하나도 없다 (0으로 메우지 않는다).")
    threshold = payload["notable_threshold"]
    for label, worse in payload["regressions_vs_baseline"].items():
        lines.append("")
        if not worse:
            lines.append(f"**{label} 대 {payload['baseline']}**: 중앙값이 나빠진 항목 없음.")
            continue
        sizes = (payload.get("relative_change_vs_baseline") or {}).get(label) or {}

        def _rel(line: str):
            name = line.split(":")[0]
            return sizes.get(name)

        big = [w for w in worse if (_rel(w) is None or _rel(w) >= threshold)]
        small = [w for w in worse if w not in big]
        lines.append(f"**{label} 대 {payload['baseline']} — 퇴화·견줄 수 없는 항목 "
                     f"{len(worse)}개** (중앙값 기준):")
        lines.append("")
        lines.append(f"뚜렷한 것 ({len(big)}개 · 상대 변화 {threshold:.0%} 이상이거나 "
                     "견줄 수 없음):")
        for line in big:
            lines.append(f"- {line}")
        lines.append("")
        lines.append(f"사실상 같은 것 ({len(small)}개 · 상대 변화 {threshold:.0%} 미만) "
                     "— **숨기지 않고 적는다**:")
        for line in small:
            lines.append(f"- {line}")
    lines += ["", END]
    return "\n".join(lines) + "\n"


def render_switch(labels: list[str]) -> str:
    """A안 전환 불연속을 **관절 단위로** 적는다. 어느 관절인지가 해석을 가른다."""
    lines = [SWITCH_BEGIN, ""]
    found = False
    for label in labels:
        report = load(label)
        switch = report.get("switch")
        if not switch:
            continue
        found = True
        setup = report["setup"]
        lines.append(f"### {label} — {setup.get('architecture')}")
        lines.append("")
        lines.append(f"정지 쪽 sha256 `{str(setup.get('stand_checkpoint_sha256'))[:8]}…` · "
                     f"회피 쪽 sha256 `{str(setup.get('checkpoint_sha256'))[:8]}…` · "
                     f"명령 상한 {fmt(setup.get('max_vy_m_s'))} m/s")
        lines.append("")
        lines.append("| 단계 | 전 관절 최대 | **다리·허리만 최대** | 관절 평균 | 환경 최악 | 읽기 |")
        lines.append("|---|---|---|---|---|---|")
        for stage, gap in (switch.get("per_stage") or {}).items():
            lines.append(
                f"| {stage} | {fmt(gap.get('l_inf_rad'))} | "
                f"**{fmt(gap.get('l_inf_rad_legs_only'))}** | "
                f"{fmt(gap.get('mean_abs_rad'))} | "
                f"{fmt(gap.get('l_inf_rad_worst_env'))} | "
                f"{f4.switch_reading(gap)} |")
        lines.append("")
        lines.append("단위는 **라디안**(관절 목표각 = 기본 자세 + 0.5 × 행동).")
        first = next(iter((switch.get("per_stage") or {}).values()), None)
        if first and first.get("top_joints_rad"):
            lines.append("")
            lines.append("가장 많이 튀는 관절 (첫 단계):")
            lines.append("")
            lines.append("| 관절 | 목표각 차 (rad) |")
            lines.append("|---|---|")
            for row in first["top_joints_rad"]:
                lines.append(f"| `{row['joint']}` | {fmt(row['gap_rad'])} |")
            lines.append("")
            lines.append("`*_zero/one/two/three/four/five/six_joint`은 **손 관절**이다 - "
                         "크게 튀어도 균형에 쓰이지 않는다. 균형을 지는 관절의 크기는 "
                         "위 표의 **다리·허리만 최대** 칸으로 읽는다.")
    if not found:
        lines.append("A안(두 정책) 보고가 없다 - `--stand_checkpoint`를 준 실행이 필요하다.")
    lines += ["", SWITCH_END]
    return "\n".join(lines) + "\n"


def apply_block(text: str, begin: str, end: str, body: str) -> tuple[str, bool]:
    if begin in text and end in text:
        return text.split(begin)[0] + body + text.split(end)[1], True
    if not text.endswith("\n"):
        text += "\n"
    return text + "\n" + body, False


def apply_to_doc(body: str, switch_body: str | None = None) -> bool:
    text = DOC.read_text(encoding="utf-8")
    if switch_body is not None:
        text, _ = apply_block(text, SWITCH_BEGIN, SWITCH_END, switch_body)
    if BEGIN in text and END in text:
        head = text.split(BEGIN)[0]
        tail = text.split(END)[1]
        DOC.write_text(head + body + tail, encoding="utf-8")
        return True
    if not text.endswith("\n"):
        text += "\n"
    DOC.write_text(text + "\n" + body, encoding="utf-8")
    return False


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="f4 평가 보고 비교표 (D405)")
    parser.add_argument("--labels", required=True, help="쉼표로 구분한 label 목록")
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--out-stem", default="f4_comparison",
                        help="reports/f4/<stem>.{json,md} 로 쓴다. 파일럿 비교표를 "
                             "덮지 않으려면 다른 이름을 준다 (D409)")
    parser.add_argument("--apply", action="store_true",
                        help="docs/f4_stand_to_dodge.md의 생성 블록을 갈아 끼운다")
    args = parser.parse_args(argv)

    labels = [s for s in args.labels.split(",") if s]
    if args.baseline not in labels:
        raise SystemExit(f"기준선 {args.baseline!r}이 label 목록에 없다")
    payload = build(labels, args.baseline)
    body = render(payload)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{args.out_stem}.json").write_text(
        json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT_DIR / f"{args.out_stem}.md").write_text(body, encoding="utf-8")
    print(body)
    switch_body = render_switch(labels)
    (OUT_DIR / "f4_switch.md").write_text(switch_body, encoding="utf-8")
    print(switch_body)
    if args.apply:
        replaced = apply_to_doc(body, switch_body)
        print(f"[f4] 문서 {'블록 교체' if replaced else '끝에 추가'}: {DOC}")
    print(f"[f4] -> {OUT_DIR / (args.out_stem + '.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
