"""§4 비교표 (지시 8): 일곱 팔을 **같은 공**에서 네 축으로 맞댄 한 표.

왜 있는가 `[확실]`: 지시 8은 "원래 커넥톰 · 단순 좌우 기준선 · 입력량 보존 교차 ·
(맥락) 전역/가중치 보존/반구 보존 섞기 · ④ η 함수"를 **한 표**로, **같은 공**에서,
**네 축**(회피율 · 방향 정확도 · 경보 선행 · 헛경보)으로 보라고 했다. 팔마다
"무엇을 검증했고 무엇을 아직 검증하지 못했는가"도 한 줄로 적는다.

새 측정은 없다 `[확실]`. 두 결과 파일만 읽는다 (D397 "새 측정 없음" 아래):

- `reports/p0/new_arms_table.json` - 팔마다 짝지은 **같은 공**에서 센 네 축
- `reports/p0/family_stats.json`  - 계열의 **실현 단위** t 구간(자유도 4)과 다중 비교

규칙 `[확실]`:

1. 숫자는 손으로 적지 않는다 - 전부 위 두 파일에서 읽는다 (저장소 규칙 3).
2. 아직 돌지 않은 팔은 **PENDING**이고, 빈 자리를 0이나 공백으로 메우지 않는다
   (규칙 5). (g)는 실현 5개가 **다 끝난 뒤에만** 값이 생긴다 - 부분 결과를 팔의
   점추정으로 싣지 않는다. 몇 개가 끝났는지는 상태 칸에 적는다.
3. 팔마다 ⑥ 값을 **그 팔의 짝 묶음에서 다시 센다**. ④는 다른 실행(D378)의 짝이라
   ⑥ 값이 다르다 - 같은 줄 안에서만 맞대야 한다.
4. 해석(검증/미검증 한 줄)은 `CLAIMS`에 있고 **숫자를 담지 않는다**. (g)의 해석은
   결과를 보기 전에 적지 않는다.

    env -u PYTHONPATH .venv/bin/python scripts/p0_comparison_table.py           # 미리 보기
    env -u PYTHONPATH .venv/bin/python scripts/p0_comparison_table.py --apply   # 부록 §4에 끼워 넣는다
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.p0_family_stats import N_WIRING_PAIRS, T975  # noqa: E402

ARMS_JSON = PROJECT_ROOT / "reports" / "p0" / "new_arms_table.json"
FAMILY_JSON = PROJECT_ROOT / "reports" / "p0" / "family_stats.json"
OUT_JSON = PROJECT_ROOT / "reports" / "p0" / "comparison_table.json"
OUT_MD = PROJECT_ROOT / "reports" / "p0" / "comparison_table.md"
ADDENDUM = PROJECT_ROOT / "revision" / "experiment_results_addendum.md"
BEGIN = "<!-- GENERATED:comparison_table -->"
END = "<!-- /GENERATED:comparison_table -->"

GFIO_SEEDS = tuple(f"circuit_gfio_gf_s{s}" for s in (1, 2, 3, 4, 5))

#: 표의 줄 순서 (지시 8의 나열 순서). (키, 이름, 계열 키 또는 None)
ROWS: tuple[tuple[str, str, str | None], ...] = (
    ("reference", "⑥ 원래 커넥톰 (기준)", None),
    ("camera_side", "⑧ 단순 좌우 기준선 (각크기 경보 + 덩어리 방위)", None),
    ("gfio", "(g) 입력량 보존 좌우 교차 섞기 (실현 5개)", "gfio"),
    ("circuit_shuffled_gf_s3", "전역 섞기 (맥락, 표의 수는 s3 = 최대 차)", "global"),
    ("circuit_keepw_gf_s2", "가중치 보존 전역 섞기 (맥락, s2 = 최대 차)", "keepw"),
    ("circuit_hemi_gf_s4", "반구 보존 섞기 (맥락, s4)", "hemi"),
    ("engineered", "④ η 함수 감지기 (커넥톰 없음, D378 짝)", None),
)

#: 팔마다 한 줄 - **숫자를 담지 않는다** `[확실]`. 숫자는 표에만 있다.
CLAIMS: dict[str, tuple[str, str]] = {
    "reference": (
        "기준 자체다 - 다른 줄은 모두 이 줄과 **같은 공**에서 맞댄 차다 `[확실]`",
        "이 표는 ⑥의 이득이 **어디서** 오는지 가르지 않는다 - 줄 사이의 차만 보여준다 "
        "`[확실]`"),
    "camera_side": (
        "⑥의 이득은 **좌우 정보 하나로 설명되지 않는다** `[확실: 실측]` - ⑧은 좌우를 "
        "⑥보다 더 정확히 알고 헛경보도 더 적은데 회피는 훨씬 낮다",
        "**시점이 원인인지**는 아직 아니다 `[확실]` - ⑧은 경보 **규칙 자체**가 달라 "
        "시점만 바꾼 비교가 아니다. 시점 × 방향 2 × 2 교차 통제(P0-5)가 필요하다"),
    "gfio": (
        "**PENDING** - 결과를 보기 전에 해석을 적지 않는다. 등록된 갈래는 §3에 있다",
        "**PENDING**"),
    "circuit_shuffled_gf_s3": (
        "배선을 전역으로 섞으면 회피가 떨어진다 `[확실: 실측]` - 실현 5개 전부 "
        "실현 단위·공 단위·본페로니에서 0을 제외한다",
        "**무엇이** 떨어뜨렸는지는 아니다 `[확실]` - 좌우 분리와 가중치 분포가 함께 "
        "바뀐다. 아래 두 줄이 그 몫을 가르려는 통제다"),
    "circuit_keepw_gf_s2": (
        "**좌우 분리만** 깨도 손실이 생긴다 `[확실: 실측]` - 가중치 다중집합을 "
        "지킨 채 섞어도 회피가 떨어지고, 실현 5개가 본페로니에서도 0을 제외한다",
        "**입력 총량**은 보존되지 않는다 `[확실: 실측, 결함 A1 정정값]` - GF 입력합이 "
        "⑥보다 커진다. 그래서 (g)가 입력합을 정확히 보존한 채 좌우만 교차한다"),
    "circuit_hemi_gf_s4": (
        "좌우 분리를 **지키면** 회피가 ⑥보다 낮아지지 않는다 `[확실: 실측]` - 부호가 "
        "뒤집히고, 손실이 섞기 자체가 아니라 좌우 분리에 달렸다는 쪽을 받친다",
        "이 줄은 다중 비교에서 **유지되지 않는다** `[확실: 실측]` - 실현 단위 구간은 "
        "0을 제외하지만 배선 쌍 전체 보정에서는 제외하지 못한다. 방향만 읽고 크기는 "
        "주장하지 않는다"),
    "engineered": (
        "커넥톰 없이 만든 감지기가 ⑥보다 **더** 피한다 `[확실: 실측]` - 이 과제에서 "
        "\"커넥톰이어야 한다\"는 주장은 이 자료로 지지되지 않는다",
        "⑥ 값이 **다른 실행(D378)의 짝 묶음**에서 왔다 `[확실]` - 같은 줄 안에서만 "
        "맞댈 수 있고 다른 줄의 ⑥ 값과 비교하면 안 된다"),
}

MISSING = "-"


def fmt(value, digits: int = 4) -> str:
    """값이 없으면 `-`. **0으로 메우지 않는다** (규칙 5)."""
    if value is None:
        return MISSING
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def signed(value) -> str:
    return MISSING if value is None else f"{value:+.4f}"


def ci_text(ci) -> str:
    if not ci or ci[0] is None or ci[1] is None:
        return MISSING
    return f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"


def mean_of(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def t_interval(values: list[float]) -> tuple[float, float] | None:
    """실현을 표본으로 본 95 % t 구간 (`p0_family_stats`와 같은 표를 쓴다)."""
    n = len(values)
    if n < 2 or (n - 1) not in T975:
        return None
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    se = (var / n) ** 0.5
    t = T975[n - 1]
    return (round(mean - t * se, 4), round(mean + t * se, 4))


def gfio_row(arms: dict) -> dict:
    """(g) 한 줄. 실현 5개가 **다 끝난 뒤에만** 값이 생긴다."""
    done = [k for k in GFIO_SEEDS if arms.get(k, {}).get("status") == "완료"]
    row = {"key": "gfio", "n_realisations_done": len(done),
           "n_realisations_planned": len(GFIO_SEEDS),
           "seeds": {k: arms.get(k, {}).get("status", "없음") for k in GFIO_SEEDS}}
    if len(done) < len(GFIO_SEEDS):
        row.update(status="PENDING",
                   status_text=f"**PENDING** (완료 {len(done)}/{len(GFIO_SEEDS)})",
                   note="[확실] 실현이 다 끝나기 전에는 점추정을 싣지 않는다 (규칙 5)")
        return row
    diffs = [arms[k]["paired_cell_mean"] for k in done]
    refs = [arms[k]["pooled_reference"] for k in done]
    pools = [arms[k]["pooled_arm"] for k in done]
    pick = lambda rows, field: mean_of([r[field] for r in rows            # noqa: E731
                                        if r.get(field) is not None])
    row.update(
        status="완료", status_text=f"완료 {len(done)}/{len(GFIO_SEEDS)}",
        realisation_values=diffs, realisation_mean=mean_of(diffs),
        realisation_t_ci95=t_interval(diffs),
        n_paired_balls_mean=pick(refs, "n_ball"),
        reference={f: pick(refs, f) for f in AXES}, arm={f: pick(pools, f) for f in AXES},
        per_seed={k: {"paired_cell_mean": arms[k]["paired_cell_mean"],
                      "paired_ci95": arms[k]["paired_ci95"],
                      "dodge": arms[k]["pooled_arm"]["dodge"],
                      "direction_accuracy": arms[k]["pooled_arm"]["direction_accuracy"],
                      "lead_median_s": arms[k]["pooled_arm"]["lead_median_s"],
                      "false_alarm_rate": arms[k]["pooled_arm"]["false_alarm_rate"]}
                  for k in done},
        note="[확실] 네 축은 실현 5개의 **평균**이고 짝 차는 실현을 표본으로 본 "
             "t 구간(자유도 4)이다 - 공 단위 구간보다 넓다")
    return row


AXES = ("dodge", "direction_accuracy", "lead_median_s", "false_alarm_rate")


def build(arms: dict, families: dict) -> dict:
    out = {"stage": "p0_comparison_table", "source": "지시 8 (2026-11-17)",
           "registered": "D395 (P0-2) · D396 (P0-4) · D397 (재분석, 새 측정 없음)",
           "inputs": {"arms": str(ARMS_JSON.relative_to(PROJECT_ROOT)),
                      "families": str(FAMILY_JSON.relative_to(PROJECT_ROOT))},
           "n_wiring_pairs_for_multiplicity": N_WIRING_PAIRS, "rows": []}
    #: ⑥ 줄은 **어느 짝 묶음의 ⑥인지** 밝혀야 한다 - 팔마다 묶음이 조금 다르다.
    ref_arm = next((k for k, _l, _f in ROWS[1:] if arms.get(k, {}).get("status")
                    == "완료"), None)
    for key, label, family in ROWS:
        rec: dict = {"key": key, "label": label, "family": family,
                     "claim_verified": CLAIMS[key][0], "claim_open": CLAIMS[key][1]}
        if key == "reference":
            base = arms.get(ref_arm or "", {})
            if base.get("status") == "완료":
                rec.update(status="완료", status_text="완료",
                           n_paired_balls=base["pooled_reference"]["n_ball"],
                           arm={f: base["pooled_reference"][f] for f in AXES},
                           pool_note=f"[확실] {base['label']}과 짝지은 묶음의 ⑥이다")
            else:
                rec.update(status="PENDING", status_text="**PENDING**")
        elif key == "gfio":
            rec.update(gfio_row(arms))
            rec["label"], rec["family"] = label, family
            rec["claim_verified"], rec["claim_open"] = CLAIMS[key]
        else:
            arm = arms.get(key, {})
            if arm.get("status") == "완료":
                rec.update(status="완료", status_text="완료",
                           n_paired_balls=arm["pooled_reference"]["n_ball"],
                           reference={f: arm["pooled_reference"][f] for f in AXES},
                           arm={f: arm["pooled_arm"][f] for f in AXES},
                           paired_cell_mean=arm["paired_cell_mean"],
                           paired_ci95=arm["paired_ci95"],
                           plan_mismatch=arm["plan_mismatch"],
                           n_cells=arm["n_cells"])
            else:
                rec.update(status="PENDING", status_text="**PENDING**")
        fam = families.get(family or "", {})
        if fam and key != "gfio":
            rec["family_realisation_mean"] = fam.get("mean")
            rec["family_t_ci95"] = fam.get("t_ci95_over_realisations")
            rec["family_excludes_zero_bonferroni"] = fam.get(
                "excludes_zero_bonferroni_mcnemar")
        out["rows"].append(rec)
    return out


def md_table(out: dict) -> list[str]:
    lines = [
        "### 4.1 일곱 팔 × 네 축 — 같은 공에서", "",
        "부호 `[확실]`: **짝 차**는 ⑥ − 팔이므로 **양수 = ⑥이 더 많이 피한다**. "
        "판정 7칸의 칸 평균이다(바닥 칸 제외, D311 가중).",
        "분모 `[확실]`: 방향 정확도·경보 선행은 **경보가 켜진 공**만, 헛경보는 "
        "**공 없는 에피소드**가 분모다. 선행은 중앙값(초).",
        "⑥ 열 `[확실]`: 줄마다 **그 팔과 짝지은 묶음에서 다시 센 ⑥**이다 — 줄 사이의 "
        "⑥ 값을 서로 비교하면 안 된다 (④는 다른 실행 D378의 짝이다).",
        "실현 열 `[확실]`: 계열이 실현 5개인 줄만 **실현 단위** t 구간(자유도 4)을 "
        f"싣는다. 본페로니는 배선 쌍 {out['n_wiring_pairs_for_multiplicity']}개 기준.",
        "",
        "| 팔 | 상태 | 짝 공 | 회피 ⑥ | 회피 팔 | 짝 차 (칸 평균) | 95 % (공) | "
        "실현 5개 평균 [t 95 %] | 본페로니 | 방향 ⑥ | 방향 팔 | 선행 ⑥ | 선행 팔 | "
        "헛경보 ⑥ | 헛경보 팔 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in out["rows"]:
        ref, arm = r.get("reference", {}), r.get("arm", {})
        if r["key"] == "reference":
            diff, ci, fam_text, bonf = "— (기준)", "— (기준)", MISSING, MISSING
            #: ⑥ 줄에서는 "⑥ 열"을 비운다 - 이 줄 자체가 ⑥이다 `[확실]`
            ref = {}
        elif r["key"] == "gfio":
            diff = signed(r.get("realisation_mean"))
            ci = "— (실현 단위만)" if r["status"] == "완료" else MISSING
            fam_text = (f"{signed(r.get('realisation_mean'))} "
                        f"{ci_text(r.get('realisation_t_ci95'))}"
                        if r["status"] == "완료" else MISSING)
            bonf = MISSING
        else:
            diff, ci = signed(r.get("paired_cell_mean")), ci_text(r.get("paired_ci95"))
            fam_mean, fam_ci = r.get("family_realisation_mean"), r.get("family_t_ci95")
            fam_text = (f"{signed(fam_mean)} {ci_text(fam_ci)}" if fam_mean is not None
                        else "— (실현 1개)")
            flag = r.get("family_excludes_zero_bonferroni")
            bonf = MISSING if flag is None else ("0 제외" if flag else "**유지 안 됨**")
        n_balls = r.get("n_paired_balls", r.get("n_paired_balls_mean"))
        lines.append(
            f"| {r['label']} | {r['status_text']} | {fmt(n_balls, 0)} | "
            f"{fmt(ref.get('dodge'))} | {fmt(arm.get('dodge'))} | {diff} | {ci} | "
            f"{fam_text} | {bonf} | {fmt(ref.get('direction_accuracy'))} | "
            f"{fmt(arm.get('direction_accuracy'))} | {fmt(ref.get('lead_median_s'), 2)} | "
            f"{fmt(arm.get('lead_median_s'), 2)} | {fmt(ref.get('false_alarm_rate'))} | "
            f"{fmt(arm.get('false_alarm_rate'))} |")
    return lines


def md_seeds(out: dict) -> list[str]:
    row = next(r for r in out["rows"] if r["key"] == "gfio")
    lines = ["", "### 4.2 (g) 실현별 — 평균 뒤에 가려지는 흩어짐", "",
             "왜 따로 싣는가 `[확실]`: 실현 5개의 평균만 싣으면 **실현 사이 분산**이 "
             "보이지 않는다. 다섯을 그대로 적는다.", "",
             "| 실현 | 상태 | 짝 차 (칸 평균) | 95 % (공) | 회피 | 방향 | 선행 | 헛경보 |",
             "|---|---|---|---|---|---|---|---|"]
    per_seed = row.get("per_seed", {})
    for seed in GFIO_SEEDS:
        label = f"시드 {seed[-1]}"
        s = per_seed.get(seed)
        if not s:
            lines.append(f"| {label} | **PENDING** | {MISSING} | {MISSING} | "
                         f"{MISSING} | {MISSING} | {MISSING} | {MISSING} |")
            continue
        lines.append(
            f"| {label} | 완료 | {signed(s['paired_cell_mean'])} | "
            f"{ci_text(s['paired_ci95'])} | {fmt(s['dodge'])} | "
            f"{fmt(s['direction_accuracy'])} | {fmt(s['lead_median_s'], 2)} | "
            f"{fmt(s['false_alarm_rate'])} |")
    if row["status"] == "PENDING":
        lines += ["", f"**PENDING** — 폐루프 완료 {row['n_realisations_done']}/"
                      f"{row['n_realisations_planned']}. {row['note']}"]
    return lines


def md_claims(out: dict) -> list[str]:
    lines = ["", "### 4.3 팔마다 무엇을 검증했고 무엇을 아직 검증하지 못했는가", "",
             "규칙 `[확실]`: 이 두 열은 **숫자를 담지 않는다** — 숫자는 §4.1에만 "
             "있다. 아직 돌지 않은 팔의 해석은 **결과를 보기 전에 적지 않는다**.", "",
             "| 팔 | 검증한 것 | 아직 검증하지 못한 것 |", "|---|---|---|"]
    for r in out["rows"]:
        lines.append(f"| {r['label']} | {r['claim_verified']} | {r['claim_open']} |")
    return lines


def render(out: dict) -> str:
    head = ["<!-- 이 블록은 scripts/p0_comparison_table.py가 만든다. 손으로 고치지 "
            "말고 스크립트를 다시 돌린다 -->",
            f"생성: `scripts/p0_comparison_table.py` · 입력 "
            f"`{out['inputs']['arms']}` · `{out['inputs']['families']}` · 등록 "
            f"{out['registered']}", ""]
    return "\n".join(head + md_table(out) + md_seeds(out) + md_claims(out)) + "\n"


def apply_to_addendum(body: str) -> bool:
    text = ADDENDUM.read_text(encoding="utf-8")
    if BEGIN not in text or END not in text:
        print(f"끼워 넣지 못했다: {ADDENDUM.name}에 {BEGIN} / {END} 표시가 없다")
        return False
    before, rest = text.split(BEGIN, 1)
    _old, after = rest.split(END, 1)
    ADDENDUM.write_text(f"{before}{BEGIN}\n{body}{END}{after}", encoding="utf-8")
    print(f"→ {ADDENDUM.relative_to(PROJECT_ROOT)} §4 블록을 갈아 넣었다")
    return True


def main(argv: list[str]) -> int:
    for path in (ARMS_JSON, FAMILY_JSON):
        if not path.is_file():
            print(f"입력이 없다: {path.relative_to(PROJECT_ROOT)} — 먼저 그 표를 "
                  f"만드는 스크립트를 돌린다")
            return 1
    arms = json.loads(ARMS_JSON.read_text(encoding="utf-8"))["arms"]
    families = json.loads(FAMILY_JSON.read_text(encoding="utf-8"))["families"]
    out = build(arms, families)
    body = render(out)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    OUT_MD.write_text(body, encoding="utf-8")
    print(f"→ {OUT_MD.relative_to(PROJECT_ROOT)}")
    for r in out["rows"]:
        print(f"{r['key']:24} {r['status']}")
    if "--apply" in argv:
        return 0 if apply_to_addendum(body) else 1
    print("미리 보기만 했다. 부록에 끼워 넣으려면 --apply")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
