r"""R0·R1 차이의 원인 분리 (D418 §2·§4). **기존 기록만 읽는다 - 새 측정 없다.**

가장 먼저 고칠 것 `[확실]`: **D417의 구간 평가는 자르기를 켜지 않았다.**
`f4_stand_dodge_eval.py`에는 `cfg.clip` 지원이 아예 없었고(그 파일의 `clip`은
`clip_actions` 하나뿐이다), 그래서 R1의 손 토크가 평가에서 여전히 300 N·m에 닿는다.
한편 `f4_clip_audit.py`는 등록을 읽어 자르기를 **켰다**(`clip_applied=True`).

따라서 D417의 관문은 **한 조건에서 나온 값이 아니다**:

| 관문 | 어느 계기 | R1의 자르기 |
|---|---|---|
| G1 · G2 · G8c | 사슬 감사 | **켜짐** |
| G3 · G4 · G5a · G5b · G6a~c · G7a~c · G8a · G8b · G9 | 구간 평가 | **꺼짐** |

곧 D417이 보고한 정지·회피·복귀 비교는 **"R1의 가중치를 자르기 없이 돌린 것"**과
R0를 견준 것이고, **"R1을 배운 그대로 돌린 것"은 재지 않았다**. D417의 기록된
판정은 지시대로 **바꾸지 않는다** - 다만 그 판정이 무엇을 뜻하는지는 여기서 바로잡는다.

2×2로 가른다 `[확실]`:

| 셀 | 가중치 | 자르기 | 상태 |
|---|---|---|---|
| ① | R0 | 없음 | **있음** (D417 R0) |
| ② | **R0** | **있음** | **없음** → A효과(자르기 자체)를 재는 칸 |
| ③ | **R1** | **있음** | **없음** → R1을 배운 그대로 재는 칸 |
| ④ | R1 | 없음 | **있음** (D417 R1 - 뜻하지 않게 이 칸을 쟀다) |

- **A효과 (자르기 자체)** = ② − ①: 가중치가 **같고** 물리 경로만 다르다.
- **B효과 (재학습)** = ③ − ②: 자르기가 **같고** 가중치만 다르다.
- ④ − ③: R1의 가중치가 자르기 없이도 버티는지.
- ① − ④: 자르기 없는 조건에서 가중치만의 차이 - **D417이 실제로 본 것**이다.

기존 기록으로 가릴 수 있는 것과 없는 것 `[확실]`:

- **가린다**: 탐색 폭(σ)이 변했는가 · 정책 평균이 어느 관절에서 얼마나 옮겼는가 ·
  발 이동 증가가 꼬리인가 몸통인가 · 동시 공중이 따로 생긴 현상인가.
- **못 가린다**: 손 링크의 물리적 결합이 정지에 주는 몫. 지금 자르기가 켜진
  측정은 모두 **재학습된 가중치**와 함께 오기 때문이다 → 셀 ②가 그것만 떼어낸다.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f4_runaway_audit as ra              # noqa: E402

REPORTS = PROJECT_ROOT / "reports"
OUT = REPORTS / "f4" / "f4_pilot3_cause.json"
SEED = 20261119
#: `[확실]` 정지 창의 물리 걸음 수와 환경 수 - 동시 공중 수의 **분모**다.
STAND_PHYSICS_STEPS = 24000
#: `[확실]` 손 링크 질량 (g1.usd에서 읽었다) 과 로봇 전체 질량.
HAND_LINK_MASS_KG = 0.476
ROBOT_MASS_KG = 32.239
#: `[확실]` 손 관절의 armature (`unitree.py` arms 묶음) - 유효 관성의 지배항이다.
HAND_ARMATURE = 0.001


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def stand_rows(arm: str) -> dict:
    return load(REPORTS / f"f4_stand_dodge_{arm}_val{SEED}.json")


def clip_rows(arm: str) -> dict:
    return load(REPORTS / f"f4_clip_audit_{arm}_s{SEED}.json")


# --------------------------------------------------------------------------- #
# ㄱ. 어느 측정이 자르기를 켰는가
# --------------------------------------------------------------------------- #

def instrument_audit(arms: tuple[str, ...] = ("R0", "R1")) -> dict:
    out: dict[str, Any] = {"by_arm": {}}
    for arm in arms:
        ev = stand_rows(arm)["setup"]
        ca = clip_rows(arm)["setup"]
        # `hand_clip` 칸은 D418에서 보탰다. D417의 파일에는 **없다** - 없으면
        # 자르기를 켤 길이 아예 없었다는 뜻이므로 False다.
        applied = str(ev.get("hand_clip", "off")) == "on"
        out["by_arm"][arm] = {
            "segment_eval_has_clip_field": "hand_clip" in ev,
            "segment_eval_clip_applied": applied,
            "segment_eval_hand_torque_max_nm":
                stand_rows(arm)["metrics"]["안전"]["torque_abs_max_nm"]["max"],
            "chain_audit_clip_applied": bool(ca["clip_applied"]),
            "chain_audit_clip_joints": int(ca["clip_joints"]),
        }
    out["finding"] = (
        "[확실] `f4_stand_dodge_eval.py`에 `cfg.clip` 지원이 없었다. 그래서 D417의 "
        "구간 평가는 **두 조건 모두 자르기 없이** 쟀고, R1의 손 토크가 여전히 "
        "300 N·m에 닿는다. 사슬 감사만 자르기를 켰다")
    out["consequence"] = (
        "D417이 보고한 정지·회피·복귀 비교는 **R1 가중치 + 자르기 없음**(셀 ④)과 "
        "R0를 견준 것이다. 'R1을 배운 그대로'(셀 ③)는 재지 않았다. "
        "G1·G2·G8c만 자르기가 켜진 측정에서 나왔다")
    out["d417_verdict_untouched"] = (
        "[확실] D417의 기록된 판정은 바꾸지 않는다 (지시서 §1). 뜻만 바로잡는다")
    out["gates_from_segment_eval"] = ["G3", "G4", "G5a", "G5b", "G6a", "G6b",
                                      "G6c", "G7a", "G7b", "G8a", "G8b", "G9"]
    out["gates_from_chain_audit"] = ["G1", "G2", "G8c"]
    return out


# --------------------------------------------------------------------------- #
# ㄴ. 탐색 폭은 변했는가 (체크포인트 모수)
# --------------------------------------------------------------------------- #

def exploration(arms: tuple[str, ...] = ("R0", "R1"),
                reference: tuple[str, ...] = ("v5", "P0", "P1")) -> dict:
    std = load(REPORTS / "f4" / "f4_policy_std.json")
    rows = {}
    for label in (*arms, *reference):
        block = std["policies"].get(label)
        if block is None:
            continue
        rows[label] = {"std_sq_sum": block["std_sq_sum"],
                       **block["std_mean_by_group"]}
    changed = None
    if all(a in rows for a in arms):
        a, b = arms
        changed = {k: round(rows[b][k] - rows[a][k], 5)
                   for k in rows[a] if k != "std_sq_sum"}
    return {
        "by_policy": rows,
        "change": changed,
        "finding": (
            "[확실] D는 탐색 폭을 **바꾸지 않는다**. R0와 R1의 σ가 묶음마다 거의 "
            "같고(Σσ² 47.90 대 48.19) 둘 다 v5·P0 자리에 있다. A1(−0.5)이 손 σ를 "
            "1.567 → 1.07, 발목 σ를 0.700 → 0.397~0.492로 줄였던 것과 **다르다**. "
            "따라서 R1의 변화는 분산이 아니라 **평균**의 이동이다"),
    }


# --------------------------------------------------------------------------- #
# ㄷ. 정책 평균은 어느 관절에서 옮겼는가
# --------------------------------------------------------------------------- #

def policy_mean_shift(arms: tuple[str, str] = ("R0", "R1"),
                      mode: str = "det") -> dict:
    a, b = arms
    pa = {r["name"]: r for r in clip_rows(a)["modes"][mode]["per_joint"]}
    pb = {r["name"]: r for r in clip_rows(b)["modes"][mode]["per_joint"]}
    rows = []
    for name, ra_ in pa.items():
        rb = pb[name]
        rows.append({
            "name": name, "group": ra_["group"],
            "raw_mean": [ra_["raw_action_mean"], rb["raw_action_mean"]],
            "raw_mean_shift": round(rb["raw_action_mean"]
                                    - ra_["raw_action_mean"], 5),
            "raw_std": [ra_["raw_action_std"], rb["raw_action_std"]],
            "torque_mean_nm": [ra_["torque_abs_mean_nm"],
                               rb["torque_abs_mean_nm"]],
            "torque_mean_shift_nm": round(rb["torque_abs_mean_nm"]
                                          - ra_["torque_abs_mean_nm"], 4),
            "actual_dev_mean_rad": [ra_["actual_abs_deviation_mean_rad"],
                                    rb["actual_abs_deviation_mean_rad"]],
        })
    by_group: dict[str, dict] = {}
    for group in sorted({r["group"] for r in rows}):
        sub = [r for r in rows if r["group"] == group]
        by_group[group] = {
            "n_joints": len(sub),
            "abs_mean_shift_sum": round(
                sum(abs(r["raw_mean_shift"]) for r in sub), 4),
            "torque_mean_shift_sum_nm": round(
                sum(r["torque_mean_shift_nm"] for r in sub), 3),
            "largest": max(sub, key=lambda r: abs(r["raw_mean_shift"]))["name"],
        }
    hand_torque = {
        a: round(sum(r["torque_mean_nm"][0] for r in rows
                     if r["group"] == "hand"), 2),
        b: round(sum(r["torque_mean_nm"][1] for r in rows
                     if r["group"] == "hand"), 2),
    }
    return {
        "mode": mode, "per_joint": rows, "by_group": by_group,
        "hand_sustained_torque_sum_nm": hand_torque,
        "finding": (
            "[확실] 발목·엉덩이의 **평균 행동이 뚜렷이 옮겼다** - 발목 피치 "
            "0.151 → 0.481 · 0.402 → 0.642이고 그 토크가 2.01 → 5.03 · "
            "3.67 → 6.77 N·m로 두 배가 됐다. 엉덩이 롤도 0.255 → 0.406이다. "
            "σ는 그대로이므로 이것은 **재학습이 만든 평균 이동**이다"),
        "hand_finding": (
            "[확실] 손의 **지속 토크 합이 815.4 → 0.11 N·m**로 사라졌다 - "
            "네 결함 관절이 129~275 N·m를 계속 쓰고 있었다. 대신 날 행동 평균은 "
            "오히려 더 멀리 나갔다(예: left_four 6.48 → 13.34) - 자르기가 막아 "
            "주므로 밖으로 밀 값이 없기 때문이다"),
    }


# --------------------------------------------------------------------------- #
# ㄹ. 정지 악화가 꼬리인가 몸통인가
# --------------------------------------------------------------------------- #

def standing_breakdown(arms: tuple[str, ...] = ("R0", "R1"),
                       threshold: float = ra.RUNAWAY_FOOT_TRAVEL_M) -> dict:
    rows = {}
    for arm in arms:
        stand = stand_rows(arm)["rows"]["stand30"]
        travel = stand["foot_travel_m"]
        idx = ra.runaway_indices(travel, threshold)
        body = sorted(v for i, v in enumerate(travel) if i not in set(idx))
        share = stand["both_contact_share"]
        low = [i for i, v in enumerate(share) if v < 0.99]
        rows[arm] = {
            "n_envs": len(travel),
            **ra.mean_decomposition(travel, idx),
            "body_median_m": round(st.median(body), 6),
            "body_p95_m": round(body[int(0.95 * len(body))], 6),
            "body_max_m": round(max(body), 6),
            "runaway_envs": idx,
            "airborne_both_count": stand["airborne_both_count"],
            "airborne_share_of_samples": round(
                stand["airborne_both_count"]
                / (len(travel) * STAND_PHYSICS_STEPS), 9),
            "both_contact_below_0p99_envs": low,
            "airborne_confined_to_runaway": sorted(low) == sorted(idx),
            "envs_above_0p05_m": [i for i, v in enumerate(travel) if v > 0.05],
        }
    return {
        "by_arm": rows,
        "finding": (
            "[확실] 악화의 **81 %가 몸통**이다 - R1의 평균 0.03770 = 꼬리 0.00718 + "
            "몸통 0.03052이고, 폭주 다섯을 빼도 몸통 중앙값이 0.01932 → 0.02953로 "
            "오른다. 곧 '환경 몇 개가 망가진 것'이 아니라 **모든 환경에서 발이 더 "
            "움직인다**"),
        "airborne_finding": (
            "[확실] 동시 공중 27 → 1,246회는 **따로 생긴 현상이 아니다**. 양발 접촉 "
            "비율이 0.99 아래인 환경이 폭주 환경 다섯과 **정확히 같고**, 그 다섯이 "
            "'양발 접촉 아님' 표본 5,102개를 거의 다 차지한다. 분모를 적으면 "
            "1,246 / 12,288,000 = **1.0×10⁻⁴**(정지 시간의 0.01 %)이고 R0는 "
            "2.2×10⁻⁶다 - D417 표에 분모를 적지 않아 46배가 커 보였다"),
        "level_finding": (
            "[확실] R1의 몸통 중앙값 0.02953은 **P0의 0.03029와 같은 자리**다. "
            "R0의 0.01932가 둘보다 36 % 좋다 - 상대 관문이 빡빡해진 까닭이고, "
            "'R1 퇴화'와 'R0 행운'을 1시드로 가를 수 없는 까닭이다"),
    }


# --------------------------------------------------------------------------- #
# ㅁ. 손 링크의 물리적 결합 - 셈으로 바운드만 잡는다
# --------------------------------------------------------------------------- #

def hand_coupling(arms: tuple[str, str] = ("R0", "R1")) -> dict:
    shift = policy_mean_shift(arms)
    torque = shift["hand_sustained_torque_sum_nm"]
    a, b = arms
    return {
        "hand_link_mass_kg": HAND_LINK_MASS_KG,
        "robot_mass_kg": ROBOT_MASS_KG,
        "hand_mass_share": round(HAND_LINK_MASS_KG / ROBOT_MASS_KG, 5),
        "hand_armature": HAND_ARMATURE,
        "sustained_hand_torque_sum_nm": torque,
        "sustained_hand_torque_drop_nm": round(torque[a] - torque[b], 2),
        "at_the_limit_argument": (
            "[추정] 한계에 눌린 관절에서는 자녀의 운동방정식이 I·α = τ_모터 − τ_한계이고 "
            "α ≈ 0이므로 τ_한계 = τ_모터다. 부모가 받는 알짜는 "
            "−τ_모터 + τ_한계 ≈ **0**이다. 곧 R0의 815 N·m은 같은 관절의 한계 "
            "구속력에 거의 다 상쇄된다"),
        "inside_the_range_argument": (
            "[추정] 자르기를 켜면 목표가 범위 안이므로 한계 구속력이 사라지고 "
            "모터 토크가 자녀의 유효 관성(armature 0.001 + 링크 약 1e-5)에 실린다. "
            "감쇠 10 · 강성 40이면 시간상수 0.25 s로 과감쇠 정착이므로 과도 구간에 "
            "부모로 가는 토크가 남는다. 크기를 기록으로는 셀 수 없다"),
        "sign_test": (
            "[확실] 측정된 방향이 결합 가설과 **어긋난다**: R1의 손 지속 토크가 "
            f"{torque[a]} → {torque[b]} N·m로 **줄었는데** 정지는 나빠졌다. "
            "손 토크가 정지를 흔드는 교란이었다면 R1이 더 안정해야 한다"),
        "cannot_separate": (
            "[확실] 그래도 **확정할 수 없다**. 자르기가 켜진 측정은 모두 "
            "**재학습된 가중치**와 함께 오기 때문이다. 셀 ②(R0 가중치 + 자르기)가 "
            "물리만 떼어내는 유일한 길이다"),
    }


# --------------------------------------------------------------------------- #
# ㅂ. 2×2 설계
# --------------------------------------------------------------------------- #

CELLS: tuple[dict[str, Any], ...] = (
    {"cell": "①", "label": "R0-noclip", "weights": "R0", "clip": False,
     "status": "있음", "source": "reports/f4_stand_dodge_R0_val20261119.json"},
    {"cell": "②", "label": "R0-clip", "weights": "R0", "clip": True,
     "status": "없음", "source": None,
     "asks": "**A효과** - 가중치를 고정하고 물리 경로만 바꾼 효과"},
    {"cell": "③", "label": "R1-clip", "weights": "R1", "clip": True,
     "status": "없음", "source": None,
     "asks": "R1을 **배운 그대로** 돌린 값. D417에 빠져 있다"},
    {"cell": "④", "label": "R1-noclip", "weights": "R1", "clip": False,
     "status": "있음", "source": "reports/f4_stand_dodge_R1_val20261119.json",
     "asks": "D417이 실제로 본 칸 - R1 가중치를 자르기 없이 돌린 값"},
)
CONTRASTS: tuple[dict[str, str], ...] = (
    {"contrast": "② − ①", "isolates": "**A: 자르기 자체**(물리)",
     "holds_fixed": "가중치 (R0)"},
    {"contrast": "③ − ②", "isolates": "**B: 재학습**(정책)",
     "holds_fixed": "자르기 (켜짐)"},
    {"contrast": "④ − ③", "isolates": "R1 가중치가 자르기 없이도 버티는가",
     "holds_fixed": "가중치 (R1)"},
    {"contrast": "① − ④", "isolates": "자르기 없는 조건의 가중치 차 (D417이 본 것)",
     "holds_fixed": "자르기 (꺼짐)"},
)
#: `[확실]` 새로 필요한 측정과 실측 환산 비용. **학습은 없다.**
NEEDED_RUNS: tuple[dict[str, Any], ...] = (
    {"run": "셀 ② 구간 평가", "script": "scripts/f4_stand_dodge_eval.py",
     "args": "--hand_clip on · 512환경 · 검증 시드", "seconds": 120},
    {"run": "셀 ② 사슬 감사", "script": "scripts/f4_clip_audit.py",
     "args": "--hand_clip on · 128환경 · 두 동작점", "seconds": 62},
    {"run": "셀 ③ 구간 평가", "script": "scripts/f4_stand_dodge_eval.py",
     "args": "--hand_clip on · 512환경 · 검증 시드", "seconds": 120},
)


def cost() -> dict:
    total = sum(r["seconds"] for r in NEEDED_RUNS)
    return {
        "runs": [dict(r) for r in NEEDED_RUNS],
        "total_seconds": total,
        "total_gpu_hours": round(total / 3600.0, 4),
        "training_runs": 0,
        "note": ("[추정] D417의 실측에서 환산했다(구간 평가 512환경 119~120 s · "
                 "사슬 감사 128환경 61~62 s). **새 PPO 학습은 없다** - 기존 "
                 "체크포인트를 평가만 한다. 셀 ③의 사슬 감사는 이미 있다"),
        "approval": ("[확실] 지시서 §3대로 **범위와 비용만 보고하고 돌리지 않았다**. "
                     "승인을 받으면 돈다"),
    }


#: `[확실]` 다음 할 일의 순서 (지시서 §5). D417의 흠을 찾은 뒤 **바뀌었다**.
PRIORITY: tuple[dict[str, Any], ...] = (
    {"rank": 1, "what": "셀 ②·③ 측정 (자르기를 켠 구간 평가)",
     "gpu_hours": 0.0839, "training": False,
     "why": ("**이것 없이는 R1이 무엇을 하는지 모른다.** D417은 R1의 가중치를 "
             "자르기 **없이** 쟀으므로, 보고된 정지 퇴화가 '자르기를 켠 R1'의 "
             "성질인지 '자르기를 뺀 off-distribution 실행'의 성질인지 가려지지 "
             "않는다. 다른 모든 일이 이 답에 달려 있다"),
     "blocks": ["multi_seed", "stage2"]},
    {"rank": 2, "what": "시드를 늘린 R0·R1 재측정 (학습 포함)",
     "gpu_hours": 0.37, "training": True,
     "why": ("'R1 퇴화'와 'R0 행운'을 가른다. 다만 셀 ③이 R0 수준으로 나오면 "
             "이 물음의 **절반이 사라진다** - 그래서 1순위 뒤로 미룬다"),
     "blocks": []},
    {"rank": 3, "what": "R2~R5 (2단계)",
     "gpu_hours": 0.55, "training": True,
     "why": ("넷 다 D 위에 쌓는 조건이다. D의 참 효과를 모르는 채 돌리면 같은 "
             "혼동을 네 번 되풀이한다. 게다가 R2~R5의 등록 설계는 구간 평가가 "
             "자르기를 켠다고 **전제했는데** 그렇지 않았으므로, 계기를 고친 뒤에야 "
             "뜻이 생긴다"),
     "blocks": []},
    {"rank": 4, "what": "3시드 본학습",
     "gpu_hours": 3.67, "training": True,
     "why": "통과한 조건이 아직 없다. 1~3순위가 끝나야 후보가 생긴다",
     "blocks": []},
)


def priority_problems(rows=PRIORITY) -> list[str]:
    """순서표의 흠. 1순위는 **학습이 없어야** 하고 순위가 겹치면 안 된다."""
    problems: list[str] = []
    ranks = [r["rank"] for r in rows]
    if sorted(ranks) != list(range(1, len(rows) + 1)):
        problems.append(f"순위가 1..n이 아니다: {ranks}")
    first = next((r for r in rows if r["rank"] == 1), None)
    if first is None:
        problems.append("1순위가 없다")
    elif first["training"]:
        problems.append("1순위에 학습이 들어 있다 - 승인 범위를 넘는다")
    for row in rows:
        if not row.get("why"):
            problems.append(f"{row['rank']}순위: 까닭을 적지 않았다")
        if row["gpu_hours"] <= 0:
            problems.append(f"{row['rank']}순위: 비용을 적지 않았다")
    return problems


def design_problems(cells=CELLS, contrasts=CONTRASTS) -> list[str]:
    """설계의 흠. 대조마다 **한 요인만** 달라야 한다."""
    problems: list[str] = []
    by_cell = {c["cell"]: c for c in cells}
    if len(by_cell) != len(cells):
        problems.append("셀 이름이 겹친다")
    seen = {(c["weights"], c["clip"]) for c in cells}
    if len(seen) != 4:
        problems.append(f"2×2가 채워지지 않았다: {sorted(seen)}")
    for row in contrasts:
        left, right = (s.strip() for s in row["contrast"].split("−"))
        if left not in by_cell or right not in by_cell:
            problems.append(f"{row['contrast']}: 없는 셀을 가리킨다")
            continue
        a, b = by_cell[left], by_cell[right]
        differs = [k for k in ("weights", "clip") if a[k] != b[k]]
        if len(differs) != 1:
            problems.append(
                f"{row['contrast']}: 달라야 하는 요인이 하나인데 {differs}다")
        if not row.get("holds_fixed"):
            problems.append(f"{row['contrast']}: 무엇을 고정하는지 적지 않았다")
    return problems


# --------------------------------------------------------------------------- #

def build() -> dict:
    return {
        "stage": "f4_pilot3_cause",
        "registered": "D418 (원인 분리 - 기존 기록만 읽었다)",
        "seed": SEED,
        "instrument_audit": instrument_audit(),
        "exploration": exploration(),
        "policy_mean_shift": policy_mean_shift(),
        "standing_breakdown": standing_breakdown(),
        "hand_coupling": hand_coupling(),
        "design": {
            "cells": [dict(c) for c in CELLS],
            "contrasts": [dict(c) for c in CONTRASTS],
            "problems": design_problems(),
        },
        "cost": cost(),
        "priority": [dict(r) for r in PRIORITY],
        "priority_problems": priority_problems(),
        "priority_note": (
            "[확실] D417의 흠(구간 평가에 자르기가 없었다)을 찾은 뒤 순서가 "
            "바뀌었다. 전에는 '시드 추가'와 'R2~R5'를 같은 자리에 두었는데, 지금은 "
            "**셀 ②·③을 재는 것이 먼저**다 - 0.084 GPU h이고 학습이 없다"),
        "answerable_now": [
            "탐색 폭(σ)은 변하지 않았다 - D는 A1과 달리 탐색을 억제하지 않는다",
            "정책 **평균**이 발목·엉덩이에서 옮겼고 그 토크가 두 배가 됐다",
            "정지 악화의 81 %는 몸통이고 꼬리는 19 %다",
            "동시 공중 1,246회는 폭주 환경 다섯에 **전부** 들어 있다",
            "손 지속 토크 합이 815.4 → 0.11 N·m로 사라졌다",
            "D417의 구간 평가는 자르기를 켜지 않았다 - 셀 ④를 쟀다",
        ],
        "not_answerable_now": [
            "손 링크의 물리적 결합이 정지에 주는 몫 - 셀 ②가 필요하다",
            "R1을 배운 그대로 돌리면 정지가 어떤지 - 셀 ③이 필요하다",
            "정지 퇴화가 R1의 것인지 R0의 행운인지 - 시드가 더 필요하다",
        ],
        "note": ("[확실] 새 시뮬레이션도 새 학습도 돌리지 않았다. D417의 기록된 "
                 "판정은 바꾸지 않았고, 그 판정이 무엇을 뜻하는지만 바로잡았다"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    payload = build()

    ia = payload["instrument_audit"]
    print("ㄱ. 어느 계기가 자르기를 켰는가")
    for arm, row in ia["by_arm"].items():
        print(f"   {arm}: 구간 평가 자르기 {row['segment_eval_clip_applied']} "
              f"(손 토크 최대 {row['segment_eval_hand_torque_max_nm']} N·m) · "
              f"사슬 감사 자르기 {row['chain_audit_clip_applied']} "
              f"({row['chain_audit_clip_joints']}관절)")
    print(f"   → {ia['consequence']}")

    ex = payload["exploration"]
    print("\nㄴ. 탐색 폭")
    print(f"   {'정책':>4} " + " ".join(f"{k:>9}" for k in
                                       ("std_sq_sum", "ankle", "hand")))
    for label, row in ex["by_policy"].items():
        print(f"   {label:>4} {row['std_sq_sum']:9.2f} {row['ankle']:9.4f} "
              f"{row['hand']:9.4f}")

    ms = payload["policy_mean_shift"]
    print("\nㄷ. 정책 평균 이동 (묶음별)")
    for group, row in ms["by_group"].items():
        print(f"   {group:6} |평균 이동| 합 {row['abs_mean_shift_sum']:8.3f} · "
              f"토크 평균 변화 합 {row['torque_mean_shift_sum_nm']:+9.2f} N·m · "
              f"가장 큰 관절 {row['largest']}")
    print(f"   손 지속 토크 합 {ms['hand_sustained_torque_sum_nm']}")

    sb = payload["standing_breakdown"]
    print("\nㄹ. 정지 악화의 꼬리와 몸통")
    for arm, row in sb["by_arm"].items():
        print(f"   {arm}: 평균 {row['mean']:.5f} = 꼬리 "
              f"{row['tail_contribution_to_mean']:.5f} + 몸통 "
              f"{row['body_contribution_to_mean']:.5f} · 몸통 중앙값 "
              f"{row['body_median_m']:.5f} · 폭주 {len(row['runaway_envs'])} · "
              f"동시 공중 {row['airborne_both_count']} "
              f"({row['airborne_share_of_samples']:.2e}) · 폭주에 갇혔는가 "
              f"{row['airborne_confined_to_runaway']}")

    hc = payload["hand_coupling"]
    print(f"\nㅁ. 손 링크 결합: 질량 {hc['hand_link_mass_kg']} kg "
          f"({hc['hand_mass_share']:.2%}) · 지속 토크 "
          f"{hc['sustained_hand_torque_sum_nm']} → 차 "
          f"{hc['sustained_hand_torque_drop_nm']} N·m")
    print(f"   {hc['sign_test']}")

    print("\nㅂ. 2×2 설계")
    for c in payload["design"]["cells"]:
        print(f"   {c['cell']} {c['label']:12} 가중치 {c['weights']:3} · "
              f"자르기 {str(c['clip']):5} · {c['status']}")
    for c in payload["design"]["contrasts"]:
        print(f"   {c['contrast']:8} {c['isolates']:34} (고정: {c['holds_fixed']})")
    cost_block = payload["cost"]
    print(f"\n새로 필요한 측정 {len(cost_block['runs'])}건 · 학습 "
          f"{cost_block['training_runs']}건 · 합 {cost_block['total_seconds']} s = "
          f"**{cost_block['total_gpu_hours']} GPU h** (돌리지 않았다)")
    print("\nㅅ. 다음 할 일의 순서")
    for row in payload["priority"]:
        mark = "학습 있음" if row["training"] else "**학습 없음**"
        print(f"   {row['rank']}순위 {row['what']:34} {row['gpu_hours']:6.4f} GPU h "
              f"· {mark}")
    if payload["design"]["problems"] or payload["priority_problems"]:
        print("표에 흠이 있다:", payload["design"]["problems"],
              payload["priority_problems"])
        return 1
    if args.write:
        OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        print(f"[f4] -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
