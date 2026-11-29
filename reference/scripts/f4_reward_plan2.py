"""보상 개선안 **설계** (D410 §4·§5). 순수 규칙과 명세만 - 학습도 텐서도 없다.

왜 이 설계인가 — **측정으로 확인된 원인 셋** `[확실]`:

1. **손 관절의 토크 포화는 명령 과주행이다.** `right_six_joint`의 단단한 한계는
   [0.000, 1.840] rad인데 정책이 행동 −21.68을 내 목표 −10.84 rad(한계 아래로
   10.84 rad)을 쓴다. 실제 각은 −0.030 rad로 물리에서 잡히고, PD 오차 ~10.8 rad가
   토크를 상한 300 N·m에 붙인다. v5도 같은 일을 하지만(행동 −9.57 · 목표 −4.79 ·
   토크 −190.66) 덜 멀리 간다. 즉 새 정책의 '토크 +26.6 %'는 **같은 손 관절**이
   포화까지 간 것이고 균형과 무관하다 (D410 측정).
2. **지금의 벌점은 그것을 볼 수 없다.** 재고 `dof_pos_limits`는
   `asset.data.joint_pos`, 곧 **물리에서 잡힌 실제 각**을 쓴다
   (`isaaclab/envs/mdp/rewards.py:227`). 목표가 −10 rad든 −1000 rad든 실제 각은
   한계 안이므로 벌점이 **자라지 않는다**(실측 `dof_pos_limits` −0.0024).
   그래서 과주행에 사실상 값이 없고, 반복이 늘면 더 멀리 간다.
3. **균형의 병목은 발목이다.** 발목(상한 **20** N·m, 다른 33개는 300)은 회피 중
   스텝의 7~16 %, 반전 중 24~26 %에서 토크 포화 또는 연한 위치 한계 밖이다 -
   v5도 새 정책도 똑같다. 엉덩·무릎·허리·팔의 포화는 **0건**이다.

설계 규칙 `[확실]`:

- **정지 벌점만 키우지 않는다** - phase 1 단독 학습에서 회피가 악화됐다(D407).
  `plan_problems`가 정지 항만 더하는 안을 막는다.
- 모든 저울은 `[추정]`이고 근거를 `why`에 적는다. 사전등록 대상이다.
- 새 항은 **목표각**이나 **상한 대비 비율**을 본다 - 실제 각만 보는 항은 과주행을
  볼 수 없다는 것이 2번이다.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f4_logic as _f4   # noqa: E402

#: `[확실]` 동작 상태 게이트. `recover`가 새로 생긴다 - 지금은 정지와 회피 둘뿐이고,
#: 복귀가 1.77 → 1.50 s로 좋아진 것은 **아무 항도 그것을 보상하지 않은 채** 일어난
#: 부수 효과였다 (D409 ㄹ).
GATES = ("standing", "dodging", "recovering")
#: `[확실]` 복귀 게이트의 창 - 명령이 0으로 돌아온 뒤 이만큼 동안 켜진다.
RECOVER_WINDOW_S = 1.5

#: `[추정]` 다리 목표 변화의 **무료 허용량** (rad). 근거: v5의 회피 중 스텝별 다리
#: 목표 변화 중앙값이 0.311 rad이었다(D410 측정). 보통의 회피는 값을 치르지 않고,
#: 명령 전환 순간의 급변(실측 0.747~0.912 rad)만 치르게 하는 문턱이다.
LEG_TARGET_RATE_FREE_RAD = 0.40
#: `[추정]` 토크 여유 벌점이 켜지는 비율. 상한의 이 비율을 넘는 만큼만 벌한다.
TORQUE_MARGIN_FRACTION = 0.90
#: `[추정]` 시간 가중 회피 보상의 기준 시간 (s). 근거: 실측 0.22 m 도달 중앙값이
#: 0.385~0.389 s이므로 그보다 넉넉한 0.5 s를 두어 **빠를수록 더** 받게 한다.
REACH_REFERENCE_S = 0.50
#: `[추정]` 반전 보상의 기준 시간 (s). 실측 1.003~1.118 s보다 넉넉한 값.
REVERSAL_REFERENCE_S = 1.20


# --------------------------------------------------------------------------- #
# 순수 커널 - 텐서 구현은 승인 뒤에 붙인다. 여기서는 **한 관절·한 스텝**의 규칙이다
# --------------------------------------------------------------------------- #

def target_outside_limits(target_rad: float, lower_rad: float,
                          upper_rad: float) -> float:
    """목표각이 **단단한 관절 한계** 밖으로 나간 양 (rad). 안이면 0.0.

    핵심 `[확실]`: 이것은 `joint_pos`가 아니라 **목표각**을 본다. 그래서 물리에서
    각이 잡혀도 과주행이 그대로 보인다 - 재고 `dof_pos_limits`가 못 보는 바로 그것.
    """
    if target_rad < lower_rad:
        return float(lower_rad - target_rad)
    if target_rad > upper_rad:
        return float(target_rad - upper_rad)
    return 0.0


def torque_margin_excess(torque_nm: float, limit_nm: float,
                         fraction: float = TORQUE_MARGIN_FRACTION) -> float:
    """상한의 `fraction`을 넘은 **비율**. 관절마다 자기 상한으로 나눈다.

    왜 나누는가 `[확실]`: 발목 상한은 20 N·m, 나머지는 300 N·m이다. 절대 토크를
    벌하면 발목이 상한에 붙어도 거의 벌점이 없고 무릎이 조금 쓰면 크게 벌한다 -
    균형에 쓰이는 관절을 거꾸로 벌하는 셈이다.
    """
    if limit_nm is None or float(limit_nm) <= 0.0:
        return 0.0            # 상한을 모르면 벌하지 않는다 (모르는 것을 벌하지 않는다)
    ratio = abs(float(torque_nm)) / float(limit_nm)
    return max(0.0, ratio - float(fraction))


def leg_target_rate_excess(delta_rad: float,
                           free_rad: float = LEG_TARGET_RATE_FREE_RAD) -> float:
    """스텝 사이 다리 목표 변화가 **허용량을 넘은** 양 (rad).

    허용량을 두는 까닭 `[확실]`: 재고 `action_rate_l2`는 모든 관절의 변화를 고르게
    벌해서(실측 −0.315, 가장 큰 벌점) 회피 출발 자체를 누른다. 여기서는 보통의
    회피(v5 중앙값 0.311 rad)를 무료로 두고 전환 순간의 급변만 벌한다.
    """
    return max(0.0, abs(float(delta_rad)) - float(free_rad))


def time_shaped_reach(reached_s: float | None, reference_s: float,
                      weight: float = 1.0) -> float:
    """도달 시각에 따라 **빠를수록 큰** 한 번 보상. 못 닿으면 0.0.

    지금의 `dodge_reach`는 닿으면 1.0을 주는 희소 보상이라 **언제** 닿았는지에
    기울기가 없다 - 실측에서 회피 시간이 0.3887 → 0.3848 s로 거의 움직이지 않은
    까닭으로 본다 `[추정]`.
    """
    if reached_s is None:
        return 0.0
    share = 1.0 - float(reached_s) / float(reference_s)
    return float(weight) * max(0.0, share)


# --------------------------------------------------------------------------- #
# 개선안 A~E - 지시서 §4의 다섯 갈래
# --------------------------------------------------------------------------- #

PROPOSALS: tuple[dict[str, Any], ...] = (
    {
        "id": "A1", "family": "A", "name": "joint_target_outside_limits",
        "new": True, "gate": None, "weight": -0.5, "kernel": "target_outside_limits",
        "measures": "목표각",
        "why": "확인된 원인 1·2를 **직접** 겨눈다. 손 관절 과주행(−10.84 rad)에 "
               "처음으로 값이 붙는다. 실제 각이 아니라 목표각을 보므로 물리의 "
               "클램프가 벌점을 가리지 못한다",
        "expected_side_effect": "거의 없다고 본다 `[추정]` - 벌하는 것이 **쓸 수 없는** "
                                "명령뿐이고, 한계 안에서는 정확히 0이다. 다만 손 "
                                "관절의 행동이 갑자기 0 근처로 눌리면 `last_action` "
                                "37차원의 분포가 바뀌어 초기 몇백 반복이 흔들릴 수 있다",
        "risk": "저울이 너무 크면 모든 관절이 한계 중앙으로 몰려 회피 가동범위가 준다",
    },
    {
        "id": "A2", "family": "A", "name": "balance_torque_margin",
        "new": True, "gate": None, "weight": -0.2, "kernel": "torque_margin_excess",
        "measures": "상한 대비 토크 비율 (균형 관절만)",
        "why": "균형에 실제로 쓰이는 포화는 **발목**이다(회피 7~16 % · 반전 24~26 %). "
               "관절마다 자기 상한으로 나누어 발목과 무릎을 같은 자로 본다",
        "expected_side_effect": "**회피가 느려진다** `[추정]` - 발목 포화가 곧 회피 "
                                "구동이므로 이 항과 D는 정면으로 맞선다. 그 맞섬의 "
                                "크기를 재는 것이 이번 파일럿의 핵심이다",
        "risk": "회피 시간 퇴화. D(시간 가중 회피)와 **함께** 넣지 않으면 "
                "0.22 m 시간이 나빠질 수 있다",
    },
    {
        "id": "B", "family": "B", "name": "leg_target_rate_excess",
        "new": True, "gate": None, "weight": -0.3, "kernel": "leg_target_rate_excess",
        "measures": "다리 관절 목표각의 스텝 간 변화 (허용량 초과분)",
        "why": "전환 순간의 다리 목표 급변이 v5 0.747 → 새 정책 0.842 rad로 커졌다. "
               "허용량 0.40 rad을 두어 보통의 회피는 무료로 둔다",
        "expected_side_effect": "출발 첫 스텝이 완만해져 **첫 2 cm가 늦어질 수 있다** "
                                "`[추정]` (실측 0.0925 s). 허용량이 그것을 막는 장치다",
        "risk": "허용량을 너무 낮게 잡으면 `action_rate_l2`와 겹쳐 회피 출발을 "
                "두 번 벌한다 - 겹침을 파일럿에서 확인한다",
    },
    {
        "id": "C", "family": "C", "name": "recover_settle",
        "new": True, "gate": "recovering", "weight": 1.0,
        "kernel": "time_shaped_reach", "measures": "명령 해제 뒤 정지 네 조건 도달 시각",
        "why": "복귀를 보상하는 항이 **하나도 없다**. 1.77 → 1.50 s는 부수 효과였다. "
               "상태 게이트를 셋(정지·회피·복귀)으로 늘려 서로 충돌하지 않게 한다",
        "expected_side_effect": "복귀가 빨라지는 대신 **회피 변위를 짧게 끊을** 수 "
                                "있다 `[추정]` - 빨리 멈추는 것이 이득이 되므로",
        "risk": "phase 1의 실패를 되풀이할 위험. 막는 장치: 한 번 보상이고 "
                "**회피 뒤에만** 켜지므로 회피를 거부해서는 받을 수 없다",
    },
    {
        "id": "D", "family": "D", "name": "dodge_reach_time_shaped",
        "new": False, "replaces": "dodge_reach", "gate": "dodging", "weight": 2.0,
        "kernel": "time_shaped_reach", "measures": "0.22 m 도달 시각",
        "why": "지금의 `dodge_reach`는 닿으면 1.0인 희소 보상이라 **언제** 닿는지에 "
               "기울기가 없다 - 회피 시간이 0.3887 → 0.3848 s로 거의 안 움직였다. "
               "시간 가중으로 바꾸면 빠를수록 더 받는다",
        "expected_side_effect": "발목을 더 세게 쓴다 `[추정]` → A2와 맞선다. 또 "
                                "**과도한 이동**(오경보 비용)이 늘 수 있다",
        "risk": "회피를 위해 정지 안정성을 내줄 수 있다. 정지 관문 S1·S2·S4로 잡는다",
    },
    {
        "id": "E", "family": "E", "name": "reversal_reach_time_shaped",
        "new": True, "gate": "dodging", "weight": 1.0,
        "kernel": "time_shaped_reach", "measures": "명령 **부호가 바뀐 뒤** 0.22 m 도달 시각",
        "why": "반전 1.0288 s는 회피 0.3848 s의 2.7배다. 지금 반전을 직접 겨누는 항이 "
               "없다 - `dodge_reach`는 명령 변화 때마다 기준점을 다시 잡지만 시간 "
               "가중이 없어 반전의 느림에 값을 붙이지 않는다",
        "expected_side_effect": "감속·재가속이 거칠어져 **다리 목표 급변이 늘** 수 "
                                "있다 `[추정]` → B와 맞선다",
        "risk": "반전 중 낙상. 실측 낙상률 0이지만 시드 20250615에서 0.0039가 한 번 "
                "나왔다 - 관문 F1로 잡는다",
    },
)

#: `[확실]` 보상이 아니라 **구조**로 고치는 길. 보상보다 확실하지만 계약을 바꾼다.
STRUCTURAL_OPTIONS: tuple[dict[str, Any], ...] = (
    {"id": "S-i", "what": "손 관절 14개의 행동 저울을 0으로 둔다",
     "effect": "손 과주행이 **원리적으로** 불가능해진다",
     "cost": "행동 차원이 37 → 23으로 바뀌고 `last_action`이 관측에 들어 있으므로 "
             "관측도 310 → 296이 된다. **v5에서 이어 학습할 수 없다**",
     "verdict": "이번 후속 학습에서는 **쓰지 않는다** - 기준선과의 비교가 끊긴다"},
    {"id": "S-ii", "what": "`clip_actions`를 유한값(예: ±4)으로 둔다",
     "effect": "목표각이 기본 자세 ±2 rad 안으로 묶여 과주행이 막힌다",
     "cost": "행동의 뜻이 v5와 달라진다 - 이어 학습하면 v5의 정책이 다른 환경에 "
             "놓이는 셈이다",
     "verdict": "**새로** 학습할 때의 선택지로 남긴다. 이어 학습에는 쓰지 않는다"},
    {"id": "S-iii", "what": "A1 벌점만 넣고 계약은 그대로 둔다",
     "effect": "정책이 **스스로** 과주행을 줄이도록 한다",
     "cost": "없다 - 관측 310 · 행동 37 · 행동 저울 0.5가 그대로다",
     "verdict": "**권장**. v5와 F4 세 시드 모두와 이어서·견주어 학습할 수 있다"},
)


def standing_only(plan: Sequence[Mapping[str, Any]]) -> bool:
    """이 안이 **정지 쪽만** 건드리는가. phase 1의 실패를 되풀이하는 모양이다."""
    gates = {p.get("gate") for p in plan}
    return gates <= {"standing"} and bool(gates)


def plan_problems(plan: Sequence[Mapping[str, Any]]) -> list[str]:
    """안을 돌리기 **전에** 막아야 할 것. 비어 있으면 돌릴 수 있다."""
    problems: list[str] = []
    if not plan:
        return ["안이 비었다"]
    if standing_only(plan):
        problems.append("정지 쪽 항만 있다 - phase 1에서 회피가 악화된 그 모양이다 "
                        "(D407). 회피나 복귀 항을 함께 넣는다")
    for item in plan:
        if item.get("weight") is None:
            problems.append(f"{item.get('id')}: 저울이 없다")
        if not item.get("why"):
            problems.append(f"{item.get('id')}: 근거가 없다")
        if not item.get("expected_side_effect"):
            problems.append(f"{item.get('id')}: 예상 부작용을 적지 않았다")
        gate = item.get("gate")
        if gate is not None and gate not in GATES:
            problems.append(f"{item.get('id')}: 모르는 게이트 {gate!r}")
    ids = [item.get("id") for item in plan]
    if len(ids) != len(set(ids)):
        problems.append("같은 id가 두 번 있다")
    return problems


#: `[추정]` 파일럿 팔. 맞서는 항을 **갈라** 넣어 어느 것이 무엇을 바꾸는지 본다.
#: 한 팔에 전부 넣으면 회피가 느려졌을 때 A2 때문인지 B 때문인지 가를 수 없다.
PILOT_ARMS: tuple[dict[str, Any], ...] = (
    {"arm": "P0", "terms": (), "why": "phase 3 그대로 다시 - 파일럿 규모에서의 기준선"},
    {"arm": "P1", "terms": ("A1",),
     "why": "확인된 원인만 고친다. 회피에 손해가 **없어야** 한다는 예측의 시험"},
    {"arm": "P2", "terms": ("A1", "D"),
     "why": "과주행을 막고 회피를 시간 가중으로. 회피 시간이 줄어드는가"},
    {"arm": "P3", "terms": ("A1", "A2", "D"),
     "why": "A2와 D의 맞섬 크기. 발목 포화를 누르면 회피가 얼마나 느려지는가"},
    {"arm": "P4", "terms": ("A1", "B", "D"),
     "why": "목표 급변을 누르면서 회피를 빠르게. 첫 2 cm가 늦어지는가"},
    {"arm": "P5", "terms": ("A1", "C", "E"),
     "why": "복귀와 반전만. 정지·회피를 건드리지 않고 두 약점을 고칠 수 있는가"},
)

#: `[확실]` 측정된 비용. 파일럿 1024환경 × 300반복 = 103.6 s (D407 실측)에서
#: 반복당 0.345 s이고, 본학습 4096 × 5000 = 2549.5~2603 s가 같은 자로 맞는다.
PILOT_SECONDS_PER_ITERATION_1024 = 103.6 / 300.0
MAIN_SECONDS_PER_ITERATION_4096 = 2603.0 / 5000.0


def pilot_cost_hours(arms: int, iterations: int = 1000,
                     seconds_per_iteration: float = PILOT_SECONDS_PER_ITERATION_1024
                     ) -> float:
    """파일럿 팔 `arms`개 × `iterations` 반복의 GPU 시간 (h). 평가는 따로다."""
    return round(arms * iterations * seconds_per_iteration / 3600.0, 4)


def main_cost_hours(seeds: int = 3, iterations: int = 5000,
                    seconds_per_iteration: float = MAIN_SECONDS_PER_ITERATION_4096
                    ) -> float:
    """고른 팔을 본학습할 GPU 시간 (h)."""
    return round(seeds * iterations * seconds_per_iteration / 3600.0, 4)


def by_id(identifier: str) -> dict[str, Any]:
    """제안을 id로 찾는다. 없으면 KeyError - 조용히 빈 것을 돌려주지 않는다."""
    for item in PROPOSALS:
        if item["id"] == identifier:
            return item
    raise KeyError(identifier)


def arm_plan(arm: Mapping[str, Any]) -> list[dict[str, Any]]:
    """팔이 쓰는 제안들. 빈 팔(P0)은 phase 3 그대로이므로 빈 목록이다."""
    return [by_id(i) for i in arm.get("terms") or ()]


def arm_problems(arm: Mapping[str, Any]) -> list[str]:
    """팔을 돌리기 전에 막아야 할 것. P0(기준선)은 빈 안이어도 괜찮다."""
    plan = arm_plan(arm)
    if not plan:
        return []
    return plan_problems(plan)


#: `[확실]` 후속 학습의 합격 조건 - 지시서 §5의 여섯을 **동시에** 본다.
#: 단일 목표(회피 시간)만 보지 않는다.
SUCCESS_CONDITIONS = (
    ("정지", "등록 기준 ③(발 이동 ≤ 0.05 m · 동시 공중 0)을 지킨다", "유지"),
    ("등록기준", "①~④·⑥을 세 시드 모두 통과한다", "유지"),
    ("안전", "A1이 겨눈 목표 과주행이 0에 가깝고, 균형 관절 포화가 "
             "v5 대비 늘지 않는다 (관문 T1·T2·T3)", "개선"),
    ("회피", "0.22 m 도달 시간이 **시드 간 흩어짐보다 크게** 줄어든다", "개선"),
    ("반전·복귀", "반전 1.0288 s와 복귀 1.50 s가 나빠지지 않는다", "유지 또는 개선"),
    ("낙상·복귀실패", "회피·반전 낙상률과 복귀 실패율이 늘지 않는다", "유지"),
)


def success_problems(before: Mapping[str, Any], after: Mapping[str, Any],
                     spread: Mapping[str, float] | None = None) -> list[str]:
    """여섯 조건 가운데 **지키지 못한 것**. 값을 모르면 통과로 바꾸지 않는다 (규칙 5).

    회피 개선은 시드 간 흩어짐(`spread`)보다 커야 개선으로 센다 - 세 시드로
    통계적 우월성을 확정하지 않기 위한 장치다 (지시서 §3).
    """
    problems: list[str] = []
    lower = _f4.LOWER_IS_BETTER
    keep = ("foot_travel_m", "reversal_clear_0p22_s", "recovery_to_standstill_s",
            "fall_rate", "reversal_fall_rate")
    for name in keep:
        a, b = before.get(name), after.get(name)
        if a is None or b is None:
            problems.append(f"{name}: 견줄 수 없다 (값이 없다)")
            continue
        worse = float(b) > float(a) if name in lower else float(b) < float(a)
        if worse:
            margin = (spread or {}).get(name)
            if margin is None or abs(float(b) - float(a)) > float(margin):
                problems.append(f"{name}: 나빠졌다 ({a} → {b})")
    a, b = before.get("clear_0p22_s"), after.get("clear_0p22_s")
    if a is None or b is None:
        problems.append("clear_0p22_s: 견줄 수 없다 (값이 없다)")
    else:
        margin = (spread or {}).get("clear_0p22_s")
        if margin is None:
            problems.append("clear_0p22_s: 시드 간 흩어짐을 모른다 - 개선으로 "
                            "셀 수 없다")
        elif float(a) - float(b) <= float(margin):
            problems.append(f"clear_0p22_s: 줄었지만 흩어짐(±{margin})보다 작다 "
                            f"({a} → {b}) - 개선으로 단정하지 않는다")
    return problems
