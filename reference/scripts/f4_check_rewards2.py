"""A1 커널을 **순수 규칙과 맞대어** 검증한다 (D412). pytest 없이 돈다.

까닭 `[확실]`: `.venv`에는 torch가 없고 Isaac 환경에는 pytest가 없다. 그래서
`tests/test_f4_rewards2.py`는 어느 쪽에서도 돌지 않는다
(`tests/test_f1_rewards_v2.py`·`tests/test_f4_rewards.py`와 같은 처지).
이 스크립트가 Isaac 환경에서 같은 사례를 돌려 `f4_reward_plan2`의 순수 규칙과
자리수까지 맞춘다.

    env -u PYTHONPATH ~/miniforge3/envs/isaac_env/bin/python scripts/f4_check_rewards2.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f4_reward_plan2 as plan   # noqa: E402
from scripts import f4_rewards2 as rw         # noqa: E402

#: `[확실]` 사례. (이름, 목표각, 하한, 상한, 기대 초과량). 앞 넷은 D411 실측이다.
CASES = (
    ("right_six 새 정책 실측", -10.8408, 0.0, 1.840, 10.8408),
    ("right_six v5 실측", -4.7855, 0.0, 1.840, 4.7855),
    ("right_six 기본 자세 (한계에 정확히 걸린다 - 벌점 0)", 0.0, 0.0, 1.840, 0.0),
    ("무릎 실측 (범위 안)", 0.3555, -0.335, 2.545, 0.0),
    ("상한 초과", 2.5, 0.0, 1.840, 0.66),
    ("상한에 정확히", 1.840, 0.0, 1.840, 0.0),
    ("한계 안쪽 한가운데", 0.92, 0.0, 1.840, 0.0),
    ("발목 범위 안", 0.1019, -0.262, 0.262, 0.0),
)


def main() -> int:
    import torch

    checks, failures, worst = [], 0, 0.0

    # 1) 커널 대 순수 규칙 - 한 관절씩
    for name, target, lower, upper, expected in CASES:
        total, excess, non_finite = rw.target_excess_torch(
            torch.tensor([[target]]), torch.tensor([[lower]]),
            torch.tensor([[upper]]))
        pure = plan.target_outside_limits(target, lower, upper)
        got = float(total.item())
        diff = max(abs(got - pure), abs(got - expected))
        worst = max(worst, diff)
        ok = diff < 1e-5 and float(non_finite.item()) == 0.0
        failures += 0 if ok else 1
        checks.append({"check": name, "kernel": got, "pure_rule": pure,
                       "expected": expected, "diff": diff, "ok": ok})

    # 2) 관절 여러 개가 **합**으로 들어가는가
    target = torch.tensor([[-10.8408, 0.3555, 2.5]])
    lower = torch.tensor([[0.0, -0.335, 0.0]])
    upper = torch.tensor([[1.840, 2.545, 1.840]])
    total, _, _ = rw.target_excess_torch(target, lower, upper)
    pure = sum(plan.target_outside_limits(t, lo, hi) for t, lo, hi
               in zip(target[0].tolist(), lower[0].tolist(), upper[0].tolist()))
    diff = abs(float(total.item()) - pure)
    worst = max(worst, diff)
    failures += 0 if diff < 1e-5 else 1
    checks.append({"check": "관절 셋의 합", "kernel": float(total.item()),
                   "pure_rule": pure, "diff": diff, "ok": diff < 1e-5})

    # 3) 환경마다 따로 나오는가
    target = torch.tensor([[-10.8408], [0.5], [2.5]])
    lower = torch.tensor([[0.0], [0.0], [0.0]])
    upper = torch.tensor([[1.840], [1.840], [1.840]])
    total, _, _ = rw.target_excess_torch(target, lower, upper)
    want = [10.8408, 0.0, 0.66]
    diff = max(abs(a - b) for a, b in zip(total.tolist(), want))
    worst = max(worst, diff)
    failures += 0 if diff < 1e-5 else 1
    checks.append({"check": "환경 셋이 각각", "kernel": total.tolist(),
                   "expected": want, "diff": diff, "ok": diff < 1e-5})

    # 4) NaN/Inf가 **0이 아니라 고정 벌점**으로 나오는가 (규칙 5)
    for label, bad in (("NaN", float("nan")), ("+Inf", float("inf")),
                       ("−Inf", float("-inf"))):
        target = torch.tensor([[bad, 0.5]])
        lower = torch.tensor([[0.0, 0.0]])
        upper = torch.tensor([[1.840, 1.840]])
        total, _, non_finite = rw.target_excess_torch(target, lower, upper)
        got, count = float(total.item()), float(non_finite.item())
        ok = (abs(got - rw.NON_FINITE_PENALTY_RAD) < 1e-6 and count == 1.0
              and got > 0.0)
        failures += 0 if ok else 1
        checks.append({"check": f"{label}는 고정 벌점 {rw.NON_FINITE_PENALTY_RAD}",
                       "kernel": got, "non_finite": count, "ok": ok})

    # 5) 제곱 꼴이 왜 기본이 아닌지 - 실측 초과량에서 다른 항을 삼킨다
    total_sq, _, _ = rw.target_excess_torch(
        torch.tensor([[-10.8408]]), torch.tensor([[0.0]]),
        torch.tensor([[1.840]]), power=2.0)
    swamps = float(total_sq.item()) > 100.0
    failures += 0 if swamps else 1
    checks.append({"check": "제곱 꼴은 실측 초과량에서 100을 넘는다 (선형을 기본으로 "
                            "둔 까닭)", "kernel": float(total_sq.item()),
                   "ok": swamps})

    out = PROJECT_ROOT / "reports" / "f4" / "f4_reward_check2.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"stage": "f4_reward_check2", "registered": "D412 (A1 구현 검증)",
         "n_checks": len(checks), "n_failures": failures,
         "max_abs_diff": worst, "checks": checks,
         "note": ("[확실] 커널을 `f4_reward_plan2.target_outside_limits`의 순수 "
                  "규칙과 맞댄다. pytest가 없는 환경에서 돌도록 만든 판이다")},
        indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[f4] 검사 {len(checks)}건 · 실패 {failures}건 · 최대 차 {worst:.3e}")
    for c in checks:
        if not c["ok"]:
            print("  실패:", c)
    print(f"[f4] -> {out}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
