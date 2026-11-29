"""텐서 보상 항을 **순수 규칙과 맞대 보는 독립 검사기** (D406).

왜 따로 있는가 `[확실]`: `tests/test_f4_rewards.py`는 pytest 시험이지만 이 PC에서는
**어디서도 돌지 않는다** - `.venv`에는 torch가 없고 Isaac 환경에는 pytest가 없다
(기존 `tests/test_f1_rewards_v2.py`도 같은 상태다). 그래서 같은 사례를 pytest 없이
돌려 **구현이 규칙을 벗어나지 않는지** 확인하고 결과를 보고로 남긴다.

    OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH \
        <LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python scripts/f4_check_rewards.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

OUT = PROJECT_ROOT / "reports" / "f4" / "f4_reward_check.json"
TOL = 1e-6


def main() -> int:                      # noqa: C901
    import torch

    from scripts import f4_logic as f4
    from scripts import f4_rewards as rw

    checks: list[dict] = []

    def record(name: str, got, want, note: str = "") -> None:
        got = [float(v) for v in got]
        want = [float(v) for v in want]
        worst = max((abs(a - b) for a, b in zip(got, want)), default=0.0)
        checks.append({"check": name, "n_cases": len(got), "got": got, "want": want,
                       "max_abs_diff": worst, "passed": worst <= TOL and
                       len(got) == len(want), "note": note})

    def command_tensor(commands):
        out = torch.zeros((len(commands), 3))
        for e, (cx, cy) in enumerate(commands):
            out[e, 0], out[e, 1] = cx, cy
        return out

    # --- 1. 머리 각속도 -------------------------------------------------- #
    head_cases = [(1.0804, (0.0, 0.0)), (0.0024, (0.0, 0.0)),
                  (1.0804, (0.0, 2.0)), (0.3, (0.05, 0.05))]
    rates = torch.zeros((len(head_cases), 1, 3))
    for e, (rate, _) in enumerate(head_cases):
        rates[e, 0, 0] = rate
    command = command_tensor([c for _, c in head_cases])
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=SimpleNamespace(
            body_ang_vel_w=SimpleNamespace(torch=rates)))},
        command_manager=SimpleNamespace(get_command=lambda name: command))
    record("stand_still_head_rate",
           rw.stand_still_head_rate(env, SimpleNamespace(name="robot", body_ids=[0])),
           [f4.standing_head_rate_penalty(r, c) for r, c in head_cases],
           "v1 실측 1.0804 · v5 실측 0.0024 · 회피 중 0 · 문턱 아래 작은 명령")

    # --- 2. 양발 접지 ----------------------------------------------------- #
    contact_cases = [([True, True], (0.0, 0.0)), ([True, False], (0.0, 0.0)),
                     ([False, False], (0.0, 0.0)), ([True, True], (0.0, 2.0))]
    forces = torch.zeros((len(contact_cases), 1, 2, 3))
    for e, (contacts, _) in enumerate(contact_cases):
        for f, touching in enumerate(contacts):
            forces[e, 0, f, 2] = 50.0 if touching else 0.0
    command = command_tensor([c for _, c in contact_cases])
    env = SimpleNamespace(
        scene=SimpleNamespace(sensors={"contact_forces": SimpleNamespace(
            data=SimpleNamespace(net_normal_forces_w_history=SimpleNamespace(
                torch=forces)))}),
        command_manager=SimpleNamespace(get_command=lambda name: command))
    got = rw.stand_still_both_feet_contact(
        env, SimpleNamespace(name="contact_forces", body_ids=[0, 1]))
    record("stand_still_both_feet_contact", got,
           [f4.standing_both_feet_contact_reward(c, cmd) for c, cmd in contact_cases],
           "양 보상이고 제약이 아니다 - 발을 떼면 0일 뿐 음수가 아니다")
    checks.append({"check": "both_feet_contact_is_never_negative",
                   "n_cases": len(contact_cases),
                   "got": [float(v) for v in got], "want": [">= 0"] * len(got),
                   "max_abs_diff": 0.0, "passed": bool((got >= 0.0).all()),
                   "note": "음수면 접지가 절대 제약이 된다 (지시서 4절)"})

    # --- 3. dodge_reach (상태가 있는 항) ---------------------------------- #
    cls = rw.make_dodge_reach_cls()
    target = f4.CLEAR_DISTANCES_M[0]
    robot = SimpleNamespace(data=SimpleNamespace(
        root_pos_w=torch.zeros((2, 3)), root_quat_w=torch.zeros((2, 4))))
    robot.data.root_quat_w[:, 3] = 1.0            # (x, y, z, w) 단위 사원수 → 요 0
    command = torch.zeros((2, 3))
    env = SimpleNamespace(num_envs=2, device="cpu", scene={"robot": robot},
                          command_manager=SimpleNamespace(
                              get_command=lambda name: command))
    term = cls(SimpleNamespace(params={}), env)
    command[:, 1] = torch.tensor([2.0, -2.0])
    steps = [("명령 시작 - 기준점만 잡는다", term(env).tolist(), [0.0, 0.0])]
    robot.data.root_pos_w[0, 1] = target * 0.5
    robot.data.root_pos_w[1, 1] = -target * 0.5
    steps.append(("아직 모자라다", term(env).tolist(), [0.0, 0.0]))
    robot.data.root_pos_w[0, 1] = target + 0.01
    robot.data.root_pos_w[1, 1] = -(target + 0.01)
    steps.append(("목표에 닿았다", term(env).tolist(), [1.0, 1.0]))
    robot.data.root_pos_w[0, 1] = target + 0.5
    robot.data.root_pos_w[1, 1] = -(target + 0.5)
    steps.append(("두 번은 주지 않는다", term(env).tolist(), [0.0, 0.0]))
    for label, got, want in steps:
        record(f"dodge_reach · {label}", got, want,
               "명령 방향 변위만 센다 · 에피소드에 한 번")

    # 반대 방향은 주지 않는다
    term.reset()
    robot.data.root_pos_w[:] = 0.0
    command[:, 1] = torch.tensor([2.0, 2.0])
    term(env)
    robot.data.root_pos_w[:, 1] = -(target + 0.1)
    record("dodge_reach · 반대 방향은 0", term(env).tolist(), [0.0, 0.0],
           "왼쪽 명령인데 오른쪽으로 밀렸다")

    # 정지 명령에서는 0
    term.reset()
    robot.data.root_pos_w[:, 1] = 1.0
    command[:, 1] = 0.0
    record("dodge_reach · 정지 명령은 0", term(env).tolist(), [0.0, 0.0],
           "게이트가 민첩성 항을 끈다")

    payload = {
        "stage": "f4_reward_check",
        "note": ("[확실] pytest 없이 도는 맞대 보기다 - `.venv`에 torch가 없고 Isaac "
                 "환경에 pytest가 없어 `tests/test_f4_rewards.py`가 어디서도 돌지 "
                 "않는다. 같은 사례를 여기서 돌린다"),
        "tolerance": TOL,
        "torch_version": str(torch.__version__),
        "n_checks": len(checks),
        "n_failed": sum(1 for c in checks if not c["passed"]),
        "checks": checks,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    for c in checks:
        mark = "통과" if c["passed"] else "**실패**"
        print(f"  {mark}  {c['check']}  (최대 차 {c['max_abs_diff']:.2e})")
    print(f"[f4] 검사 {payload['n_checks']}건 · 실패 {payload['n_failed']}건 -> {OUT}")
    return 1 if payload["n_failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
