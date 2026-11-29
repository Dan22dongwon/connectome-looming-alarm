"""P-3: 외력 크기 파일럿 (D55). **PREPARE 없이** 방향×펄스길이×크기를 훑는다.

한 조건 = 모든 환경을 리셋 → 안정 대기 → **사각 펄스 한 번** → 관찰. 넘어짐 비율을
방향마다 0.35~0.65로 맞추는 수준을 찾는다(사전 등록). 무작위화는 켠 채로 둔다(D41).

    OMNI_KIT_ACCEPT_EULA=yes python scripts/p3_force.py --forces 50,100,200,400,800
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

SETTLE_S = 3.0        # 리셋 후 자세가 안정될 때까지
OBSERVE_S = 3.0       # 펄스 뒤 관찰 구간


def _parse(argv=None):
    from isaaclab.app import add_launcher_args

    from scripts.p1_env_check import POLICIES

    parser = argparse.ArgumentParser(description="P-3 외력 크기 파일럿 (PREPARE 없음)")
    parser.add_argument("--forces", default="50,100,200,400,800", help="크기 격자 (N)")
    parser.add_argument("--pulses", default=None, help="펄스 길이 (s). 기본은 후보 전체")
    parser.add_argument("--directions", default=None, help="방위각 (deg). 기본은 승인된 셋")
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=2, help="같은 격자를 몇 번 (D46 변동)")
    parser.add_argument("--policy", choices=tuple(POLICIES), default="rough")
    parser.add_argument("--mass_randomisation", choices=("on", "off"), default="on")
    parser.add_argument("--heading", choices=("off", "on"), default="off")
    parser.add_argument("--seed", type=int, default=20261019)
    parser.add_argument("--seconds", type=float, default=SETTLE_S + OBSERVE_S + 1.0)
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--out", default=None)
    add_launcher_args(parser)
    return parser.parse_args(argv)


def one_condition(wrapped, policy, bearing_deg, pulse_s, force_n, p3) -> dict:
    """한 조건을 돌린다: 리셋 → 안정 → 펄스 → 관찰."""
    import torch

    unwrapped = wrapped.unwrapped
    robot = unwrapped.scene["robot"]
    torso = list(robot.body_names).index("torso_link")
    step_dt = float(unwrapped.step_dt)
    settle = int(round(SETTLE_S / step_dt))
    pulse_steps = max(1, int(round(float(pulse_s) / step_dt)))
    steps = settle + pulse_steps + int(round(OBSERVE_S / step_dt))

    wrapped.reset()
    robot.permanent_wrench_composer.reset(env_ids=slice(None))
    fx, fy = p3.force_direction(bearing_deg)
    fell = torch.zeros(unwrapped.num_envs, dtype=torch.bool, device=unwrapped.device)
    fell_before = torch.zeros_like(fell)

    obs = wrapped.get_observations()
    velocity = {"before": None, "after": None, "peak": 0.0}
    for step in range(steps):
        if step == settle:
            velocity["before"] = float(torch.linalg.norm(
                robot.data.root_lin_vel_w, dim=-1).mean())
            fell_before = fell.clone()          # 펄스 전에 이미 넘어진 환경은 따로 센다
            forces = torch.zeros((unwrapped.num_envs, 1, 3), device=unwrapped.device)
            forces[:, 0, 0] = float(force_n) * fx
            forces[:, 0, 1] = float(force_n) * fy
            robot.permanent_wrench_composer.set_forces_and_torques_index(
                forces=forces, torques=torch.zeros_like(forces),
                body_ids=[torso], env_ids=slice(None))
        if step == settle + pulse_steps:
            velocity["after"] = float(torch.linalg.norm(
                robot.data.root_lin_vel_w, dim=-1).mean())
            robot.permanent_wrench_composer.reset(env_ids=slice(None))
        with torch.inference_mode():
            obs, _, _, _ = wrapped.step(policy(obs))
        fell |= unwrapped.termination_manager.terminated
        if step >= settle:
            velocity["peak"] = max(velocity["peak"], float(torch.linalg.norm(
                robot.data.root_lin_vel_w, dim=-1).max()))

    after = int((fell & ~fell_before).sum())
    scored = int((~fell_before).sum())
    return {
        "bearing_deg": float(bearing_deg), "pulse_s": float(pulse_s), "force_n": float(force_n),
        "impulse_ns": float(force_n) * float(pulse_s),
        "n_envs": int(unwrapped.num_envs),
        "n_fell_before_pulse": int(fell_before.sum()),
        "n_scored": scored, "n_fell": after,
        "rate": after / scored if scored else float("nan"),
        "steps": steps, "pulse_steps": pulse_steps,
        # 힘이 실제로 들어갔는지 확인하는 값 (들어갔다면 펄스 동안 속도가 오른다)
        "root_speed_m_s": velocity,
        "expected_delta_v_m_s": float(force_n) * float(pulse_s) / 32.239,
    }


def main(argv=None) -> int:
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import resolve_task_config

    from scripts import p1_logic as p1
    from scripts import p3_logic as p3
    from scripts.p1_env_check import POLICIES, _apply_common, checkpoint_dims

    args = _parse(argv)
    forces = [float(x) for x in str(args.forces).split(",") if x.strip()]
    pulses = ([float(x) for x in str(args.pulses).split(",")] if args.pulses else list(p3.PULSE_S))
    bearings = ([float(x) for x in str(args.directions).split(",")] if args.directions
                else list(p3.DIRECTIONS_DEG))

    task = POLICIES[args.policy]["task"]
    checkpoint = POLICIES[args.policy]["checkpoint"]
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=True,
                                             overrides=[])
    setup = _apply_common(env_cfg, args, p1)
    setup["checkpoint_dims"] = checkpoint_dims(checkpoint)
    setup["prepare"] = "없음 (P-3은 PREPARE 없이 돈다)"

    out_path = Path(args.out or (PROJECT_ROOT / "reports" / "p3_force.json"))
    started = time.monotonic()
    with launch_simulation(env_cfg, args):
        import gymnasium as gym

        import isaaclab_tasks  # noqa: F401
        from isaaclab_rl.rsl_rl import (
            RslRlVecEnvWrapper,
            check_rsl_rl_version,
            create_rsl_rl_runner,
            handle_deprecated_rsl_rl_cfg,
        )

        env = gym.make(task, cfg=env_cfg)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        runner = create_rsl_rl_runner(wrapped, agent_cfg)
        runner.load(str(checkpoint))
        policy = runner.get_inference_policy(device=wrapped.unwrapped.device)

        rows = []
        total = len(bearings) * len(pulses) * len(forces) * args.repeats
        done = 0
        for repeat in range(args.repeats):
            for bearing in bearings:
                for pulse in pulses:
                    for force in forces:
                        row = one_condition(wrapped, policy, bearing, pulse, force, p3)
                        row["repeat"] = repeat
                        rows.append(row)
                        done += 1
                        print(f"  [{done}/{total}] 방위 {bearing:+.0f}° 펄스 {pulse}s "
                              f"{force:.0f}N -> {row['n_fell']}/{row['n_scored']} "
                              f"({row['rate']:.2f})", flush=True)
                        payload = {"stage": "p3", "setup": setup, "rows": rows,
                                   "runtime_s": time.monotonic() - started}
                        out_path.write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                                       default=str) + "\n", encoding="utf-8")
        env.close()
    print(f"[p3] {len(rows)}조건 -> {out_path}")
    return 0


if __name__ == "__main__":
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
