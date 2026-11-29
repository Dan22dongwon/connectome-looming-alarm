"""하위 제어기가 **실제로** 얼마나 빨리 비켜설 수 있나 (공 없음).

F-1 본 실행에서 회피 동작 A(횡속도)·B(요)가 전혀 듣지 않았다. 그런데 Rough-G1 정책의
학습 명령 범위는 `lin_vel_x (0.0, 1.0)` · **`lin_vel_y (-0.0, 0.0)`** · `ang_vel_z (-1, 1)`
이다(`isaaclab_tasks/core/velocity/config/g1/rough_env_cfg.py:122-124`). 즉 **옆으로 걷는
명령은 학습 분포 밖**이다. 여기서 명령별 실제 변위를 재서 "피할 수 있는 한계"의 근거를
만든다.

    OMNI_KIT_ACCEPT_EULA=yes python scripts/f1_mobility.py --num_envs 64
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

SETTLE_S = 3.0
DRIVE_S = 2.0
#: 비켜서야 하는 거리: 몸통 반폭(0.085) + 공 반지름(0.12) ≈ 0.21 m
CLEAR_M = 0.21

COMMANDS = {
    "vy_left": {"vx": 0.0, "vy": 1.0, "yaw": 0.0},
    "vy_right": {"vx": 0.0, "vy": -1.0, "yaw": 0.0},
    "vy_half_left": {"vx": 0.0, "vy": 0.5, "yaw": 0.0},
    "vx_forward": {"vx": 1.0, "vy": 0.0, "yaw": 0.0},
    "yaw_left": {"vx": 0.0, "vy": 0.0, "yaw": 1.0},
    "vx_and_yaw": {"vx": 1.0, "vy": 0.0, "yaw": 1.0},
}


def main(argv=None) -> int:
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="하위 제어기 기동성 측정 (공 없음)")
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--policy", default="rough")
    parser.add_argument("--mass_randomisation", default="on")
    parser.add_argument("--heading", default="off")
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--checkpoint", default=None,
                        help="체크포인트 경로 교체 (D79 검증용)")
    parser.add_argument("--physics_dt", type=float, default=None)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "f1_mobility.json"))
    add_launcher_args(parser)
    args = parser.parse_args(argv)

    from isaaclab_tasks.utils import resolve_task_config

    from scripts import f1_logic as f1
    from scripts import p1_logic as p1
    from scripts.f1_dodge import _as_torch
    from scripts.p1_env_check import POLICIES, _apply_common

    task = POLICIES[args.policy]["task"]
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=True,
                                             overrides=[])
    setup = _apply_common(env_cfg, args, p1)
    usd_path = str(PROJECT_ROOT / "data/raw/isaac/g1/Robots/Unitree/G1" / f1.ASSET)
    env_cfg.scene.robot.spawn.usd_path = usd_path
    setup["usd_path"] = usd_path
    env_cfg.terminations.base_contact = None
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.commands.base_velocity.resampling_time_range = (1000.0, 1000.0)
    policy_dt = env_cfg.decimation * env_cfg.sim.dt
    env_cfg.sim.dt = float(args.physics_dt or f1.PHYSICS_DT_S)      # D71
    hold = f1.physics_steps_per_decision(policy_dt, env_cfg.sim.dt)
    env_cfg.decimation = 1
    env_cfg.episode_length_s = max(float(env_cfg.episode_length_s), 10.0)
    setup["physics_dt_s"] = float(env_cfg.sim.dt)
    setup["checkpoint"] = str(p1.resolve_checkpoint(
        args.checkpoint, POLICIES[args.policy]["checkpoint"]))
    setup["trained_command_ranges"] = {
        "lin_vel_x": [0.0, 1.0], "lin_vel_y": [-0.0, 0.0], "ang_vel_z": [-1.0, 1.0],
        "source": "isaaclab_tasks/core/velocity/config/g1/rough_env_cfg.py:122-124",
    }
    setup["clear_distance_m"] = {"forward": f1.CLEAR_FORWARD_M,
                                "lateral": f1.CLEAR_DISTANCE_M}
    setup["retrain_criteria"] = "D79 (decisions.md)"

    rows, started = [], time.monotonic()
    with launch_simulation(env_cfg, args):
        import gymnasium as gym
        import torch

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
        runner.load(str(p1.resolve_checkpoint(args.checkpoint, POLICIES[args.policy]["checkpoint"])))
        policy = runner.get_inference_policy(device=wrapped.unwrapped.device)

        u = wrapped.unwrapped
        robot = u.scene["robot"]
        step_dt = float(u.step_dt)
        settle = int(round(SETTLE_S / step_dt))
        steps = settle + int(round(DRIVE_S / step_dt))
        sample_every = max(1, int(round(0.05 / step_dt)))

        for name, command in COMMANDS.items():
            wrapped.reset()
            obs = wrapped.get_observations()
            action = None
            base = None
            series = []
            cleared_step = torch.full((u.num_envs,), -1, dtype=torch.long, device=u.device)
            clear_m = (f1.CLEAR_DISTANCE_M if command["vy"] != 0.0 else f1.CLEAR_FORWARD_M)
            fell = torch.zeros(u.num_envs, dtype=torch.bool, device=u.device)
            for step in range(steps):
                term = u.command_manager.get_term("base_velocity")
                if step >= settle:
                    term.vel_command_b[:, 0] = command["vx"]
                    term.vel_command_b[:, 1] = command["vy"]
                    term.vel_command_b[:, 2] = command["yaw"]
                else:
                    term.vel_command_b[:] = 0.0
                if step % hold == 0:
                    with torch.inference_mode():
                        action = policy(obs)
                with torch.inference_mode():
                    obs, _, _, _ = wrapped.step(action)
                if step == settle:
                    base = _as_torch(robot.data.root_pos_w)[:, :2].clone()
                if base is not None and step > settle:
                    moved = torch.linalg.norm(
                        _as_torch(robot.data.root_pos_w)[:, :2] - base, dim=-1)
                    new = (moved >= clear_m) & (cleared_step < 0)
                    cleared_step[new] = step
                    tilt = torch.rad2deg(torch.arccos(
                        (-_as_torch(robot.data.projected_gravity_b)[:, 2]).clamp(-1.0, 1.0)))
                    fell |= tilt > f1.FALL_TILT_DEG
                    if (step - settle) % sample_every == 0:
                        vel = _as_torch(robot.data.root_lin_vel_b)
                        series.append({
                            "t_s": round((step - settle) * step_dt, 3),
                            "displacement_m": round(float(moved.mean()), 4),
                            "vx_b": round(float(vel[:, 0].mean()), 3),
                            "vy_b": round(float(vel[:, 1].mean()), 3),
                        })
            reached = cleared_step[cleared_step >= 0]
            rows.append({
                "command": name, "values": command, "n_envs": int(u.num_envs),
                "displacement_at_0p27s_m": next((s["displacement_m"] for s in series
                                                 if s["t_s"] >= 0.267), None),
                "displacement_at_0p4s_m": next((s["displacement_m"] for s in series
                                                if s["t_s"] >= 0.4), None),
                "displacement_at_0p8s_m": next((s["displacement_m"] for s in series
                                                if s["t_s"] >= 0.8), None),
                "displacement_at_2s_m": series[-1]["displacement_m"] if series else None,
                "clear_distance_m": round(clear_m, 4),
                "n_cleared": int((cleared_step >= 0).sum()),
                "cleared_fraction": round(float((cleared_step >= 0).float().mean()), 4),
                "cleared_within_criterion_s": round(float(
                    ((cleared_step >= 0) & ((cleared_step - settle) * step_dt
                                            <= f1.RETRAIN_CLEAR_S)).float().mean()), 4),
                "steady_vy_b": (round(sum(x["vy_b"] for x in series if 0.5 <= x["t_s"] <= 1.5)
                                      / max(1, len([x for x in series
                                                    if 0.5 <= x["t_s"] <= 1.5])), 4)
                                if series else None),
                "fall_rate_tilt45": round(float(fell.float().mean()), 4),
                "time_to_clear_s": (None if not len(reached)
                                    else round(float((reached.float().mean() - settle) * step_dt),
                                               3)),
                "series": series,
            })
            print(f"  {name:>12s} -> 0.27 s {rows[-1]['displacement_at_0p27s_m']} m | "
                  f"0.8 s {rows[-1]['displacement_at_0p8s_m']} m | "
                  f"2 s {rows[-1]['displacement_at_2s_m']} m | "
                  f"{clear_m:.3f} m 통과 {rows[-1]['n_cleared']}/{u.num_envs} "
                  f"({rows[-1]['time_to_clear_s']} s)", flush=True)
        payload = {"stage": "f1_mobility", "setup": setup, "rows": rows,
                   "runtime_s": time.monotonic() - started,
                   "note": "[확실] 공은 쓰지 않는다. 명령을 직접 넣어 변위만 잰다."}
        Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                             default=str) + "\n", encoding="utf-8")
        env.close()
    print(f"[mobility] -> {args.out}")
    return 0


if __name__ == "__main__":
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
