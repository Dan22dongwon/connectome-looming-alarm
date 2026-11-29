"""진단: 선행 조준(속도 x 비행시간)을 다시 재어 본다 - 고친 측정으로 (D69 재검토).

D69는 선행 보정을 **없애기로** 했지만, 그 근거의 절반은 **고치기 전 측정**(정책 스텝
경계에서만 읽은 접촉 + 몸통·머리 정의)이었다. 여기서는 D66·D67의 고친 측정으로
켜고/끄고를 다시 비교한다. 본 실행 스크립트(`f1_dodge.py`)에는 선행 항을 넣지 않는다 -
이 파일은 **진단 전용**이다.

    OMNI_KIT_ACCEPT_EULA=yes python scripts/f1_lead_probe.py --num_envs 64
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="선행 조준 진단 (고친 측정)")
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--speeds", default="5,10,15")
    parser.add_argument("--policy", default="rough")
    parser.add_argument("--mass_randomisation", default="on")
    parser.add_argument("--heading", default="off")
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "f1_lead_probe.json"))
    add_launcher_args(parser)
    args = parser.parse_args(argv)

    import numpy as np
    from isaaclab_tasks.utils import resolve_task_config

    from scripts import f1_logic as f1
    from scripts import p1_logic as p1
    from scripts.f1_dodge import SETTLE_S, add_ball, ball_force_norms, _as_torch
    from scripts.p1_env_check import POLICIES, _apply_common

    speeds = [float(x) for x in args.speeds.split(",")]
    task = POLICIES[args.policy]["task"]
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=True,
                                             overrides=[])
    setup = _apply_common(env_cfg, args, p1)
    setup["ball"] = add_ball(env_cfg, f1)
    usd_path = str(PROJECT_ROOT / "data/raw/isaac/g1/Robots/Unitree/G1" / f1.ASSET)
    env_cfg.scene.robot.spawn.usd_path = usd_path
    setup["usd_path"] = usd_path
    env_cfg.terminations.base_contact = None
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.commands.base_velocity.resampling_time_range = (1000.0, 1000.0)
    hold = f1.physics_steps_per_decision(env_cfg.decimation * env_cfg.sim.dt, env_cfg.sim.dt)
    env_cfg.decimation = 1
    env_cfg.episode_length_s = max(float(env_cfg.episode_length_s), 10.0)
    setup["contact_sampling"] = "물리 스텝마다 (D66)"
    setup["hit_definition"] = "전신 = 공과의 접촉 (D65·D67)"

    rows, started = [], time.monotonic()
    with launch_simulation(env_cfg, args):
        import gymnasium as gym
        import torch
        from isaaclab.utils.math import quat_apply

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
        runner.load(str(POLICIES[args.policy]["checkpoint"]))
        policy = runner.get_inference_policy(device=wrapped.unwrapped.device)

        u = wrapped.unwrapped
        robot, ball = u.scene["robot"], u.scene["ball"]
        ball_contact = u.scene["ball_contact"]
        whole = f1.hit_body_ids(list(ball_contact.body_names), f1.HIT_BODIES_WHOLE_BODY)
        torso_head = f1.hit_body_ids(list(ball_contact.body_names), f1.HIT_BODIES)
        step_dt = float(u.step_dt)
        settle = int(round(SETTLE_S / step_dt))
        n, dev = u.num_envs, u.device

        for lead_on in (False, True):
            for speed in speeds:
                flight = f1.flight_time(speed)
                steps = settle + int(round((flight + 1.0) / step_dt))
                wrapped.reset()
                rng = np.random.default_rng(20271101 + int(speed) * 13)
                dz, dy = f1.aim_offsets(n, rng)
                dz_t = torch.tensor(dz, device=dev, dtype=torch.float32)
                dy_t = torch.tensor(dy, device=dev, dtype=torch.float32)
                hit = torch.zeros(n, dtype=torch.bool, device=dev)
                hit_th = torch.zeros(n, dtype=torch.bool, device=dev)
                aim_world = None
                action = None
                obs = wrapped.get_observations()
                for step in range(steps):
                    if step == settle:
                        local = torch.stack([torch.zeros_like(dz_t), dy_t, dz_t], dim=-1)
                        quat = _as_torch(robot.data.root_quat_w)
                        aim = _as_torch(robot.data.root_pos_w) + quat_apply(quat, local)
                        if lead_on:
                            aim = aim + _as_torch(robot.data.root_lin_vel_w) * flight
                        vx, vy = f1.launch_velocity(0.0, speed)
                        state = ball.data.default_root_state.clone()
                        state[:, 0] = aim[:, 0] + f1.LAUNCH_DISTANCE_M
                        state[:, 1] = aim[:, 1]
                        state[:, 2] = aim[:, 2]
                        state[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev)
                        state[:, 7], state[:, 8] = vx, vy
                        state[:, 9] = 0.5 * 9.81 * flight
                        state[:, 10:13] = 0.0
                        ball.write_root_state_to_sim(state)
                        aim_world = aim.clone()
                    if step % hold == 0:
                        with torch.inference_mode():
                            action = policy(obs)
                    with torch.inference_mode():
                        obs, _, _, _ = wrapped.step(action)
                    if step >= settle:
                        forces = ball_force_norms(ball_contact, torch).tolist()
                        hit |= torch.tensor(f1.hit_from_ball_forces(forces, whole),
                                            device=dev, dtype=torch.bool)
                        hit_th |= torch.tensor(f1.hit_from_ball_forces(forces, torso_head),
                                               device=dev, dtype=torch.bool)
                # 도착 시점의 조준점 오차: 공이 조준점을 지날 때 몸통 충돌체가 어디 있었나
                rows.append({"lead_aim": lead_on, "speed_m_s": speed, "n_envs": int(n),
                             "flight_s": flight,
                             "n_hit_whole_body": int(hit.sum()),
                             "n_hit_torso_head": int(hit_th.sum()),
                             "hit_rate_whole_body": int(hit.sum()) / n})
                print(f"  선행 {'켬' if lead_on else '끔'} {speed:>5.1f} m/s -> "
                      f"전신 {int(hit.sum())}/{n} ({int(hit.sum())/n:.2f}) "
                      f"몸통·머리 {int(hit_th.sum())}/{n}", flush=True)
        payload = {"stage": "f1_lead_probe", "setup": setup, "rows": rows,
                   "runtime_s": time.monotonic() - started,
                   "note": "진단 전용. 본 실행 스크립트에는 선행 항이 없다 (D69)."}
        Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                             default=str) + "\n", encoding="utf-8")
        env.close()
    print(f"[lead_probe] -> {args.out}")
    return 0


if __name__ == "__main__":
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
