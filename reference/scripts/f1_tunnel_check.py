"""터널링 확인: 정지한 로봇의 충돌체 중심을 겨눈 공이 **매번** 접촉으로 기록되는가.

회피도 정책 명령도 없다. 공을 **몸통 충돌체 중심**(국소 +0.147 m)에 정확히 겨누고 속도만
바꾼다. 기대값은 전 환경 피격이다. 하나라도 빠지면 물리 스텝·CCD 설정을 손봐야 한다.

    OMNI_KIT_ACCEPT_EULA=yes python scripts/f1_tunnel_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def main(argv=None) -> int:
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="공 터널링 확인")
    parser.add_argument("--num_envs", type=int, default=32)
    parser.add_argument("--speeds", default="5,10,15")
    parser.add_argument("--policy", default="rough")
    parser.add_argument("--mass_randomisation", default="on")
    parser.add_argument("--heading", default="off")
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--physics_dt", type=float, default=None,
                        help="기본값은 D71의 f1_logic.PHYSICS_DT_S")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "f1_tunnel.json"))
    add_launcher_args(parser)
    args = parser.parse_args(argv)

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
    setup["asset"] = f1.ASSET
    env_cfg.terminations.base_contact = None
    # D66: 접촉을 물리 스텝마다 읽는다 (제어 주기는 그대로)
    policy_dt = env_cfg.decimation * env_cfg.sim.dt
    env_cfg.sim.dt = float(args.physics_dt or f1.PHYSICS_DT_S)      # D71
    hold = f1.physics_steps_per_decision(policy_dt, env_cfg.sim.dt)
    env_cfg.decimation = 1
    setup["physics_dt_s"] = float(env_cfg.sim.dt)
    env_cfg.episode_length_s = max(float(env_cfg.episode_length_s), 10.0)
    setup["physics_steps_per_decision"] = hold
    setup["contact_sampling"] = "물리 스텝마다 (decimation=1)"
    setup["hit_definition"] = "전신 = 공과의 접촉 > 1 N (D65·D67)"

    rows = []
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
        sensor = list(ball_contact.body_names)
        hit_ids = f1.hit_body_ids(sensor, f1.HIT_BODIES_WHOLE_BODY)   # 전신 (D65)
        step_dt = float(u.step_dt)
        settle = int(round(SETTLE_S / step_dt))

        for speed in speeds:
            flight = f1.flight_time(speed)
            steps = settle + int(round((flight + 0.6) / step_dt))
            wrapped.reset()
            hit = torch.zeros(u.num_envs, dtype=torch.bool, device=u.device)
            closest = torch.full((u.num_envs,), 1e9, device=u.device)
            aim_world = None
            obs = wrapped.get_observations()
            action = None
            for step in range(steps):
                if step == settle:
                    # 충돌체 중심에 정확히 겨눈다 (분포 없음)
                    local = torch.zeros((u.num_envs, 3), device=u.device)
                    local[:, 2] = f1.HIT_COLLIDERS[0]["centre_z"]
                    aim = (_as_torch(robot.data.root_pos_w)
                           + quat_apply(_as_torch(robot.data.root_quat_w), local))
                    vx, vy = f1.launch_velocity(0.0, speed)
                    state = ball.data.default_root_state.clone()
                    state[:, 0] = aim[:, 0] + f1.LAUNCH_DISTANCE_M
                    state[:, 1] = aim[:, 1]
                    state[:, 2] = aim[:, 2]
                    state[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=u.device)
                    state[:, 7], state[:, 8] = vx, vy
                    state[:, 9] = 0.5 * 9.81 * flight
                    state[:, 10:13] = 0.0
                    ball.write_root_state_to_sim(state)
                    aim_world = aim.clone()
                    print(f"    발사: 공 {[round(float(x),3) for x in state[0,:3]]} "
                          f"속도 {[round(float(x),2) for x in state[0,7:10]]} "
                          f"조준 {[round(float(x),3) for x in aim_world[0]]} "
                          f"루트 {[round(float(x),3) for x in robot.data.root_pos_w[0]]}", flush=True)
                if step % hold == 0:
                    with torch.inference_mode():
                        action = policy(obs)
                with torch.inference_mode():
                    obs, _, _, _ = wrapped.step(action)
                if step >= settle:
                    forces = ball_force_norms(ball_contact, torch).tolist()
                    hit |= torch.tensor(f1.hit_from_ball_forces(forces, hit_ids),
                                        device=u.device, dtype=torch.bool)
                    gap = torch.linalg.norm(_as_torch(ball.data.root_pos_w) - aim_world, dim=-1)
                    closest = torch.minimum(closest, gap)
                    if step == settle + int(round(flight / step_dt)):
                        print(f"    도달 시점: 공 {[round(float(x),3) for x in ball.data.root_pos_w[0]]} "
                              f"조준 {[round(float(x),3) for x in aim_world[0]]} "
                              f"오차 {float(gap[0]):.3f} m", flush=True)
            rows.append({"speed_m_s": speed, "n_envs": int(u.num_envs),
                         "n_hit": int(hit.sum()), "flight_s": flight,
                         "closest_to_aim_m": {"mean": float(closest.mean()),
                                              "min": float(closest.min())},
                         "ball_travel_per_physics_step_m": speed * float(u.sim.cfg.dt)})
            print(f"  {speed:>5.1f} m/s -> 피격 {int(hit.sum())}/{u.num_envs} "
                  f"(물리 스텝당 {speed * float(u.sim.cfg.dt):.3f} m)", flush=True)
        payload = {"stage": "f1_tunnel", "setup": setup, "rows": rows,
                   "physics_dt_s": float(u.sim.cfg.dt),
                   "note": "[확실] 충돌체 중심을 정확히 겨눴다. 전 환경 피격이 기대값이다."}
        Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                             default=str) + "\n", encoding="utf-8")
        env.close()
    print(f"[tunnel] -> {args.out}")
    return 0


if __name__ == "__main__":
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
