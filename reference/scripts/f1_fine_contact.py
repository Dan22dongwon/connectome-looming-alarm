"""접촉 표본화 원인 시험: 접촉을 **물리 스텝마다** 읽으면 피격이 잡히는가.

로봇의 몸통 충돌체 중심을 정확히 겨눈다(터널링 확인과 같은 조건). 한 번의 실행에서
같은 물리에 대해 두 가지 표본화를 **동시에** 센다:

- `fine`   : 물리 스텝마다(0.005 s) 접촉을 읽는다
- `coarse` : 정책 스텝 경계(0.02 s)에서만 읽는다 - 지금까지의 F-1 측정 방식

정책 판단 주기는 바꾸지 않는다. `decimation=1`로 돌리면서 **같은 동작을 4 물리 스텝
동안 유지**하므로 제어 주기는 50 Hz 그대로다.

    OMNI_KIT_ACCEPT_EULA=yes python scripts/f1_fine_contact.py --num_envs 32
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

SETTLE_S = 3.0
OBSERVE_AFTER_S = 0.6


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="접촉 표본화 원인 시험")
    parser.add_argument("--num_envs", type=int, default=32)
    parser.add_argument("--speeds", default="5,10,15")
    parser.add_argument("--policy", default="rough")
    parser.add_argument("--mass_randomisation", default="on")
    parser.add_argument("--heading", default="off")
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "f1_fine_contact.json"))
    add_launcher_args(parser)
    args = parser.parse_args(argv)

    from isaaclab_tasks.utils import resolve_task_config

    from scripts import f1_logic as f1
    from scripts import p1_logic as p1
    from scripts.f1_dodge import add_ball, _as_torch
    from scripts.p1_env_check import POLICIES, _apply_common

    speeds = [float(x) for x in args.speeds.split(",")]
    task = POLICIES[args.policy]["task"]
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=True,
                                             overrides=[])
    setup = _apply_common(env_cfg, args, p1)
    setup["ball"] = add_ball(env_cfg, f1)
    env_cfg.scene.robot.spawn.usd_path = str(
        PROJECT_ROOT / "data/raw/isaac/g1/Robots/Unitree/G1" / f1.ASSET)
    env_cfg.terminations.base_contact = None

    # 제어 주기는 그대로, 파이썬이 물리 스텝마다 센서를 읽게 한다.
    hold = f1.physics_steps_per_decision(env_cfg.decimation * env_cfg.sim.dt, env_cfg.sim.dt)
    env_cfg.decimation = 1
    setup["physics_steps_per_decision"] = hold
    setup["contact_sampling"] = "물리 스텝마다 (decimation=1, 동작은 4 스텝 유지)"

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
        robot, ball, contact = u.scene["robot"], u.scene["ball"], u.scene["contact_forces"]
        sensor = list(contact.body_names)
        ids = {
            "whole_body": f1.hit_body_ids(sensor, f1.HIT_BODIES_WHOLE_BODY),
            "torso_head": f1.hit_body_ids(sensor, f1.HIT_BODIES),
            "arms": f1.hit_body_ids(sensor, f1.ARM_BODIES),
            "legs": f1.hit_body_ids(sensor, f1.LEG_BODIES),
        }
        physics_dt = float(u.sim.cfg.dt)
        step_dt = float(u.step_dt)
        assert f1.contact_sampling_ok(step_dt, physics_dt), "표본화가 물리 스텝보다 느리다"
        settle = int(round(SETTLE_S / step_dt))
        n, dev = u.num_envs, u.device
        setup["sensor_bodies"] = len(sensor)
        setup["policy_dt_s"] = physics_dt * hold
        setup["physics_dt_s"] = physics_dt

        for speed in speeds:
            flight = f1.flight_time(speed)
            steps = settle + int(round((flight + OBSERVE_AFTER_S) / step_dt))
            wrapped.reset()
            fine = {k: torch.zeros(n, dtype=torch.bool, device=dev) for k in ids}
            coarse = {k: torch.zeros(n, dtype=torch.bool, device=dev) for k in ids}
            first = [None] * n
            min_gap = [1e9] * n
            action = None
            obs = wrapped.get_observations()
            for step in range(steps):
                if step == settle:
                    local = torch.zeros((n, 3), device=dev)
                    local[:, 2] = f1.HIT_COLLIDERS[0]["centre_z"]
                    aim = (_as_torch(robot.data.root_pos_w)
                           + quat_apply(_as_torch(robot.data.root_quat_w), local))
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
                if step % hold == 0:                   # 정책 판단은 50 Hz 그대로
                    with torch.inference_mode():
                        action = policy(obs)
                with torch.inference_mode():
                    obs, _, _, _ = wrapped.step(action)
                if step < settle:
                    continue
                forces = torch.linalg.norm(contact.data.net_forces_w, dim=-1)
                touched = forces > 1.0
                at_policy_boundary = ((step - settle) % hold) == (hold - 1)
                for key, index in ids.items():
                    if not index:
                        continue
                    any_touch = touched[:, index].any(dim=1)
                    fine[key] |= any_touch
                    if at_policy_boundary:
                        coarse[key] |= any_touch
                # 어느 링크가 언제 얼마의 힘으로 (환경별 첫 접촉)
                hit_now = touched.any(dim=1).nonzero(as_tuple=False).flatten().tolist()
                for e in hit_now:
                    if first[e] is None:
                        b = int(torch.argmax(forces[e]))
                        first[e] = {"body": sensor[b], "t_s": round((step - settle) * step_dt, 4),
                                    "force_n": round(float(forces[e, b]), 2),
                                    "at_policy_boundary": bool(at_policy_boundary)}
                # 접근거리: 몸체 좌표에서 충돌체 **박스 표면**까지 (안이면 0)
                root_pos = _as_torch(robot.data.root_pos_w).tolist()
                root_quat = _as_torch(robot.data.root_quat_w).tolist()
                ball_pos = _as_torch(ball.data.root_pos_w).tolist()
                for e in range(n):
                    local_pt = f1.to_body_frame(root_pos[e], root_quat[e], ball_pos[e])
                    gap = max(f1.hit_collider_gap(local_pt) - f1.BALL_RADIUS_M, 0.0)
                    min_gap[e] = min(min_gap[e], gap)
            row = {"speed_m_s": speed, "n_envs": int(n), "flight_s": flight,
                   "fine": {k: int(v.sum()) for k, v in fine.items()},
                   "coarse": {k: int(v.sum()) for k, v in coarse.items()},
                   "geometric_reach": int(sum(1 for g in min_gap if g <= 1e-6)),
                   "min_gap_m": {"mean": round(sum(min_gap) / n, 4),
                                 "min": round(min(min_gap), 4),
                                 "max": round(max(min_gap), 4)},
                   "first_contacts": [x for x in first if x is not None][:8],
                   "n_no_contact": sum(1 for x in first if x is None)}
            rows.append(row)
            print(f"  {speed:>5.1f} m/s  fine(전신) {row['fine']['whole_body']}/{n} "
                  f"coarse(전신) {row['coarse']['whole_body']}/{n} "
                  f"기하 도달 {row['geometric_reach']}/{n} "
                  f"간격 평균 {row['min_gap_m']['mean']} m", flush=True)

        payload = {"stage": "f1_fine_contact", "setup": setup, "rows": rows,
                   "runtime_s": time.monotonic() - started,
                   "note": "[확실] 충돌체 중심을 정확히 겨눴다. 전 환경 피격이 기대값이다. "
                           "fine=물리 스텝마다, coarse=정책 스텝 경계에서만 읽은 결과."}
        Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                             default=str) + "\n", encoding="utf-8")
        env.close()
    print(f"[fine_contact] -> {args.out}")
    return 0


if __name__ == "__main__":
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
