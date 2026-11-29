"""접촉 센서 감사: 집계 센서(`net_forces_w`)가 공 접촉을 빠뜨리나.

안전 지표 "공 이외 접촉"은 집계 센서를 쓴다(`net − ball > 1 N`). 그런데 진단에서 공이
`torso_link`를 때린 환경이 26~32/64인데 집계 쪽은 11~16이었다. 원인을 가린다:

- **누락**이면: 공만 닿는 바디(`head_link`)에서도 집계가 0인 순간이 있다
- **벡터 합**이면: 집계는 모든 접촉의 **합**이라 서로 상쇄될 수 있다 - 공만 닿는 바디에서는
  집계 ≈ 공이어야 한다

세 센서를 같은 바디에 걸어 같은 스텝에서 비교한다: 집계 · 공 필터 · 지면 필터.
(`max_contact_data_count_per_prim`은 Newton 백엔드에서 **지원되지 않는다** - 설정하면
경고와 함께 무시된다: `isaaclab_newton/sensors/contact_sensor/contact_sensor_cfg.py:43`)

    OMNI_KIT_ACCEPT_EULA=yes python scripts/f1_contact_audit.py --num_envs 16
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

SETTLE_S = 3.0
TOL_N = 1.0
#: 임계값 근처의 깜빡임을 가려내기 위한 여유. 1 N 경계에서 두 센서 값이 미세하게 달라
#: 서로 번갈아 "안 보인다"가 되는 것은 손실이 아니다.
STRONG_N = 10.0


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="접촉 센서 감사")
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--speed", type=float, default=10.0)
    parser.add_argument("--policy", default="rough")
    parser.add_argument("--mass_randomisation", default="on")
    parser.add_argument("--heading", default="off")
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--physics_dt", type=float, default=None)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "f1_contact_audit.json"))
    add_launcher_args(parser)
    args = parser.parse_args(argv)

    from isaaclab_tasks.utils import resolve_task_config

    from scripts import f1_logic as f1
    from scripts import p1_logic as p1
    from scripts.f1_dodge import add_ball, ball_force_norms, _as_torch
    from scripts.p1_env_check import POLICIES, _apply_common

    task = POLICIES[args.policy]["task"]
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=True,
                                             overrides=[])
    setup = _apply_common(env_cfg, args, p1)
    setup["ball"] = add_ball(env_cfg, f1)
    setup["ground_sensor"] = {"filter_shape": f1.GROUND_SHAPE,
                              "note": "add_ball이 함께 만든다 (D82)"}
    usd_path = str(PROJECT_ROOT / "data/raw/isaac/g1/Robots/Unitree/G1" / f1.ASSET)
    env_cfg.scene.robot.spawn.usd_path = usd_path
    setup["usd_path"] = usd_path
    env_cfg.terminations.base_contact = None
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.commands.base_velocity.resampling_time_range = (1000.0, 1000.0)
    policy_dt = env_cfg.decimation * env_cfg.sim.dt
    env_cfg.sim.dt = float(args.physics_dt or f1.PHYSICS_DT_S)
    hold = f1.physics_steps_per_decision(policy_dt, env_cfg.sim.dt)
    env_cfg.decimation = 1
    env_cfg.episode_length_s = max(float(env_cfg.episode_length_s), 10.0)
    setup["physics_dt_s"] = float(env_cfg.sim.dt)
    setup["checkpoint"] = str(p1.resolve_checkpoint(
        args.checkpoint, POLICIES[args.policy]["checkpoint"]))

    started = time.monotonic()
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
        runner.load(setup["checkpoint"])
        policy = runner.get_inference_policy(device=wrapped.unwrapped.device)

        u = wrapped.unwrapped
        robot, ball = u.scene["robot"], u.scene["ball"]
        aggregate, ball_contact = u.scene["contact_forces"], u.scene["ball_contact"]
        ground_contact = u.scene["ground_contact"]
        agg_names = list(aggregate.body_names)
        ball_names = list(ball_contact.body_names)
        ground_names = list(ground_contact.body_names)
        setup["sensor_body_order_matches"] = (agg_names == ball_names == ground_names)
        watch = [b for b in ("torso_link", "head_link", "pelvis") if b in ball_names]
        step_dt = float(u.step_dt)
        settle = int(round(SETTLE_S / step_dt))
        flight = f1.flight_time(args.speed)
        steps = settle + int(round((flight + 0.6) / step_dt))
        n, dev = u.num_envs, u.device

        counts = {b: {"ball_events": 0, "aggregate_also": 0, "aggregate_missing": 0,
                      "ground_events": 0} for b in watch}
        samples = []
        # 누락 점검: **서 있는 동안 발은 항상 지면에 닿아 있어야 한다**.
        feet = [b for b in ground_names if b.endswith("ankle_roll_link")]
        feet_ids = [ground_names.index(b) for b in feet]
        standing = {"steps": 0, "env_steps": 0, "with_ground": 0, "both_feet": 0,
                    "aggregate_only": 0, "ground_only": 0, "both_sensors": 0,
                    "aggregate_only_strong": 0, "ground_only_strong": 0}
        ever_ground = None      # 환경별로 "서기 창 안에 한 번이라도 지면 접촉"
        wrapped.reset()
        obs = wrapped.get_observations()
        action = None
        for step in range(steps):
            if step == settle:
                local = torch.zeros((n, 3), device=dev)
                local[:, 2] = f1.HIT_COLLIDERS[0]["centre_z"]
                aim = (_as_torch(robot.data.root_pos_w)
                       + quat_apply(_as_torch(robot.data.root_quat_w), local))
                vx, vy = f1.launch_velocity(0.0, args.speed)
                state = ball.data.default_root_state.clone()
                state[:, 0] = aim[:, 0] + f1.LAUNCH_DISTANCE_M
                state[:, 1] = aim[:, 1]
                state[:, 2] = aim[:, 2]
                state[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev)
                state[:, 7], state[:, 8] = vx, vy
                state[:, 9] = 0.5 * 9.81 * flight
                state[:, 10:13] = 0.0
                ball.write_root_state_to_sim(state)
            if step % hold == 0:
                with torch.inference_mode():
                    action = policy(obs)
            with torch.inference_mode():
                obs, _, _, _ = wrapped.step(action)
            if settle - int(round(1.0 / step_dt)) <= step < settle and feet_ids:
                # 공은 아직 50 m 밖이다. 지면 필터 센서가 발 접촉을 빠뜨리는지 본다.
                gf = torch.linalg.norm(
                    _as_torch(ground_contact.data.force_matrix_w), dim=-1).amax(dim=-1)
                touching = (gf[:, feet_ids] > TOL_N)
                standing["steps"] += 1
                standing["env_steps"] += n
                standing["with_ground"] += int(touching.any(dim=1).sum())
                standing["both_feet"] += int(touching.all(dim=1).sum())
                # 두 센서를 같은 발·같은 스텝에서 맞대 본다. 거른 센서가 집계 센서가 본
                # 접촉을 놓치는 일이 있으면 `aggregate_only`가 올라간다.
                agg_feet = torch.linalg.norm(aggregate.data.net_forces_w, dim=-1)[
                    :, [agg_names.index(b) for b in feet]] > TOL_N
                standing["aggregate_only"] += int((agg_feet & ~touching).sum())
                standing["ground_only"] += int((touching & ~agg_feet).sum())
                standing["both_sensors"] += int((agg_feet & touching).sum())
                # 여유를 둔 비교: 한쪽이 10 N 넘게 보는데 다른 쪽이 1 N 이하인가
                agg_norm = torch.linalg.norm(aggregate.data.net_forces_w, dim=-1)[
                    :, [agg_names.index(b) for b in feet]]
                gf_feet = gf[:, feet_ids]
                standing["aggregate_only_strong"] += int(
                    ((agg_norm > STRONG_N) & (gf_feet <= TOL_N)).sum())
                standing["ground_only_strong"] += int(
                    ((gf_feet > STRONG_N) & (agg_norm <= TOL_N)).sum())
                # 지표가 실제로 쓰는 단위: 에피소드 안에 **한 번이라도** 접촉했는가
                any_now = touching.any(dim=1)
                ever_ground = any_now if ever_ground is None else (ever_ground | any_now)
            if step < settle:
                continue
            net = torch.linalg.norm(aggregate.data.net_forces_w, dim=-1)
            net_vec = _as_torch(aggregate.data.net_forces_w)
            ball_n = ball_force_norms(ball_contact, torch)
            ball_vec = torch.linalg.norm(
                _as_torch(ball_contact.data.force_matrix_w), dim=-1).amax(dim=-1)
            ground_n = torch.linalg.norm(
                _as_torch(ground_contact.data.force_matrix_w), dim=-1).amax(dim=-1)
            for body in watch:
                i_a, i_b, i_g = agg_names.index(body), ball_names.index(body), \
                    ground_names.index(body)
                hits = (ball_n[:, i_b] > TOL_N).nonzero(as_tuple=False).flatten().tolist()
                counts[body]["ball_events"] += len(hits)
                counts[body]["ground_events"] += int((ground_n[:, i_g] > TOL_N).sum())
                for e in hits:
                    if float(net[e, i_a]) > TOL_N:
                        counts[body]["aggregate_also"] += 1
                    else:
                        counts[body]["aggregate_missing"] += 1
                        if len(samples) < 12:
                            samples.append({
                                "body": body, "env": int(e),
                                "t_s": round((step - settle) * step_dt, 4),
                                "ball_n": round(float(ball_n[e, i_b]), 2),
                                "aggregate_n": round(float(net[e, i_a]), 4),
                                "aggregate_vec": [round(float(v), 3) for v in net_vec[e, i_a]],
                                "ground_n": round(float(ground_n[e, i_g]), 2),
                            })
                assert float(ball_vec[e, i_b]) >= 0.0 if hits else True
        payload = {"stage": "f1_contact_audit", "setup": setup, "speed_m_s": args.speed,
                   "tolerance_n": TOL_N, "strong_n": STRONG_N, "counts": counts,
                   "aggregate_missing_examples": samples,
                   "standing_ground_check": {
                       **standing, "feet": feet,
                       "envs_with_ground_ever": (int(ever_ground.sum())
                                                 if ever_ground is not None else None),
                       "n_envs": int(n),
                       "fraction_with_ground": (round(standing["with_ground"]
                                                      / standing["env_steps"], 4)
                                                if standing["env_steps"] else None),
                       "fraction_both_feet": (round(standing["both_feet"]
                                                    / standing["env_steps"], 4)
                                              if standing["env_steps"] else None),
                       "note": "서 있는 동안(공은 50 m 밖) 지면 필터 센서가 발 접촉을 "
                               "보고하는 비율. 누락이 없으면 1.0에 가까워야 한다"},
                   "runtime_s": time.monotonic() - started,
                   "note": "ball_events = 공 필터가 1 N 넘게 보고한 (환경, 스텝) 수. "
                           "aggregate_missing = 그 순간 집계 센서가 1 N 이하였던 수."}
        Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                             default=str) + "\n", encoding="utf-8")
        print(f"  서기 중 지면 접촉: 한 발 이상 "
              f"{payload['standing_ground_check']['fraction_with_ground']} · 양발 "
              f"{payload['standing_ground_check']['fraction_both_feet']}", flush=True)
        for body, c in counts.items():
            print(f"  {body:>12s}: 공 접촉 {c['ball_events']:>4d} | 집계도 봄 "
                  f"{c['aggregate_also']:>4d} | 집계 누락 {c['aggregate_missing']:>4d} | "
                  f"지면 접촉 {c['ground_events']:>5d}", flush=True)
        env.close()
    print(f"[contact_audit] -> {args.out}")
    return 0


if __name__ == "__main__":
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
