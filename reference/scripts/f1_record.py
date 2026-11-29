"""F-1 대표 장면 mp4 녹화 (화면 없음). 조건 하나 = 영상 몇 개.

사전 등록대로 **동작별·속도별 1개씩** 녹화한다(`docs/plan_dodge.md` 5-6). 측정은
`f1_dodge.py`와 같은 함수를 쓰므로 영상과 숫자가 같은 코드에서 나온다.

    OMNI_KIT_ACCEPT_EULA=yes python scripts/f1_record.py --speed 10 --action A --lead 0.4
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

VIDEO_DIR = PROJECT_ROOT / "reports" / "video" / "f1"
VIDEO_FPS = 25


def main(argv=None) -> int:
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="F-1 장면 녹화 (화면 없음)")
    parser.add_argument("--num_envs", type=int, default=4)
    parser.add_argument("--speed", type=float, required=True)
    parser.add_argument("--bearing", type=float, default=0.0)
    parser.add_argument("--action", default="none")
    parser.add_argument("--lead", type=float, default=0.4)
    parser.add_argument("--policy", default="rough")
    parser.add_argument("--mass_randomisation", default="on")
    parser.add_argument("--heading", default="off")
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--physics_dt", type=float, default=None)
    parser.add_argument("--out", default=None)
    add_launcher_args(parser)
    args = parser.parse_args(argv)

    import imageio.v2 as imageio
    from isaaclab_tasks.utils import resolve_task_config

    from scripts import f1_logic as f1
    from scripts import p1_logic as p1
    from scripts.f1_dodge import add_ball, one_condition
    from scripts.p1_env_check import POLICIES, _apply_common
    from scripts.p1_record import EYE_OFFSET, LOOK_OFFSET, add_chase_camera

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
    policy_dt = env_cfg.decimation * env_cfg.sim.dt
    env_cfg.sim.dt = float(args.physics_dt or f1.PHYSICS_DT_S)      # D71
    env_cfg.decimation = f1.physics_steps_per_decision(policy_dt, env_cfg.sim.dt)
    hold = f1.physics_steps_per_decision(policy_dt, env_cfg.sim.dt)
    env_cfg.decimation = 1
    env_cfg.episode_length_s = max(float(env_cfg.episode_length_s), 10.0)
    # 카메라는 정책 주기(50 fps)로만 갱신한다 - 물리 스텝마다 렌더하면 느리다
    setup["camera"] = add_chase_camera(env_cfg, update_period=policy_dt)
    setup["physics_dt_s"] = float(env_cfg.sim.dt)

    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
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
        runner.load(str(POLICIES[args.policy]["checkpoint"]))
        policy = runner.get_inference_policy(device=wrapped.unwrapped.device)

        u = wrapped.unwrapped
        robot, camera = u.scene["robot"], u.scene["chase_cam"]
        eye = torch.tensor(EYE_OFFSET, device=u.device)
        look = torch.tensor(LOOK_OFFSET, device=u.device)
        tag = (f"{args.action}_{args.speed:.0f}ms_{args.bearing:+.0f}deg"
               f"{'' if args.action == 'none' else f'_lead{args.lead:.1f}'}")
        paths = {i: VIDEO_DIR / f".tmp_{tag}_env{i:02d}.mp4" for i in range(u.num_envs)}
        writers = {i: imageio.get_writer(str(p), fps=VIDEO_FPS, macro_block_size=1)
                   for i, p in paths.items()}
        every = hold * 2                    # 50 Hz 정책 -> 25 fps 영상

        def recorder(step: int) -> None:
            root = robot.data.root_pos_w
            camera.set_world_poses_from_view(root + eye, root + look)
            if step % every == 0:
                frame = camera.data.output["rgb"][..., :3].to(torch.uint8).cpu().numpy()
                for index, writer in writers.items():
                    writer.append_data(frame[index])

        row = one_condition(wrapped, policy, args.bearing, args.speed, args.action,
                            args.lead, f1, hold, recorder=recorder)
        for writer in writers.values():
            writer.close()
        finals = {}
        for index, path in paths.items():
            label = "hit" if row["hit_env_ids"] and index in row["hit_env_ids"] else "avoided"
            final = VIDEO_DIR / f"{tag}_env{index:02d}_{label}.mp4"
            path.rename(final)
            finals[index] = final
        payload = {"stage": "f1_record", "setup": setup, "row": row,
                   "videos": [{"env": i, "path": str(p.relative_to(PROJECT_ROOT)),
                               "bytes": p.stat().st_size if p.exists() else None}
                              for i, p in sorted(finals.items())],
                   "runtime_s": time.monotonic() - started}
        out = Path(args.out or (PROJECT_ROOT / "reports" / f"f1_record_{tag}.json"))
        out.write_text(json.dumps(payload, indent=1, ensure_ascii=False, default=str) + "\n",
                       encoding="utf-8")
        env.close()
    print(f"[f1_record] {tag} -> {VIDEO_DIR}")
    return 0


if __name__ == "__main__":
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
