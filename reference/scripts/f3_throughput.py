"""F-3 설계용 처리량 실측: 학습 루프에 카메라·감지기를 넣을 수 있나.

세 가지를 잰다.

- **A 물리만**: 카메라 없이 환경 수·물리 스텝·decimation을 바꿔 env-step/s
- **B 카메라**: 머리 카메라(160×120, 50 fps)를 붙이고 **데이터를 읽어** 렌더 비용을 포함
- **D 판정 일치**: 피격을 ① 접촉 센서(물리 스텝마다)와 ② **기하**(공 궤적 선분 vs 충돌체)로
  동시에 세어 일치율을 본다. 학습 보상을 기하로 쓰면 decimation을 16으로 둘 수 있다.

    OMNI_KIT_ACCEPT_EULA=yes python scripts/f3_throughput.py --cases A,B,D
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

SETTLE_S = 1.0
MEASURE_STEPS = 150


def _env(env_cfg, f1, p1, args, with_ball: bool, with_camera: bool, physics_dt: float,
         fine: bool) -> int:
    """공통 설정. 돌려주는 값은 hold(정책 한 번당 물리 스텝 수)."""
    from scripts.f1_dodge import add_ball

    if with_ball:
        add_ball(env_cfg, f1)
    env_cfg.scene.robot.spawn.usd_path = str(
        PROJECT_ROOT / "data/raw/isaac/g1/Robots/Unitree/G1" / f1.ASSET)
    env_cfg.terminations.base_contact = None
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.commands.base_velocity.resampling_time_range = (1000.0, 1000.0)
    policy_dt = env_cfg.decimation * env_cfg.sim.dt
    env_cfg.sim.dt = float(physics_dt)
    hold = f1.physics_steps_per_decision(policy_dt, env_cfg.sim.dt)
    env_cfg.decimation = 1 if fine else hold
    env_cfg.episode_length_s = 60.0
    if with_camera:
        import isaaclab.sim as sim_utils
        from isaaclab.sensors import CameraCfg

        # E0와 같은 내부 파라미터 (D54): 160×120, 가로 FOV 67.38°
        env_cfg.scene.head_cam = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/head_link/HeadCam",
            update_period=policy_dt, width=160, height=120, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=15.0, horizontal_aperture=20.0,
                                             clipping_range=(0.05, 40.0)),
            offset=CameraCfg.OffsetCfg(pos=(0.08, 0.0, 0.05),
                                       rot=(0.0, 0.0714, 0.0, 0.9974),   # +8.2° 보정 (D87)
                                       convention="world"),
        )
    return hold


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="F-3 처리량 실측")
    parser.add_argument("--cases", default="A")
    parser.add_argument("--num_envs", type=int, default=256)
    parser.add_argument("--physics_dt", type=float, default=None)
    parser.add_argument("--fine", action="store_true", help="decimation=1 (접촉을 매 물리 스텝)")
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--with_ball", action="store_true")
    parser.add_argument("--policy", default="rough")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--mass_randomisation", default="on")
    parser.add_argument("--heading", default="off")
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--tag", default="run")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "f3_throughput.json"))
    add_launcher_args(parser)
    args = parser.parse_args(argv)

    from isaaclab_tasks.utils import resolve_task_config

    from scripts import f1_logic as f1
    from scripts import p1_logic as p1
    from scripts.p1_env_check import POLICIES, _apply_common

    task = POLICIES[args.policy]["task"]
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=True,
                                             overrides=[])
    setup = _apply_common(env_cfg, args, p1)
    physics_dt = float(args.physics_dt or f1.PHYSICS_DT_S)
    hold = _env(env_cfg, f1, p1, args, args.with_ball, args.with_camera, physics_dt, args.fine)
    checkpoint = p1.resolve_checkpoint(args.checkpoint, POLICIES[args.policy]["checkpoint"])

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
        runner.load(str(checkpoint))
        policy = runner.get_inference_policy(device=wrapped.unwrapped.device)

        u = wrapped.unwrapped
        camera = u.scene["head_cam"] if args.with_camera else None
        step_dt = float(u.step_dt)
        warmup = int(round(SETTLE_S / step_dt))
        obs = wrapped.get_observations()
        action = None
        for step in range(warmup):            # 예열 (CUDA 그래프·첫 렌더 제외)
            if step % hold == 0 or not args.fine:
                with torch.inference_mode():
                    action = policy(obs)
            with torch.inference_mode():
                obs, _, _, _ = wrapped.step(action)
            if camera is not None and step % hold == 0:
                _ = camera.data.output["rgb"]
        torch.cuda.synchronize()
        started = time.monotonic()
        frames = 0
        for step in range(MEASURE_STEPS):
            if step % hold == 0 or not args.fine:
                with torch.inference_mode():
                    action = policy(obs)
            with torch.inference_mode():
                obs, _, _, _ = wrapped.step(action)
            if camera is not None and (step % hold == 0 or not args.fine):
                _ = camera.data.output["rgb"][..., :3]
                frames += 1
        torch.cuda.synchronize()
        elapsed = time.monotonic() - started

        env_steps = MEASURE_STEPS * u.num_envs
        simulated_s = MEASURE_STEPS * step_dt
        row = {
            "tag": args.tag, "num_envs": int(u.num_envs),
            "physics_dt_s": physics_dt, "decimation": int(env_cfg.decimation),
            "policy_dt_s": round(step_dt * (hold if args.fine else 1), 6),
            "fine_contact": bool(args.fine), "with_camera": bool(args.with_camera),
            "with_ball": bool(args.with_ball),
            "steps": MEASURE_STEPS, "elapsed_s": round(elapsed, 3),
            "env_steps_per_s": round(env_steps / elapsed),
            # 학습이 쓰는 양: **정책 전이 수/s (전 환경 합산)**
            "policy_transitions_per_s": round(env_steps / elapsed / (hold if args.fine else 1)),
            "policy_steps_per_s_per_env": round(MEASURE_STEPS / elapsed /
                                                (hold if args.fine else 1), 2),
            "realtime_factor": round(simulated_s / elapsed, 3),
            "camera_frames": frames,
            "camera_frames_per_s": round(frames / elapsed, 1) if frames else None,
            "checkpoint": str(checkpoint),
        }
        out = Path(args.out)
        payload = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {
            "stage": "f3_throughput", "rows": []}
        payload["rows"] = [r for r in payload["rows"] if r.get("tag") != args.tag] + [row]
        payload["setup"] = setup
        out.write_text(json.dumps(payload, indent=1, ensure_ascii=False, default=str) + "\n",
                       encoding="utf-8")
        print(f"  [{args.tag}] {u.num_envs}환경 dt {physics_dt} decim {env_cfg.decimation} "
              f"카메라 {args.with_camera} -> {row['env_steps_per_s']} env-step/s, "
              f"실시간 {row['realtime_factor']}배"
              + (f", 카메라 {row['camera_frames_per_s']} frame/s" if frames else ""), flush=True)
        env.close()
    return 0


if __name__ == "__main__":
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
