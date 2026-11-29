"""F-3 환경 연기 시험: 환경이 돌아가고 지표가 말이 되는지 본다 (학습 없음).

세 가지 고정 정책으로 몇 에피소드씩 돌린다.
- `still`: 아무 명령도 내지 않는다 → 피격률이 1에 가까워야 한다
- `always`: 항상 횡걸음 → 공 없는 에피소드에서도 이동 비용을 낸다
- `on_alarm`: 경보가 있을 때만 횡걸음 → 정답 신호의 쓸모를 본다

    OMNI_KIT_ACCEPT_EULA=yes python scripts/f3_smoke.py --num_envs 64 --episodes 2
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def build(args, f1, f3, p1):
    """F-3 환경 설정 (물리 스텝·공·접촉 센서·명령 덮어쓰기 방지)."""
    from isaaclab_tasks.utils import resolve_task_config

    from scripts.f1_dodge import add_ball
    from scripts.p1_env_check import POLICIES, _apply_common

    task = POLICIES[args.policy]["task"]
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=True,
                                             overrides=[])
    setup = _apply_common(env_cfg, args, p1)
    setup["ball"] = add_ball(env_cfg, f1)
    usd = str(PROJECT_ROOT / "data/raw/isaac/g1/Robots/Unitree/G1" / f1.ASSET)
    env_cfg.scene.robot.spawn.usd_path = usd
    setup["usd_path"] = usd
    env_cfg.terminations.base_contact = None
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.commands.base_velocity.resampling_time_range = (1000.0, 1000.0)
    env_cfg.sim.dt = f3.PHYSICS_DT_S
    # 폐루프 시각 입력을 E0 자극 계약(단일 물체 + 매끄러운 배경)에 맞춘다:
    # 가까운 지면 질감이 인코더의 평면 배경 가정을 깨서(잔차 0.10~0.18) 지면을 물체로
    # 잡았다. 실내 평평한 바닥을 상정해 **단색 재질**로 바꾼다.
    if getattr(args, "plain_floor", True):
        import isaaclab.sim as sim_utils
        from isaaclab.assets import AssetBaseCfg

        env_cfg.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.45, 0.45, 0.45), roughness=0.9, metallic=0.0)
        # 기본 장면은 **태양이 있는 HDR 하늘**(kloofendal_..._puresky_4k.hdr)을 쓴다.
        # 태양이 바닥에 그림자를 드리우고 하늘 질감이 상단을 채워 인코더의 매끄러운 배경
        # 가정을 깬다. 실내 확산 조명을 상정해 **텍스처 없는 균일 돔**으로 바꾼다.
        env_cfg.scene.sky_light = AssetBaseCfg(
            prim_path="/World/skyLight",
            spawn=sim_utils.DomeLightCfg(intensity=1500.0, color=(1.0, 1.0, 1.0)))
    # 이웃 로봇을 시야에서 빼기 위해 간격을 벌린다 (D107)
    env_cfg.scene.env_spacing = float(getattr(args, 'env_spacing', None)
                                      or f3.ENV_SPACING_M)
    env_cfg.decimation = 1
    env_cfg.episode_length_s = 1000.0        # 에피소드는 F-3 환경이 직접 관리한다
    setup["f3"] = f3.settings_dump()
    return task, env_cfg, agent_cfg, setup


def main(argv=None) -> int:
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="F-3 환경 연기 시험")
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--speed", type=float, default=None)
    parser.add_argument("--distance", type=float, default=None)
    parser.add_argument("--env_spacing", type=float, default=None)
    parser.add_argument("--textured_floor", action="store_true",
                        help="지면 재질을 원래대로 둔다 (기본은 단색)")
    parser.add_argument("--policy", default="rough")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--mass_randomisation", default="on")
    parser.add_argument("--heading", default="off")
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--seconds", type=float, default=1000.0)
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "f3_smoke.json"))
    add_launcher_args(parser)
    args = parser.parse_args(argv)
    args.plain_floor = not args.textured_floor

    from scripts import f1_logic as f1
    from scripts import f3_logic as f3
    from scripts import p1_logic as p1
    from scripts.p1_env_check import POLICIES

    task, env_cfg, agent_cfg, setup = build(args, f1, f3, p1)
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

        from scripts.f3_env import SIGNALS, DodgeVecEnv

        env = gym.make(task, cfg=env_cfg)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        runner = create_rsl_rl_runner(wrapped, agent_cfg)
        checkpoint = p1.resolve_checkpoint(args.checkpoint, POLICIES[args.policy]["checkpoint"])
        runner.load(str(checkpoint))
        low_level = runner.get_inference_policy(device=wrapped.unwrapped.device)
        setup["checkpoint"] = str(checkpoint)

        for name in ("still", "always", "on_alarm"):
            dodge = DodgeVecEnv(wrapped, low_level, SIGNALS["oracle"], seed=args.seed,
                                speed_m_s=args.speed or f3.TRAIN_SPEED_M_S,
                                distance_m=args.distance or f3.LAUNCH_DISTANCE_M)
            obs, _ = dodge.reset()
            logs = []
            for _ in range(args.episodes * dodge.max_episode_length):
                policy_obs = obs["policy"]
                action = torch.zeros((dodge.num_envs, dodge.num_actions), device=dodge.device)
                if name == "always":
                    action[:, 1] = 1.0
                elif name == "on_alarm":
                    action[:, 1] = policy_obs[:, 0]        # 경보가 1이면 횡걸음
                obs, reward, done, extras = dodge.step(action)
                if bool(done.any()) and extras["log"]:
                    logs.append({**extras["log"], "reward_mean": float(reward[done].mean())})
            row = {"policy": name, "speed_m_s": dodge.speed,
                   "distance_m": dodge.distance, "flight_s": round(dodge.flight, 3),
                   "reactive_budget_s": round(f3.reactive_budget_s(dodge.speed,
                                                                   dodge.distance), 3),
                   "n_envs": dodge.num_envs,
                   "episode_steps": dodge.max_episode_length, "logs": logs}
            if logs:
                row["mean"] = {k: round(sum(d[k] for d in logs) / len(logs), 4)
                               for k in logs[0]}
            rows.append(row)
            print(f"  {name:>9s} ({dodge.speed:.0f} m/s @ {dodge.distance:.0f} m, "
                  f"비행 {dodge.flight:.2f} s): " + (", ".join(f"{k.split('/')[-1]} {v}"
                                                 for k, v in row["mean"].items())
                                       if logs else "에피소드 완료 없음"), flush=True)
        Path(args.out).write_text(json.dumps(
            {"stage": "f3_smoke", "setup": setup, "rows": rows,
             "runtime_s": time.monotonic() - started}, indent=1, ensure_ascii=False,
            default=str) + "\n", encoding="utf-8")
        env.close()
    return 0


if __name__ == "__main__":
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
