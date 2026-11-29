"""지시 3: **방향 정보가 값이 있는가** (학습 없이, 정답 신호로).

조준점을 몸 중심에서 좌우로 0.10~0.20 m 밀어 두고(`f3_logic.AIM_LATERAL_RANGE_M`),
정답으로 **공이 오는 쪽**을 알려준 뒤 네 고정 정책의 회피율을 비교한다.

- `away`   : 공 반대쪽으로 횡걸음
- `same`   : 공과 같은 쪽으로 횡걸음
- `forward`: 전진
- `random` : 좌우 무작위 (방향 정보를 쓰지 않는다)
- `still`  : 가만히 (바닥)

`away`가 구간 비중첩으로 높은 조건이 **하나라도** 있어야 방향 성분이 의미 있다.

    OMNI_KIT_ACCEPT_EULA=yes python scripts/f3_direction_value.py --speeds 5,10
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

#: `away`/`same`은 **맞을 쪽(조준 오프셋)** 기준, `away_bearing`은 **방위** 기준이다 (D110)
POLICIES_TO_TEST = ("still", "away", "same", "away_bearing", "forward", "random")


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="방향 정보의 가치 (정답 신호)")
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--speeds", default="5,10")
    parser.add_argument("--coupling", default="independent,coincide",
                        help="방위와 맞을 쪽의 관계 (D110)")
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
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports"
                                             / "f3_direction_value.json"))
    add_launcher_args(parser)
    args = parser.parse_args(argv)
    args.plain_floor = not args.textured_floor

    import numpy as np

    from scripts import f1_logic as f1
    from scripts import f3_logic as f3
    from scripts import p1_logic as p1
    from scripts.f3_smoke import build
    from scripts.p1_env_check import POLICIES

    speeds = [float(x) for x in args.speeds.split(",")]
    task, env_cfg, agent_cfg, setup = build(args, f1, f3, p1)
    setup["aim_lateral_range_m"] = list(f3.AIM_LATERAL_RANGE_M)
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
        rng = np.random.default_rng(args.seed)

        for coupling in [c for c in args.coupling.split(",") if c]:
         for speed in speeds:
            for name in POLICIES_TO_TEST:
                dodge = DodgeVecEnv(wrapped, low_level, SIGNALS["oracle"], seed=args.seed,
                                    speed_m_s=speed,
                                    distance_m=args.distance or f3.LAUNCH_DISTANCE_M,
                                    aim_lateral=True, coupling=coupling)
                obs, _ = dodge.reset()
                hits, n_ball, falls = 0, 0, 0
                # `random`은 **에피소드마다 한 번** 쪽을 뽑는다. 매 스텝 다시 뽑으면
                # 좌우로 진동만 하고 비켜나지 못한다 (첫 측정에서 0.071로 나온 원인).
                episode_side = torch.where(
                    torch.rand(dodge.num_envs, device=dodge.device) < 0.5,
                    torch.ones(dodge.num_envs, device=dodge.device),
                    -torch.ones(dodge.num_envs, device=dodge.device))
                for _ in range(args.episodes * dodge.max_episode_length):
                    alarm = obs["policy"][:, 0]
                    side = torch.sign(dodge.aim_dy)
                    action = torch.zeros((dodge.num_envs, 3), device=dodge.device)
                    for e in range(dodge.num_envs):
                        if float(alarm[e]) <= 0.0:
                            continue            # 경보가 없으면 움직이지 않는다
                        if name == "random":
                            use, policy = float(episode_side[e]), "away"
                        elif name == "away_bearing":
                            # 방위 부호 기준으로 반대쪽 (감지기가 읽는 양)
                            b = float(dodge.bearing[e])
                            use = 1.0 if b > 0 else (-1.0 if b < 0 else 0.0)
                            policy = "away"
                        else:
                            use, policy = float(side[e]), name
                        vx, vy, yaw = f3.side_command(policy, use)
                        action[e, 0], action[e, 1], action[e, 2] = vx, vy, yaw
                    obs, reward, done, extras = dodge.step(action)
                    ep = extras.get("episode_records")
                    if ep:
                        # 에피소드가 끝나면 random의 쪽도 다시 뽑는다
                        for e in ep["env_ids"]:
                            episode_side[e] = 1.0 if rng.random() < 0.5 else -1.0      # 리셋 전에 내보낸 결과를 쓴다 (버퍼를 직접 읽으면 안 된다)
                        for has_ball, hit, fell in zip(ep["has_ball"], ep["hit"], ep["fell"]):
                            if not has_ball:
                                continue
                            n_ball += 1
                            hits += int(bool(hit))
                            falls += int(bool(fell))
                row = {"speed_m_s": speed, "coupling": coupling,
                       "policy": name, "n_ball_episodes": n_ball,
                       "n_hit": hits, "avoid_rate": round(1 - hits / max(1, n_ball), 4),
                       "ci95_avoid": [round(1 - x, 4) for x in
                                      reversed(f1._wilson(hits, max(1, n_ball)))],
                       "fall_rate": round(falls / max(1, n_ball), 4),
                       "distance_m": dodge.distance, "flight_s": round(dodge.flight, 3)}
                rows.append(row)
                print(f"  [{coupling:>11s}] {speed:>4.0f} m/s {name:>12s}: "
                      f"회피 {row['avoid_rate']:.3f} "
                      f"{row['ci95_avoid']} (공 {n_ball}건)", flush=True)

        # 판정: away가 다른 정책들과 구간 비중첩으로 높은가
        verdicts = []
        for coupling in [c for c in args.coupling.split(",") if c]:
          for speed in speeds:
            by = {r["policy"]: r for r in rows
                  if r["speed_m_s"] == speed and r["coupling"] == coupling}
            if "away" not in by:
                continue
            away = by["away"]
            for other in ("same", "away_bearing", "forward", "random", "still"):
                o = by[other]
                overlap = not (away["ci95_avoid"][0] > o["ci95_avoid"][1]
                               or o["ci95_avoid"][0] > away["ci95_avoid"][1])
                verdicts.append({"speed_m_s": speed, "coupling": coupling, "vs": other,
                                 "gain": round(away["avoid_rate"] - o["avoid_rate"], 4),
                                 "overlap": overlap,
                                 "away_higher_nonoverlapping": bool(
                                     away["avoid_rate"] > o["avoid_rate"] and not overlap)})
        payload = {"stage": "f3_direction_value", "setup": setup, "rows": rows,
                   "coupling_note": "away/same은 맞을 쪽(조준 오프셋) 기준, away_bearing은 "
                                    "방위 기준이다. independent에서는 두 부호가 독립으로 "
                                    "뽑히고 coincide에서는 같다 (D110)",
                   "verdicts": verdicts,
                   "direction_matters": any(v["away_higher_nonoverlapping"]
                                            for v in verdicts if v["vs"] in
                                            ("same", "random")),
                   "runtime_s": time.monotonic() - started,
                   "note": "정답으로 공이 오는 쪽을 알려준 뒤 네 고정 정책을 비교했다. "
                           "away가 same·random보다 구간 비중첩으로 높아야 방향 성분이 의미 있다"}
        Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                             default=str) + "\n", encoding="utf-8")
        for v in verdicts:
            print(f"  [{v['coupling']:>11s}] {v['speed_m_s']:>4.0f} m/s "
                  f"away vs {v['vs']:>12s}: "
                  f"이득 {v['gain']:+.3f} 겹침 {'예' if v['overlap'] else '아니오'}", flush=True)
        print(f"방향 성분이 의미 있나: {'예' if payload['direction_matters'] else '아니오'}")
        env.close()
    return 0


if __name__ == "__main__":
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
