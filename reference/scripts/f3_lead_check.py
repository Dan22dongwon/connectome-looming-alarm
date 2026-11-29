"""D131: 투수 선행 조준을 **학습 없이** 고정 정책 네 가지로 확인한다.

관문 1차에서 학습된 "상시 이동"이 0.873~0.950을 피했다. 조준점이 **발사 순간 위치**
라서 발사 뒤 계속 움직이면 그 자리에서 벗어나는 꼼수가 성립했기 때문이다(D130 진단).
선행 조준은 비행 시간 뒤 있을 곳을 겨누므로 그 꼼수를 없애야 한다.

고정 정책 네 가지 (학습 없음):

    still      가만히
    lateral    상시 횡이동 (일정 방향)
    zigzag     상시 지그재그 (0.4 s 주기 `[추정]`)
    on_alarm   정답 경보가 오면 **방위 반대쪽** 최대 횡속도

목표(D131): `lateral`·`zigzag`가 크게 떨어지고 `on_alarm`이 높게 남는 설정. 선행 조준을
끈 경우도 같은 시드로 함께 돌려 **차이가 선행 조준에서 온 것임**을 보인다. 조준 노이즈
(투수 정확도)는 여러 수준을 쓸어 이 단계에서 정한다.

    OMNI_KIT_ACCEPT_EULA=yes python scripts/f3_lead_check.py \
        --num_envs 128 --episodes 4 --noise 0,0.05,0.10
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def summarise(records: list[dict]) -> dict:
    """회피율과 구간. 실패는 분모에 남긴다 (규칙 5)."""
    import numpy as np

    from src.eval.decoder import rate_with_ci

    from scripts import f3_logic as f3

    ball = [r for r in records if r["has_ball"]]
    avoided = sum(1 for r in ball if not r["hit"])
    # 보상은 순수 함수로 다시 계산한다 (환경이 에피소드 끝에 주는 값과 같은 식)
    rewards = [f3.reward(bool(r["has_ball"]), bool(r["hit"]), bool(r["fell"]),
                         float(r["command_sum"])) for r in records]
    out = {"n_episodes": len(records), "n_ball": len(ball),
           "n_null": len(records) - len(ball)}
    out.update(rate_with_ci(avoided, len(ball)) if ball else
               {"n": 0, "k": 0, "rate": None, "ci95": [None, None]})
    out["avoid_rate"] = out.pop("rate")
    out["fall_rate"] = (round(sum(1 for r in records if r["fell"]) / len(records), 4)
                        if records else None)
    out["command_sum_mean"] = (round(float(np.mean([r["command_sum"] for r in records])), 2)
                               if records else None)
    out["reward_mean"] = round(float(np.mean(rewards)), 4) if rewards else None
    out["reward_mean_ball"] = (round(float(np.mean(
        [r for r, rec in zip(rewards, records) if rec["has_ball"]])), 4) if ball else None)
    out["reward_mean_null"] = (round(float(np.mean(
        [r for r, rec in zip(rewards, records) if not rec["has_ball"]])), 4)
        if len(records) > len(ball) else None)
    if ball:
        out["lead_abs_mean_m"] = round(float(np.mean(
            [abs(r["aim_lead_x"]) + abs(r["aim_lead_y"]) for r in ball])), 4)
        out["noise_abs_mean_m"] = round(float(np.mean(
            [abs(r["aim_noise_dy"]) for r in ball])), 4)
    return out


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="선행 조준 고정 정책 확인 (D131)")
    parser.add_argument("--num_envs", type=int, default=128)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--noise", default="0,0.05,0.10",
                        help="조준 노이즈 표준편차 목록 (m)")
    parser.add_argument("--lead", default="on,off", help="선행 조준 on/off")
    parser.add_argument("--policies", default="still,lateral,zigzag,on_alarm")
    parser.add_argument("--speed", type=float, default=None)
    parser.add_argument("--distance", type=float, default=None)
    parser.add_argument("--env_spacing", type=float, default=None)
    parser.add_argument("--textured_floor", action="store_true")
    parser.add_argument("--policy", default="rough")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--mass_randomisation", default="on")
    parser.add_argument("--heading", default="off")
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--seconds", type=float, default=1000.0)
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "f3_lead_check.json"))
    add_launcher_args(parser)
    args = parser.parse_args(argv)
    args.plain_floor = not args.textured_floor

    from scripts import f1_logic as f1
    from scripts import f3_logic as f3
    from scripts import p1_logic as p1
    from scripts.f3_smoke import build
    from scripts.p1_env_check import POLICIES

    task, env_cfg, agent_cfg, setup = build(args, f1, f3, p1)
    noises = [float(x) for x in args.noise.split(",") if x != ""]
    leads = [x.strip() == "on" for x in args.lead.split(",") if x.strip()]
    policies = [p for p in args.policies.split(",") if p]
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

        from src import manifest as mf
        from scripts.f3_env import SIGNALS, DodgeVecEnv

        env = gym.make(task, cfg=env_cfg)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        low_runner = create_rsl_rl_runner(wrapped, agent_cfg)
        f3_config = mf.load_config(PROJECT_ROOT / "configs" / "F3_connectome.yaml")
        # 그래프 해시 검사(D132 (나-2))는 **연결체 그래프를 쓰는** 진입점에서 한다.
        # 이 실행은 물리만 쓰고 회로를 돌리지 않으므로 대상이 아니다(검사 함수가
        # pandas를 요구하기도 한다 - Isaac 환경에는 없다).
        configured = ((f3_config.get("extensions") or {}).get("control_detail") or {}
                      ).get("low_level_checkpoint")
        checkpoint = p1.resolve_checkpoint(args.checkpoint,
                                           configured or POLICIES[args.policy]["checkpoint"])
        low_runner.load(str(checkpoint))
        low_level = low_runner.get_inference_policy(device=wrapped.unwrapped.device)
        setup["checkpoint"] = str(checkpoint)
        setup["checkpoint_sha256"] = mf.sha256_file(Path(checkpoint))
        expected = (f3_config.get("control") or {}).get("controller_hash") or ""
        if expected and expected.split(":")[-1] != setup["checkpoint_sha256"]:
            raise SystemExit("controller_hash 불일치 - D84 체크포인트가 아니다")

        for lead in leads:
            for noise in noises:
                for policy in policies:
                    dodge = DodgeVecEnv(wrapped, low_level, SIGNALS["oracle"],
                                        seed=args.seed,
                                        speed_m_s=args.speed or f3.TRAIN_SPEED_M_S,
                                        distance_m=args.distance or f3.LAUNCH_DISTANCE_M,
                                        aim_lateral=True, coupling=f3.MAIN_COUPLING,
                                        lead_aim=lead, aim_noise_m=noise)
                    records: list[dict] = []
                    with torch.inference_mode():
                        obs, _ = dodge.reset()
                        for step in range(args.episodes * dodge.max_episode_length):
                            policy_obs = obs["policy"]
                            alarm = policy_obs[:, 0]
                            dir_y = policy_obs[:, 2]
                            action = torch.zeros((dodge.num_envs, dodge.num_actions),
                                                 device=dodge.device)
                            if policy == "lateral":
                                action[:, 1] = 1.0
                            elif policy == "zigzag":
                                vy = f3.fixed_policy_command("zigzag", step, 0.0, 0.0)[1]
                                action[:, 1] = vy
                            elif policy == "on_alarm":
                                side = torch.sign(dir_y)
                                side[side == 0] = 1.0
                                action[:, 1] = -side * (alarm > 0).float()
                            obs, _, done, extras = dodge.step(action)
                            episode = extras.get("episode_records")
                            if episode:
                                for i in range(len(episode["env_ids"])):
                                    records.append({k: episode[k][i] for k in
                                                    ("has_ball", "hit", "fell",
                                                     "command_sum", "aim_dy",
                                                     "bearing_deg", "aim_lead_x",
                                                     "aim_lead_y", "aim_noise_dy")})
                    row = {"lead_aim": lead, "aim_noise_m": noise, "policy": policy,
                           **summarise(records)}
                    rows.append(row)
                    print(f"  선행 {'on ' if lead else 'off'} 노이즈 {noise:.2f} "
                          f"{policy:>9s}: 회피 {row['avoid_rate']} {row['ci95']} "
                          f"(공 {row['n_ball']}건) | 넘어짐 {row['fall_rate']} "
                          f"| 이동량 {row['command_sum_mean']} "
                          f"| 보상 {row['reward_mean']} "
                          f"(공 {row['reward_mean_ball']} / 무공 {row['reward_mean_null']}) "
                          f"| 선행 {row.get('lead_abs_mean_m')} m", flush=True)

        payload = {"stage": "f3_lead_check", "rows": rows, "setup": setup,
                   "seed": args.seed, "episodes_per_env": args.episodes,
                   "num_envs": dodge.num_envs,
                   "lead_window_s": f3.LEAD_WINDOW_S,
                   "zigzag_period_s": f3.ZIGZAG_PERIOD_S,
                   "runtime_s": time.monotonic() - started,
                   "note": "[확실] 학습 없음. 정답 경보(오라클)를 쓰는 on_alarm도 고정 "
                           "규칙이다. 목표는 상시 이동 계열이 떨어지고 on_alarm이 남는 "
                           "설정을 찾는 것이다 (D131)"}
        Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                             default=str) + "\n", encoding="utf-8")
        print(f"[lead] -> {args.out}")
        env.close()
    return 0


if __name__ == "__main__":
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
