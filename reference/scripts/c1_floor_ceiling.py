"""C1 (D375 · D379): 2차 실험 C 격자에 **바닥선과 천장선**을 넣는다. 학습 없음.

세 팔을 **감지기 없이** 돌린다 — ⑤a 항상 경보 · ⑤b 항상 침묵 · ① 정답 경보. 2차 표의
칸 값이 무엇 사이에 있는지를 보여 주는 용도이고 **가설 판정에 쓰지 않는다**(D375).

- 칸은 실험 C와 같다(거리 × 조준). 이 스크립트는 **칸 하나**를 돌린다.
- ①의 선행은 **하나로 등록된 0.54 s**다(D375). 비행 시간보다 길면 환경이 경보를
  **발사 순간으로 깎고**(`oracle_lead_signal`) 그 사실을 `lead_clamped`로 적는다.
- ⑤a의 방향은 1차 구현 그대로다 — `constant_alarm_signal`이 쪽을 0으로 주고 사람
  규칙이 그것을 **고정 쪽**으로 읽는다(D379).
- 공 계획은 `--plan-start`로 **⑥과 같은 공**에서 시작한다(D327 방식). 구간은 등록대로
  **독립 표본**으로 낸다(D314).

    python scripts/c1_floor_ceiling.py --distance 5.4 --fixed-aim 0.15 --episodes 20
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

#: 등록된 세 팔 (D375). 순서대로 돈다.
ARMS = (("constant_alarm", "⑤a 항상 경보"),
        ("constant_silent", "⑤b 항상 침묵"),
        ("oracle_lead", "① 정답 경보"))
#: ①의 선행 — **하나로 등록**했다 (D375: 실험 A가 격자 안에서 닫은 중앙 조준의 몸 한계)
ORACLE_LEAD_S = 0.54


def main(argv=None) -> int:                 # noqa: C901
    import argparse
    import time

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="C1 바닥선·천장선 (D375)")
    parser.add_argument("--num_envs", type=int, default=32)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20291101)
    parser.add_argument("--distance", type=float, required=True)
    parser.add_argument("--fixed-aim", dest="fixed_aim", type=float, required=True)
    parser.add_argument("--oracle-lead", dest="oracle_lead", type=float,
                        default=ORACLE_LEAD_S)
    parser.add_argument("--arms", default=",".join(name for name, _ in ARMS))
    parser.add_argument("--plan-start", dest="plan_start", default=None)
    parser.add_argument("--controller", default="v5")
    parser.add_argument("--speed", type=float, default=10.0)
    parser.add_argument("--policy", default="rough")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--mass_randomisation", default="on")
    parser.add_argument("--heading", default="off")
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--seconds", type=float, default=1000.0)
    parser.add_argument("--env_spacing", type=float, default=None)
    parser.add_argument("--textured_floor", action="store_true")
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--out", required=True)
    add_launcher_args(parser)
    args = parser.parse_args(argv)
    args.plain_floor = not args.textured_floor

    from scripts import f1_logic as f1
    from scripts import f3_logic as f3
    from scripts import p1_logic as p1
    from scripts.f3_expA import required_displacement
    from scripts.f3_rule_gate import plan_start_for
    from scripts.f3_smoke import build
    from scripts.p1_env_check import POLICIES

    labels = dict(ARMS)
    arms = [a for a in args.arms.split(",") if a]
    unknown = [a for a in arms if a not in labels]
    if unknown:
        raise SystemExit(f"등록되지 않은 팔: {unknown} (등록: {sorted(labels)})")
    flight = f3.flight_steps(args.speed, args.distance)
    lead_steps = int(round(float(args.oracle_lead) / f3.POLICY_DT_S))
    lead_clamped = lead_steps > int(flight)
    clear_target = required_displacement(float(args.fixed_aim))
    starts = (json.loads(Path(args.plan_start).read_text(encoding="utf-8"))
              if args.plan_start else None)

    task, env_cfg, agent_cfg, setup = build(args, f1, f3, p1)
    started = time.monotonic()
    rows = []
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
        from scripts import f3_imitate as imitate
        from scripts.f1_logic import _wilson
        from scripts.f3_env import SIGNALS, DodgeVecEnv
        from scripts.f3_train import aggregate, evaluate

        env = gym.make(task, cfg=env_cfg)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        low_runner = create_rsl_rl_runner(wrapped, agent_cfg)
        f3_config = mf.load_config(PROJECT_ROOT / "configs" / "F3_connectome.yaml")
        detail = (f3_config.get("extensions") or {}).get("control_detail") or {}
        configured = (detail.get("low_level_checkpoints") or {}).get(args.controller) \
            or detail.get("low_level_checkpoint")
        checkpoint = p1.resolve_checkpoint(
            args.checkpoint, configured or POLICIES[args.policy]["checkpoint"])
        low_runner.load(str(checkpoint))
        low_level = low_runner.get_inference_policy(device=wrapped.unwrapped.device)
        digest = mf.sha256_file(Path(checkpoint))
        expected = (detail.get("controller_hashes") or {}).get(args.controller)
        if expected and expected.split(":")[-1] != digest:
            raise SystemExit(
                f"controller_hash 불일치: 설정 {expected} 대 실제 sha256:{digest}")

        holder = {"fn": None}
        dodge = DodgeVecEnv(
            wrapped, low_level, lambda e, s: holder["fn"](e, s), seed=int(args.seed),
            speed_m_s=args.speed, distance_m=args.distance,
            aim_lateral=True, coupling=f3.MAIN_COUPLING, lead_aim=True,
            aim_noise_m=None, action_mode="discrete3", epsilon_side=0.0,
            controller=args.controller, paired_episodes=True,
            fixed_aim_m=args.fixed_aim, clear_target_m=clear_target,
            oracle_lead_s=float(args.oracle_lead))

        def rule_policy(obs):
            flat = obs["policy"]
            return imitate.rule_targets(flat[:, 0], flat[:, 2], torch).unsqueeze(-1)

        for arm in arms:
            holder["fn"] = SIGNALS[arm]
            dodge.episode_index = plan_start_for(starts, arm, int(args.num_envs))
            records = evaluate(dodge, rule_policy, int(args.episodes),
                               torch=torch, f3=f3)
            metrics = aggregate(records)
            n_ball = int(metrics["n_ball"])
            hits = int(round((1.0 - float(metrics["avoid_rate"])) * n_ball))
            ci = tuple(sorted(1 - x for x in _wilson(hits, n_ball)))
            rows.append({
                "arm": arm, "label": labels[arm],
                "avoid_rate": metrics["avoid_rate"],
                "ci95": [round(ci[0], 4), round(ci[1], 4)],
                "hit_rate": metrics["hit_rate"], "fall_rate": metrics["fall_rate"],
                "n_ball": n_ball, "n_null": metrics["n_null"],
                "command_sum_mean": metrics["command_sum_mean"],
                "command_sum_mean_null": metrics.get("command_sum_mean_null"),
                "oracle_lead_s": (float(args.oracle_lead)
                                  if arm == "oracle_lead" else None),
                "lead_clamped": (bool(lead_clamped) if arm == "oracle_lead" else None),
            })
            got = rows[-1]
            print(f"[{arm}] 회피 {got['avoid_rate']} {got['ci95']} "
                  f"(공 {got['n_ball']}) · 이동량 {got['command_sum_mean']} "
                  f"({time.monotonic() - started:.0f} s)", flush=True)

    report = {
        "stage": "f3_c1_floor_ceiling", "registered": "D375 · D379",
        "seed": int(args.seed), "controller": args.controller,
        "checkpoint_sha256": digest, "speed_m_s": args.speed,
        "distance_m": args.distance, "aim_offset_m": args.fixed_aim,
        "required_displacement_m": clear_target, "flight_steps": flight,
        "oracle_lead_s": float(args.oracle_lead),
        "oracle_lead_clamped_to_launch": bool(lead_clamped),
        "learning": False, "paired_plan_source": args.plan_start, "rows": rows,
        "runtime_s": round(time.monotonic() - started, 1),
        "note": "[확실] 감지기 없는 세 팔이다 - 보정도 해독기도 없다. ⑤a의 쪽은 1차 "
                "구현 그대로 **고정 쪽**이다(D379). 선행이 비행보다 길면 경보가 발사 "
                "순간으로 깎이고 `oracle_lead_clamped_to_launch`에 적는다. 구간은 "
                "윌슨이고 짝 비교가 아니다(D314). 판정에 쓰지 않는다(D375)",
    }
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    print(f"→ {args.out}  ({report['runtime_s'] / 60:.1f}분)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
