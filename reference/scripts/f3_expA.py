"""실험 A (D266 · D272): **몸 한계 T90**을 폐루프로 잰다. 학습 없음.

오라클 경보를 **충돌 전 L초**에 주고(감지기 없음) **사람 규칙**으로 비키게 해, 경보
순간부터 **필요 변위를 비우는 시간**을 잰다. T90 = 성공한 회피의 90 분위다.

- 칸: 선행 {0.3 · 0.4 · 0.5 · 0.6 · 0.7} s × 조준 {0.22 · 0.37} m = **10칸** (D272)
- 조준은 칸마다 **고정**이다(무작위가 아니다) - 필요 변위를 정하는 양이기 때문이다
- 못 비운 공은 **분모에 남긴다** (규칙 5). T90은 비운 공만으로 내고 **비운 비율을 같이
  적는다**
- 쓸기 p90(D260, 공 없이 명령만 준 측정)은 교차 확인으로 같은 표에 **병기**한다

    python scripts/f3_expA.py --num_envs 32 --episodes 18 --seed 20281101
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

#: D272가 등록한 선행 칸 (D303: 0.32~0.38을 더해 피격 기준 몸 한계를 정한다)
LEADS_S = (0.3, 0.32, 0.34, 0.36, 0.38, 0.4, 0.5, 0.6, 0.7)
#: **조준 오프셋 → 필요 변위** (D238 실측 · D259 등록). 두 양은 **다르다**:
#: 오프셋은 공을 몸 중심에서 얼마나 옆으로 쏘는가이고, 필요 변위는 그 공을 피하려면
#: 몸이 얼마나 비켜야 하는가다. 2026-11-02에 이 둘을 같은 수로 넣는 결함이 있었다(D302).
OFFSET_TO_DISPLACEMENT = {0.0: 0.37, 0.10: 0.27, 0.15: 0.22, 0.20: 0.17}
#: 2차가 쓰는 두 조건 (D270·D272): 오프셋 0.15 → 0.22 m · 중앙 조준 → 0.37 m
CONDITIONS = {0.15: 0.22, 0.0: 0.37}
AIM_OFFSETS_M = tuple(CONDITIONS)


def required_displacement(offset_m: float) -> float:
    """조준 오프셋에 대응하는 **필요 변위**. 등록표에 없으면 **거부한다** (D302)."""
    for key, value in OFFSET_TO_DISPLACEMENT.items():
        if abs(float(offset_m) - key) < 1e-9:
            return value
    raise SystemExit(
        f"등록되지 않은 조준 오프셋: {offset_m} - 거부한다 (D302). 등록된 대응은 "
        f"{OFFSET_TO_DISPLACEMENT}다. 0.22·0.37은 **필요 변위**이고 오프셋이 "
        f"아니다 (오프셋 0.15 → 0.22 · 오프셋 0 → 0.37)")
POLICY_DT_S = 0.02
#: 쓸기 교차 확인 값 (D260 실측, v5 · 명령 2.0 · 정지 출발 256환경의 평균).
#: 열쇠는 **필요 변위**다 (쓸기는 변위를 비우는 시간을 재므로 조준이 없다).
SWEEP_MEAN_S = {0.22: 0.4058, 0.37: 0.5319}


def alarm_step(launch_step: int, flight_steps: int, lead_s: float,
               dt_s: float = POLICY_DT_S) -> int:
    """충돌 전 `lead_s`에 해당하는 걸음. 발사보다 이를 수는 없다."""
    arrival = int(launch_step) + int(flight_steps)
    want = arrival - int(round(float(lead_s) / float(dt_s)))
    return max(int(launch_step), want)


def lead_fits(flight_steps: int, lead_s: float, dt_s: float = POLICY_DT_S) -> bool:
    """선행이 비행 시간 안에 들어가는가 (아니면 경보가 발사 순간으로 깎인다)."""
    return int(round(float(lead_s) / float(dt_s))) <= int(flight_steps)


def clear_time_s(lateral_track, alarm_index: int, target_m: float,
                 dt_s: float = POLICY_DT_S):
    """경보 순간부터 **필요 변위**를 처음 넘긴 시간. 못 넘기면 `None` (규칙 5)."""
    if alarm_index is None or alarm_index < 0 or alarm_index >= len(lateral_track):
        return None
    base = float(lateral_track[alarm_index])
    for offset, value in enumerate(lateral_track[alarm_index:]):
        if abs(float(value) - base) >= float(target_m):
            return round(offset * float(dt_s), 4)
    return None


def percentile(values, q: float):
    """선형 보간 분위 (numpy 없이도 같은 값을 준다)."""
    rows = sorted(float(v) for v in values)
    if not rows:
        return None
    if len(rows) == 1:
        return rows[0]
    position = (len(rows) - 1) * float(q)
    low = int(position)
    high = min(low + 1, len(rows) - 1)
    weight = position - low
    return rows[low] * (1 - weight) + rows[high] * weight


def tracking_window_s(rows, dt_s: float = POLICY_DT_S) -> dict:
    """D300: **비움 추적이 언제 끝났나** - 경보 → 에피소드 끝까지 남은 시간."""
    spans = [(int(r["episode_steps"]) - int(r["alarm_step"])) * dt_s
             for r in rows if r.get("alarm_step") is not None
             and int(r.get("alarm_step", -1)) >= 0 and r.get("episode_steps") is not None]
    if not spans:
        return {"median_s": None, "p25_s": None, "min_s": None, "n": 0}
    return {"median_s": round(percentile(spans, 0.50), 4),
            "p25_s": round(percentile(spans, 0.25), 4),
            "min_s": round(min(spans), 4), "n": len(spans)}


def unclear_shortfall(rows, target_m: float) -> dict:
    """D300: **못 비운 공**이 필요 변위에 얼마나 못 미쳤나 (부호 없는 크기)."""
    missed = [abs(float(r["moved_dy_m"])) for r in rows
              if r.get("clear_time_s") is None and r.get("moved_dy_m") is not None]
    if not missed:
        return {"n": 0, "median_m": None, "p90_m": None,
                "share_above_half_target": None}
    return {
        "n": len(missed), "median_m": round(percentile(missed, 0.50), 4),
        "p90_m": round(percentile(missed, 0.90), 4),
        "share_above_half_target": round(
            sum(1 for v in missed if v >= 0.5 * float(target_m)) / len(missed), 4),
        "note": "[확실] 필요 변위의 절반을 넘긴 공이 많으면 **창이 짧아 잘린 것**이고, "
                "작으면 **애초에 비키지 않은 것**이다 (D300)",
    }


def cell_summary(rows) -> dict:
    """한 칸의 T50·T90과 **비운 비율**. 못 비운 공은 분모에 남는다 (규칙 5)."""
    cleared = [r["clear_time_s"] for r in rows if r.get("clear_time_s") is not None]
    n = len(rows)
    return {
        "n_balls": n, "n_cleared": len(cleared),
        "clear_share": round(len(cleared) / n, 4) if n else None,
        "t50_s": (round(percentile(cleared, 0.50), 4) if cleared else None),
        "t90_s": (round(percentile(cleared, 0.90), 4) if cleared else None),
        "max_s": (round(max(cleared), 4) if cleared else None),
        "note": "[확실] T50·T90은 **비운 공만**으로 냈고, 못 비운 공은 분모에 남아 "
                "`clear_share`로 적힌다 (규칙 5). 0초로 메우지 않았다",
    }


def main(argv=None) -> int:                 # noqa: C901
    import argparse
    import time

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="실험 A - 몸 한계 T90 (D272)")
    parser.add_argument("--num_envs", type=int, default=32)
    parser.add_argument("--episodes", type=int, default=18,
                        help="칸당 걸음 예산 배수 (공 ≈ num_envs × 이 값 × 0.5)")
    parser.add_argument("--seed", type=int, default=20281101)
    parser.add_argument("--leads", default=",".join(str(x) for x in LEADS_S))
    parser.add_argument("--aim-offsets", dest="aim_offsets",
                        default=",".join(str(x) for x in AIM_OFFSETS_M),
                        help="조준 **오프셋** (필요 변위는 등록표에서 유도한다, D302)")
    parser.add_argument("--controller", default="v5")
    parser.add_argument("--speed", type=float, default=10.0)
    # 7.4 m (비행 0.74 s): 선행 0.7 s 칸이 들어가는 **등록된 층 거리**다 (D270·D299).
    parser.add_argument("--distance", type=float, default=7.4)
    parser.add_argument("--policy", default="rough")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--mass_randomisation", default="on")
    parser.add_argument("--heading", default="off")
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--seconds", type=float, default=1000.0)
    parser.add_argument("--env_spacing", type=float, default=None)
    parser.add_argument("--textured_floor", action="store_true")
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--dump-episodes", dest="dump_episodes", default=None,
                        help="에피소드별 기록을 쓸 경로 (D300 잘림 확인 · D301 분해)")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "f3_expA.json"))
    add_launcher_args(parser)
    args = parser.parse_args(argv)
    args.plain_floor = not args.textured_floor

    from scripts import f1_logic as f1
    from scripts import f3_logic as f3
    from scripts import p1_logic as p1
    from scripts.f3_smoke import build
    from scripts.p1_env_check import POLICIES

    leads = [float(x) for x in args.leads.split(",") if x]
    offsets = [float(x) for x in args.aim_offsets.split(",") if x]
    # D302: 필요 변위는 **등록표에서만** 온다 (같은 수를 두 뜻으로 쓰지 않는다)
    needed = {off: required_displacement(off) for off in offsets}
    flight = f3.flight_steps(args.speed, args.distance)
    for lead in leads:
        if not lead_fits(flight, lead):
            raise SystemExit(
                f"선행 {lead} s가 비행 {flight * POLICY_DT_S:.2f} s보다 길다 - "
                f"경보가 발사 순간으로 깎인다. 거리를 늘려라 (D272·D299)")

    task, env_cfg, agent_cfg, setup = build(args, f1, f3, p1)
    # D402: 시뮬레이터를 띄우기 **전에** 실행 조건을 설정과 맞댄다. 실험 A는 오라클
    # 경보를 쓰므로 머리 카메라 보정과 판독 보정 자료는 걸릴 자리가 없다 - 그 두 칸은
    # **명시적으로** 건너뛰고 체크포인트·회피 명령은 그대로 대조한다.
    from src import manifest as mf

    from scripts import run_preflight as pre

    pre_config = mf.load_config(PROJECT_ROOT / "configs" / "F3_connectome.yaml")
    pre_detail = pre.control_detail(pre_config)
    pre_checkpoint = p1.resolve_checkpoint(
        args.checkpoint,
        (pre_detail.get("low_level_checkpoints") or {}).get(args.controller)
        or pre_detail.get("low_level_checkpoint")
        or POLICIES[args.policy]["checkpoint"])
    pre_digest = (mf.sha256_file(Path(pre_checkpoint))
                  if Path(pre_checkpoint).is_file() else None)
    setup["preflight"] = {
        "controller": args.controller, "checkpoint_sha256": pre_digest,
        "dodge_command_m_s": f3.dodge_command_m_s(args.controller),
        "camera": "쓰지 않는다 (오라클 경보)",
        "calibration_capture_dir": "쓰지 않는다 (오라클 경보)",
    }
    setup["preflight"]["problems"] = pre.preflight(
        pre_config, strict=True, controller=args.controller,
        checkpoint_sha256=pre_digest,
        dodge_command_m_s=f3.dodge_command_m_s(args.controller),
        require_capture=False, require_pitch=False)
    started = time.monotonic()
    cells, episodes = {}, []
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
        from scripts.f3_env import SIGNALS, DodgeVecEnv
        from scripts.f3_train import evaluate

        env = gym.make(task, cfg=env_cfg)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        low_runner = create_rsl_rl_runner(wrapped, agent_cfg)
        f3_config = mf.load_config(PROJECT_ROOT / "configs" / "F3_connectome.yaml")
        detail = (f3_config.get("extensions") or {}).get("control_detail") or {}
        configured = (detail.get("low_level_checkpoints") or {}).get(args.controller) \
            or detail.get("low_level_checkpoint")
        checkpoint = p1.resolve_checkpoint(args.checkpoint,
                                           configured or POLICIES[args.policy]["checkpoint"])
        low_runner.load(str(checkpoint))
        low_level = low_runner.get_inference_policy(device=wrapped.unwrapped.device)
        # D301: 접촉 부위 번호 → 이름 (피격 분해에 쓴다)
        names = list(wrapped.unwrapped.scene["ball_contact"].body_names)
        setup["hit_body_names"] = [names[i] for i in
                                   f1.hit_body_ids(names, f1.HIT_BODIES_WHOLE_BODY)]
        digest = mf.sha256_file(Path(checkpoint))
        expected = (detail.get("controller_hashes") or {}).get(args.controller)
        if expected and expected.split(":")[-1] != digest:
            raise SystemExit(
                f"controller_hash 불일치: 설정 {expected} 대 실제 sha256:{digest}")

        def rule_policy(obs):
            flat = obs["policy"]
            return imitate.rule_targets(flat[:, 0], flat[:, 2], torch).unsqueeze(-1)

        for offset in offsets:
            aim = needed[offset]
            for lead in leads:
                dodge = DodgeVecEnv(
                    wrapped, low_level, SIGNALS["oracle_lead"], seed=int(args.seed),
                    speed_m_s=args.speed, distance_m=args.distance,
                    aim_lateral=True, coupling="coincide", lead_aim=True,
                    aim_noise_m=0.0, action_mode="discrete3",
                    controller=args.controller, paired_episodes=True,
                    fixed_aim_m=offset, oracle_lead_s=lead, clear_target_m=aim)
                records = evaluate(dodge, rule_policy, int(args.episodes),
                                   torch=torch, f3=f3)
                balls = [r for r in records if r.get("has_ball")]
                key = f"lead{lead:.2f}_off{offset:.2f}"
                cells[key] = {
                    "lead_s": lead, "aim_offset_m": offset,
                    "required_displacement_m": aim, **cell_summary(balls),
                    "tracking_window": tracking_window_s(balls),
                    "unclear_shortfall": unclear_shortfall(balls, aim),
                    "hit_rate": (round(sum(1 for r in balls if r.get("hit"))
                                       / len(balls), 4) if balls else None),
                    "fall_rate": (round(sum(1 for r in records if r.get("fell"))
                                        / len(records), 4) if records else None),
                }
                if args.dump_episodes:
                    for row in balls:
                        episodes.append({"lead_s": lead, "aim_offset_m": offset,
                                         "required_displacement_m": aim,
                                         **{k: row.get(k) for k in
                                            ("has_ball", "hit", "fell", "bearing_deg",
                                             "aim_dy", "alarm_step", "clear_step",
                                             "clear_time_s", "moved_dy_m", "hit_body",
                                             "first_cmd_step", "move2cm_step",
                                             "episode_steps", "command_sum")}})
                got = cells[key]
                print(f"선행 {lead:.2f} s · 오프셋 {offset:.2f} m (필요 "
                      f"{aim:.2f} m): 공 {got['n_balls']} · "
                      f"비움 {got['clear_share']} · T50 {got['t50_s']} · "
                      f"T90 {got['t90_s']} · 피격 {got['hit_rate']} · 넘어짐 "
                      f"{got['fall_rate']} ({time.monotonic() - started:.0f} s)",
                      flush=True)
    report = {
        "stage": "f3_expA", "registered": "D272", "seed": int(args.seed),
        "controller": args.controller, "checkpoint_sha256": digest,
        "speed_m_s": args.speed, "distance_m": args.distance,
        "flight_steps": flight, "leads_s": leads,
        "aim_offsets_m": offsets, "required_displacement_m": needed,
        "learning": False, "cells": cells,
        "sweep_cross_check_mean_s": SWEEP_MEAN_S,
        # D300: 여유용 T90 = 조준별 **가장 긴 선행 칸**의 T90 (최대값이 아니다)
        "t90_by_condition": {
            f"off{off:.2f}_need{needed[off]:.2f}":
                cells.get(f"lead{max(leads):.2f}_off{off:.2f}", {}).get("t90_s")
            for off in offsets},
        "t90_rule": "[확실] D300: 가장 긴 선행 칸의 T90을 쓴다. 그 값이 선행 − 0.05 s "
                    "이상이면 **하한**으로 표시하고 쓸기 p90을 병기한다",
        "runtime_s": round(time.monotonic() - started, 1),
        "note": "[확실] 학습 없음 - 오라클 경보(충돌 전 L초) + 사람 규칙이다. T90은 "
                "비운 공만으로 내고 비운 비율을 같이 적는다 (규칙 5). 조준은 칸마다 "
                "고정이고 쪽은 방위에 맞춘다(coincide). 쓸기 p90은 교차 확인으로 병기",
    }
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1),
                             encoding="utf-8")
    if args.dump_episodes:
        Path(args.dump_episodes).write_text(json.dumps(
            {"stage": "f3_expA_episodes", "registered": "D300·D301",
             "n_rows": len(episodes), "seed": int(args.seed),
             "body_names_note": "[확실] `hit_body`는 `f1.HIT_BODIES_WHOLE_BODY` 안의 "
                                "번호다 - 이름은 `hit_body_names`에 적는다",
             "hit_body_names": setup.get("hit_body_names"),
             "rows": episodes}, ensure_ascii=False), encoding="utf-8")
        print(f"→ {args.dump_episodes} ({len(episodes)}줄)")
    print(f"→ {args.out}  ({report['runtime_s'] / 60:.1f}분)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
