"""학습된 정책의 **폐루프 평가** (D154 조건 4 · D178 · D193 · D179).

무엇이 다른가 `[확실]`: `f3_rule_gate.py`는 **사람 규칙**을 폐루프로 돌린다. 2단계
학습이 끝난 지금 재야 하는 것은 **학습된 정책**이 실제 카메라+감지기 아래에서 얼마나
피하는가다. 그래서 같은 폐루프 배관(`f3_closed_loop.WorkerSignal`)에 규칙 대신
**체크포인트에서 읽은 상위층 정책**을 끼운다.

한 회가 재는 것 둘 (D178 규칙 1):

- ⓐ **대리** - 같은 정책을 학습 때와 같은 대리 신호로 평가한다 (회로 없음, 빠르다).
- ⓑ **폐루프** - 같은 정책을 실제 카메라 → 인코더 → 감지기 → 해독기로 평가한다.

간격 `|ⓐ − ⓑ|`가 **0.05를 넘는 입력이 하나라도 있으면** 일곱 입력 전부 갱신 재학습
1회가 걸린다(상한 1회). 이 스크립트는 **재학습을 시작하지 않는다** - 간격만 적는다.

규모는 등록된 값(D178): 입력당 공 **약 2,880건** · 시드 5 → 시드당 **576건**.
주 조건은 **10 m/s · 6 m**(D120 확정)이고 방위는 환경이 −/정면/+로 표집한다.

    OMNI_KIT_ACCEPT_EULA=yes <LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python \
        scripts/f3_policy_loop.py --signal surrogate_circuit_gf --seed 20271101
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

#: D178이 등록한 폐루프 규모: 입력당 공 약 2,880건
REGISTERED_BALLS_PER_INPUT = 2880
#: 공 없는 에피소드 비율 0.5 (D99) → 공은 에피소드의 절반이다
BALL_FRACTION = 0.5
#: `evaluate(episodes)`가 도는 **칸** 하나(= 에피소드 길이 한 번)에서 실제로 나오는
#: 공의 수 `[확실: 측정]`. 에피소드는 공이 지나가면 **일찍 끝나므로** 칸 하나에
#: 에피소드가 둘 가까이 들어간다 - 측정값은 사람 규칙 1.12(관문 3차: 32환경 ×
#: 16칸 → 공 561~588), 학습된 정책 1.00(⑥ 시드 20271101, 4환경 × 2칸 → 공 8)이다.
#: 작은 쪽을 쓴다 - 등록된 규모보다 **적게** 돌지 않기 위해서다 (D196).
BALLS_PER_SLOT = 1.0
#: D178의 갱신 기준값 (36절의 근거: 잡음 폭 0.026의 약 1.9배)
GAP_THRESHOLD = 0.05
#: 대리 신호 이름 → 감지기 이름
SIGNAL_TO_DETECTOR = {
    "surrogate_circuit_pattern": "circuit_pattern",
    "surrogate_circuit_gf": "circuit_gf",
    "surrogate_circuit_shuffled": "circuit_shuffled",
    "surrogate_engineered": "engineered",
    "surrogate_ttc_integrator": "ttc_integrator",
}


def episode_plan(*, balls_per_input: int = REGISTERED_BALLS_PER_INPUT,
                 n_seeds: int = 5, num_envs: int = 32,
                 balls_per_slot: float = BALLS_PER_SLOT) -> dict:
    """등록된 공 수를 `evaluate`의 **칸 수**로 환산한다 (**올림**).

    왜 올림인가 `[확실]`: 내림하면 등록된 규모보다 **적게** 돌게 되고, 그러면
    D178의 기준값 0.05를 뒷받침한 잡음 폭 계산(윌슨 반폭 0.018)이 더 이상 맞지
    않는다. 남는 쪽은 해롭지 않다.

    왜 '칸'인가 `[확실]` (D196 정정): `evaluate(episodes)`는 에피소드를 세지 않고
    `episodes × 에피소드 길이` **스텝**을 돈다. 공이 지나가면 에피소드가 일찍
    끝나므로 칸 하나에 에피소드가 둘 가까이 들어가고, 공은 칸당 **약 1건**이다
    (`BALLS_PER_SLOT`, 측정값). 처음 쓴 식은 칸을 에피소드로 보고 공 없는 비율
    0.5만 곱했는데(칸당 0.5건), 그러면 등록된 규모의 **약 2배**를 돌게 된다 -
    통계는 해롭지 않지만 GPU 시간이 두 배다.
    """
    balls_per_seed = int(math.ceil(balls_per_input / max(1, int(n_seeds))))
    per_env = int(math.ceil(balls_per_seed
                            / (int(num_envs) * float(balls_per_slot))))
    return {"registered": ("D178: 입력당 공 약 2,880건 (9조건 × 128 × 시드 5의 "
                           "절반). 주 조건은 10 m/s · 6 m (D120 확정)"),
            "balls_per_input": int(balls_per_input),
            "n_seeds": int(n_seeds), "num_envs": int(num_envs),
            "ball_fraction": float(BALL_FRACTION),
            "balls_per_slot": float(balls_per_slot),
            "balls_per_slot_basis": ("[확실: 측정] 사람 규칙 1.12 (관문 3차) · "
                                     "학습된 정책 1.00 (⑥ 시드 20271101 연기). "
                                     "작은 쪽을 쓴다 (D196)"),
            "balls_per_seed": balls_per_seed,
            "episodes_per_env": per_env,
            "slots_per_seed": per_env * int(num_envs),
            "expected_balls_per_seed": round(per_env * int(num_envs)
                                             * float(balls_per_slot), 1),
            "rounding": "올림 - 등록된 규모보다 적게 돌지 않는다",
            "note": ("`episodes_per_env`는 에피소드가 아니라 **칸**이다 "
                     "(칸 = 에피소드 길이 한 번). 실제 에피소드 수는 더 많다")}


def gap_verdict(gaps: Mapping[str, float | None], *,
                threshold: float = GAP_THRESHOLD) -> dict:
    """D178 간격 판정. **재학습은 시작하지 않는다** - 사용자 승인 사항이다.

    규칙 5: 간격을 재지 못한 입력이 있으면 `triggered`를 **판정할 수 없다**로
    두고 0으로 읽지 않는다 - 0은 '통과'로 보여 승인 없이 넘어가게 만든다.
    """
    missing = sorted(k for k, v in gaps.items() if v is None)
    over = [{"signal": k, "gap": round(float(v), 4)}
            for k, v in sorted(gaps.items()) if v is not None
            and float(v) > float(threshold)]
    triggered: bool | None = bool(over)
    if missing and not over:
        # 못 잰 입력이 그 혼자 기준을 넘길 수 있다 - 통과로 적지 않는다
        triggered = None
    return {"registered": "D178", "threshold": float(threshold),
            "gaps": {k: (None if v is None else round(float(v), 4))
                     for k, v in sorted(gaps.items())},
            "over": over, "missing": missing, "triggered": triggered,
            "start_retraining": False,
            "scope": ("발동하면 **일곱 입력 전부** 폐루프 기록으로 대리 표를 다시 "
                      "만들고 재학습 1회 (상한 1회, D178 규칙 2·3·4)"),
            "action": ("발동했거나 판정할 수 없으면 **멈추고 보고**한다 - 갱신 "
                       "재학습(약 52시간)은 사용자 승인 사항이다"
                       if triggered is not False else
                       "간격이 모두 기준 이하다 - 갱신 없이 결과를 그대로 쓴다")}


def selected_checkpoint(signal: str, seed: int, *,
                        reports_dir: Path | str = PROJECT_ROOT / "reports",
                        prefix: str = "f3_stage2_") -> dict:
    """2단계 보고서가 **고른** 체크포인트를 읽는다 (여기서 다시 고르지 않는다)."""
    path = Path(reports_dir) / f"{prefix}{signal}_seed{seed}.json"
    if not path.is_file():
        raise SystemExit(f"2단계 보고서가 없다: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    sel = payload.get("checkpoint_selection") or {}
    loaded = sel.get("loaded")
    if not loaded or not Path(loaded).is_file():
        raise SystemExit(f"고른 체크포인트 파일이 없다: {loaded} ({path.name})")
    return {"path": str(loaded), "chosen": str(sel.get("chosen")),
            "collapsed": sel.get("chosen") in (None, 0, "0"),
            "surrogate_avoid_rate": (payload.get("eval") or {}).get("avoid_rate"),
            "surrogate_n_ball": (payload.get("eval") or {}).get("n_ball"),
            "report": path.name, "clip_records": payload.get("clip_records")}


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    from isaaclab.app import add_launcher_args, launch_simulation

    parser.add_argument("--signal", required=True,
                        help="대리 신호 이름 (예: surrogate_circuit_gf)")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--num_envs", type=int, default=32)
    parser.add_argument("--episodes", type=int, default=None,
                        help="환경당 에피소드. 비우면 등록된 규모에서 환산한다")
    parser.add_argument("--checkpoint-of", dest="checkpoint_of", default=None,
                        help="체크포인트를 읽을 2단계 보고서 앞머리 (기본 f3_stage2_)")
    parser.add_argument("--upper-checkpoint", dest="upper_checkpoint", default=None,
                        help="상위층 체크포인트를 직접 준다 (기본은 보고서가 고른 것)")
    parser.add_argument("--surrogate", default="on",
                        help="ⓐ 대리 평가도 같은 회에서 돌린다 (D178 규칙 1)")
    parser.add_argument("--closed-loop", dest="closed_loop", default="on")
    parser.add_argument("--timing", default=None, help="경보 임계값 표")
    parser.add_argument("--clip-records", dest="clip_records",
                        default=str(PROJECT_ROOT / "reports"
                                    / "f3_closed_loop_records.json"))
    parser.add_argument("--record", default="off", help="D179 녹화")
    parser.add_argument("--record-envs", dest="record_envs", type=int, default=4)
    parser.add_argument("--record-dir", dest="record_dir", default=None)
    parser.add_argument("--dump-closed-loop", dest="dump_closed_loop", default=None,
                        help="폐루프 에피소드 기록을 쓸 파일 (D193 선행 시간 표용)")
    parser.add_argument("--out", default=None)
    # 학습과 **같은 값**이어야 하는 칸들 (사전 등록 1항)
    parser.add_argument("--steps_per_env", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--init-std", dest="init_std", type=float, default=0.3)
    parser.add_argument("--entropy-coef", dest="entropy_coef", type=float,
                        default=0.002)
    parser.add_argument("--symmetry-weight", dest="symmetry_weight", type=float,
                        default=0.01)
    parser.add_argument("--symmetry-form", dest="symmetry_form", default="mse")
    parser.add_argument("--mirror-imitation", dest="mirror_imitation", default="on")
    parser.add_argument("--no-obs-normalization", dest="obs_normalization",
                        action="store_false")
    parser.add_argument("--action-mode", dest="action_mode", default="discrete3")
    parser.add_argument("--action-hold", dest="action_hold", type=int, default=1)
    parser.add_argument("--reward-timing", dest="reward_timing", default="per_step")
    parser.add_argument("--shaping", dest="shaping", default="on")
    parser.add_argument("--speed", type=float, default=None)
    parser.add_argument("--distance", type=float, default=None)
    parser.add_argument("--lead-aim", dest="lead_aim", default="on")
    parser.add_argument("--aim-noise", dest="aim_noise", type=float, default=None)
    parser.add_argument("--policy", default="rough")
    parser.add_argument("--checkpoint", default=None, help="하위 제어기 (동결, D84)")
    parser.add_argument("--mass_randomisation", default="on")
    parser.add_argument("--heading", default="off")
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--textured_floor", action="store_true")
    parser.add_argument("--env_spacing", type=float, default=None)
    parser.add_argument("--seconds", type=float, default=1000.0)
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--pilot-config", dest="pilot_config", default=None)
    add_launcher_args(parser)
    args = parser.parse_args(argv)
    args.plain_floor = not args.textured_floor

    detector = SIGNAL_TO_DETECTOR.get(str(args.signal))
    if detector is None:
        raise SystemExit(f"폐루프로 돌릴 수 없는 신호다: {args.signal} "
                         f"(있는 것: {sorted(SIGNAL_TO_DETECTOR)}). ①·⑤는 카메라 "
                         f"경로를 쓰지 않으므로 간격이 정의되지 않는다")
    prefix = args.checkpoint_of or "f3_stage2_"
    picked = selected_checkpoint(args.signal, int(args.seed), prefix=prefix)
    upper_ckpt = args.upper_checkpoint or picked["path"]
    plan = episode_plan(num_envs=int(args.num_envs))
    episodes = int(args.episodes) if args.episodes else plan["episodes_per_env"]
    out_path = Path(args.out or (PROJECT_ROOT / "reports"
                                 / f"f3_loop_{args.signal}_seed{args.seed}.json"))

    from scripts import f1_logic as f1
    from scripts import f3_closed_loop as cl
    from scripts import f3_logic as f3
    from scripts import f3_surrogate as sur
    from scripts import p1_logic as p1
    from scripts.f1_logic import _wilson
    from scripts.f3_smoke import build
    from scripts.f3_train import aggregate, evaluate, upper_policy_cfg
    from scripts.p1_env_check import POLICIES

    task, env_cfg, agent_cfg, setup = build(args, f1, f3, p1)
    env_cfg.scene.head_cam = cl.head_camera_cfg(f3.POLICY_DT_S)
    recording = str(args.record).lower() == "on"
    if recording:
        env_cfg.scene.third_cam = cl.third_person_camera_cfg(f3.POLICY_DT_S)
    setup["camera"] = {"width": 160, "height": 120,
                       "fps": round(1.0 / f3.POLICY_DT_S, 1),
                       "mount": "매 정책 스텝 수동 포즈 (D96)"}
    for needed in ("f3_alarm_decoders.json", "f3_decoders.json"):
        if not (PROJECT_ROOT / "reports" / needed).is_file():
            raise SystemExit(f"해독기 파일이 없다: reports/{needed}")
    started = time.monotonic()

    with launch_simulation(env_cfg, args):
        import gymnasium as gym
        import torch
        from isaaclab.utils.math import quat_apply, quat_mul

        import isaaclab_tasks  # noqa: F401
        from isaaclab_rl.rsl_rl import (
            RslRlVecEnvWrapper,
            check_rsl_rl_version,
            create_rsl_rl_runner,
            handle_deprecated_rsl_rl_cfg,
        )
        from rsl_rl.runners import OnPolicyRunner

        from scripts import f3_record as rc
        from scripts.f1_dodge import _as_torch
        from scripts.f3_env import DodgeVecEnv
        from src import manifest as mf
        from src.encoder import features as fe

        env = gym.make(task, cfg=env_cfg)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        low_runner = create_rsl_rl_runner(wrapped, agent_cfg)
        f3_config = mf.load_config(PROJECT_ROOT / "configs" / "F3_connectome.yaml")
        configured = ((f3_config.get("extensions") or {}).get("control_detail") or {}
                      ).get("low_level_checkpoint")
        checkpoint = p1.resolve_checkpoint(
            args.checkpoint, configured or POLICIES[args.policy]["checkpoint"])
        low_runner.load(str(checkpoint))
        low_level = low_runner.get_inference_policy(device=wrapped.unwrapped.device)
        setup["checkpoint"] = str(checkpoint)
        setup["checkpoint_sha256"] = mf.sha256_file(Path(checkpoint))

        u = wrapped.unwrapped
        robot, camera = u.scene["robot"], u.scene["head_cam"]
        third_cam = u.scene["third_cam"] if recording else None
        head_idx = list(robot.body_names).index("head_link")
        n, dev = u.num_envs, u.device
        cam_offset = torch.tensor((0.08, 0.0, 0.05), device=dev).repeat(n, 1)
        corr = torch.tensor(f1.pitch_correction_quat(8.2), device=dev).repeat(n, 1)
        third_eye = torch.tensor((-1.8, -1.8, 1.3), device=dev).repeat(n, 1)
        third_look = torch.tensor((0.0, 0.0, 0.5), device=dev).repeat(n, 1)

        def pose_camera():
            head_pos = _as_torch(robot.data.body_pos_w)[:, head_idx]
            head_quat = _as_torch(robot.data.body_quat_w)[:, head_idx]
            camera.set_world_poses(head_pos + quat_apply(head_quat, cam_offset),
                                   quat_mul(head_quat, corr), convention="world")
            if third_cam is not None:
                root = _as_torch(robot.data.root_pos_w)
                third_cam.set_world_poses_from_view(root + third_eye, root + third_look)

        stash: dict = {"head": None, "third": None}

        def frames_now():
            rgb = _as_torch(camera.data.output["rgb"])[..., :3].float().mean(dim=-1)
            grey = rgb.clamp(0, 255).to(torch.uint8).cpu().numpy()
            if recording:
                stash["head"] = grey
                stash["third"] = (_as_torch(third_cam.data.output["rgb"])[..., :3]
                                  .clamp(0, 255).to(torch.uint8).cpu().numpy())
            return fe.crop_for_closed_loop(grey)

        class ClosedLoopDodgeEnv(DodgeVecEnv):
            """카메라를 **스텝 앞에서** 옮겨 두는 환경 (센서는 스텝 중에 렌더한다)."""

            def step(self, actions):
                pose_camera()
                return super().step(actions)

            def reset(self):
                pose_camera()
                return super().reset()

        holder: dict = {"fn": None}
        capture_fps = round(1.0 / f3.POLICY_DT_S, 1)
        dodge = ClosedLoopDodgeEnv(
            wrapped, low_level, lambda e, s: holder["fn"](e, s), seed=args.seed,
            speed_m_s=args.speed or f3.TRAIN_SPEED_M_S,
            distance_m=args.distance or f3.LAUNCH_DISTANCE_M,
            aim_lateral=True, coupling=f3.MAIN_COUPLING,
            lead_aim=str(args.lead_aim).lower() == "on", aim_noise_m=args.aim_noise,
            reward_timing=args.reward_timing, action_mode=args.action_mode,
            action_hold=args.action_hold, epsilon_side=0.0,
            shaping=str(args.shaping).lower() == "on")

        # 상위층 정책: **학습과 같은 설정**으로 틀을 만들고 고른 체크포인트를 읽는다
        cfg, cfg_setup = upper_policy_cfg(args, agent_cfg)
        setup.update(cfg_setup)
        log_dir = PROJECT_ROOT / "runs" / f"f3_loop_{args.signal}_seed{args.seed}"
        log_dir.mkdir(parents=True, exist_ok=True)
        runner = OnPolicyRunner(dodge, cfg, str(log_dir), device=str(dodge.device))
        runner.load(str(upper_ckpt))
        policy = runner.get_inference_policy(device=str(dodge.device))
        setup["upper_checkpoint"] = str(upper_ckpt)
        setup["upper_checkpoint_sha256"] = mf.sha256_file(Path(upper_ckpt))
        setup["upper_selected_iteration"] = picked["chosen"]
        setup["upper_collapsed"] = bool(picked["collapsed"])
        print(f"[정책] {args.signal} 시드 {args.seed}: it {picked['chosen']} "
              f"({Path(upper_ckpt).name}"
              f"{', 붕괴 - 모방 초기화다' if picked['collapsed'] else ''})",
              flush=True)

        def measure(records) -> dict:
            metrics = aggregate(records)
            hits = int(round((1.0 - float(metrics["avoid_rate"]))
                             * int(metrics["n_ball"])))
            ci = tuple(sorted(1 - x for x in _wilson(hits, int(metrics["n_ball"]))))
            return {"avoid_rate": round(float(metrics["avoid_rate"]), 4),
                    "ci95": [round(ci[0], 4), round(ci[1], 4)],
                    "n_ball": metrics["n_ball"], "n_null": metrics["n_null"],
                    "command_sum_mean": metrics["command_sum_mean"],
                    "command_sum_mean_null": metrics.get("command_sum_mean_null"),
                    "metrics": metrics}

        rows: dict[str, Any] = {}
        closed_loop_records: list[dict] = []
        recordings: list[dict] = []

        # ---- ⓐ 대리 (회로 없음, D178 규칙 1) ----
        if str(args.surrogate).lower() == "on":
            table = sur.load_table(args.clip_records, detector)
            holder["fn"] = sur.surrogate_signal(table, seed=args.seed,
                                                fps=capture_fps)
            rows["surrogate"] = {
                **measure(evaluate(dodge, policy, episodes, torch=torch, f3=f3)),
                "signal": "대리 (학습과 같은 표)",
                "records": str(args.clip_records),
                "false_alarm_rate": table["false_alarm_rate"]}
            print(f"[대리] 회피 {rows['surrogate']['avoid_rate']} "
                  f"{rows['surrogate']['ci95']} (공 {rows['surrogate']['n_ball']})",
                  flush=True)

        # ---- ⓑ 폐루프 (실제 카메라 + 감지기) ----
        if str(args.closed_loop).lower() == "on":
            signal = cl.WorkerSignal(
                detector, frames_now, n_envs=int(n), rows=fe.CLOSED_LOOP_ROWS,
                cols=160, fps=capture_fps, seed=args.seed, timing=args.timing,
                pilot_config=args.pilot_config)
            holder["fn"] = signal
            recorder = None
            if recording:
                recorder = rc.SceneRecorder(
                    detector, record_envs=min(int(args.record_envs), int(n)),
                    fps=capture_fps, book=rc.SceneBook(seed=int(args.seed)),
                    out_dir=(args.record_dir or rc.VIDEO_DIR),
                    crop_rows=fe.CLOSED_LOOP_ROWS)

            def on_step(step_now, vy, extras, recorder=recorder, signal=signal):
                if recorder is not None and stash["head"] is not None:
                    recorder.push([int(v) for v in step_now], stash["head"],
                                  signal.last_diagnostics, [float(v) for v in vy],
                                  third_person=stash["third"],
                                  bearings=[float(v) for v in dodge.bearing])
                episode = (extras or {}).get("episode_records") or {}
                for index, env_id in enumerate(episode.get("env_ids", [])):
                    row = {k: episode[k][index] for k in
                           ("has_ball", "hit", "fell", "bearing_deg",
                            "episode_steps") if k in episode}
                    filmed = (recorder is not None
                              and int(env_id) < recorder.record_envs)
                    if filmed:
                        row["alarmed"] = bool(
                            signal.alarmed_in_closed_episode(int(env_id)))
                    signal.note_outcome(int(env_id), row)
                    if not filmed:
                        continue
                    written = recorder.finish_episode(int(env_id), row)
                    if written and written.get("written"):
                        print(f"  [녹화] {written['cell']} → "
                              f"{Path(written['file']).name} "
                              f"({written['n_frames']}프레임)", flush=True)

            try:
                records = evaluate(dodge, policy, episodes, torch=torch, f3=f3,
                                   on_step=on_step)
            finally:
                signal.close()
                if recorder is not None:
                    recordings.append(recorder.report())
            null_alarms = sum(1 for r in signal.episode_rows
                              if not r.get("has_ball") and r.get("alarmed"))
            rows["closed_loop"] = {
                **measure(records), "signal": "폐루프 (실제 감지기)",
                "detector": detector,
                "false_alarm_episodes": null_alarms,
                "false_alarm_rate_per_episode": round(
                    null_alarms / max(1, int(aggregate(records)["n_null"])), 4),
                "signal_report": signal.report(),
                "calibration": signal.worker_report.get("calibration", {})}
            closed_loop_records.extend(signal.episode_rows)
            print(f"[폐루프] 회피 {rows['closed_loop']['avoid_rate']} "
                  f"{rows['closed_loop']['ci95']} "
                  f"(공 {rows['closed_loop']['n_ball']})", flush=True)

        gap = None
        if "surrogate" in rows and "closed_loop" in rows:
            gap = round(abs(rows["surrogate"]["avoid_rate"]
                            - rows["closed_loop"]["avoid_rate"]), 4)
            print(f"[간격] |대리 − 폐루프| = {gap} (기준 {GAP_THRESHOLD}, D178)",
                  flush=True)

        payload = {"stage": "f3_policy_loop",
                   "registered": "D154 조건 4 · D178 · D193",
                   "signal": args.signal, "detector": detector,
                   "seed": int(args.seed),
                   "policy": {"upper_checkpoint": str(upper_ckpt),
                              "selected_iteration": picked["chosen"],
                              "collapsed": bool(picked["collapsed"]),
                              "from_report": picked["report"],
                              "stage2_surrogate_avoid_rate":
                                  picked["surrogate_avoid_rate"],
                              "stage2_surrogate_n_ball": picked["surrogate_n_ball"]},
                   "plan": plan, "episodes_per_env": episodes,
                   "num_envs": int(n), "rows": rows, "gap": gap,
                   "gap_threshold": GAP_THRESHOLD,
                   "recordings": (recordings or None),
                   "setup": setup,
                   "runtime_s": round(time.monotonic() - started, 1),
                   "split": "dev (규칙 11: test 분할은 열지 않는다)",
                   "note": ("[확실] **학습된 정책**을 돌렸다 - 사람 규칙이 아니다. "
                            "ⓐ·ⓑ는 같은 정책·같은 조건이고 신호 경로만 다르다")}
        out_path.write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                       default=str) + "\n", encoding="utf-8")
        if args.dump_closed_loop and closed_loop_records:
            Path(args.dump_closed_loop).write_text(json.dumps(
                {"stage": "f3_closed_loop_records",
                 "policy": "학습된 정책 (f3_policy_loop)",
                 "signal": args.signal, "seed": int(args.seed),
                 "upper_checkpoint": str(upper_ckpt),
                 "n_rows": len(closed_loop_records), "rows": closed_loop_records,
                 "note": ("[확실] **학습된 정책 아래**의 폐루프 에피소드 기록이다. "
                          "조용한 에피소드도 줄로 남는다(규칙 5). D193의 선행 "
                          "시간 표를 이 기록으로 다시 낸다")},
                indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
            print(f"[기록] {len(closed_loop_records)}줄 → {args.dump_closed_loop}")
        print(f"[policy-loop] -> {out_path}")
        env.close()
    return 0


if __name__ == "__main__":
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
