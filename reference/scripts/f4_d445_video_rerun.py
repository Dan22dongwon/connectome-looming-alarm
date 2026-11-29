"""D445 E - RTX 카메라 포함 GF 폐루프 **영상용 재실행** (원 D443 실행과 같은 공·씨·조건; 새 실행이다).
D443 실행기를 복사했고 바뀐 것: 블록 = NO-DODGE(조준 0.15) · G0 0.15 · G1sym 0.15 각 1에피소드(모든 환경에 공) · 에피소드 4.4 s ·
고른 환경(0 · 17)의 **RTX 머리 카메라 RGB · 작업자에 들어간 회색 크롭 · 작업자 진단값**을 스텝마다 저장한다.
대기 공은 D443과 같은 기존 규칙이다(조건 동일 · 환경 0·17은 영향 없음). 결과가 원 실행과 다르면 그대로 보고한다.

(아래는 D443 실행기 설명)
D443 - G0(등록 해독기) 대 G1sym(대칭 해독기) 폐루프 파일럿. D441 실행기(`f4_gf_closed_loop.py`)를 복사해
해독기만 블록마다 바꾼다 - GF 회로·인코더·카메라(−2.6°)·L3·L4·R0clip·접촉 판정은 같다. 계획은 `f4_d443_plan`.

(아래는 D441 실행기의 설명 그대로)
D441 V3 - GF 신경회로(L1·L2) → L3·L4 → R0clip G1(L5) 폐루프 파일럿 (RTX 머리 카메라 · 실제 공 접촉).

D403 부품을 **그대로** 쓴다 `[확실]`: 감지기 작업자 `f3_closed_loop.WorkerSignal`(⑥ circuit_gf, 보정
`f3_alarm_timing_v5c_pooled_fa010.json`), 카메라 `f3_closed_loop.head_camera_cfg`, 환경 `f3_env.DodgeVecEnv`
(공 거른 접촉 = 피격, 첫 착지 전까지). 바뀌는 것은 운동층(R0clip 프로필)과 상위층(L3·L4 `DodgeCommander`)뿐이다.
GF 신호는 L4의 속도 명령으로만 L5에 닿는다 - R0clip 관측(310)은 그대로다.

단계 (사전등록 D441):
  gate  : NO-DODGE(명령 0) 조준 0.00 · 0.15 · 0.80 - 접촉 센서 관문 + NO-DODGE 기준선. 실패하면 멈춘다
  gf    : 블록 ABBA (A −2.6° · B −3.4° × 조준 0.00 · 0.15), 블록마다 에피소드 2개(공 1 + 무공 1, 환경 절반씩 순서 바꿈)

    OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH ~/miniforge3/envs/isaac_env/bin/python \\
        scripts/f4_gf_closed_loop.py --label main
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

TIMING = "reports/f3_alarm_timing_v5c_pooled_fa010.json"      # 논문 2차 ⑥ 주 판독 보정 (D403)
GATE_EPISODE_S = 2.8                                          # 발사 ≤1.5 + 비행 0.6 + 여유


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    ap = argparse.ArgumentParser(description="D441 V3 GF 폐루프 파일럿")
    ap.add_argument("--label", default="main")
    ap.add_argument("--num_envs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--smoke", action="store_true", help="배선·시간 측정 - 결과에 쓰지 않는다")
    ap.add_argument("--budget_s", type=float, default=0.35 * 3600, help="이 실행이 쓸 수 있는 벽시계 상한")
    ap.add_argument("--policy", default="rough")
    ap.add_argument("--mass_randomisation", default="on")
    ap.add_argument("--heading", default="off")
    ap.add_argument("--seconds", type=float, default=1000.0)
    ap.add_argument("--stage", default="stand")
    ap.add_argument("--with_camera", action="store_true")
    ap.add_argument("--env_spacing", type=float, default=None)
    add_launcher_args(ap)
    args = ap.parse_args(argv)
    args.plain_floor = True
    if hasattr(args, "enable_cameras"):
        args.enable_cameras = True
    t_start = time.monotonic()

    import numpy as np

    from scripts import f1_logic as f1
    from scripts import f3_closed_loop as cl
    from scripts import f3_logic as f3
    from scripts import f4_r0clip_profile as rp
    from scripts import p1_logic as p1
    from scripts.f3_smoke import build
    import f4_d443_plan as dp
    import f4_v3_plan as vp

    cfg = rp.load()
    bad = rp.profile_problems(cfg) + rp.seed_problems(args.seed)
    if bad:
        raise SystemExit("프로필 관문 실패:\n  " + "\n  ".join(bad))
    if float(cfg["camera"]["pitch_correction_deg"]) != dp.ANGLE_DEG:
        raise SystemExit("설정 보정각이 −2.6°와 다르다")
    if args.seed != dp.SEED:
        raise SystemExit("사전등록 씨가 아니다")
    n_cfg = int(args.num_envs)
    aim_plans = {aim: dp.plan(aim, n_cfg, args.seed) for aim in (0.00, 0.15)}
    pp = dp.plan_problems(aim_plans)
    if pp:
        raise SystemExit("계획 관문 실패:\n  " + "\n  ".join(pp))
    for arm in dp.ARMS.values():
        for key in ("alarm_decoders", "timing"):
            if arm[key] and not (PROJECT_ROOT / arm[key]).is_file():
                raise SystemExit(f"해독기·보정 파일이 없다: {arm[key]}")
    plans = {f"{arm}_{aim:.2f}": aim_plans[aim] for arm in dp.ARMS for aim in (0.00, 0.15)}
    gate_plans = {"aim0.00": aim_plans[0.00], "aim0.15": aim_plans[0.15],
                  "far0.80": vp.ball_plan(vp.GATE_FAR_AIM_M, n_cfg, args.seed)}

    task, env_cfg, agent_cfg, setup = build(args, f1, f3, p1)
    rp.apply_env_cfg(env_cfg, cfg, setup)
    env_cfg.scene.head_cam = cl.head_camera_cfg(f3.POLICY_DT_S)
    label_dir = PROJECT_ROOT / "data" / "derived" / f"d445_video_{args.label}"
    out_path = PROJECT_ROOT / "reports" / "d445" / f"video_rerun_{args.label}.json"
    if label_dir.exists() or out_path.exists():
        raise SystemExit(f"이미 있다 - 덮지 않는다: {label_dir} / {out_path}")
    label_dir.mkdir(parents=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    SAVE_ENVS = (0, 17)
    EP_STEPS = int(round(4.4 / vp.POLICY_DT_S))
    payload = {"stage": "d445_video_rerun", "registered": "D445 E", "save_envs": SAVE_ENVS, "episode_s": 4.4, "arms": dp.ARMS, "blocks_order": dp.BLOCKS, "label": args.label, "smoke": bool(args.smoke),
               "seed": args.seed, "plans": plans, "gate_plans": gate_plans, "timing_file": TIMING,
               "blocks": [], "timings_s": {}}

    def save():
        payload["timings_s"]["total"] = time.monotonic() - t_start
        out_path.write_text(json.dumps(payload, ensure_ascii=False, default=str) + "\n", encoding="utf-8")

    with launch_simulation(env_cfg, args):
        import gymnasium as gym
        import torch
        from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_mul

        import isaaclab_tasks  # noqa: F401
        from isaaclab_rl.rsl_rl import (RslRlVecEnvWrapper, check_rsl_rl_version,
                                        create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg)

        from scripts.f1_dodge import _as_torch, ball_force_norms
        from scripts.f3_env import DodgeVecEnv, constant_silent_signal
        from src.encoder import features as fe

        env = gym.make(task, cfg=env_cfg)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        runner = create_rsl_rl_runner(wrapped, agent_cfg)
        ckpt = PROJECT_ROOT / cfg["motor_layer"]["checkpoint"]
        runner.load(str(ckpt))
        low = runner.get_inference_policy(device=wrapped.unwrapped.device)
        u = wrapped.unwrapped
        robot, camera, ball = u.scene["robot"], u.scene["head_cam"], u.scene["ball"]
        payload["r0clip_runtime"] = rp.runtime_checks(u, robot, cfg, ckpt)
        payload["setup"] = setup
        payload["joint_names"] = list(robot.joint_names)
        n, dev = u.num_envs, u.device
        head_idx = list(robot.body_names).index("head_link")
        cam_offset = torch.tensor(cfg["camera"]["offset_m"], device=dev, dtype=torch.float32).repeat(n, 1)
        state = {"corr_deg": dp.ANGLE_DEG, "plan": [None] * n}

        def pose_camera():
            corr = torch.tensor(f1.pitch_correction_quat(state["corr_deg"]), device=dev).repeat(n, 1)
            hp = _as_torch(robot.data.body_pos_w)[:, head_idx]
            hq = _as_torch(robot.data.body_quat_w)[:, head_idx]
            camera.set_world_poses(hp + quat_apply(hq, cam_offset), quat_mul(hq, corr), convention="world")

        stash = {}

        def frames_now():
            raw_rgb = _as_torch(camera.data.output["rgb"])[..., :3]
            rgb = raw_rgb.float().mean(dim=-1)
            crop = fe.crop_for_closed_loop(rgb.clamp(0, 255).to(torch.uint8).cpu().numpy())
            stash["rgb"] = raw_rgb[list(SAVE_ENVS)].to(torch.uint8).cpu().numpy()
            stash["crop"] = crop[list(SAVE_ENVS)].copy()
            return crop

        pose_log = []

        def pose_hook():
            rec = rp.write_pose1(u, robot, env_cfg, cfg, float(u.step_dt))
            pose_log.append(rec["gate_problems"])
            return rec

        class V3Env(DodgeVecEnv):
            """카메라를 스텝 앞에서 옮기고(D96), 리셋 뒤 **사전등록 계획**을 쓴다."""

            def step(self, actions):
                pose_camera()
                return super().step(actions)

            def reset(self):
                pose_camera()
                return super().reset()

            def _reset_episode(self, all_envs=False, env_ids=None):
                super()._reset_episode(all_envs=all_envs, env_ids=env_ids)
                ids = list(range(self.num_envs)) if (all_envs or env_ids is None) else list(env_ids)
                for e in ids:
                    p = state["plan"][e]
                    self.has_ball[e] = p is not None
                    self.launch_step[e] = int(p["launch_step"]) if p else 10_000
                    self.bearing[e] = float(p["bearing_deg"]) if p else 0.0
                    self.aim_dy[e] = float(p["aim_dy_m"]) if p else 0.0

        holder = {"fn": constant_silent_signal}
        dodge = V3Env(wrapped, low, lambda e, s: holder["fn"](e, s), seed=args.seed,
                      speed_m_s=vp.SPEED_M_S, distance_m=vp.DISTANCE_M, aim_lateral=True,
                      coupling=f3.MAIN_COUPLING, lead_aim=False, aim_noise_m=0.0,
                      action_mode="continuous", terminate_on_outcome=False, controller="r0clip",
                      dodge_command_m_s=float(cfg["motor_layer"]["dodge_command_m_s"]),
                      clear_target_m=0.22, shaping=False, post_reset_hook=pose_hook)
        # 에피소드 길이는 이 실행기가 정한다 - 환경 안에서 끝나면 작업자가 되돌림을 두 번 본다
        dodge.max_episode_length = 10 ** 6
        flight = float(dodge.flight)
        payload["flight_s"] = flight
        payload["hold"] = int(dodge.hold)
        bank = vp.CommanderBank(n)
        signal = None

        def run_episode(block, ep, steps, use_gf):
            state["plan"] = [block["plan_fn"](e, ep) for e in range(n)]
            bank.reset()
            obs, _ = dodge.reset()
            T = steps
            buf = {k: np.zeros((T, n) + s, np.float32) for k, s in (
                ("alarm", ()), ("side", ()), ("score", ()), ("cmd_vy", ()), ("hit", ()), ("fell", ()),
                ("contact", ()), ("root_pos", (3,)), ("root_quat", (4,)), ("joint_pos", (37,)),
                ("ball_pos", (3,)), ("ball_uvz", (3,)))}
            sel = {"rgb": np.zeros((T, len(SAVE_ENVS), 120, 160, 3), np.uint8),
                   "crop": np.zeros((T, len(SAVE_ENVS), 55, 160), np.uint8),
                   "cell_left": np.full((T, len(SAVE_ENVS)), np.nan, np.float32),
                   "cell_right": np.full((T, len(SAVE_ENVS)), np.nan, np.float32),
                   "detected": np.zeros((T, len(SAVE_ENVS)), np.float32)}
            for k in range(T):
                flat = obs["policy"]
                alarm = flat[:, 0].detach().cpu().numpy()
                side = flat[:, 2].detach().cpu().numpy()
                acts = bank.step(k * vp.POLICY_DT_S, alarm, side) if use_gf else np.zeros((n, 3))
                obs, _, _, _ = dodge.step(torch.tensor(acts, device=dev, dtype=torch.float32))
                cp = _as_torch(camera.data.pos_w)
                cq = _as_torch(camera.data.quat_w_ros)
                K = _as_torch(camera.data.intrinsic_matrices)[0]
                bpos = _as_torch(ball.data.root_pos_w)
                bl = quat_apply_inverse(cq, bpos - cp)
                bz = bl[:, 2]
                zz = bz.clamp_min(1e-6)
                buf["ball_uvz"][k] = torch.stack([K[0][0] * bl[:, 0] / zz + K[0][2],
                                                  K[1][1] * bl[:, 1] / zz + K[1][2], bz], -1).cpu().numpy()
                f = obs["policy"]
                buf["alarm"][k] = f[:, 0].cpu().numpy()
                buf["side"][k] = f[:, 2].cpu().numpy()
                buf["cmd_vy"][k] = acts[:, 1]
                if use_gf and signal is not None:
                    buf["score"][k] = np.asarray(signal.last_diagnostics.get("score") or [0.0] * n, np.float32)
                buf["hit"][k] = dodge.hit.float().cpu().numpy()
                buf["fell"][k] = dodge.fell.float().cpu().numpy()
                buf["contact"][k] = ball_force_norms(dodge.ball_contact, torch)[:, dodge.hit_ids].amax(1).cpu().numpy()
                buf["root_pos"][k] = _as_torch(robot.data.root_pos_w).cpu().numpy()
                buf["root_quat"][k] = _as_torch(robot.data.root_quat_w).cpu().numpy()
                buf["joint_pos"][k] = _as_torch(robot.data.joint_pos).cpu().numpy()
                buf["ball_pos"][k] = bpos.cpu().numpy()
                # 이 스텝 끝의 카메라 출력 = 같은 스텝 `_push_signal`에서 작업자가 받은 프레임과 같은 텐서
                raw_rgb = _as_torch(camera.data.output["rgb"])[..., :3]
                sel["rgb"][k] = raw_rgb[list(SAVE_ENVS)].to(torch.uint8).cpu().numpy()
                g = raw_rgb[list(SAVE_ENVS)].float().mean(dim=-1).clamp(0, 255).to(torch.uint8).cpu().numpy()
                sel["crop"][k] = fe.crop_for_closed_loop(g)
                if use_gf and signal is not None:
                    dg = signal.last_diagnostics
                    for j, e in enumerate(SAVE_ENVS):
                        for key in ("cell_left", "cell_right"):
                            v = (dg.get(key) or [None] * n)[e]
                            sel[key][k, j] = np.nan if v is None else float(v)
                        sel["detected"][k, j] = float(bool((dg.get("detected") or [False] * n)[e]))
            fn = label_dir / f"{block['name']}_ep{ep}.npz"
            np.savez_compressed(fn, **buf)
            np.savez_compressed(label_dir / f"{block['name']}_ep{ep}_camera.npz", **sel)
            has_ball = [p is not None for p in state["plan"]]
            rec_ep = {"has_ball": has_ball, "hit": [bool(h) for h in buf["hit"][-1]],
                      "fell": [bool(h) for h in buf["fell"].max(axis=0)],
                      "hit_body": [int(v) for v in dodge.hit_body], "alarm_step": [int(v) for v in dodge.alarm_step],
                      "first_cmd_step": [int(v) for v in dodge.first_cmd_step],
                      "move2cm_step": [int(v) for v in dodge.move2cm_step],
                      "hit_body_names": list(dodge.ball_contact.body_names)}
            return {"ep": ep, "file": str(fn.relative_to(PROJECT_ROOT)), "episode_records": rec_ep,
                    "commander": bank.summary() if use_gf else None,
                    "plan": state["plan"]}

        # ------------------------------------------------ 관문 + NO-DODGE ---------- #
        gate_steps = int(round(GATE_EPISODE_S / vp.POLICY_DT_S))
        gate_hits = {}
        for key, gp in [(k, v) for k, v in gate_plans.items() if k == "aim0.15"]:
            t0 = time.monotonic()
            state["corr_deg"] = dp.ANGLE_DEG
            blk = {"name": f"gate_{key}", "plan_fn": (lambda e, ep, gp=gp: gp[e])}
            r = run_episode(blk, 0, EP_STEPS, use_gf=False)
            hits = [bool(h) for h in r["episode_records"]["hit"]]
            gate_hits[key] = hits
            payload["blocks"].append({"name": blk["name"], "kind": "no_dodge", "angle": "A",
                                      "wall_s": time.monotonic() - t0, "episodes": [r]})
            print(f"[d445v] NO-DODGE {key}: 피격 {sum(hits)}/{len(hits)} ({time.monotonic() - t0:.0f}s)", flush=True)
        payload["gate"] = {"note": "영상용 재실행 - 관문 대신 NO-DODGE 한 블록만", "hits": gate_hits, "pass": True}
        payload["pose1_gate_problems_total"] = sum(len(x) for x in pose_log)
        save()
        if not payload["gate"]["pass"]:
            print("[d443] 접촉 관문 실패 - GF 블록을 돌리지 않는다", flush=True)
            env.close()
            return 2
        # ------------------------------------------------ GF 폐루프 블록 ----------- #
        workers = {}
        for arm, spec in dp.ARMS.items():
            workers[arm] = cl.WorkerSignal(
                "circuit_gf", frames_now, n_envs=int(n), rows=fe.CLOSED_LOOP_ROWS, cols=160,
                fps=round(1.0 / f3.POLICY_DT_S, 1), seed=args.seed, timing=str(PROJECT_ROOT / spec["timing"]),
                pilot_config=str(PROJECT_ROOT / "configs" / "F3_connectome.yaml"),
                alarm_decoders=(None if spec["alarm_decoders"] is None else str(PROJECT_ROOT / spec["alarm_decoders"])),
                decoders=None, readout_report=None, swap=None)
        payload["worker_reports"] = {a: w.worker_report for a, w in workers.items()}
        blocks = (("G0", 0.15), ("G1sym", 0.15))
        try:
            for angle, aim in blocks:
                signal = workers[angle]
                holder["fn"] = signal
                t0 = time.monotonic()
                used = t0 - t_start
                per_block = None
                done_blocks = [b for b in payload["blocks"] if b["kind"] == "gf"]
                if done_blocks:
                    per_block = sum(b["wall_s"] for b in done_blocks) / len(done_blocks)
                if per_block is not None and used + per_block > args.budget_s:
                    payload["stopped_for_budget"] = {"used_s": used, "per_block_s": per_block}
                    print("[d443] 예산 초과 예상 - 남은 블록을 돌리지 않는다", flush=True)
                    break
                state["corr_deg"] = dp.ANGLE_DEG
                plan = plans[f"{angle}_{aim:.2f}"]
                blk = {"name": f"gf_{angle}_{aim:.2f}", "plan_fn": (lambda e, ep, plan=plan: plan[e])}
                eps = []
                eps.append(run_episode(blk, 0, EP_STEPS, use_gf=True))
                payload["blocks"].append({"name": blk["name"], "kind": "gf", "angle": angle,
                                          "decoder": angle, "angle_deg": dp.ANGLE_DEG, "aim_m": aim,
                                          "wall_s": time.monotonic() - t0, "episodes": eps})
                hits = [h for r in eps for h, hb in zip(r["episode_records"]["hit"],
                                                       r["episode_records"]["has_ball"]) if hb]
                print(f"[d445v] {blk['name']}: 공 {len(hits)} 피격 {sum(hits)} ({time.monotonic() - t0:.0f}s)",
                      flush=True)
                save()
        finally:
            payload["signal_reports"] = {a: w.report() for a, w in workers.items()}
            payload["signal_episode_rows"] = {a: list(getattr(w, "episode_rows", []) or []) for a, w in workers.items()}
            for w in workers.values():
                w.close()
        save()
        env.close()
    return 0


if __name__ == "__main__":
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
