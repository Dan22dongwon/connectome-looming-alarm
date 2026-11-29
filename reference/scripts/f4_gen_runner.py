"""일반화 탐색 실행기 (D452 F - CPU 개발만, **실행 승인 없음**, 계획 docs/d452_generalisation_plan.md).
D452 실행기를 복사했고 바뀐 것: 계획 `f4_gen_plan`(환경마다 속도 · 거리 · 조준 크기 · 방위) · 씨 20261207 ·
발사 때 환경을 (속도, 거리)로 묶어 묶음마다 전역값을 바꿔 원래 `_launch`를 부른다(f3_env.py는 바꾸지 않는다) · 산출 경로 gen.

(아래는 D452 설명)
D452 - 좌우 상호작용(H1 · H2) 확인 실험 실행기 (사전등록 docs/d452_prereg.md). D450 실행기를 복사했고 바뀐 것:
거울 짝 계획(`f4_d452_plan`, 6블록 × 16 짝 = 192 공 조건) · 공 에피소드만(무공 없음) · 씨 20261202 · 산출 경로 d452.

(아래는 D450 설명)
D450 F - GF 대 TTC 256쌍 확인 실험 실행기 (사전등록 docs/d450_prereg.md). D448 실행기를 복사했고 바뀐 것:
세 팔(G0 · G1sym · TTC ⑦-d321) · 8블록 × 32쌍 · 블록마다 새 계획(`f4_d450_plan.block_plan`, 층화 연속 방위)을 세 팔에 똑같이 ·
블록마다 팔 순서 회전 · 감지기별 작업자 씨(`WORKER_SEED`) · 실행 전 모든 설정 · 파일 해시 기록 · 예산 예측 중단.

(아래는 D448 설명)
D448 D - TTC ⑦-d321 폐루프 독립 진단 (D447 실행기 복사, 바뀐 것: 씨 20261206 · 리셋 관문에서도 TTC 점수 기록 ·
산출 경로 d448). 알고리즘·보정·장면·명령 규칙은 D447과 같다.

(아래는 D447 설명)
D447 A - TTC ⑦-d321 폐루프 진단 (G0 대조 · 무공 32 에피소드씩 · 씨 20261203). D445 실행기를 복사했고 바뀐 것:
팔 = G0 · TTC ⑦-d321(D321 보정) · 실행 전 보정 관문(폐기 보정 거부)·파일 해시·TTC 경로 코드 불변 확인 · 리셋 관문 두 팔 모두 ·
TTC 블록의 회색 크롭(작업자 입력) 저장. 대기 공은 D445 수정 판(자기 원점 + (50, 50, r)).

(아래는 D445 실행기 설명)
D445 D - GF 대 TTC 탐색 파일럿 (6팔: G0 · G1sym · TTC ⑦ · 재배선 KEEPW1 · NO-DODGE(관문) · ORACLE 평가용 상한).
D443 실행기를 복사했고, 바뀐 것: 대기 공을 **자기 환경 원점 + (50, 50, r)**에 둔다(D445 C, 결함 수정 버전) ·
팔별 감지기 작업자 · ORACLE은 `src/eval/f4_oracle_alarm`(정답은 eval 안에서만) · 리셋 뒤 1 s 무공 경보 관문 · 블록 우선순위.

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
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--i_have_gpu_approval", action="store_true", help="승인 전에는 실행하지 않는다")
    ap.add_argument("--smoke", action="store_true", help="배선·시간 측정 - 결과에 쓰지 않는다")
    ap.add_argument("--budget_s", type=float, default=1380.0, help="이 실행이 쓸 수 있는 벽시계 상한")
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
    import f4_d445_plan as pp
    import f4_d446_plan as tp
    import f4_gen_plan as cp
    import f4_d452_plan as mp
    import hashlib
    import subprocess
    import f4_v3_plan as vp

    cfg = rp.load()
    bad = rp.profile_problems(cfg) + rp.seed_problems(args.seed)
    if bad:
        raise SystemExit("프로필 관문 실패:\n  " + "\n  ".join(bad))
    if float(cfg["camera"]["pitch_correction_deg"]) != dp.ANGLE_DEG:
        raise SystemExit("설정 보정각이 −2.6°와 다르다")
    if not args.i_have_gpu_approval:
        raise SystemExit("일반화 탐색은 GPU 승인 전에는 실행하지 않는다 (D452 결정)")
    if args.seed != cp.SEED:
        raise SystemExit(f"일반화 탐색 씨는 {cp.SEED}이다")
    bad = tp.ttc_calibration_problems(tp.TTC_D321_TIMING)
    if bad or not tp.ttc_calibration_problems(tp.TTC_OLD_TIMING):
        raise SystemExit("TTC 보정 관문 실패: " + "; ".join(bad or ["폐기 보정이 거부되지 않는다"]))
    code = ["scripts/d452_analysis.py", "scripts/f4_gen_runner.py", "scripts/f4_gen_plan.py", "docs/d452_generalisation_plan.md", "configs/F4_gf_r0clip.yaml",
            "scripts/f4_v3_plan.py", "scripts/f4_gf_control.py", "scripts/f3_env.py", "src/circuit/online.py",
            "src/baselines/ttc_integrator.py", "src/baselines/ttc_window.py", "src/baselines/ttc.py",
            "src/baselines/common.py", "src/encoder/input_mapping.py",
            "scripts/f3_closed_loop.py", "scripts/f3_detector_worker.py", "src/encoder/streaming.py", "src/encoder/features.py"]
    if any(not (PROJECT_ROOT / f).is_file() for f in code) or subprocess.run(["git", "diff", "--quiet", "HEAD", "--"] + code, cwd=PROJECT_ROOT).returncode != 0:
        raise SystemExit("TTC·작업자·인코더 코드가 커밋과 다르다 - 진단하지 않는다")
    sha = lambda f: hashlib.sha256((PROJECT_ROOT / f).read_bytes()).hexdigest()
    provenance = {"ttc_timing": {"path": tp.TTC_D321_TIMING, "sha256": sha(tp.TTC_D321_TIMING)},
                  "ttc_timing_refused": tp.TTC_OLD_TIMING, "alarm_decoders": {"path": "reports/f3_alarm_decoders.json",
                  "sha256": sha("reports/f3_alarm_decoders.json")},
                  "g0_timing": {"path": pp.ARMS["G0"]["timing"], "sha256": sha(pp.ARMS["G0"]["timing"])},
                  "g1sym_decoders": {"path": pp.ARMS["G1sym"]["alarm_decoders"], "sha256": sha(pp.ARMS["G1sym"]["alarm_decoders"])},
                  "g1sym_timing": {"path": pp.ARMS["G1sym"]["timing"], "sha256": sha(pp.ARMS["G1sym"]["timing"])},
                  "direction_decoders": {"path": "reports/f3_decoders.json", "sha256": sha("reports/f3_decoders.json")},
                  "profile": {"path": "configs/F4_gf_r0clip.yaml", "sha256": sha("configs/F4_gf_r0clip.yaml")},
                  "checkpoint": {"path": cfg["motor_layer"]["checkpoint"], "sha256": sha(cfg["motor_layer"]["checkpoint"])},
                  "pose1": {"path": "reports/f4/f4_init_pose_single_reset.json", "sha256": sha("reports/f4/f4_init_pose_single_reset.json")},
                  "runner": {"path": "scripts/f4_gen_runner.py", "sha256": sha("scripts/f4_gen_runner.py")},
                  "plan_module": {"path": "scripts/f4_gen_plan.py", "sha256": sha("scripts/f4_gen_plan.py")},
                  "prereg": {"path": "docs/d452_generalisation_plan.md", "sha256": sha("docs/d452_generalisation_plan.md")},
                  "analysis": {"path": "scripts/d452_analysis.py", "sha256": sha("scripts/d452_analysis.py")},
                  "worker_seeds": cp.WORKER_SEED,
                  "code_unchanged_vs_HEAD": code,
                  "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT).decode().strip()}
    n_cfg = int(args.num_envs)
    block_plans = cp.all_plans(args.seed)
    pk = pp.park_problems(pp.grid_origins(n_cfg), "local")
    if pk["problems"]:
        raise SystemExit("대기 공 수정 프로필 관문 실패: " + "; ".join(pk["problems"]))
    plan_bad = cp.plan_problems(block_plans)
    if plan_bad:
        raise SystemExit("계획 관문 실패:\n  " + "\n  ".join(plan_bad))
    ARMS_D447 = {"G0": pp.ARMS["G0"], "G1sym": pp.ARMS["G1sym"], "TTC_d321": tp.TTC_ARM}
    for arm in ARMS_D447.values():
        for key in ("alarm_decoders", "timing", "readout_report"):
            if arm.get(key) and not (PROJECT_ROOT / arm[key]).is_file():
                raise SystemExit(f"해독기·보정 파일이 없다: {arm[key]}")
    plans = {f"block{b}": pl for b, pl in enumerate(block_plans)}
    gate_plans = {"aim0.15": mp.block_plan(0),                    # 접촉 관문은 D452와 같은 0.15 계획 (전역 속도 · 거리)
                  "far0.80": vp.ball_plan(vp.GATE_FAR_AIM_M, n_cfg, args.seed)}

    task, env_cfg, agent_cfg, setup = build(args, f1, f3, p1)
    rp.apply_env_cfg(env_cfg, cfg, setup)
    env_cfg.scene.head_cam = cl.head_camera_cfg(f3.POLICY_DT_S)
    label_dir = PROJECT_ROOT / "data" / "derived" / f"gen_{args.label}"
    out_path = PROJECT_ROOT / "reports" / "gen" / f"gen_{args.label}.json"
    if label_dir.exists() or out_path.exists():
        raise SystemExit(f"이미 있다 - 덮지 않는다: {label_dir} / {out_path}")
    label_dir.mkdir(parents=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"stage": "generalisation", "registered": "미등록 - 실행 전 별도 등록 필요", "arms": ARMS_D447, "provenance": provenance,
               "blocks_order": [list(cp.block_order(b)) for b in range(cp.N_BLOCKS)],
               "factors": {"speed": cp.SPEED_RANGE, "distance": cp.DIST_RANGE, "aims": cp.AIMS},
               "park_profile": {"rule": "local", "offset": pp.PARK_LOCAL, "check": pk,
                                "note": "[확실] 결함 수정 버전 - 대기 공을 자기 환경 원점 + (50, 50, r)에 둔다"},
               "gate_rule": "docs/d452_generalisation_plan.md", "label": args.label, "smoke": bool(args.smoke),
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

        crop_log = {"on": False, "frames": []}

        def frames_now():
            rgb = _as_torch(camera.data.output["rgb"])[..., :3].float().mean(dim=-1)
            crop = fe.crop_for_closed_loop(rgb.clamp(0, 255).to(torch.uint8).cpu().numpy())
            if crop_log["on"]:
                crop_log["frames"].append(crop.copy())          # TTC 블록 - 작업자에 들어간 입력 그대로
            return crop

        pose_log = []

        def pose_hook():
            rec = rp.write_pose1(u, robot, env_cfg, cfg, float(u.step_dt))
            pose_log.append(rec["gate_problems"])
            return rec

        origins = _as_torch(u.scene.env_origins).clone()
        park = torch.tensor(pp.PARK_LOCAL, device=dev, dtype=torch.float32)

        class V3Env(DodgeVecEnv):
            """카메라를 스텝 앞에서 옮기고(D96), 리셋 뒤 **사전등록 계획**을 쓴다."""

            def step(self, actions):
                pose_camera()
                return super().step(actions)

            def reset(self):
                pose_camera()
                return super().reset()

            def _park_ball(self, idx):
                """D445 C: 자기 환경 원점 + (50, 50, r) (네 환경 사이, 모든 카메라의 먼 면 밖)."""
                st = self.ball.data.default_root_state.clone()
                st[:, 0:3] = origins + park
                st[:, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=dev)
                st[:, 7:13] = 0.0
                self.ball.write_root_state_to_sim(st[idx], env_ids=idx)

            def _reset_episode(self, all_envs=False, env_ids=None):
                super()._reset_episode(all_envs=all_envs, env_ids=env_ids)
                ids = list(range(self.num_envs)) if (all_envs or env_ids is None) else list(env_ids)
                for e in ids:
                    p = state["plan"][e]
                    self.has_ball[e] = p is not None
                    self.launch_step[e] = int(p["launch_step"]) if p else 10_000
                    self.bearing[e] = float(p["bearing_deg"]) if p else 0.0
                    self.aim_dy[e] = float(p["aim_dy_m"]) if p else 0.0

            def _launch(self, idx):
                """환경별 속도 · 거리: (속도, 거리) 묶음마다 전역값을 바꿔 부모의 발사를 부른다."""
                groups = cp.launch_groups([int(e) for e in idx.tolist()], state["plan"])
                keep = (self.speed, self.distance, self.flight)
                try:
                    for (spd, dist), envs in groups.items():
                        self.speed, self.distance = spd, dist
                        self.flight = f3.flight_time(spd, dist)
                        super()._launch(torch.tensor(envs, device=dev, dtype=torch.long))
                finally:
                    self.speed, self.distance, self.flight = keep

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
                if signal is not None:                      # D448: 리셋 관문(명령 0)에서도 점수 기록
                    buf["score"][k] = np.asarray(signal.last_diagnostics.get("score") or [0.0] * n, np.float32)
                buf["hit"][k] = dodge.hit.float().cpu().numpy()
                buf["fell"][k] = dodge.fell.float().cpu().numpy()
                buf["contact"][k] = ball_force_norms(dodge.ball_contact, torch)[:, dodge.hit_ids].amax(1).cpu().numpy()
                buf["root_pos"][k] = _as_torch(robot.data.root_pos_w).cpu().numpy()
                buf["root_quat"][k] = _as_torch(robot.data.root_quat_w).cpu().numpy()
                buf["joint_pos"][k] = _as_torch(robot.data.joint_pos).cpu().numpy()
                buf["ball_pos"][k] = bpos.cpu().numpy()
            fn = label_dir / f"{block['name']}_ep{ep}.npz"
            np.savez_compressed(fn, **buf)
            if crop_log["on"] and crop_log["frames"]:
                np.savez_compressed(label_dir / f"{block['name']}_ep{ep}_crops.npz", crops=np.stack(crop_log["frames"]))
                crop_log["frames"] = []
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
        for key, gp in gate_plans.items():
            t0 = time.monotonic()
            state["corr_deg"] = dp.ANGLE_DEG
            blk = {"name": f"gate_{key}", "plan_fn": (lambda e, ep, gp=gp: gp[e])}
            r = run_episode(blk, 0, gate_steps if not args.smoke else gate_steps, use_gf=False)
            hits = [bool(h) for h in r["episode_records"]["hit"]]
            gate_hits[key] = hits
            payload["blocks"].append({"name": blk["name"], "kind": "no_dodge", "angle": "A",
                                      "wall_s": time.monotonic() - t0, "episodes": [r]})
            print(f"[d445] 관문 {key}: 피격 {sum(hits)}/{len(hits)} ({time.monotonic() - t0:.0f}s)", flush=True)
        gate_hits["aim0.00"] = gate_hits["aim0.15"]            # D447은 0.15만 잰다 (같은 관문 함수에 넣기 위한 자리)
        payload["gate"] = vp.gate_verdict(gate_hits)
        payload["gate"]["note"] = "D447: 조준 0.15 · 0.80 두 블록만 잼 (aim0.00 칸은 0.15 값 복사)"
        payload["pose1_gate_problems_total"] = sum(len(x) for x in pose_log)
        save()
        if not payload["gate"]["pass"]:
            print("[d445] 접촉 관문 실패 - GF 블록을 돌리지 않는다", flush=True)
            env.close()
            return 2
        # ------------------------------------------------ GF 폐루프 블록 ----------- #
        from src.eval.f4_oracle_alarm import oracle_signal_factory

        workers = {}
        for arm, spec in ARMS_D447.items():
            workers[arm] = cl.WorkerSignal(
                spec["detector"], frames_now, n_envs=int(n), rows=fe.CLOSED_LOOP_ROWS, cols=160,
                fps=round(1.0 / f3.POLICY_DT_S, 1), seed=cp.WORKER_SEED[arm],
                timing=(None if spec["timing"] is None else str(PROJECT_ROOT / spec["timing"])),
                pilot_config=str(PROJECT_ROOT / "configs" / "F3_connectome.yaml"),
                alarm_decoders=(None if spec["alarm_decoders"] is None else str(PROJECT_ROOT / spec["alarm_decoders"])),
                decoders=None,
                readout_report=(None if spec["readout_report"] is None else str(PROJECT_ROOT / spec["readout_report"])),
                swap=None)
        payload["worker_reports"] = {a: w.worker_report for a, w in workers.items()}
        oracle_fn = oracle_signal_factory(1)
        # ---- 리셋 뒤 1 s 무공 경보 관문 (대기 공 수정 확인, 모든 환경 · 모든 작업자 팔) ----
        reset_alarms = {}
        rsteps = int(round(pp.RESET_WINDOW_S / vp.POLICY_DT_S))
        for arm, w in workers.items():                     # D447: 두 팔 모두 (사전등록 관문)
            holder["fn"] = w
            signal = w
            crop_log["on"] = arm.startswith("TTC")
            rr = run_episode({"name": f"resetcheck_{arm}", "plan_fn": (lambda e, ep: None)}, 0, rsteps, use_gf=False)
            reset_alarms[arm] = int(np.load(PROJECT_ROOT / rr["file"])["alarm"].max(axis=0).sum())
        payload["reset_check"] = {"window_s": pp.RESET_WINDOW_S, "alarmed_envs": reset_alarms,
                                  "pass": all(v == 0 for v in reset_alarms.values())}
        save()
        print(f"[d445] 리셋 관문 {reset_alarms}", flush=True)
        if not payload["reset_check"]["pass"]:
            # D447은 진단이다 - 관문 실패를 기록하고, 원인 분석용 영상·점수·상태를 남기려 무공 블록은 그대로 한 번 돈다(반복 없음)
            print("[d447] 리셋 관문 실패 - 기록 후 진단 블록은 한 번 진행", flush=True)
        expected = {"G0": 67.0, "G1sym": 67.0, "TTC_d321": 40.0}         # D450 실측의 절반 (블록 = 공 에피소드 1개)
        try:
            stop = False
            for bi in range(cp.N_BLOCKS):
                plan = block_plans[bi]
                for angle in cp.block_order(bi):
                    signal = workers.get(angle)
                    holder["fn"] = signal
                    crop_log["on"] = angle.startswith("TTC")
                    t0 = time.monotonic()
                    used = t0 - t_start
                    done = [x["wall_s"] for x in payload["blocks"] if x["kind"] == "gf" and x["angle"] == angle]
                    per = max(done) if done else expected[angle]
                    if used + 1.1 * per > args.budget_s:
                        payload["stopped_for_budget"] = {"used_s": used, "next": [bi, angle], "predicted_s": per}
                        print(f"[gen] 예산 초과 예상 - 블록 {bi} {angle}부터 돌리지 않는다", flush=True)
                        stop = True
                        break
                    state["corr_deg"] = dp.ANGLE_DEG
                    blk = {"name": f"gf_{angle}_b{bi}",
                           "plan_fn": (lambda e, ep, plan=plan: plan[e])}          # 모든 환경이 공 (거울 짝)
                    eps = [run_episode(blk, 0, vp.EPISODE_STEPS, use_gf=True)]
                    payload["blocks"].append({"name": blk["name"], "kind": "gf", "angle": angle, "block": bi,
                                              "decoder": angle, "angle_deg": dp.ANGLE_DEG, "aim_m": cp.AIM_M,
                                              "wall_s": time.monotonic() - t0, "episodes": eps})
                    hits = [h for r in eps for h, hb in zip(r["episode_records"]["hit"],
                                                           r["episode_records"]["has_ball"]) if hb]
                    print(f"[gen] 블록 {bi} {angle}: 공 {len(hits)} 피격 {sum(hits)} ({time.monotonic() - t0:.0f}s, 누적 {time.monotonic() - t_start:.0f}s)",
                          flush=True)
                    save()
                if stop:
                    break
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
