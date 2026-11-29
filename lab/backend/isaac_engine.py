"""[확실] Interactive Lab engine: one persistent single-environment Isaac Lab process that runs the
**real** D450 closed loop for one user-specified ball at a time.

Chain per run (all research code, imported read-only from the frozen repository):
RTX head camera (`f3_closed_loop.head_camera_cfg`, −2.6° correction) → grey crop
(`features.crop_for_closed_loop`) → detector worker subprocess (`f3_closed_loop.WorkerSignal`:
encoder → LC4/LPLC2 input mapping → GF circuit or TTC integrator → the arm's registered alarm
decoder + threshold + 2-frame confirmation, direction decoder) → L3/L4 `CommanderBank`
(`f4_v3_plan`, `f4_gf_control.DodgeCommander`) → R0clip G1 policy (`f4_r0clip_profile`,
checkpoint sha f7d9a189…) → PhysX → ball-contact hit judgment (`f3_env.DodgeVecEnv`).

This file is a trimmed copy of `scripts/f4_d450_confirm.py` with these lab-only differences
(also written into every run record under `lab_differences`):
  * 1 environment instead of 32; a fresh detector worker per run (its first-episode RNG
    stream), so the same seed gives the same Poisson input noise;
  * ball plan (bearing, aim, launch time, speed, distance) comes from the user, not from the
    registered block plan; `torch`/`numpy` RNGs are reseeded with the run seed before reset;
  * every policy step also stores body positions and the crop the worker saw (for display);
  * no gate/reset-check blocks, no budget logic; outputs go to the lab run directory only.

Jobs arrive as JSON files in `<runs>/_queue/`; progress and results are written to
`<runs>/<run_id>/`. Launch with the lab server (`lab/backend/lab_server.py`), not by hand.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import research_link as rl  # noqa: E402

RESEARCH = rl.RESEARCH_ROOT
sys.path.insert(0, str(RESEARCH))
sys.path.insert(0, str(RESEARCH / "scripts"))

LAB_ENV_SEED = 20261130                 # [확실] startup seed of the lab scene (mass draw); not a D450 seed


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, default=float), encoding="utf-8")
    os.replace(tmp, path)


def main(argv=None) -> int:              # noqa: C901
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    ap = argparse.ArgumentParser(description="Interactive Lab Isaac engine")
    ap.add_argument("--runs_dir", default=str(rl.RUNS_DIR))
    ap.add_argument("--num_envs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=LAB_ENV_SEED)
    ap.add_argument("--policy", default="rough")
    ap.add_argument("--mass_randomisation", default="on")
    ap.add_argument("--heading", default="off")
    ap.add_argument("--seconds", type=float, default=1000.0)
    ap.add_argument("--stage", default="stand")
    ap.add_argument("--with_camera", action="store_true")
    ap.add_argument("--env_spacing", type=float, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--idle_minutes", type=float, default=20.0,
                    help="exit (freeing the GPU) after this long without a job; 0 = never")
    ap.add_argument("--run_wall_s", type=float, default=600.0, help="abort a condition that runs longer than this")
    add_launcher_args(ap)
    args = ap.parse_args(argv)
    args.plain_floor = True
    if hasattr(args, "enable_cameras"):
        args.enable_cameras = True
    runs = Path(args.runs_dir)
    queue = runs / "_queue"
    queue.mkdir(parents=True, exist_ok=True)
    engine_file = runs / "_engine.json"
    engine = {"state": "starting", "pid": os.getpid(), "started_at": time.time(), "problems": []}
    write_json(engine_file, engine)

    status = rl.research_status()
    if status["problems"]:
        engine.update(state="refused", problems=status["problems"])
        write_json(engine_file, engine)
        return 2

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
    import f4_v3_plan as vp

    cfg = rp.load()
    bad = rp.profile_problems(cfg) + rp.seed_problems(args.seed)
    if float(cfg["camera"]["pitch_correction_deg"]) != dp.ANGLE_DEG:
        bad.append("camera correction differs from −2.6°")
    bad += tp.ttc_calibration_problems(tp.TTC_D321_TIMING)
    research_arms = {"G0": pp.ARMS["G0"], "G1sym": pp.ARMS["G1sym"], "TTC_d321": tp.TTC_ARM}
    for name, spec in research_arms.items():
        mine = {k: v for k, v in rl.ARMS[name].items() if k != "label"}
        theirs = {k: v for k, v in spec.items() if k != "label"}
        if mine != theirs:
            bad.append(f"arm {name} differs from research definition: {theirs}")
    if bad:
        engine.update(state="refused", problems=bad)
        write_json(engine_file, engine)
        return 2

    task, env_cfg, agent_cfg, setup = build(args, f1, f3, p1)
    rp.apply_env_cfg(env_cfg, cfg, setup)
    env_cfg.scene.head_cam = cl.head_camera_cfg(f3.POLICY_DT_S)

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
        ckpt = RESEARCH / cfg["motor_layer"]["checkpoint"]
        runner.load(str(ckpt))
        low = runner.get_inference_policy(device=wrapped.unwrapped.device)
        u = wrapped.unwrapped
        robot, camera, ball = u.scene["robot"], u.scene["head_cam"], u.scene["ball"]
        runtime = rp.runtime_checks(u, robot, cfg, ckpt)
        n, dev = u.num_envs, u.device
        head_idx = list(robot.body_names).index("head_link")
        cam_offset = torch.tensor(cfg["camera"]["offset_m"], device=dev, dtype=torch.float32).repeat(n, 1)
        state = {"corr_deg": dp.ANGLE_DEG, "plan": [None] * n}

        def pose_camera():
            corr = torch.tensor(f1.pitch_correction_quat(state["corr_deg"]), device=dev).repeat(n, 1)
            hp = _as_torch(robot.data.body_pos_w)[:, head_idx]
            hq = _as_torch(robot.data.body_quat_w)[:, head_idx]
            camera.set_world_poses(hp + quat_apply(hq, cam_offset), quat_mul(hq, corr), convention="world")

        crop_log = {"frames": [], "seen": False}

        def frames_now():
            rgb = _as_torch(camera.data.output["rgb"])[..., :3].float().mean(dim=-1)
            crop = fe.crop_for_closed_loop(rgb.clamp(0, 255).to(torch.uint8).cpu().numpy())
            crop_log["frames"].append(crop[0].copy())          # exactly what goes to the worker
            crop_log["seen"] = True
            return crop

        def pose_hook():
            return rp.write_pose1(u, robot, env_cfg, cfg, float(u.step_dt))

        origins = _as_torch(u.scene.env_origins).clone()
        park = torch.tensor(pp.PARK_LOCAL, device=dev, dtype=torch.float32)

        class LabEnv(DodgeVecEnv):
            def step(self, actions):
                pose_camera()
                return super().step(actions)

            def reset(self):
                pose_camera()
                return super().reset()

            def _park_ball(self, idx):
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

        holder = {"fn": constant_silent_signal}
        dodge = LabEnv(wrapped, low, lambda e, s: holder["fn"](e, s), seed=args.seed,
                       speed_m_s=vp.SPEED_M_S, distance_m=vp.DISTANCE_M, aim_lateral=True,
                       coupling=f3.MAIN_COUPLING, lead_aim=False, aim_noise_m=0.0,
                       action_mode="continuous", terminate_on_outcome=False, controller="r0clip",
                       dodge_command_m_s=float(cfg["motor_layer"]["dodge_command_m_s"]),
                       clear_target_m=0.22, shaping=False, post_reset_hook=pose_hook)
        dodge.max_episode_length = 10 ** 6
        bank = vp.CommanderBank(n)
        body_names = list(robot.body_names)
        ball_radius = float(f1.BALL_RADIUS_M)
        engine.update(state="ready", runtime=runtime, body_names=body_names, joint_names=list(robot.joint_names),
                      setup={k: setup[k] for k in setup if k in ("seed", "mass_randomisation", "usd_path", "ball", "f3")},
                      research=status, env_seed=args.seed, ready_at=time.time(), ball_radius_m=ball_radius,
                      hold=int(dodge.hold), physics_dt_s=float(u.sim.cfg.dt))
        write_json(engine_file, engine)
        print("[lab] engine ready", flush=True)

        def run_arm(run_dir: Path, job: dict, arm: str, progress) -> dict:
            c = job["cfg"]
            spec = rl.ARMS[arm]
            seed = int(c["seed"])
            dodge.speed = float(c["speed_m_s"])
            dodge.distance = float(c["distance_m"])
            dodge.flight = f3.flight_time(dodge.speed, dodge.distance)
            dodge.flight_steps = f3.flight_steps(dodge.speed, dodge.distance)
            state["plan"] = [{"launch_step": int(c["launch_step"]), "bearing_deg": float(c["bearing_deg"]),
                              "aim_dy_m": float(c["aim_dy_m"])}]
            signal = None
            if spec["kind"] == "worker":
                signal = cl.WorkerSignal(
                    spec["detector"], frames_now, n_envs=int(n), rows=fe.CLOSED_LOOP_ROWS, cols=160,
                    fps=round(1.0 / f3.POLICY_DT_S, 1), seed=seed,
                    timing=str(RESEARCH / spec["timing"]),
                    pilot_config=str(RESEARCH / rl.PILOT_CONFIG),
                    alarm_decoders=(None if spec["alarm_decoders"] is None else str(RESEARCH / spec["alarm_decoders"])),
                    decoders=None, readout_report=None, swap=None)
                holder["fn"] = signal
            else:
                holder["fn"] = constant_silent_signal
            use_gf = signal is not None
            torch.manual_seed(seed)
            np.random.seed(seed % (2 ** 32))
            dodge.rng = np.random.default_rng(seed)
            crop_log["frames"] = []
            bank.reset()
            t0 = time.monotonic()
            obs, _ = dodge.reset()
            if not crop_log["frames"]:
                frames_now()                           # NO-DODGE: no worker - record the reset view too
            T = int(round(rl.episode_seconds(c) / vp.POLICY_DT_S))
            B = len(body_names)
            buf = {k: np.zeros((T, n) + s, np.float32) for k, s in (
                ("alarm", ()), ("side", ()), ("score", ()), ("cmd_vy", ()), ("hit", ()), ("fell", ()),
                ("contact", ()), ("root_pos", (3,)), ("root_quat", (4,)), ("joint_pos", (37,)),
                ("ball_pos", (3,)), ("ball_uvz", (3,)), ("body_pos", (B, 3)),
                ("cell_left", ()), ("cell_right", ()), ("detected", ()), ("size_deg", ()), ("azimuth_deg", ()))}
            try:
                for k in range(T):
                    if time.monotonic() - t0 > args.run_wall_s:
                        raise TimeoutError(f"{arm}: wall-clock limit {args.run_wall_s:.0f} s exceeded at step {k}/{T}")
                    flat = obs["policy"]
                    alarm = flat[:, 0].detach().cpu().numpy()
                    side = flat[:, 2].detach().cpu().numpy()
                    acts = bank.step(k * vp.POLICY_DT_S, alarm, side) if use_gf else np.zeros((n, 3))
                    crop_log["seen"] = False
                    obs, _, _, _ = dodge.step(torch.tensor(acts, device=dev, dtype=torch.float32))
                    if not crop_log["seen"]:
                        frames_now()                   # NO-DODGE: no worker - record the view anyway
                    cp_ = _as_torch(camera.data.pos_w)
                    cq = _as_torch(camera.data.quat_w_ros)
                    K = _as_torch(camera.data.intrinsic_matrices)[0]
                    bpos = _as_torch(ball.data.root_pos_w)
                    bl = quat_apply_inverse(cq, bpos - cp_)
                    zz = bl[:, 2].clamp_min(1e-6)
                    buf["ball_uvz"][k] = torch.stack([K[0][0] * bl[:, 0] / zz + K[0][2],
                                                      K[1][1] * bl[:, 1] / zz + K[1][2], bl[:, 2]], -1).cpu().numpy()
                    f = obs["policy"]
                    buf["alarm"][k] = f[:, 0].cpu().numpy()
                    buf["side"][k] = f[:, 2].cpu().numpy()
                    buf["cmd_vy"][k] = acts[:, 1]
                    if signal is not None:
                        d = signal.last_diagnostics
                        buf["score"][k] = np.asarray(d.get("score") or [0.0] * n, np.float32)
                        for key in ("cell_left", "cell_right", "size_deg", "azimuth_deg"):
                            buf[key][k] = np.asarray([np.nan if v is None else v for v in (d.get(key) or [None] * n)],
                                                     np.float32)
                        buf["detected"][k] = np.asarray([1.0 if v else 0.0 for v in (d.get("detected") or [False] * n)],
                                                        np.float32)
                    buf["hit"][k] = dodge.hit.float().cpu().numpy()
                    buf["fell"][k] = dodge.fell.float().cpu().numpy()
                    buf["contact"][k] = ball_force_norms(dodge.ball_contact, torch)[:, dodge.hit_ids].amax(1).cpu().numpy()
                    buf["root_pos"][k] = _as_torch(robot.data.root_pos_w).cpu().numpy()
                    buf["root_quat"][k] = _as_torch(robot.data.root_quat_w).cpu().numpy()
                    buf["joint_pos"][k] = _as_torch(robot.data.joint_pos).cpu().numpy()
                    buf["body_pos"][k] = _as_torch(robot.data.body_pos_w).cpu().numpy()
                    buf["ball_pos"][k] = bpos.cpu().numpy()
                    if k % 25 == 0:
                        progress(arm, k, T)
                commander = bank.summary()[0] if use_gf else None
                worker_report = signal.worker_report if signal is not None else None
                signal_report = signal.report() if signal is not None else None
            finally:
                if signal is not None:
                    signal.close()
                holder["fn"] = constant_silent_signal
            wall = time.monotonic() - t0
            origin = _as_torch(u.scene.env_origins)[0].cpu().numpy()
            rec = {k: v[:, 0] for k, v in buf.items()}
            # [확실] every frame the worker received, in order: index 0 = the reset frame
            # (`DodgeVecEnv.reset` pushes one signal), index k+1 = policy step k
            if len(crop_log["frames"]) != T + 1:
                raise RuntimeError(f"worker saw {len(crop_log['frames'])} frames, expected {T + 1}")
            rec["crops"] = np.stack(crop_log["frames"]).astype(np.uint8)
            crop_log["frames"] = []
            rec["origin"] = origin.astype(np.float32)
            npz = run_dir / f"{arm}.npz"
            np.savez_compressed(npz, **rec)
            events = vp.episode_events({"alarm": rec["alarm"], "side": rec["side"], "cmd_vy": rec["cmd_vy"],
                                        "root_pos": rec["root_pos"], "root_quat": rec["root_quat"],
                                        "ball_uvz": rec["ball_uvz"], "hit": rec["hit"] > 0.5},
                                       int(c["launch_step"]), float(dodge.flight))
            frontal = abs(float(c["bearing_deg"])) < vp.FRONTAL_DEG
            cause = vp.failure_cause(events, frontal=frontal, aim_dy=float(c["aim_dy_m"]),
                                     bearing=float(c["bearing_deg"])) if spec["kind"] == "worker" else None
            out = {"arm": arm, "label": spec["label"], "kind": spec["kind"], "wall_s": wall, "steps": T,
                   "flight_s": float(dodge.flight), "file": npz.name,
                   "hit": bool(rec["hit"][-1] > 0.5), "fell": bool(rec["fell"].max() > 0.5),
                   "hit_body": int(dodge.hit_body[0]), "hit_body_names": list(dodge.ball_contact.body_names),
                   "alarm_step": int(dodge.alarm_step[0]), "first_cmd_step": int(dodge.first_cmd_step[0]),
                   "move2cm_step": int(dodge.move2cm_step[0]), "events": events, "failure_cause": cause,
                   "commander": commander, "worker_report": worker_report, "signal_report": signal_report,
                   "files": rl.arm_files(arm)}
            if signal is not None:
                setup_json = run_dir / f"{arm}_replay_setup.json"
                write_json(setup_json, {"research_root": str(RESEARCH), "worker_setup": {
                    "detector": spec["detector"], "n_envs": 1, "rows": fe.CLOSED_LOOP_ROWS, "cols": 160, "fps": 50.0,
                    "seed": seed, "timing": str(RESEARCH / spec["timing"]),
                    "alarm_decoders": str(RESEARCH / (spec["alarm_decoders"] or rl.DEFAULT_ALARM_DECODERS)),
                    "decoders": str(RESEARCH / rl.DIRECTION_DECODERS),
                    "pilot_config": str(RESEARCH / rl.PILOT_CONFIG),
                    "readout_report": str(cl.SPECIFICITY_REPORT)}})
                progress(arm, T, T, phase="replay")
                t1 = time.monotonic()
                res = subprocess.run([str(rl.RESEARCH_PYTHON), "-I", "-B", str(HERE / "gf_replay.py"), str(npz),
                                      str(setup_json), str(run_dir / f"{arm}_replay.json")],
                                     cwd=str(run_dir), env={"PATH": "/usr/bin:/bin", "HOME": str(Path.home())},
                                     capture_output=True, text=True, timeout=900)
                out["replay"] = {"returncode": res.returncode, "wall_s": time.monotonic() - t1,
                                 "stderr_tail": res.stderr[-2000:] if res.returncode else ""}
            write_json(run_dir / f"{arm}_web.json", web_payload(rec, out, run_dir, arm, int(c["launch_step"])))
            return out

        def web_payload(rec, out, run_dir, arm, launch_step) -> dict:
            """Compact, display-only copy of the record (local frame: env origin removed)."""
            import base64

            o = rec["origin"]
            r3 = lambda a: np.round(np.asarray(a, float), 3)                    # noqa: E731
            nan_none = lambda a: [None if not np.isfinite(x) else round(float(x), 5) for x in np.asarray(a, float)]  # noqa: E731
            T = len(rec["alarm"])
            fs = int(round(out["flight_s"] / vp.POLICY_DT_S))
            lo, hi = max(0, launch_step - 15), min(T, launch_step + fs + 20)   # policy steps; crop index = step + 1
            crops = rec["crops"]
            replay = None
            rp_path = run_dir / f"{arm}_replay.json"
            if rp_path.is_file():
                replay = json.loads(rp_path.read_text(encoding="utf-8"))
            return {"arm": arm, "dt": vp.POLICY_DT_S, "steps": T, "launch_step": launch_step,
                    "t": [round((i + 1) * vp.POLICY_DT_S, 3) for i in range(T)],
                    "ball": r3(rec["ball_pos"] - o).tolist(), "root": r3(rec["root_pos"] - o).tolist(),
                    "root_quat": np.round(rec["root_quat"], 4).tolist(),
                    "bodies": r3(rec["body_pos"] - o).tolist(),
                    "alarm": rec["alarm"].astype(int).tolist(), "side": rec["side"].tolist(),
                    "score": nan_none(rec["score"]), "cmd_vy": np.round(rec["cmd_vy"], 3).tolist(),
                    "contact": np.round(rec["contact"], 2).tolist(), "hit": (rec["hit"] > 0.5).astype(int).tolist(),
                    "fell": (rec["fell"] > 0.5).astype(int).tolist(),
                    "cell_left": nan_none(rec["cell_left"]), "cell_right": nan_none(rec["cell_right"]),
                    "size_deg": nan_none(rec["size_deg"]), "azimuth_deg": nan_none(rec["azimuth_deg"]),
                    "ball_uv": np.round(rec["ball_uvz"], 1).tolist(),
                    "crops": {"first_step": lo, "rows": int(crops.shape[1]), "cols": int(crops.shape[2]),
                              "frames": [base64.b64encode(crops[i + 1].tobytes()).decode() for i in range(lo, hi)]},
                    "replay": replay}

        engine["idle_minutes"] = args.idle_minutes
        last_job = time.monotonic()
        last_beat = 0.0
        stop_reason = "stop requested"
        while True:
            jobs = sorted(queue.glob("*.json"), key=lambda p: p.stat().st_mtime)
            if not jobs:
                now = time.monotonic()
                if now - last_beat >= 5.0:
                    engine["heartbeat"] = time.time()
                    engine["idle_s"] = round(now - last_job, 1)
                    write_json(engine_file, engine)
                    last_beat = now
                if (runs / "_stop").exists():
                    break
                if args.idle_minutes > 0 and now - last_job > 60.0 * args.idle_minutes:
                    stop_reason = f"idle for {args.idle_minutes:g} min"
                    break
                time.sleep(0.2)
                continue
            jp = jobs[0]
            job = json.loads(jp.read_text(encoding="utf-8"))
            jp.unlink()
            run_dir = runs / job["run_id"]
            run_dir.mkdir(parents=True, exist_ok=True)
            st = {"run_id": job["run_id"], "state": "running", "arms_done": [], "started_at": time.time()}

            def progress(arm, k, T, phase="physics"):
                st.update(current_arm=arm, step=k, steps=T, phase=phase)
                write_json(run_dir / "status.json", st)

            write_json(run_dir / "status.json", st)
            engine.update(state="busy", current=job["run_id"])
            write_json(engine_file, engine)
            results = []
            try:
                for arm in job["cfg"]["arms"]:
                    results.append(run_arm(run_dir, job, arm, progress))
                    st["arms_done"].append(arm)
                    write_json(run_dir / "status.json", st)
                write_json(run_dir / "engine_result.json", {"run_id": job["run_id"], "arms": results,
                                                            "engine": {k: engine.get(k) for k in (
                                                                "env_seed", "hold", "physics_dt_s", "body_names",
                                                                "ball_radius_m", "runtime", "setup", "research")}})
                st["state"] = "engine_done"
            except Exception as exc:          # noqa: BLE001 - reported to the user, never hidden
                st.update(state="failed", error=f"{type(exc).__name__}: {exc}", trace=traceback.format_exc()[-4000:])
            st["finished_at"] = time.time()
            write_json(run_dir / "status.json", st)
            engine.update(state="ready", current=None)
            write_json(engine_file, engine)
            last_job = time.monotonic()
        # [확실] record the stop before closing Isaac: Kit may end the process inside close()
        final = "idle_stopped" if stop_reason.startswith("idle") else "stopped"
        engine.update(state=final, stop_reason=stop_reason, stopped_at=time.time())
        write_json(engine_file, engine)
        env.close()
    write_json(engine_file, engine)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
