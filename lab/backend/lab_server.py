"""[확실] Interactive Lab local server (standard library only).

Serves the built research atlas from `dist/` at /connectome-looming-alarm/ and a small JSON API
under /connectome-looming-alarm/api/lab/. It starts the single-environment Isaac engine
(`isaac_engine.py`, run with the Isaac Lab Python) as a child process and hands it jobs through
files in the run directory. Only 127.0.0.1 is bound. Nothing is uploaded anywhere.

    python3 lab/backend/lab_server.py            # then open http://127.0.0.1:8768/connectome-looming-alarm/#lab
    python3 lab/backend/lab_server.py --no-engine  # site + API only (status shows the engine as off)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import research_link as rl  # noqa: E402

MOUNT = "/connectome-looming-alarm"
SITE = rl.PROJECT_ROOT / "dist"
RUN_ID = re.compile(r"^[0-9]{8}T[0-9]{6}-[0-9a-f]{8}$")
DOWNLOADABLE = re.compile(r"^(config\.json|result\.json|(G0|G1sym|TTC_d321|NO_DODGE)(\.npz|_replay\.json))$")
MAX_BODY = 4096


class Lab:
    def __init__(self, runs: Path, engine: bool, idle_minutes: float = 20.0):
        self.runs = runs
        self.runs.mkdir(parents=True, exist_ok=True)
        (self.runs / "_queue").mkdir(exist_ok=True)
        self.proc = None
        self.engine_wanted = engine
        self.idle_minutes = float(idle_minutes)

    # ---------------------------------------------------------------- engine ---- #
    def start_engine(self):
        if not self.engine_wanted:
            return
        if self.proc is not None and self.proc.poll() is None:
            return
        stop = self.runs / "_stop"
        if stop.exists():
            stop.unlink()
        engine_file = self.runs / "_engine.json"
        if engine_file.exists():
            engine_file.unlink()
        log = open(self.runs / "engine.log", "ab")
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env["OMNI_KIT_ACCEPT_EULA"] = "yes"
        self.proc = subprocess.Popen([str(rl.ISAAC_PYTHON), str(HERE / "isaac_engine.py"), "--runs_dir", str(self.runs),
                                      "--idle_minutes", str(self.idle_minutes)],
                                     cwd=str(self.runs), stdout=log, stderr=subprocess.STDOUT, env=env,
                                     start_new_session=True)   # Ctrl-C on the server stops it via _stop, gracefully

    def stop_engine(self):
        """[확실] graceful first (_stop file), then SIGTERM, then SIGKILL to the engine's own process group."""
        if not self.proc or self.proc.poll() is not None:
            return "not running"
        (self.runs / "_stop").write_text("stop")
        for sig, wait in ((None, 90), (signal.SIGTERM, 20), (signal.SIGKILL, 10)):
            if sig is not None:
                try:
                    os.killpg(self.proc.pid, sig)
                except ProcessLookupError:
                    break
            try:
                self.proc.wait(timeout=wait)
                return "stopped" if sig is None else f"stopped by {sig.name}"
            except subprocess.TimeoutExpired:
                continue
        return "unknown"

    def engine_state(self) -> dict:
        if not self.engine_wanted:
            # [확실] a stale _engine.json from an earlier session must not be reported as this server's engine
            return {"state": "off"}
        f = self.runs / "_engine.json"
        st = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {"state": "off" if not self.engine_wanted else "starting"}
        if self.engine_wanted and self.proc is not None and self.proc.poll() is not None \
                and st.get("state") not in ("refused", "stopped", "idle_stopped"):
            st = {**st, "state": "exited", "returncode": self.proc.returncode}
        keep = ("state", "problems", "env_seed", "hold", "physics_dt_s", "ball_radius_m", "body_names", "current",
                "returncode", "runtime", "idle_minutes", "idle_s", "stop_reason")
        return {k: st.get(k) for k in keep if k in st}

    # ------------------------------------------------------------------ runs ---- #
    def submit(self, req: dict) -> tuple[int, dict]:
        cfg, problems = rl.validate_request(req)
        if problems:
            return 400, {"error": "invalid request", "problems": problems}
        status = rl.research_status()
        if status["problems"]:
            return 409, {"error": "research repository is not the frozen baseline", "problems": status["problems"]}
        eng = self.engine_state()
        if eng.get("state") not in ("ready", "busy"):
            return 503, {"error": f"engine is {eng.get('state')}", "engine": eng}
        if any(self.runs.glob("_queue/*.json")) or eng.get("state") == "busy":
            return 429, {"error": "a run is already in progress; wait for it to finish"}
        stamp = time.strftime("%Y%m%dT%H%M%S")
        canon = json.dumps({k: cfg[k] for k in sorted(cfg)}, sort_keys=True)
        run_id = f"{stamp}-{hashlib.sha256((canon + stamp).encode()).hexdigest()[:8]}"
        run_dir = self.runs / run_id
        run_dir.mkdir()
        config = {"run_id": run_id, "kind": "exploratory interactive launch (not a registered experiment)",
                  "computation": "real: Isaac Lab physics + research GF/TTC worker + R0clip policy (local)",
                  "request": {k: cfg[k] for k in ("bearing_deg", "distance_m", "speed_m_s", "aim_dy_m", "launch_s", "seed", "arms")},
                  "derived": {"launch_step": cfg["launch_step"], "flight_s": cfg["distance_m"] / cfg["speed_m_s"],
                              "episode_s": rl.episode_seconds(cfg), **rl.points_from_launch(
                                  cfg["bearing_deg"], cfg["distance_m"], cfg["aim_dy_m"])},
                  "envelope": rl.envelope(cfg),
                  "research": {"root": status["root"], "head": status.get("head"),
                               "code_unchanged_vs_head": status.get("code_unchanged_vs_head")},
                  "arm_files": {a: rl.arm_files(a) for a in cfg["arms"]},
                  "rerun": {"endpoint": f"{MOUNT}/api/lab/runs", "body": {k: cfg[k] for k in (
                      "bearing_deg", "distance_m", "speed_m_s", "aim_dy_m", "launch_s", "seed", "arms")}},
                  "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (run_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")
        job = {"run_id": run_id, "cfg": cfg}
        tmp = self.runs / "_queue" / f".{run_id}.tmp"
        tmp.write_text(json.dumps(job), encoding="utf-8")
        os.replace(tmp, self.runs / "_queue" / f"{run_id}.json")
        return 202, {"run_id": run_id, "config": config}

    def run_view(self, run_id: str) -> tuple[int, dict]:
        run_dir = self.runs / run_id
        if not RUN_ID.match(run_id) or not run_dir.is_dir():
            return 404, {"error": "unknown run"}
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        st_file = run_dir / "status.json"
        status = json.loads(st_file.read_text(encoding="utf-8")) if st_file.is_file() else {"state": "queued"}
        status.pop("trace", None) if status.get("state") != "failed" else None
        out = {"run_id": run_id, "config": config, "status": status}
        if status.get("state") == "engine_done":
            result = self.result(run_dir)
            out["result"] = result
        return 200, out

    def result(self, run_dir: Path) -> dict:
        cached = run_dir / "result.json"
        if cached.is_file():
            return json.loads(cached.read_text(encoding="utf-8"))
        eng = json.loads((run_dir / "engine_result.json").read_text(encoding="utf-8"))
        arms = []
        for a in eng["arms"]:
            web = run_dir / f"{a['arm']}_web.json"
            series = json.loads(web.read_text(encoding="utf-8")) if web.is_file() else None
            replay = (series or {}).get("replay")
            a = dict(a)
            a["replay_agreement"] = None if not replay else replay.get("agreement")
            a["series"] = series
            arms.append(a)
        result = {"run_id": run_dir.name, "label": "Exploratory interactive run - not part of D450/D452 results",
                  "arms": arms, "engine": eng.get("engine")}
        cached.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        return result

    @staticmethod
    def config_key(request: dict) -> str:
        """Same launch geometry, speed, launch step and seed → same key (conditions compared per arm)."""
        keep = {k: request[k] for k in ("bearing_deg", "distance_m", "speed_m_s", "aim_dy_m", "launch_s", "seed")}
        return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:12]

    def list_runs(self) -> list[dict]:
        out = []
        for d in sorted(self.runs.iterdir(), reverse=True):
            if d.is_dir() and RUN_ID.match(d.name) and (d / "config.json").is_file():
                c = json.loads((d / "config.json").read_text(encoding="utf-8"))
                st = json.loads((d / "status.json").read_text(encoding="utf-8")) if (d / "status.json").is_file() else {}
                row = {"run_id": d.name, "request": c["request"], "state": st.get("state", "queued"),
                       "inside_d450_envelope": c["envelope"]["inside_d450_envelope"],
                       "config_key": self.config_key(c["request"])}
                er = d / "engine_result.json"
                if row["state"] == "engine_done" and er.is_file():
                    arms = json.loads(er.read_text(encoding="utf-8"))["arms"]
                    row["summary"] = {a["arm"]: {"hit": a["hit"], "t_alarm_s": (a.get("events") or {}).get("t_alarm_s"),
                                                 "cmd_sign": (a.get("events") or {}).get("cmd_sign")} for a in arms}
                out.append(row)
            if len(out) >= 60:
                break
        return out


class Handler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "InteractiveLab/1"

    def __init__(self, *args, lab: Lab, **kwargs):
        self.lab = lab
        super().__init__(*args, directory=str(SITE), **kwargs)

    def log_message(self, fmt, *args):
        sys.stderr.write("[lab-http] " + (fmt % args) + "\n")

    def translate_path(self, path):
        return super().translate_path("/" + urlsplit(path).path[len(MOUNT):].lstrip("/"))

    def list_directory(self, path):
        self.send_error(HTTPStatus.NOT_FOUND)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def send_json(self, code: int, obj, headers=None):
        body = json.dumps(obj, ensure_ascii=False, default=float).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def api_path(self):
        path = urlsplit(self.path).path
        prefix = MOUNT + "/api/lab"
        return path[len(prefix):] if path.startswith(prefix) else None

    def do_GET(self):
        sub = self.api_path()
        if sub is None:
            path = urlsplit(self.path).path
            if path == "/":
                self.send_response(HTTPStatus.TEMPORARY_REDIRECT)
                self.send_header("Location", MOUNT + "/")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if not path.startswith(MOUNT + "/"):
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            return super().do_GET()
        if sub == "/status":
            return self.send_json(200, {"mode": "local-real", "server": "lab_server.py",
                                        "research": rl.research_status(), "engine": self.lab.engine_state(),
                                        "arms": {k: v["label"] for k, v in rl.ARMS.items()},
                                        "limits": rl.LIMITS, "d450_envelope": rl.D450})
        if sub == "/runs":
            return self.send_json(200, {"runs": self.lab.list_runs()})
        m = re.fullmatch(r"/runs/([^/]+)", sub)
        if m:
            code, obj = self.lab.run_view(m.group(1))
            return self.send_json(code, obj)
        m = re.fullmatch(r"/runs/([^/]+)/download/([^/]+)", sub)
        if m and RUN_ID.match(m.group(1)) and DOWNLOADABLE.match(m.group(2)):
            f = self.lab.runs / m.group(1) / m.group(2)
            if m.group(2) == "result.json" and not f.is_file() and (self.lab.runs / m.group(1) / "engine_result.json").is_file():
                self.lab.result(self.lab.runs / m.group(1))
            if f.is_file():
                data = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream" if f.suffix == ".npz" else "application/json")
                self.send_header("Content-Disposition", f'attachment; filename="{m.group(1)}_{m.group(2)}"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
        return self.send_json(404, {"error": "not found"})

    def do_POST(self):
        sub = self.api_path()
        if sub not in ("/runs", "/engine/start"):
            return self.send_json(404, {"error": "not found"})
        # [확실] same-origin only: refuse cross-site form/fetch posts to the local engine
        origin = self.headers.get("Origin")
        host = self.headers.get("Host", "")
        if origin and urlsplit(origin).netloc != host:
            return self.send_json(403, {"error": "cross-origin request refused"})
        if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
            return self.send_json(415, {"error": "send application/json"})
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= MAX_BODY:
            return self.send_json(413, {"error": "body too large or empty"})
        try:
            req = json.loads(self.rfile.read(length))
        except ValueError:
            return self.send_json(400, {"error": "invalid JSON"})
        if not isinstance(req, dict):
            return self.send_json(400, {"error": "JSON object expected"})
        if sub == "/engine/start":
            if not self.lab.engine_wanted:
                return self.send_json(409, {"error": "server was started with --no-engine"})
            self.lab.start_engine()
            return self.send_json(202, {"engine": "starting"})
        code, obj = self.lab.submit(req)
        return self.send_json(code, obj)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8768)
    ap.add_argument("--no-engine", action="store_true")
    ap.add_argument("--runs_dir", default=str(rl.RUNS_DIR))
    ap.add_argument("--idle-minutes", type=float, default=20.0, help="engine exits after this idle time (0 = never)")
    args = ap.parse_args(argv)
    if not (SITE / "index.html").is_file():
        ap.error("Build the site first: python3 scripts/build_site.py")
    lab = Lab(Path(args.runs_dir), engine=not args.no_engine, idle_minutes=args.idle_minutes)

    def _term(*_):
        raise KeyboardInterrupt          # SIGTERM takes the same graceful path as Ctrl-C
    signal.signal(signal.SIGTERM, _term)
    lab.start_engine()
    with ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, lab=lab)) as server:
        print(f"http://127.0.0.1:{server.server_port}{MOUNT}/#lab", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            print(f"[lab] engine: {lab.stop_engine()}", flush=True)


if __name__ == "__main__":
    main()
