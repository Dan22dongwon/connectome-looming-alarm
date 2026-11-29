"""[확실] Interactive Lab: geometry, request validation, envelope labelling and the local API.

These tests never start Isaac Lab. API tests run the HTTP server with the engine switched off
and check the refusals that keep exploratory runs honest. Research-file checks are skipped when
the frozen research checkout is not on this machine (for example in public CI).
"""
import json
import math
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lab" / "backend"))
import research_link as rl  # noqa: E402

HAVE_RESEARCH = (rl.RESEARCH_ROOT / ".git").exists()
GOOD = {"bearing_deg": 15.0, "distance_m": 6.0, "speed_m_s": 10.0, "aim_dy_m": 0.15, "launch_s": 1.0, "seed": 7,
        "arms": ["G0"]}


class Geometry(unittest.TestCase):
    def test_points_round_trip(self):
        for b, d, a in ((15, 6, 0.15), (-21.8, 5.39, -0.5), (0.3, 2.0, 0.0), (70, 11.5, 0.6)):
            pts = rl.points_from_launch(b, d, a)
            back = rl.launch_from_points(pts["launch_xy"], pts["aim_xy"][1])
            self.assertAlmostEqual(back["bearing_deg"], b, places=9)
            self.assertAlmostEqual(back["distance_m"], d, places=9)
            self.assertAlmostEqual(back["aim_dy_m"], a, places=12)

    def test_matches_research_launch_rule(self):
        # f3_env._launch: start = aim + (d cos b, d sin b), velocity = -speed (cos b, sin b)
        b, d, a = 12.5, 6.0, 0.15
        p = rl.points_from_launch(b, d, a)["launch_xy"]
        self.assertAlmostEqual(p[0], d * math.cos(math.radians(b)))
        self.assertAlmostEqual(p[1], a + d * math.sin(math.radians(b)))


class Validation(unittest.TestCase):
    def test_good_request(self):
        cfg, problems = rl.validate_request(GOOD)
        self.assertEqual(problems, [])
        self.assertEqual(cfg["launch_step"], 50)

    def test_launch_snaps_to_policy_step(self):
        cfg, _ = rl.validate_request({**GOOD, "launch_s": 1.011})
        self.assertEqual(cfg["launch_step"], 51)
        self.assertAlmostEqual(cfg["launch_s"], 1.02)

    def test_refusals(self):
        bad = [({**GOOD, "speed_m_s": 40}, "speed_m_s"), ({**GOOD, "bearing_deg": float("nan")}, "not finite"),
               ({**GOOD, "seed": rl.FINAL_SEED}, "reserved"), ({**GOOD, "arms": ["G0", "G0"]}, "arms"),
               ({**GOOD, "arms": ["oracle"]}, "arms"), ({**GOOD, "arms": []}, "arms"),
               ({k: v for k, v in GOOD.items() if k != "seed"}, "missing seed"), ({**GOOD, "distance_m": "x"}, "not a number")]
        for req, needle in bad:
            _, problems = rl.validate_request(req)
            self.assertTrue(any(needle in p for p in problems), (req, problems))

    def test_envelope(self):
        cfg, _ = rl.validate_request(GOOD)
        self.assertTrue(rl.envelope(cfg)["inside_d450_envelope"])
        for change, why in (({"distance_m": 8}, "distance"), ({"speed_m_s": 12}, "speed"), ({"bearing_deg": 30}, "bearing"),
                            ({"aim_dy_m": -0.15}, "coupling"), ({"aim_dy_m": 0.3}, "aim"), ({"launch_s": 0.8}, "launch")):
            cfg, _ = rl.validate_request({**GOOD, **change})
            env = rl.envelope(cfg)
            self.assertFalse(env["inside_d450_envelope"], change)
            self.assertTrue(any(why in r for r in env["reasons"]), env)
        cfg, _ = rl.validate_request({**GOOD, "bearing_deg": 2.0, "aim_dy_m": -0.15})
        self.assertTrue(rl.envelope(cfg)["inside_d450_envelope"], "frontal band: either aim sign")

    def test_episode_length(self):
        cfg, _ = rl.validate_request(GOOD)
        self.assertEqual(rl.episode_seconds(cfg), 6.0)
        cfg, _ = rl.validate_request({**GOOD, "distance_m": 12, "speed_m_s": 4, "launch_s": 1.5})
        self.assertEqual(rl.episode_seconds(cfg), 7.5)


@unittest.skipUnless(HAVE_RESEARCH, "frozen research checkout not present")
class ResearchLink(unittest.TestCase):
    def test_frozen_head_and_code(self):
        st = rl.research_status()
        self.assertEqual(st.get("head"), rl.FROZEN_HEAD)
        self.assertTrue(st["code_unchanged_vs_head"])

    def test_arms_match_d450_record(self):
        rec = json.loads((rl.RESEARCH_ROOT / "reports/d450/confirm_main.json").read_text(encoding="utf-8"))["arms"]
        for name in ("G0", "G1sym", "TTC_d321"):
            mine = {k: v for k, v in rl.ARMS[name].items() if k != "label"}
            theirs = {k: v for k, v in rec[name].items() if k != "label"}
            self.assertEqual(mine, theirs, name)

    def test_arm_files_hashed(self):
        files = rl.arm_files("G1sym")
        self.assertEqual(files["alarm_decoders"]["path"], "reports/d443/alarm_decoders_g1sym.json")
        self.assertEqual(len(files["timing"]["sha256"]), 64)
        self.assertEqual(rl.arm_files("G0")["alarm_decoders"]["path"], rl.DEFAULT_ALARM_DECODERS)


class Api(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import lab_server as ls
        if not (ls.SITE / "index.html").is_file():
            raise unittest.SkipTest("dist/ not built")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.lab = ls.Lab(Path(cls.tmp.name), engine=False)
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), partial(ls.Handler, lab=cls.lab))
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_port}{ls.MOUNT}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        cls.tmp.cleanup()

    def req(self, path, body=None, headers=None):
        data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
        h = {"Content-Type": "application/json"} if body is not None else {}
        h.update(headers or {})
        r = urllib.request.Request(self.base + path, data=data, headers=h, method="POST" if body is not None else "GET")
        try:
            with urllib.request.urlopen(r) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def test_site_and_status(self):
        code, body = self.req("/")
        self.assertEqual(code, 200)
        self.assertIn(b"Interactive Lab", body)
        code, body = self.req("/api/lab/status")
        st = json.loads(body)
        self.assertEqual((code, st["mode"], st["engine"]["state"]), (200, "local-real", "off"))

    def test_invalid_request_is_400(self):
        code, body = self.req("/api/lab/runs", {**GOOD, "speed_m_s": 99})
        self.assertEqual(code, 400)
        self.assertIn("speed_m_s", json.loads(body)["problems"][0])

    def test_engine_off_is_not_faked(self):
        code, body = self.req("/api/lab/runs", GOOD)
        self.assertIn(code, (409, 503))
        self.assertFalse(any(p.is_dir() for p in Path(self.tmp.name).iterdir() if p.name[0].isdigit()))

    def test_cross_origin_and_content_type_refused(self):
        code, _ = self.req("/api/lab/runs", GOOD, {"Origin": "http://evil.example"})
        self.assertEqual(code, 403)
        code, _ = self.req("/api/lab/runs", json.dumps(GOOD).encode(), {"Content-Type": "text/plain"})
        self.assertEqual(code, 415)
        code, _ = self.req("/api/lab/runs", b"x" * 5000)
        self.assertEqual(code, 413)

    def test_download_whitelist(self):
        for p in ("/api/lab/runs/../../etc/passwd", "/api/lab/runs/20261130T000000-deadbeef/download/engine.log",
                  "/api/lab/runs/20261130T000000-deadbeef/download/..%2Fconfig.json", "/api/lab/runs/nope"):
            code, _ = self.req(p)
            self.assertEqual(code, 404, p)


if __name__ == "__main__":
    unittest.main()
