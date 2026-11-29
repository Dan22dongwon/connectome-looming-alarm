"""D431 - Tailscale 내부 전용 영상 서버 (휴대폰 시청용).

- `~/robot_videos` 바로 아래의 `*.mp4`만 내보낸다. 하위 폴더·다른 확장자·`..` 경로는 404.
- Tailscale IPv4에만 묶는다 (0.0.0.0이 아니다). Funnel을 쓰지 않는다.
- Range 요청을 지원한다 - 휴대폰 Chrome의 영상 탐색(seek)에 필요하다.
- 자동 서비스 등록 없음: `scripts/robot_videos_start.sh` / `robot_videos_stop.sh`로 켜고 끈다.
- 재생 `/v/<이름>`(inline) · 다운로드 `/d/<이름>`(Content-Disposition: attachment, 원본 바이트 그대로) ·
  묶음 `/zip/<all|realbody|d431>` (ZIP_STORED - 다시 압축하지 않아 안의 MP4는 원본과 같은 바이트다).

    python3 scripts/robot_video_server.py --host <PRIVATE_NETWORK_ADDRESS> --port 8765
"""
from __future__ import annotations

import argparse
import html
import ipaddress
import os
import re
import struct
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

ROOT = Path.home() / "robot_videos"
NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]+\.mp4$")
TAILNET = ipaddress.ip_network("100.64.0.0/10")
CHUNK = 1 << 20

TITLES = {
    "g1_realbody_stand_dodge_left.mp4": "★ 실제 G1 외형 · 왼쪽 회피 · 전체 34.5초 (정면 + 측면 + 발)",
    "g1_realbody_stand_dodge_right.mp4": "★ 실제 G1 외형 · 오른쪽 회피 · 전체 34.5초 (정면 + 측면 + 발)",
    "g1_realbody_comparison.mp4": "★ 실제 G1 외형 · 좌·우 비교 · 34.5초",
    "g1_realbody_summary.mp4": "★ 실제 G1 외형 · 요약 36초 (회피·제동 0.25배속)",
    "g1_gf_rtx_env17_comparison.mp4": "▲ RTX 카메라 포함 · 같은 공 세 결과 (NO-DODGE 피격 · G0 피격 · G1sym 회피) · −8° (D445 재실행)",
    "g1_gf_rtx_env17_nododge.mp4": "▲ RTX · NO-DODGE 피격 · −8° (D445 재실행)",
    "g1_gf_rtx_env17_G0.mp4": "▲ RTX · G0 늦은 경보(선행 0.32 s) 피격 · −8° (D445 재실행)",
    "g1_gf_rtx_env17_G1sym.mp4": "▲ RTX · G1sym 조기 경보(선행 0.46 s) 회피 · −8° (D445 재실행)",
    "g1_gf_rtx_env0_comparison.mp4": "▲ RTX · 정면 +2.5° G0 회피 대 G1sym 피격 (원 D443은 둘 다 회피 - 재실행에서 달라짐)",
    "g1_gf_rtx_env0_G0.mp4": "▲ RTX · G0 회피 · 정면 +2.5° (D445 재실행)",
    "g1_gf_rtx_env0_G1sym.mp4": "▲ RTX · G1sym 피격(원 D443은 회피) · 정면 +2.5° (D445 재실행)",
    "g1_gf_closedloop_right_comparison.mp4": "◆ GF 폐루프 · 같은 공 세 결과 비교 (NO-DODGE 피격 · G0 피격 · G1sym 회피) · 오른쪽 접근 −8°",
    "g1_gf_closedloop_right_nododge.mp4": "◆ GF 폐루프 · NO-DODGE (명령 0, 피격) · 오른쪽 접근 −8°",
    "g1_gf_closedloop_right_G0.mp4": "◆ GF 폐루프 · G0 등록 해독기 (경보 선행 0.34 s, 피격) · 오른쪽 접근 −8°",
    "g1_gf_closedloop_right_G1sym.mp4": "◆ GF 폐루프 · G1sym 대칭 해독기 (선행 0.44 s, 회피) · 오른쪽 접근 −8°",
    "g1_gf_closedloop_left_comparison.mp4": "◆ GF 폐루프 · 성공 예 G0 대 G1sym (둘 다 회피) · 정면 왼쪽 +2.5°",
    "g1_gf_closedloop_left_G0.mp4": "◆ GF 폐루프 · G0 성공 예 · 정면 왼쪽 +2.5°",
    "g1_gf_closedloop_left_G1sym.mp4": "◆ GF 폐루프 · G1sym 성공 예 · 정면 왼쪽 +2.5°",
    "g1_stand_dodge_left.mp4": "왼쪽 회피 · 전체 34.5초 (정면 + 사선)",
    "g1_stand_dodge_right.mp4": "오른쪽 회피 · 전체 34.5초 (정면 + 사선)",
    "g1_stand_dodge_comparison.mp4": "좌·우 비교 · 전체 34.5초 (같은 시간축)",
    "g1_stand_dodge_left_summary.mp4": "왼쪽 회피 · 요약 14초",
    "g1_stand_dodge_right_summary.mp4": "오른쪽 회피 · 요약 14초",
    "g1_stand_dodge_comparison_summary.mp4": "좌·우 비교 · 요약 14초",
}


GROUPS = {
    "rtx": ("D445 RTX 카메라 포함 GF 폐루프 7편", lambda n: n.startswith("g1_gf_rtx_")),
    "gf": ("D443 GF 폐루프 7편", lambda n: n.startswith("g1_gf_closedloop_")),
    "realbody": ("D435 실제 G1 외형 4편", lambda n: n.startswith("g1_realbody_")),
    "d431": ("D431 충돌 형상 6편", lambda n: n.startswith("g1_stand_dodge_")),
    "all": ("전체", lambda n: True),
}
_DUR_CACHE: dict = {}


def mp4_duration_s(path: Path) -> float | None:
    """moov/mvhd의 duration/timescale (ffprobe 없이). 못 읽으면 None."""
    key = (str(path), path.stat().st_mtime_ns, path.stat().st_size)
    if key in _DUR_CACHE:
        return _DUR_CACHE[key]
    out = None
    try:
        with path.open("rb") as fh:
            size = path.stat().st_size

            def boxes(start, end):
                pos = start
                while pos + 8 <= end:
                    fh.seek(pos)
                    hdr = fh.read(8)
                    n, kind = struct.unpack(">I4s", hdr)
                    head = 8
                    if n == 1:
                        n = struct.unpack(">Q", fh.read(8))[0]
                        head = 16
                    elif n == 0:
                        n = end - pos
                    if n < head:
                        return
                    yield kind, pos + head, pos + n
                    pos += n
            for kind, a, b in boxes(0, size):
                if kind != b"moov":
                    continue
                for k2, a2, _ in boxes(a, b):
                    if k2 == b"mvhd":
                        fh.seek(a2)
                        ver = fh.read(1)[0]
                        fh.read(3)
                        if ver == 1:
                            fh.read(16)
                            ts, dur = struct.unpack(">IQ", fh.read(12))
                        else:
                            fh.read(8)
                            ts, dur = struct.unpack(">II", fh.read(8))
                        out = dur / ts if ts else None
                break
    except (OSError, struct.error, IndexError):
        out = None
    _DUR_CACHE[key] = out
    return out


def fmt_dur(s: float | None) -> str:
    if s is None:
        return "길이 ?"
    m, sec = divmod(s, 60)
    return f"{int(m)}:{sec:04.1f}"


def videos() -> list[Path]:
    found = [p for p in ROOT.glob("*.mp4") if p.is_file() and NAME_RE.match(p.name)]
    # 실제 외형(D435) 영상을 먼저 보인다
    # GF 폐루프(D444) → 실제 외형(D435) → D431 순서
    return sorted(found, key=lambda p: (not p.name.startswith("g1_gf_rtx"), not p.name.startswith("g1_gf_closedloop"),
                                        not p.name.startswith("g1_realbody"), p.name))


def index_html() -> bytes:
    items = []
    vs = videos()
    for i, p in enumerate(vs):
        name = html.escape(p.name)
        title = html.escape(TITLES.get(p.name, p.name))
        mb = p.stat().st_size / 1e6
        items.append(
            f'<section><h2>{title}</h2>'
            f'<video id="v{i}" controls playsinline preload="metadata" src="/v/{name}"></video>'
            f'<div class="row"><button class="btn play" onclick="playv(\'v{i}\')">▶ 영상 재생</button>'
            f'<a class="btn dl" href="/d/{name}" download="{name}">↓ MP4 다운로드</a></div>'
            f'<p>{name} · {mb:.1f} MB · {fmt_dur(mp4_duration_s(p))}</p></section>')
    body = "\n".join(items) or "<p>영상이 없다.</p>"
    zips = []
    for key, (label, pick) in GROUPS.items():
        sel = [p for p in vs if pick(p.name)]
        if sel:
            mb = sum(p.stat().st_size for p in sel) / 1e6
            zips.append(f'<a class="btn zip" href="/zip/{key}" download="g1_videos_{key}.zip">'
                        f'↓ ZIP · {html.escape(label)} ({len(sel)}편 · {mb:.1f} MB)</a>')
    page = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>G1 STAND → DODGE → STAND</title>
<style>
body{{margin:0;padding:12px 16px;background:#111;color:#eee;font-family:system-ui,sans-serif}}
h1{{font-size:1.2rem}} h2{{font-size:1rem;margin:22px 0 6px}}
video{{width:100%;max-width:960px;background:#000;border-radius:6px}}
a{{color:#8cf}} p{{margin:4px 0;color:#aaa;font-size:.85rem}}
.note{{background:#222;padding:10px;border-radius:6px;font-size:.85rem;line-height:1.5}}
.row,.zips{{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0}}
.btn{{display:inline-block;padding:10px 14px;border-radius:8px;border:0;font-size:1rem;
     text-decoration:none;color:#fff;cursor:pointer;min-height:44px;box-sizing:border-box}}
.play{{background:#2d6cdf}} .dl{{background:#2e8b57}} .zip{{background:#7a4fc9}}
</style></head><body>
<h1>G1 STAND → DODGE → STAND (D431 · D435)</h1>
<div class="note">Isaac Lab · Newton/MJWarp 시뮬레이션의 실제 궤적 (env 366, 시드 20261119, R0clip,
pose1 + 킥 OFF, 손 자르기 ON). D430과 같은 조건으로 <b>새로 실행</b>해 찍었다 (저장 궤적 재생 아님).
회피 명령은 시간표로 넣었다 — <b>GF 경보는 쓰지 않았다</b>. 한 환경의 영상이며 512환경 전체를
대표하지 않는다.<br>★ <b>g1_realbody_*</b> (D435): 실제 G1 외형 — 기록된 관절각으로 g1.usd 시각 메시를 그림.
<b>g1_stand_dodge_*</b> (D431): 물리 충돌 형상.<br>◆ <b>g1_gf_closedloop_*</b> (D443 기록 · D444 CPU 렌더): GF 경보 → L4 → R0clip
폐루프. 몸·공·경보 점수·명령·접촉은 <b>실행 기록 그대로</b>이고, RTX 머리 카메라 화면과 GF 좌우 출력은 기록하지 않아 없다.
슬로모션은 같은 프레임 반복.<br>▲ <b>g1_gf_rtx_*</b> (D445 영상용 재실행): 같은 공·씨·조건으로 <b>새로 실행</b>해 RTX 머리 카메라 화면과
GF 좌·우 출력(온라인 진단)을 같은 실행에서 기록했다. 원 D443과 결과가 다른 사례는 화면에 적었다.<br>↓ 다운로드는 원본 MP4 그대로이고, ZIP은 다시 압축하지 않는다.</div>
<div class="zips">{"".join(zips)}</div>
{body}
<script>
function playv(id){{var v=document.getElementById(id);document.querySelectorAll('video').forEach(function(o){{if(o!==v)o.pause();}});
v.scrollIntoView({{behavior:'smooth',block:'center'}});v.play();}}
</script>
</body></html>"""
    return page.encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    server_version = "robot-videos/1"

    def log_message(self, fmt, *args):
        """접속 증거를 남긴다: 직접 연결은 원격 주소, `tailscale serve` 경유는 tailscaled가 붙이는
        X-Forwarded-For · Tailscale-User-Login 헤더(어느 tailnet 기기·계정인지)를 함께 적는다."""
        xff = self.headers.get("X-Forwarded-For") if hasattr(self, "headers") and self.headers else None
        who = self.headers.get("Tailscale-User-Login") if hasattr(self, "headers") and self.headers else None
        extra = "".join(f" {k}={v}" for k, v in (("xff", xff), ("ts_user", who)) if v)
        super().log_message(fmt + "%s", *args, extra)

    def _client_ok(self) -> bool:
        try:
            ip = ipaddress.ip_address(self.client_address[0])
        except ValueError:
            return False
        return ip in TAILNET or ip.is_loopback

    def do_HEAD(self):
        self._serve(head=True)

    def do_GET(self):
        self._serve(head=False)

    def _serve(self, head: bool):
        if not self._client_ok():
            self.send_error(403)
            return
        path = unquote(self.path.split("?", 1)[0])
        if path in ("/", "/index.html"):
            data = index_html()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if not head:
                self.wfile.write(data)
            return
        z = re.fullmatch(r"/zip/([a-z0-9]+)", path)
        if z:
            self._serve_zip(z.group(1), head)
            return
        m = re.fullmatch(r"/([vd])/([^/]+)", path)
        if not m or not NAME_RE.match(m.group(2)):
            self.send_error(404)
            return
        attach = m.group(1) == "d"
        file = ROOT / m.group(2)
        if not file.is_file() or file.resolve().parent != ROOT.resolve():
            self.send_error(404)
            return
        size = file.stat().st_size
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        status = 200
        if rng:
            r = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip())
            if not r or (r.group(1) == "" and r.group(2) == ""):
                self.send_error(416)
                return
            if r.group(1) == "":
                start = max(0, size - int(r.group(2)))
            else:
                start = int(r.group(1))
                if r.group(2):
                    end = min(int(r.group(2)), size - 1)
            if start > end or start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            status = 206
        self.send_response(status)
        self.send_header("Content-Type", "video/mp4")
        if attach:
            self.send_header("Content-Disposition", f'attachment; filename="{file.name}"')
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if head:
            return
        with file.open("rb") as fh:
            fh.seek(start)
            left = end - start + 1
            try:
                while left > 0:
                    buf = fh.read(min(CHUNK, left))
                    if not buf:
                        break
                    self.wfile.write(buf)
                    left -= len(buf)
            except (BrokenPipeError, ConnectionResetError):
                pass


class _Sink:
    """zipfile이 쓰는 쓰기 전용 흐름 (seek 없음 → 자료 기술자 방식)."""

    def __init__(self, w):
        self.w, self.n = w, 0

    def write(self, b):
        self.w.write(b)
        self.n += len(b)
        return len(b)

    def tell(self):
        return self.n

    def flush(self):
        self.w.flush()


def _serve_zip(self, key: str, head: bool):
    if key not in GROUPS:
        self.send_error(404)
        return
    sel = [p for p in videos() if GROUPS[key][1](p.name)]
    if not sel:
        self.send_error(404)
        return
    self.send_response(200)
    self.send_header("Content-Type", "application/zip")
    self.send_header("Content-Disposition", f'attachment; filename="g1_videos_{key}.zip"')
    self.send_header("Cache-Control", "no-store")
    self.end_headers()
    if head:
        return
    try:
        with zipfile.ZipFile(_Sink(self.wfile), "w", compression=zipfile.ZIP_STORED) as zf:
            for p in sel:
                if p.resolve().parent != ROOT.resolve():
                    continue
                zf.write(p, arcname=p.name)
    except (BrokenPipeError, ConnectionResetError):
        pass


Handler._serve_zip = _serve_zip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True, help="Tailscale IPv4 (100.64.0.0/10)")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    if ipaddress.ip_address(args.host) not in TAILNET:
        raise SystemExit(f"Tailscale 주소(100.64.0.0/10)가 아니다 - 묶지 않는다: {args.host}")
    os.chdir(ROOT)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"serving {ROOT}/*.mp4 on http://{args.host}:{args.port}/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
