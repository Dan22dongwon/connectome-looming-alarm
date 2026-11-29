"""그림 공통부: **입력은 `results/` 파일만**, 출력은 PDF + PNG + 캡션 메타데이터.

규칙 (사용자 지시):
- 그림은 `results/`에 있는 결과 파일만 읽는다. **재계산하지 않는다**(시뮬레이터·회로를
  돌리지 않는다).
- 가짜·예시 데이터로 칸을 채우지 않는다(CLAUDE.md 규칙 6). 결과가 없으면 그 칸은
  **"결과 대기"**로 비워 둔다.
- 그림마다 쓴 파일·run_id를 PDF 메타데이터와 `*.meta.json`에 적는다.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# 그림이 `src`·`scripts`의 함수를 쓸 수 있게 한다 (예: 군집 부트스트랩 구간).
# **재계산은 하지 않는다** - 읽은 값으로 구간을 계산하는 것까지만이다.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
RESULTS = PROJECT_ROOT / "results"
#: 그림 언어 (D454): ko(기본, 한국어 원고용 figures/out) · en(영문 원고용 figures/out_en).
#: 영어판은 **같은 스크립트 · 같은 자료**로 그린 뒤 저장 직전에 글자 요소만 바꾼다(`translate_figure`).
FIG_LANG = os.environ.get("FIG_LANG", "ko")
if FIG_LANG not in ("ko", "en"):
    raise SystemExit(f"FIG_LANG은 ko 또는 en이다: {FIG_LANG}")
OUT = Path(os.environ["FIG_OUT"]) if os.environ.get("FIG_OUT") else (
    Path(__file__).resolve().parent / ("out" if FIG_LANG == "ko" else "out_en"))
HANGUL = re.compile(r"[\u3131-\u318e\uac00-\ud7a3]")
#: 영어판 글자 맞춤: 한국어판 폭의 FIT_SLACK배까지 허용, 넘으면 줄이되 FIT_MIN배 아래로는 줄이지 않는다
FIT_SLACK, FIT_MIN = 1.1, 0.7
#: 영어판에서 바꿀 글자: 한글 또는 동그라미 번호(①~⑧ → 영문 원고 표기 "(n)")
TO_TRANSLATE = re.compile(r"[\u3131-\u318e\uac00-\ud7a3\u2460-\u2467]")

#: 색: 입력(모델)마다 고정해 그림 사이에서 뜻이 흔들리지 않게 한다
COLOURS = {
    "oracle": "#444444",
    "circuit_pattern": "#1f77b4",
    "circuit_gf": "#4c9fd4",
    "circuit_shuffled": "#9467bd",
    "engineered": "#d62728",
    "ttc_integrator": "#8c564b",
    "constant": "#999999",
    "rule": "#2ca02c",
    "lc4": "#e377c2",
    "lplc2": "#17becf",
}
PENDING_NOTE = "결과 대기"


def git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                              text=True, capture_output=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def sha256_of(path: Path) -> str:
    """그림이 **실제로 읽은 파일**의 해시 (D336). 메타에 적어 출처를 못 박는다."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_hashes() -> dict:
    """`results/MANIFEST.csv`의 원본 해시 (수집 전 `reports/` 파일의 해시)."""
    path = RESULTS / "MANIFEST.csv"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as handle:
        return {row["path"]: row.get("source_sha256_12", "")
                for row in csv.DictReader(handle)}


class Inputs:
    """그림이 읽은 파일과 그 run_id·해시를 모아 둔다 (캡션 메타데이터가 된다)."""

    def __init__(self) -> None:
        self.used: list[dict] = []
        self.missing: list[str] = []
        self._manifest = manifest_hashes()

    def _record(self, relative: str, path: Path, provenance: dict) -> None:
        self.used.append({
            "path": f"results/{relative}",
            "run_id": provenance.get("run_id", ""),
            "script": provenance.get("script", ""),
            "generating_commit_inferred":
                provenance.get("generating_commit_inferred", ""),
            # D336: 그림이 읽은 사본의 해시와 MANIFEST가 적어 둔 원본 해시
            "sha256": sha256_of(path),
            "source_sha256_12": self._manifest.get(f"results/{relative}", ""),
        })

    def json(self, relative: str) -> dict | None:
        path = RESULTS / relative
        if not path.is_file():
            self.missing.append(f"results/{relative}")
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        provenance = payload.get("_provenance", {}) if isinstance(payload, dict) else {}
        self._record(relative, path, provenance)
        return payload

    def csv(self, relative: str) -> list[dict] | None:
        path = RESULTS / relative
        if not path.is_file():
            self.missing.append(f"results/{relative}")
            return None
        with path.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self._record(relative, path, {})
        return rows

    def glob(self, pattern: str) -> list[Path]:
        return sorted(RESULTS.glob(pattern))


def pending_panel(ax, text: str = PENDING_NOTE) -> None:
    """결과가 없는 칸: 비워 두고 그 사실을 적는다 (가짜 데이터로 채우지 않는다)."""
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=11, color="#888888",
            transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_linestyle(":")
        side.set_color("#bbbbbb")


def korean_font() -> str:
    """이 시스템에 설치된 한글 글꼴 이름 (없으면 DejaVu Sans로 떨어진다)."""
    from matplotlib import font_manager

    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Noto Sans CJK KR", "Noto Sans CJK JP", "Noto Sans KR", "NanumGothic",
                 "Noto Sans CJK SC", "UnDotum"):
        if name in installed:
            return name
    return "DejaVu Sans"


def style() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 300, "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
        "legend.frameon": False, "axes.grid": True, "grid.alpha": 0.25,
        "grid.linestyle": "-", "grid.linewidth": 0.5,
        # 한글이 □로 나오지 않게 시스템에 실제로 있는 CJK 글꼴을 쓴다
        "font.family": [korean_font(), "DejaVu Sans", "sans-serif"],
        "axes.unicode_minus": False,
    })


def _figure_texts(fig):
    from matplotlib.text import Text

    return [t for t in fig.findobj(Text) if t.get_text()]


def translate_figure(fig, name: str) -> None:
    """영어판: 그린 그림의 **글자 요소만** 바꾼다 (자료 · 축 범위 · 눈금 위치 · 순서는 그대로). `[확실]`

    눈금 글자가 한글이면 그려진 눈금 위치를 고정한 뒤 글자만 바꾸고, 축 범위를 원래대로 되돌린다.
    번역표(`figures/i18n_en.py`)에 없는 한글이 하나라도 남으면 저장하지 않고 멈춘다.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from i18n_en import tr

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width = lambda t: t.get_window_extent(renderer).width   # noqa: E731
    tick_axes = []
    for ax in fig.axes:
        for axis, getlim, setlim in ((ax.xaxis, ax.get_xlim, ax.set_xlim), (ax.yaxis, ax.get_ylim, ax.set_ylim)):
            ticks = axis.get_ticklabels()
            labels = [t.get_text() for t in ticks]
            if any(TO_TRANSLATE.search(x) for x in labels):
                ko_w = max((width(t) for t in ticks if t.get_text()), default=0.0)
                size = ticks[0].get_fontsize()
                lim = getlim()
                axis.set_ticks(axis.get_ticklocs())
                axis.set_ticklabels([tr(x) for x in labels])
                setlim(lim)
                tick_axes.append((axis, ko_w, size))
    def overlapping(text, others):
        a = text.get_window_extent(renderer)
        out = set()
        for o in others:
            if o is text or not o.get_visible() or not o.get_text().strip():
                continue
            b = o.get_window_extent(renderer)
            if min(a.x1, b.x1) - max(a.x0, b.x0) > 1 and min(a.y1, b.y1) - max(a.y0, b.y0) > 1:
                out.add(id(o))
        return out

    every = _figure_texts(fig)
    texts = []
    for text in every:
        if TO_TRANSLATE.search(text.get_text()):
            texts.append((text, width(text), overlapping(text, every)))
    for text, _, _ in texts:
        text.set_text(tr(text.get_text()))
    fig.canvas.draw()
    # 글자만 바뀌었으므로 자리는 한국어판과 같다. 영어가 한국어보다 넓어져 **새로 다른 글자와 겹치는** 것만 줄인다
    # (한국어판 폭의 FIT_SLACK배까지, 최소 FIT_MIN배). 제목처럼 둘레가 빈 글자는 그대로 둔다.
    every = _figure_texts(fig)
    for text, ko_w, ko_overlap in texts:
        en_w = width(text)
        if ko_w > 0 and en_w > FIT_SLACK * ko_w and overlapping(text, every) - ko_overlap:
            text.set_fontsize(text.get_fontsize() * max(FIT_MIN, FIT_SLACK * ko_w / en_w))
    every = _figure_texts(fig)
    for axis, ko_w, size in tick_axes:
        ticks = [t for t in axis.get_ticklabels() if t.get_text()]
        en_w = max((width(t) for t in ticks), default=0.0)
        crowded = any(overlapping(t, every) for t in ticks)       # 눈금 글자가 다른 글자와 겹칠 때만 줄인다
        if ko_w > 0 and en_w > FIT_SLACK * ko_w and crowded:
            axis.set_tick_params(labelsize=size * max(FIT_MIN, FIT_SLACK * ko_w / en_w))
    fig.canvas.draw()
    left = sorted({t.get_text() for t in _figure_texts(fig) if TO_TRANSLATE.search(t.get_text())})
    if left:
        raise SystemExit(f"[figure] {name}: 영어판에 한글이 남았다 (figures/i18n_en.py에 더한다): {left}")


def save(fig, name: str, *, caption: str, inputs: Inputs, note: str = "") -> dict:
    """PDF + PNG + 메타데이터를 쓴다. 메타데이터에 쓴 파일·run_id가 들어간다."""
    OUT.mkdir(parents=True, exist_ok=True)
    if os.environ.get("FIG_COLLECT"):                  # 번역표 작성용: 한글 글자를 모으기만 한다
        fig.canvas.draw()
        found = sorted({t.get_text() for t in _figure_texts(fig) if HANGUL.search(t.get_text())})
        with open(os.environ["FIG_COLLECT"], "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"figure": name, "texts": found}, ensure_ascii=False) + "\n")
    if FIG_LANG == "en":
        translate_figure(fig, name)
    if os.environ.get("FIG_NOTEXT"):                   # 검증용: 글자를 모두 숨기고 배치 그대로 저장 (자료 동일성 비교)
        fig.set_layout_engine("none")
        for text in _figure_texts(fig):
            text.set_visible(False)
        for ax in fig.axes:                            # 눈금 글자 · 범례(글자 폭에 따라 칸이 움직임)도 숨긴다
            ax.tick_params(labelbottom=False, labeltop=False, labelleft=False, labelright=False)
            if ax.get_legend() is not None:
                ax.get_legend().set_visible(False)
        for legend in fig.legends:
            legend.set_visible(False)
        fig.savefig(OUT / f"{name}.notext.png", dpi=100)
        import matplotlib.pyplot as plt

        plt.close(fig)
        return {}
    used = "; ".join(f"{item['path']}" + (f" (run_id {item['run_id']})"
                                          if item["run_id"] else "")
                     for item in inputs.used) or "(없음)"
    meta = {
        "figure": name, "caption": caption, "note": note,
        "inputs": inputs.used, "missing_inputs": inputs.missing,
        "script": f"figures/{name.split('_')[0]}*.py",
        "commit": git_head(),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rule": "입력은 results/ 파일만, 재계산 없음, 빈 칸은 '결과 대기'",
        "language": FIG_LANG,
    }
    pdf_metadata = {"Title": name, "Subject": caption,
                    "Keywords": f"inputs: {used} | commit: {meta['commit']}"}
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", metadata=pdf_metadata)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    (OUT / f"{name}.meta.json").write_text(
        json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    import matplotlib.pyplot as plt

    plt.close(fig)
    status = "결과 대기 칸 있음" if inputs.missing else "완성"
    print(f"[figure] {name}: {status} | 입력 {len(inputs.used)}개"
          + (f" | 없는 입력 {len(inputs.missing)}개" if inputs.missing else ""))
    return meta
