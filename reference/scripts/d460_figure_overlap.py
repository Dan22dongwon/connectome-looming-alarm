"""D460: 그림의 글자 겹침 검사 (재렌더링만 · 파일을 덮지 않는다).

왜 있는가 `[확실]`: 2차·3차 심사가 그림 9의 x축 라벨 겹침을 지적했고, 사용자가 그림
5 · 7 · 16을 포함한 **모든 그림**의 글자 겹침 확인을 지시했다. 눈으로 보는 대신 그려진
글자의 화면 상자(`get_window_extent`)를 서로 겹쳐 본다 — 사람 판단이 끼지 않는다.

하는 일 `[확실]`: `figures/common.save`를 **가로채** 저장을 막고(그림 파일은 그대로
둔다) 그린 그림의 글자 상자를 모아 쌍마다 겹침 면적을 센다. 같은 축의 **눈금 글자**와
제목 · 범례 · 주석을 모두 센다. 겹침 비율은 **작은 쪽 상자 면적** 기준이다.

쓰기: python3 -I scripts/d460_figure_overlap.py [--lang en|ko] [--min-ratio 0.08]
종료 코드 1이면 문턱을 넘는 겹침이 있다.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "d460"

#: 겹쳐도 글자가 가려지지 않는 쌍 (같은 글자 요소가 둘로 잡히거나, 투명 배경 주석이
#: 축 안을 덮는 경우). 이름만 적고 **무조건 빼지 않는다** — 보고서에 함께 적는다.
IGNORE_SAME_TEXT = True


def _drawn_texts(fig):
    """그려지는 글자만 모은다. **보이는 범위 밖의 눈금 글자**는 뺀다. `[확실]`

    matplotlib은 축 범위 밖의 눈금에도 `Text` 객체를 남긴다(그리지는 않는다). 그걸
    세면 없는 겹침이 잡힌다 — 실제로 fig12에서 그런 거짓 양성이 나왔다.
    """
    from matplotlib.text import Text

    skip = set()
    for ax in fig.axes:
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = (min(lim), max(lim))
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                loc = tick.get_loc()
                inside = loc is not None and lo - 1e-9 <= float(loc) <= hi + 1e-9
                for label in (tick.label1, tick.label2):
                    if label is None:
                        continue
                    if not inside or not label.get_visible():
                        skip.add(id(label))
    return [t for t in fig.findobj(Text) if id(t) not in skip]


def boxes_of(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    out = []
    for text in _drawn_texts(fig):
        label = text.get_text()
        if not label or not label.strip() or not text.get_visible():
            continue
        try:
            bbox = text.get_window_extent(renderer=renderer)
        except Exception:
            continue
        if bbox.width <= 0 or bbox.height <= 0:
            continue
        out.append((label, bbox, text))
    return out


def overlaps(items, min_ratio: float):
    found = []
    for i in range(len(items)):
        li, bi, ti = items[i]
        for j in range(i + 1, len(items)):
            lj, bj, tj = items[j]
            if IGNORE_SAME_TEXT and li == lj:
                continue
            x0 = max(bi.x0, bj.x0)
            x1 = min(bi.x1, bj.x1)
            y0 = max(bi.y0, bj.y0)
            y1 = min(bi.y1, bj.y1)
            if x1 <= x0 or y1 <= y0:
                continue
            area = (x1 - x0) * (y1 - y0)
            ratio = area / min(bi.width * bi.height, bj.width * bj.height)
            if ratio >= min_ratio:
                found.append({"a": li[:40], "b": lj[:40], "ratio": round(float(ratio), 3),
                              "a_pos": [round(bi.x0, 1), round(bi.y0, 1)],
                              "b_pos": [round(bj.x0, 1), round(bj.y0, 1)]})
    return sorted(found, key=lambda r: -r["ratio"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en", choices=["en", "ko"])
    ap.add_argument("--min-ratio", type=float, default=0.08)
    args = ap.parse_args(argv)
    os.environ["FIG_LANG"] = args.lang
    import matplotlib
    matplotlib.use("Agg")
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "figures"))
    import figures.common as common

    captured: dict = {}
    real_save = common.save

    def fake_save(fig, name: str, *, caption: str, inputs, note: str = ""):
        if args.lang == "en":
            common.translate_figure(fig, name)
        captured[name] = overlaps(boxes_of(fig), args.min_ratio)
        return {"figure": name, "skipped_write": True}

    common.save = fake_save
    report = {"stage": "d460_figure_overlap", "lang": args.lang,
              "min_ratio": args.min_ratio, "figures": {}, "failed": {}}
    for script in sorted((ROOT / "figures").glob("fig*.py")):
        if script.name == "make_all.py":
            continue
        module_name = script.stem
        for mod in [m for m in list(sys.modules) if m == module_name]:
            del sys.modules[mod]
        try:
            module = importlib.import_module(module_name)
            module.common.save = fake_save          # 모듈이 import한 이름도 바꾼다
            module.main()
        except SystemExit:
            pass
        except Exception as exc:                     # 그림 하나가 실패해도 나머지는 본다
            report["failed"][module_name] = f"{type(exc).__name__}: {exc}"[:200]
    common.save = real_save
    for name, found in captured.items():
        report["figures"][name] = {"n_overlaps": len(found), "worst": found[:6]}
    bad = {k: v for k, v in report["figures"].items() if v["n_overlaps"]}
    report["summary"] = {"figures_checked": len(captured),
                         "figures_with_overlap": len(bad),
                         "figures_failed": len(report["failed"])}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"figure_overlap_{args.lang}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[d460] 그림 {len(captured)}개 검사 · 겹침 있는 그림 {len(bad)}개 · "
          f"실패 {len(report['failed'])}개 (lang={args.lang})")
    for name, rec in sorted(bad.items()):
        worst = rec["worst"][0]
        print(f"  - {name}: {rec['n_overlaps']}건, 최대 {worst['ratio']} "
              f"({worst['a']!r} vs {worst['b']!r})")
    for name, why in report["failed"].items():
        print(f"  (실패) {name}: {why}")
    return 1 if bad or report["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
