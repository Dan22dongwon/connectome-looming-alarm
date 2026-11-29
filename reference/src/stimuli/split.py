"""Assign the E0 clips to dev / val / test by group, and lock the test split.

[확실] The unit of assignment is the group key, never the clip: clips that
share a trajectory and differ only in texture carry the same group key and
therefore always land in the same split (spec ch.8, "같은 정답 경로를 텍스처만
바꾼 샘플의 누설도 확인한다"). T11 checks that no group id appears in two
splits.

The test split is written with `test_locked: true` and its own manifest and
hash; opening it is refused elsewhere (`src/run.py`, CLAUDE.md rule 11).

CLI:
    python -m src.stimuli.split
    python -m src.stimuli.split --materialize
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from src import manifest as mf
from src.stimuli.generate import (
    DEFAULT_CONFIG,
    GROUP_KEY_FIELDS,
    PROJECT_ROOT,
    ClipSpec,
    load_config,
    plan_clips,
)

SPLIT_NAMES = ("dev", "val", "test")


def assign_groups(
    clips: Sequence[ClipSpec],
    ratios: Mapping[str, float],
    seed: int,
) -> dict[str, str]:
    """group_key -> split, balancing clip counts towards the target ratios.

    Deterministic: the group list is sorted, then permuted with `seed`, then
    each group goes to whichever split is furthest below its target share.
    """
    by_group: dict[str, list[ClipSpec]] = defaultdict(list)
    for clip in clips:
        by_group[clip.group_key].append(clip)

    groups = sorted(by_group)
    order = np.random.default_rng(int(seed)).permutation(len(groups))
    total = len(clips)
    targets = {name: float(ratios[name]) * total for name in SPLIT_NAMES}
    assigned: dict[str, int] = {name: 0 for name in SPLIT_NAMES}
    out: dict[str, str] = {}

    for index in order:
        group = groups[int(index)]
        size = len(by_group[group])
        deficit = {
            name: (targets[name] - assigned[name]) / max(targets[name], 1.0)
            for name in SPLIT_NAMES
        }
        chosen = max(SPLIT_NAMES, key=lambda name: (deficit[name], -assigned[name], name))
        out[group] = chosen
        assigned[chosen] += size
    return out


def build_split(
    clips: Sequence[ClipSpec],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """The full split record: per-clip split, per-group split, counts, hashes."""
    split_cfg = config.get("split") or {}
    ratios = dict(split_cfg.get("ratios") or {"dev": 0.6, "val": 0.2, "test": 0.2})
    missing = [name for name in SPLIT_NAMES if name not in ratios]
    if missing:
        raise ValueError(f"split.ratios is missing {missing}")
    if abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise ValueError(f"split.ratios must sum to 1.0, got {sum(ratios.values())}")

    group_split = assign_groups(clips, ratios, int(config.get("seed", 0)))
    clip_split = {clip.clip_id: group_split[clip.group_key] for clip in clips}

    counts = {name: sum(1 for s in clip_split.values() if s == name) for name in SPLIT_NAMES}
    group_counts = {name: sum(1 for s in group_split.values() if s == name) for name in SPLIT_NAMES}
    test_clips = sorted(cid for cid, s in clip_split.items() if s == "test")

    record = {
        "group_key": split_cfg.get("group_key", "scenario_family"),
        "group_key_fields": list(GROUP_KEY_FIELDS),
        "ratios_requested": ratios,
        "ratios_achieved": {name: counts[name] / max(len(clips), 1) for name in SPLIT_NAMES},
        "n_clips": len(clips),
        "n_groups": len(group_split),
        "clip_counts": counts,
        "group_counts": group_counts,
        "clip_split": clip_split,
        "group_split": group_split,
        "test_locked": bool(split_cfg.get("test_locked", True)),
        "test_manifest": {
            "n_clips": len(test_clips),
            "clip_ids": test_clips,
            "sha256": mf.sha256_obj(test_clips),
        },
        "seed": config.get("seed", mf.UNKNOWN),
    }
    record["sha256"] = mf.sha256_obj(
        {k: v for k, v in record.items() if k not in ("sha256",)}
    )
    return record


def write_split(record: Mapping[str, Any], clips_dir: Path) -> dict[str, Path]:
    """Write split_manifest.json and the separate, locked test manifest."""
    clips_dir.mkdir(parents=True, exist_ok=True)
    split_path = clips_dir / "split_manifest.json"
    split_path.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    test_path = clips_dir / "test_manifest.json"
    test_payload = {
        "test_locked": True,
        "note": "[확실] 동결 전까지 열지 않는다. 임계값·표본 수 조정에 사용 금지 (spec ch.8).",
        "split_manifest_sha256": record["sha256"],
        **record["test_manifest"],
    }
    test_path.write_text(json.dumps(test_payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"split_manifest": split_path, "test_manifest": test_path}


def materialize(
    record: Mapping[str, Any],
    clips_dir: Path,
    oracle_dir: Path,
    source: str = "_unsplit",
    move: bool = True,
) -> dict[str, int]:
    """Move already rendered clips from `_unsplit` into their split directory.

    The oracle files follow into `oracle/<split>/`, never into `stimuli/`.
    """
    moved = {"clips": 0, "oracle": 0}
    src_clips, src_oracle = clips_dir / source, oracle_dir / source
    for clip_id, split in record["clip_split"].items():
        for pattern, root, target_root, key in (
            (f"{clip_id}.*", src_clips, clips_dir / split, "clips"),
            (f"{clip_id}.*", src_oracle, oracle_dir / split, "oracle"),
        ):
            if not root.is_dir():
                continue
            for path in sorted(root.glob(pattern)):
                target_root.mkdir(parents=True, exist_ok=True)
                destination = target_root / path.name
                if destination.exists():
                    continue
                shutil.move(str(path), destination) if move else shutil.copy2(path, destination)
                moved[key] += 1
    return moved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="split the E0 clips by group")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--clips-dir", default=None)
    parser.add_argument("--oracle-dir", default=None)
    parser.add_argument("--materialize", action="store_true",
                        help="also move rendered clips from _unsplit into their split")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    clips = plan_clips(config)
    record = build_split(clips, config)

    out = config["output"]
    clips_dir = Path(args.clips_dir or (PROJECT_ROOT / out["clips_dir"]))
    oracle_dir = Path(args.oracle_dir or (PROJECT_ROOT / out["oracle_dir"]))
    paths = write_split(record, clips_dir)

    print(f"[split] {record['n_clips']} clips in {record['n_groups']} groups")
    for name in SPLIT_NAMES:
        print(f"[split]   {name:4s} clips={record['clip_counts'][name]:4d} "
              f"({record['ratios_achieved'][name]:.3f})  groups={record['group_counts'][name]}")
    print(f"[split] test_locked={record['test_locked']} "
          f"test sha256={record['test_manifest']['sha256'][:16]}…")
    for key, path in paths.items():
        print(f"[split] {key}: {path}")

    if args.materialize:
        moved = materialize(record, clips_dir, oracle_dir)
        print(f"[split] moved {moved['clips']} clip file(s), {moved['oracle']} oracle file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
