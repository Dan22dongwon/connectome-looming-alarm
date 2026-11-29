"""Create one run directory per execution and record what it was.

Every run gets `runs/<run_id>/` containing:
    run.json       - run_id, hashes, software, seed, split, status
    manifest.json  - the five manifest blocks from src.manifest
    config.yaml    - a verbatim copy of the config that was used

An existing run directory is never overwritten: creating a run whose id is
already taken raises RunExistsError.

CLI:
    python -m src.run --config configs/E0_connectome_pilot.yaml --split dev --seed 1
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from src import manifest as mf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = PROJECT_ROOT / "runs"

STATUS_CREATED = "created"
STATUS_RUNNING = "running"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"
VALID_STATUSES = (STATUS_CREATED, STATUS_RUNNING, STATUS_COMPLETED, STATUS_FAILED)


class RunExistsError(FileExistsError):
    """Raised when the target run directory already exists."""

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(
            f"run directory already exists and will not be overwritten: {path}\n"
            "pick a different --run-id, or delete the directory yourself."
        )


@dataclass(frozen=True)
class Run:
    """A created run directory."""

    run_id: str
    path: Path
    record: dict[str, Any]

    @property
    def run_json(self) -> Path:
        return self.path / "run.json"

    @property
    def manifest_json(self) -> Path:
        return self.path / "manifest.json"


def make_run_id(config: Mapping[str, Any], split: str, seed: int) -> str:
    """`<experiment>_<split>_seed<seed>_<utc timestamp>`."""
    raw = config.get("experiment") or "run"
    exp = str(raw.get("id", "run") if isinstance(raw, Mapping) else raw)
    stamp = mf.utc_now().replace("-", "").replace(":", "").replace("+00:00", "Z")
    return f"{exp}_{split}_seed{seed}_{stamp}"


def declared_inputs(config: Mapping[str, Any], split: str) -> dict[str, str]:
    """Paths whose SHA256 goes into the manifest.

    Reads the ch.11 layout: the neuron id list from `connectome`, and the data
    and stimuli roots from the local `extensions.paths` block. A value still
    reading TBD is skipped rather than hashed as a literal path.
    """
    paths_section = (config.get("extensions") or {}).get("paths") or {}
    inputs: dict[str, str] = {}

    neuron_ids = (config.get("connectome") or {}).get("neuron_ids_file")
    if neuron_ids and not mf.find_tbd(neuron_ids):
        inputs["neuron_ids_file"] = str(_resolve(neuron_ids))
    for key, name in (("data_raw", "data_raw"), ("data_derived", "data_derived")):
        value = paths_section.get(key)
        if value and not mf.find_tbd(value):
            inputs[name] = str(_resolve(value))
    stimuli_root = paths_section.get("stimuli_root")
    if stimuli_root and not mf.find_tbd(stimuli_root):
        inputs[f"stimuli_{split}"] = str(_resolve(Path(stimuli_root) / split))
    extraction_config = paths_section.get("extraction_config")
    if extraction_config and not mf.find_tbd(extraction_config):
        inputs["extraction_config"] = str(_resolve(extraction_config))
    return inputs


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def create_run(
    config_path: str | Path,
    *,
    split: str | None = None,
    seed: int | None = None,
    run_id: str | None = None,
    runs_dir: str | Path | None = None,
    dataset_release: str | None = None,
    status: str = STATUS_CREATED,
) -> Run:
    """Create `runs/<run_id>/` and write run.json, manifest.json, config.yaml.

    Raises TBDValueError if the config still has TBD values, and
    RunExistsError if the run directory is already there.
    """
    if status not in VALID_STATUSES:
        raise ValueError(f"status must be one of {VALID_STATUSES}, got {status!r}")

    config_path = Path(config_path)
    config = mf.load_config(config_path)  # per-experiment TBD gate lives here
    # 실행 진입점의 그래프 해시 검사 (D132 (나-2)): 설정이 적은 그래프와 실제
    # 산출물이 다르면 어느 그래프의 결과인지 알 수 없으므로 멈춘다.
    mf.graph_hash_check(config)
    deferred_tbd = mf.scan_tbd(config, where=config_path.name)["deferred"]

    extensions = config.get("extensions") or {}
    split = split if split is not None else extensions.get("default_split")
    seed = seed if seed is not None else config.get("seed")
    if split is None:
        raise ValueError("no split given and extensions.default_split is missing")
    if seed is None:
        raise ValueError("no seed given and config.seed is missing")
    seed = int(seed)

    allowed_splits = tuple(extensions.get("splits") or ("dev", "val", "test"))
    if split not in allowed_splits:
        raise ValueError(f"split must be one of {allowed_splits}, got {split!r}")
    if split == "test" and (config.get("split") or {}).get("test_locked", True):
        raise ValueError(
            "split.test_locked is true in the config: the test split stays shut "
            "until the configuration is frozen (CLAUDE.md rule 11)"
        )

    run_id = run_id or make_run_id(config, split, seed)
    root = Path(runs_dir) if runs_dir is not None else RUNS_DIR
    run_path = root / run_id

    root.mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(run_path)  # atomic: fails if anything is already there
    except FileExistsError as exc:
        raise RunExistsError(run_path) from exc

    inputs = declared_inputs(config, split)
    manifest = mf.build_manifest(
        config,
        split=split,
        seed=seed,
        dataset_release=dataset_release or (config.get("connectome") or {}).get("release"),
        inputs=inputs,
        repo=PROJECT_ROOT,
        check_tbd=False,  # already checked by load_config
    ).to_dict()

    record = {
        "run_id": run_id,
        "hashes": {
            "config": mf.sha256_file(config_path),
            "config_path": str(config_path),
            "manifest": manifest["manifest_sha256"],
            "model_params": manifest["model"]["params_sha256"],
            "inputs": manifest["provenance"]["sha256"],
            "git_commit": manifest["provenance"]["git"]["commit"],
        },
        "software": mf.software_versions(),
        "seed": seed,
        "split": split,
        "status": status,
        "created_at": mf.utc_now(),
        "deferred_tbd": deferred_tbd,
    }

    _write_json(run_path / "run.json", record)
    _write_json(run_path / "manifest.json", manifest)
    shutil.copy2(config_path, run_path / "config.yaml")
    return Run(run_id=run_id, path=run_path, record=record)


def set_status(run: Run | str | Path, status: str) -> dict[str, Any]:
    """Update only the `status` field of an existing run.json."""
    if status not in VALID_STATUSES:
        raise ValueError(f"status must be one of {VALID_STATUSES}, got {status!r}")
    path = run.run_json if isinstance(run, Run) else Path(run)
    if path.is_dir():
        path = path / "run.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["status"] = status
    record["updated_at"] = mf.utc_now()
    _write_json(path, record)
    return record


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="create a run directory")
    parser.add_argument("--config", required=True, help="path to a YAML config")
    parser.add_argument("--split", default=None, choices=["dev", "val", "test"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run-id", default=None, help="explicit run id (must not exist)")
    parser.add_argument("--runs-dir", default=None)
    parser.add_argument("--dataset-release", default=None)
    args = parser.parse_args(argv)

    try:
        run = create_run(
            args.config,
            split=args.split,
            seed=args.seed,
            run_id=args.run_id,
            runs_dir=args.runs_dir,
            dataset_release=args.dataset_release,
        )
    except mf.TBDValueError as exc:
        print(f"[run] config is not runnable yet:\n{exc}", file=sys.stderr)
        return 2
    except RunExistsError as exc:
        print(f"[run] {exc}", file=sys.stderr)
        return 3

    print(f"[run] {run.run_id}")
    print(f"[run] {run.path}")
    print(json.dumps(run.record, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
