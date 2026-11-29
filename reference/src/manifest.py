"""Manifest fields for a reproducible run.

Five blocks, following ch.1 of the tech doc:
    environment   - OS, CPU, GPU, RAM, driver, Python, Brian2
    provenance    - git commit, dataset release, SHA256 of inputs
    model         - model identity and parameters
    experiment    - experiment identity, split, seed, stimuli
    measurement   - what is measured and how it is written out

Everything is read from the live machine; anything that cannot be read is
recorded as the string "unknown" rather than omitted, so a manifest always
has the same shape.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

UNKNOWN = "unknown"
#: A field the spec requires but that this run genuinely does not use, e.g.
#: the robot controller during the video-only E0. Distinct from "unknown",
#: which means the value exists but has not been established.
NOT_APPLICABLE = "not_applicable"

#: What this implementation actually uses as clocks (spec ch.1 measurement).
SIMULATION_CLOCK = "brian2.defaultclock"
MONOTONIC_CLOCK = "time.monotonic_ns"
TIMESTAMP_UNITS = {"log": "ns", "neural": "ms", "manifest": "ISO-8601 UTC"}

#: Packages whose versions are pinned in pyproject.toml and recorded per run.
TRACKED_PACKAGES = {
    "python": None,  # filled from sys.version_info
    "numpy": "numpy",
    "pandas": "pandas",
    "pyarrow": "pyarrow",
    "brian2": "Brian2",
    "opencv": "opencv-python",
    "pyyaml": "PyYAML",
    "pytest": "pytest",
}

#: Which config sections must be free of TBD before an experiment may run
#: (tech doc ch.11: "TBD는 확인 전 실행을 막는 필수값"). E0 is a video-only
#: pilot, so the robot control block is not required until E1.
EXPERIMENT_REQUIRED_SECTIONS: dict[str, tuple[str, ...]] = {
    "E0": ("connectome", "encoder", "neural"),
    "E1": ("connectome", "encoder", "neural", "control"),
    "E2": ("connectome", "encoder", "neural", "control"),
    "E3": ("connectome", "encoder", "neural", "control"),
    "E4": ("connectome", "encoder", "neural", "control"),
    # [확실] 원문 밖 식별자. F-3은 물리 실험이므로 E1~E4와 같은 규칙을 쓴다
    # (D127 제안 → D132 사용자 승인 2026-10-21).
    "F3": ("connectome", "encoder", "neural", "control"),
}
DEFAULT_REQUIRED_SECTIONS: tuple[str, ...] = ("connectome", "encoder", "neural")

#: A value is considered unresolved if it is exactly "TBD" or starts with
#: "TBD" followed by a separator, e.g. "TBD (see 11.3)" or "TBD: ask DK".
_TBD_RE = re.compile(r"^\s*tbd\b", re.IGNORECASE)


class GraphHashError(ValueError):
    """설정이 적은 연결체 그래프와 실제 파일이 다르다 (D132 (나-2)).

    실행 진입점에서만 던진다. 설정을 읽는 것만으로는 검사하지 않는다 - 그래프
    파일이 없는 작업(문서·시험 일부)도 설정을 읽기 때문이다.
    """


def graph_hash_check(config: Mapping[str, Any], root: Path | str | None = None) -> str | None:
    """`connectome.graph_hash`와 실제 산출물 해시를 대조한다 (실행 진입점용).

    - 연결체 섹션이나 `neuron_ids_file`이 없으면 **검사 대상이 아니다** (None).
    - 파일이 없으면 **멈춘다**: "없으면 통과"는 게이트의 뜻을 흐린다 (D132).
    - 해시가 다르면 멈춘다. 같으면 그 해시를 돌려준다.
    """
    connectome = (config.get("connectome") or {}) if isinstance(config, Mapping) else {}
    ids_file = connectome.get("neuron_ids_file")
    expected = connectome.get("graph_hash")
    if not ids_file or not expected or _TBD_RE.match(str(expected)):
        return None

    from src.connectome import extract as ex

    base = Path(root) if root is not None else Path(__file__).resolve().parent.parent
    graph_dir = (base / str(ids_file)).parent
    missing = [name for name in ("neurons.parquet", "edges.parquet")
               if not (graph_dir / name).is_file()]
    if missing:
        raise GraphHashError(
            f"그래프 파일이 없다: {graph_dir}의 {missing}. 설정이 가리키는 그래프를 "
            "추출하지 않았거나 경로가 틀렸다"
        )
    actual = ex.graph_hash(graph_dir / "neurons.parquet", graph_dir / "edges.parquet")
    if str(expected) != actual:
        raise GraphHashError(
            f"graph_hash 불일치: 설정은 {expected}, {graph_dir}의 파일은 {actual}. "
            "그래프를 다시 추출했다면 설정의 해시를 갱신해야 한다"
        )
    return actual


class TBDValueError(ValueError):
    """Raised when a config still carries unresolved TBD values."""

    def __init__(self, paths: list[str], context: str = "") -> None:
        self.paths = list(paths)
        self.context = context
        joined = "\n  - ".join(self.paths)
        head = f"config still has {len(self.paths)} unresolved TBD value(s)"
        if context:
            head = f"{head} {context}"
        super().__init__(f"{head}:\n  - {joined}")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _run(
    cmd: list[str],
    cwd: str | Path | None = None,
    allow_empty: bool = False,
) -> str | None:
    """Run a command, return stripped stdout, or None on any failure.

    Empty output counts as failure unless `allow_empty` is set - needed for
    `git status --porcelain`, where no output is the meaningful "clean" answer.
    """
    if shutil.which(cmd[0]) is None:
        return None
    try:
        out = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    text = out.stdout.strip()
    if text or allow_empty:
        return text
    return None


def utc_now() -> str:
    """ISO-8601 UTC timestamp, second resolution."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """SHA256 of a file's bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_tree(root: str | Path, patterns: Iterable[str] = ("**/*",)) -> str:
    """SHA256 over a directory: hash of "<relpath> <filehash>" lines, sorted.

    Stable across machines and independent of mtimes, so it can be compared
    between a dev box and a cluster run.
    """
    root = Path(root)
    entries: list[str] = []
    for pattern in patterns:
        for path in sorted(root.glob(pattern)):
            if path.is_file() and path.name != ".gitkeep":
                entries.append(f"{path.relative_to(root).as_posix()} {sha256_file(path)}")
    joined = "\n".join(sorted(set(entries)))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def sha256_obj(obj: Any) -> str:
    """SHA256 of a JSON-serialisable object, key order normalised."""
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# TBD gate
# --------------------------------------------------------------------------- #
def find_tbd(obj: Any, prefix: str = "") -> list[str]:
    """Return dotted paths of every unresolved TBD value in a nested object."""
    found: list[str] = []
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            found.extend(find_tbd(value, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj):
            found.extend(find_tbd(value, f"{prefix}[{i}]"))
    elif isinstance(obj, str) and _TBD_RE.match(obj):
        found.append(f"{prefix or '<root>'} = {obj!r}")
    return found


def assert_no_tbd(obj: Any, where: str = "config") -> None:
    """Raise TBDValueError if any value is still TBD."""
    paths = find_tbd(obj)
    if paths:
        raise TBDValueError([f"{where}:{p}" for p in paths])


def experiment_id(config: Mapping[str, Any]) -> str:
    """`E0` from `experiment: E0_connectome_pilot`, else "unknown"."""
    raw = config.get("experiment")
    if isinstance(raw, Mapping):  # older layout
        raw = raw.get("id")
    if not raw:
        return UNKNOWN
    head = str(raw).split("_", 1)[0].strip().upper()
    return head if head in EXPERIMENT_REQUIRED_SECTIONS else str(raw)


def required_sections(config: Mapping[str, Any], experiment: str | None = None) -> tuple[str, ...]:
    """Sections whose TBD values block a run, for this experiment."""
    key = (experiment or experiment_id(config)).upper()
    return EXPERIMENT_REQUIRED_SECTIONS.get(key, DEFAULT_REQUIRED_SECTIONS)


def scan_tbd(
    config: Mapping[str, Any],
    where: str = "config",
    experiment: str | None = None,
) -> dict[str, Any]:
    """Split the remaining TBD values into blocking and deferred.

    Blocking = inside a section this experiment needs. Deferred = anywhere
    else; those are recorded with the run instead of stopping it.
    """
    sections = required_sections(config, experiment)
    blocking: list[str] = []
    deferred: list[str] = []
    for path in find_tbd(config):
        head = path.split(".", 1)[0].split("[", 1)[0]
        (blocking if head in sections else deferred).append(f"{where}:{path}")
    return {
        "experiment": (experiment or experiment_id(config)),
        "required_sections": list(sections),
        "blocking": blocking,
        "deferred": deferred,
    }


def assert_config_ready(
    config: Mapping[str, Any],
    where: str = "config",
    experiment: str | None = None,
) -> list[str]:
    """Raise if a required section still has TBD; return the deferred ones."""
    report = scan_tbd(config, where=where, experiment=experiment)
    if report["blocking"]:
        sections = ", ".join(report["required_sections"])
        raise TBDValueError(
            report["blocking"],
            context=f"in sections {report['experiment']} requires ({sections})",
        )
    return report["deferred"]


# --------------------------------------------------------------------------- #
# environment
# --------------------------------------------------------------------------- #
def cpu_info() -> dict[str, Any]:
    model = UNKNOWN
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    if model == UNKNOWN:
        model = platform.processor() or UNKNOWN
    return {
        "model": model,
        "arch": platform.machine() or UNKNOWN,
        "logical_cores": os.cpu_count() or UNKNOWN,
    }


def ram_total_gb() -> float | str:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / (1024**2), 2)
    except (OSError, ValueError, IndexError):
        pass
    return UNKNOWN


def gpu_info() -> dict[str, Any]:
    """GPU name/memory/driver from nvidia-smi; "unknown" when unavailable."""
    out = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version,compute_cap",
            "--format=csv,noheader",
        ]
    )
    if not out:
        return {"devices": UNKNOWN, "driver": UNKNOWN, "cuda": UNKNOWN}
    devices = []
    driver = UNKNOWN
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        devices.append(
            {
                "name": parts[0] or UNKNOWN,
                "memory_total": parts[1] or UNKNOWN,
                "compute_capability": parts[3] if len(parts) > 3 else UNKNOWN,
            }
        )
        driver = parts[2] or UNKNOWN
    if not devices:
        return {"devices": UNKNOWN, "driver": UNKNOWN, "cuda": UNKNOWN}
    cuda = _run(["nvidia-smi", "--query", "--display=COMPUTE"])
    cuda_version = UNKNOWN
    if cuda:
        m = re.search(r"CUDA Version\s*:\s*([\d.]+)", cuda)
        if m:
            cuda_version = m.group(1)
    if cuda_version == UNKNOWN:
        raw = _run(["nvidia-smi"])
        if raw:
            m = re.search(r"CUDA Version:\s*([\d.]+)", raw)
            cuda_version = m.group(1) if m else UNKNOWN
    return {"devices": devices, "driver": driver, "cuda": cuda_version}


def package_version(dist_name: str | None) -> str:
    if dist_name is None:
        return UNKNOWN
    try:
        return md.version(dist_name)
    except md.PackageNotFoundError:
        return UNKNOWN


def software_versions() -> dict[str, str]:
    """Versions of the pinned stack, as recorded in run.json["software"]."""
    versions = {"python": platform.python_version()}
    for key, dist in TRACKED_PACKAGES.items():
        if key == "python":
            continue
        versions[key] = package_version(dist)
    return versions


def environment() -> dict[str, Any]:
    """OS / CPU / GPU / RAM / driver / Python / Brian2 block."""
    gpu = gpu_info()
    return {
        "recorded_at": utc_now(),
        "hostname": platform.node() or UNKNOWN,
        "os": {
            "system": platform.system() or UNKNOWN,
            "release": platform.release() or UNKNOWN,
            "platform": platform.platform() or UNKNOWN,
            "distribution": _os_release_pretty_name(),
        },
        "cpu": cpu_info(),
        "gpu": gpu,
        "ram_total_gb": ram_total_gb(),
        "driver": gpu["driver"],
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "brian2": {
            "version": package_version("Brian2"),
            "codegen_target": _brian2_target(),
        },
        "simulator": simulator_info(),
    }


def _os_release_pretty_name() -> str:
    try:
        for line in Path("/etc/os-release").read_text().splitlines():
            if line.startswith("PRETTY_NAME="):
                return line.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    return UNKNOWN


SIMULATOR_RECORD = Path(__file__).resolve().parent.parent / "configs" / "simulator.yaml"


def simulator_info(record_path: str | Path | None = None) -> dict[str, Any]:
    """Isaac Sim / Isaac Lab, as required by spec ch.1 `environment`.

    Detected from the installed packages or ISAAC_SIM_PATH first. Isaac lives in
    a separate conda environment here, so when detection finds nothing the
    confirmed values are read from `configs/simulator.yaml`, which also carries
    how each value was verified. Nothing is guessed from directories that merely
    exist on this machine; with neither source the value stays "unknown".
    """
    isaac_sim = package_version("isaacsim")
    isaac_lab = package_version("isaaclab")
    path = os.environ.get("ISAAC_SIM_PATH") or os.environ.get("ISAACSIM_PATH")
    if isaac_sim != UNKNOWN or isaac_lab != UNKNOWN or path:
        return {
            "name": ("isaac_sim" if isaac_sim != UNKNOWN
                     else ("isaac_lab" if isaac_lab != UNKNOWN else UNKNOWN)),
            "isaac_sim": isaac_sim,
            "isaac_lab": isaac_lab,
            "path": path or UNKNOWN,
            "source": "detected",
        }

    record = Path(record_path or SIMULATOR_RECORD)
    if record.exists():
        import yaml

        payload = yaml.safe_load(record.read_text(encoding="utf-8")) or {}
        return {**payload, "source": "recorded", "record_path": str(record),
                "record_sha256": sha256_file(record)}
    return {"name": UNKNOWN, "isaac_sim": UNKNOWN, "isaac_lab": UNKNOWN, "path": UNKNOWN,
            "source": UNKNOWN}


def _brian2_target() -> str:
    """Brian2 code-generation target, without importing Brian2 if absent."""
    try:
        from brian2 import prefs  # type: ignore[import-not-found]
    except Exception:
        return UNKNOWN
    try:
        return str(prefs.codegen.target)
    except Exception:
        return UNKNOWN


# --------------------------------------------------------------------------- #
# provenance
# --------------------------------------------------------------------------- #
def git_info(repo: str | Path | None = None) -> dict[str, Any]:
    repo = Path(repo) if repo else Path(__file__).resolve().parent.parent
    commit = _run(["git", "rev-parse", "HEAD"], cwd=repo) or UNKNOWN
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo) or UNKNOWN
    status = _run(["git", "status", "--porcelain"], cwd=repo, allow_empty=True)
    return {
        "commit": commit,
        "branch": branch,
        "dirty": bool(status) if status is not None else UNKNOWN,
        "remote": _run(["git", "config", "--get", "remote.origin.url"], cwd=repo) or UNKNOWN,
    }


def third_party_info(root: str | Path | None = None) -> dict[str, Any]:
    """Commit hash of every clone under `third_party/`.

    Upstream code is pinned by recording the commit it was read at, so a run
    states which version of e.g. the Shiu Drosophila brain model it reproduced.
    Anything unreadable is recorded as "unknown".
    """
    root = Path(root) if root else Path(__file__).resolve().parent.parent / "third_party"
    clones: dict[str, Any] = {}
    if not root.is_dir():
        return clones
    for entry in sorted(p for p in root.iterdir() if p.is_dir()):
        if not (entry / ".git").exists():
            continue
        clones[entry.name] = {
            "path": str(entry),
            "commit": _run(["git", "rev-parse", "HEAD"], cwd=entry) or UNKNOWN,
            "describe": _run(["git", "describe", "--always", "--tags", "--dirty"], cwd=entry) or UNKNOWN,
            "remote": _run(["git", "config", "--get", "remote.origin.url"], cwd=entry) or UNKNOWN,
            "committed_at": _run(["git", "log", "-1", "--format=%cI"], cwd=entry) or UNKNOWN,
            "dirty": bool(_run(["git", "status", "--porcelain"], cwd=entry, allow_empty=True)),
        }
    return clones


def provenance(
    dataset_release: str | None = None,
    inputs: Mapping[str, str | Path] | None = None,
    repo: str | Path | None = None,
    annotation_tag: str | None = None,
    license_: str | None = None,
) -> dict[str, Any]:
    """git commit / dataset release / SHA256 of every declared input.

    `inputs` maps a logical name to a file or directory path; directories are
    hashed with :func:`sha256_tree`. Missing paths are recorded as "unknown"
    so the manifest still states what was expected. Clones under third_party/
    are pinned by commit hash via :func:`third_party_info`.
    """
    sha256: dict[str, Any] = {}
    for name, path in (inputs or {}).items():
        p = Path(path)
        if p.is_file():
            sha256[name] = {"path": str(p), "sha256": sha256_file(p), "kind": "file"}
        elif p.is_dir():
            sha256[name] = {"path": str(p), "sha256": sha256_tree(p), "kind": "tree"}
        else:
            sha256[name] = {"path": str(p), "sha256": UNKNOWN, "kind": "missing"}
    return {
        "git": git_info(repo),
        "dataset_release": dataset_release or UNKNOWN,
        "annotation_tag": annotation_tag or UNKNOWN,
        "license": license_ or UNKNOWN,
        "sha256": sha256,
        "third_party": third_party_info(),
    }


# --------------------------------------------------------------------------- #
# model / experiment / measurement
# --------------------------------------------------------------------------- #
def neural_parameters() -> dict[str, Any]:
    """The neural parameters actually in force: the pinned upstream values.

    Spec ch.4 fixes them in the upstream code, so they are read from the clone
    rather than restated in a config. Without the clone this is "unknown".
    """
    try:
        from src.circuit import params as cp  # local import: brian2 is heavy
    except Exception:
        return {"source": UNKNOWN, "values": UNKNOWN}
    try:
        values = cp.param_table()
    except Exception:
        return {"source": UNKNOWN, "values": UNKNOWN}
    clones = third_party_info()
    commit = (clones.get("Drosophila_brain_model") or {}).get("commit", UNKNOWN)
    return {
        "source": f"third_party/Drosophila_brain_model@{commit}",
        "values": {row["key"]: row["value"] for row in values},
    }


def model(config: Mapping[str, Any]) -> dict[str, Any]:
    """Model block with the ch.1 field names.

    `encoder version / graph hash / neural parameters / controller hash`.
    A section this experiment does not use is `not_applicable`; a value that
    exists but is not established yet stays `unknown`.
    """
    encoder = dict(config.get("encoder") or {})
    neural = dict(config.get("neural") or {})
    connectome = dict(config.get("connectome") or {})
    control = dict(config.get("control") or {})
    sections = required_sections(config)
    control_used = "control" in sections

    controller_hash = control.get("controller_hash", UNKNOWN) if control_used else NOT_APPLICABLE
    robot_model = control.get("robot_model", UNKNOWN) if control_used else NOT_APPLICABLE

    return {
        "encoder_version": encoder.get("version", UNKNOWN),
        "graph_hash": connectome.get("graph_hash", UNKNOWN),
        "neural_parameters": neural_parameters(),
        "controller_hash": controller_hash,
        "robot_model": robot_model,
        "encoder": encoder,
        "neural": neural,
        "connectome": connectome,
        "control": control if control_used else {"reason": f"{experiment_id(config)} does not use the controller"},
        "params_sha256": sha256_obj({"encoder": encoder, "neural": neural,
                                     "connectome": connectome, "control": control}),
    }


def experiment(
    config: Mapping[str, Any],
    split: str | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Experiment block; `split`/`seed` override the config when given."""
    raw = config.get("experiment")
    name = raw.get("id", UNKNOWN) if isinstance(raw, Mapping) else (raw or UNKNOWN)
    split_section = dict(config.get("split") or {})
    extensions = dict(config.get("extensions") or {})
    simulation = dict(config.get("simulation") or {})
    neural = dict(config.get("neural") or {})
    stimuli_root = ((extensions.get("paths") or {}).get("stimuli_root"))
    active_split = split if split is not None else extensions.get("default_split", UNKNOWN)
    return {
        "name": name,
        "id": experiment_id(config),
        "status": config.get("status", UNKNOWN),
        "scenario_hash": scenario_hash(stimuli_root, active_split),
        "split": active_split,
        "seeds": {
            "config_seed": config.get("seed", UNKNOWN),
            "run_seed": seed if seed is not None else config.get("seed", UNKNOWN),
            "graph_seeds": UNKNOWN,   # spec ch.8: at least 5, fixed in Step 6
            "model_seeds": UNKNOWN,   # spec ch.8: at least 5, fixed in Step 5
        },
        "timestep": {
            "neural_dt_ms": neural.get("dt_ms", UNKNOWN),
            "physics_dt_ms": simulation.get("physics_dt_ms", NOT_APPLICABLE
                                            if "control" not in required_sections(config) else UNKNOWN),
        },
        "latency_configuration": {
            "injected_latency_ms": simulation.get("injected_latency_ms", UNKNOWN),
            "camera_hz": simulation.get("camera_hz", UNKNOWN),
        },
        "group_key": split_section.get("group_key", UNKNOWN),
        "test_locked": split_section.get("test_locked", UNKNOWN),
        "required_sections": list(required_sections(config)),
    }


def scenario_hash(stimuli_root: Any, split: str | None) -> str:
    """SHA256 over the stimuli of this split, or "unknown" when none exist yet."""
    if not stimuli_root or not split or find_tbd(str(stimuli_root)):
        return UNKNOWN
    root = Path(str(stimuli_root))
    if not root.is_absolute():
        root = Path(__file__).resolve().parent.parent / root
    target = root / str(split)
    if not target.is_dir():
        return UNKNOWN
    files = [p for p in target.rglob("*") if p.is_file() and p.name != ".gitkeep"]
    if not files:
        return UNKNOWN
    return sha256_tree(target)


def measurement(config: Mapping[str, Any]) -> dict[str, Any]:
    """Measurement block: timing of the recorded signals."""
    section = dict(config.get("measurement") or {})
    simulation = dict(config.get("simulation") or {})
    neural = dict(config.get("neural") or {})
    return {
        "simulation_clock": SIMULATION_CLOCK,
        "monotonic_clock": MONOTONIC_CLOCK,
        "timestamp_units": dict(TIMESTAMP_UNITS),
        "neural_dt_ms": neural.get("dt_ms", UNKNOWN),
        "physics_dt_ms": simulation.get("physics_dt_ms", UNKNOWN),
        "camera_hz": simulation.get("camera_hz", UNKNOWN),
        "injected_latency_ms": simulation.get("injected_latency_ms", UNKNOWN),
        "outputs": section.get("outputs", {}),
    }


@dataclass(frozen=True)
class Manifest:
    """The five manifest blocks, plus a hash over the whole thing."""

    environment: dict[str, Any]
    provenance: dict[str, Any]
    model: dict[str, Any]
    experiment: dict[str, Any]
    measurement: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        body = {
            "environment": self.environment,
            "provenance": self.provenance,
            "model": self.model,
            "experiment": self.experiment,
            "measurement": self.measurement,
        }
        body["manifest_sha256"] = sha256_obj(body)
        return body


def build_manifest(
    config: Mapping[str, Any],
    *,
    split: str | None = None,
    seed: int | None = None,
    dataset_release: str | None = None,
    inputs: Mapping[str, str | Path] | None = None,
    repo: str | Path | None = None,
    check_tbd: bool = True,
) -> Manifest:
    """Assemble the full manifest for one run.

    Raises TBDValueError when the config still has unresolved values, unless
    `check_tbd=False`.
    """
    if check_tbd:
        if config.get("experiment"):
            assert_config_ready(config)   # per-experiment scope, as load_config does
        else:
            assert_no_tbd(config)
    connectome_section = dict(config.get("connectome") or {})
    return Manifest(
        environment=environment(),
        provenance=provenance(
            dataset_release=dataset_release or connectome_section.get("release"),
            inputs=inputs,
            repo=repo,
            annotation_tag=connectome_section.get("annotation_tag"),
            license_=(config.get("extensions") or {}).get("dataset_license"),
        ),
        model=model(config),
        experiment=experiment(config, split=split, seed=seed),
        measurement=measurement(config),
    )


# --------------------------------------------------------------------------- #
# config loading
# --------------------------------------------------------------------------- #
def load_config(
    path: str | Path,
    check_tbd: bool = True,
    experiment: str | None = None,
) -> dict[str, Any]:
    """Load a YAML config and apply the TBD gate.

    A config that names an `experiment` is checked per experiment: only the
    sections that experiment needs block the run (ch.11 + the per-experiment
    scope), and the rest are returned by :func:`scan_tbd` as deferred. Any
    other config - e.g. `configs/graph_extraction.yaml` - is checked whole.
    """
    import yaml

    path = Path(path)
    with open(path, "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh) or {}
    if not isinstance(config, dict):
        raise TypeError(f"{path}: top level of a config must be a mapping")
    if check_tbd:
        if config.get("experiment"):
            assert_config_ready(config, where=path.name, experiment=experiment)
        else:
            assert_no_tbd(config, where=path.name)
    return config
