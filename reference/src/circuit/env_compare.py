"""Run the same network in two Python environments and compare firing rates.

Why: the paper's environment is python 3.10 / brian2 2.5.1 / numpy 1.22-1.24
(`third_party/Drosophila_brain_model/environment*.yml`), while this project
runs python 3.12 / brian2 2.10.1 / numpy 2.5.4. Both execute the same upstream
`model.create_model`, so this script measures what the version change does to
the output.

[확실] It reports differences only. It applies no tolerance and makes no
pass/fail call - that judgement is the operator's.

The file is parsed by both interpreters, so it stays python 3.10 compatible and
the worker path imports nothing from `src`.

Usage:
    # compare the two environments on a small synthetic release
    .venv/bin/python src/circuit/env_compare.py

    # one environment only (what the driver runs internally)
    .venv-repro/bin/python src/circuit/env_compare.py --worker --out run.json
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
UPSTREAM_DIR = PROJECT_ROOT / "third_party" / "Drosophila_brain_model"
OUT_DIR = PROJECT_ROOT / "data" / "derived" / "env_compare"
MAIN_PYTHON = PROJECT_ROOT / ".venv" / "bin" / "python"
REPRO_PYTHON = PROJECT_ROOT / ".venv-repro" / "bin" / "python"

DEFAULT_DRIVE_MS = [5.0 + 20.0 * i for i in range(25)]
DEFAULT_DURATION_MS = 500.0
DEFAULT_SEED = 0


# --------------------------------------------------------------------------- #
# fixture (written by the driver, read by both workers)
# --------------------------------------------------------------------------- #
def write_fixture(out_dir, syn_count=250, inhibitory_count=100):
    """A 5-neuron release shaped exactly like the upstream files.

    0 -> 1 -> 2, 1 -> 3 -> 4 excitatory, plus one inhibitory 2 -> 4 edge so the
    signed-weight path is exercised too.
    """
    import pandas as pd

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = [720_575_940_000_000_001 + i for i in range(5)]

    comp = pd.DataFrame({"Completed": [True] * 5}, index=ids)
    comp.index.name = None
    path_comp = out_dir / "completeness_fixture.csv"
    comp.to_csv(path_comp)

    pre = [0, 1, 1, 3, 2]
    post = [1, 2, 3, 4, 4]
    conn = [syn_count, syn_count, syn_count, syn_count, inhibitory_count]
    exc = [1, 1, 1, 1, -1]
    con = pd.DataFrame(
        {
            "Presynaptic_ID": [ids[i] for i in pre],
            "Postsynaptic_ID": [ids[j] for j in post],
            "Presynaptic_Index": pre,
            "Postsynaptic_Index": post,
            "Connectivity": conn,
            "Excitatory": exc,
            "Excitatory x Connectivity": [c * e for c, e in zip(conn, exc)],
        }
    )
    path_con = out_dir / "connectivity_fixture.parquet"
    con.to_parquet(path_con)
    return path_comp, path_con


# --------------------------------------------------------------------------- #
# worker: runs in one environment, prints JSON
# --------------------------------------------------------------------------- #
def run_worker(args):
    """Build the upstream network, drive it, and report per-neuron rates."""
    sys.path.insert(0, str(UPSTREAM_DIR))
    import importlib.metadata as md

    from brian2 import (
        Network,
        SpikeGeneratorGroup,
        Synapses,
        defaultclock,
        ms,
        prefs,
        seed as brian_seed,
    )
    import numpy as np
    import model as upstream  # third_party/Drosophila_brain_model/model.py

    prefs.codegen.target = "numpy"  # same code path in both environments
    prefs.logging.console_log_level = "ERROR"
    prefs.logging.file_log = False

    params = dict(upstream.default_params)
    dt = args.dt_ms * ms
    defaultclock.dt = dt
    brian_seed(args.seed)

    neurons, synapses, spikes = upstream.create_model(args.comp, args.con, params)

    objects = [neurons, synapses, spikes]
    drive_ms = [float(t) for t in args.drive_ms.split(",")] if args.drive_ms else []
    if args.mode == "deterministic":
        times = np.asarray(drive_ms) * ms
        gen = SpikeGeneratorGroup(1, np.zeros(len(times), dtype=int), times, name="cmp_drive")
        link = Synapses(gen, neurons, "w_ext : volt", on_pre="v_post += w_ext", name="cmp_drive_syn")
        link.connect(i=0, j=args.drive_index)
        link.w_ext = params["w_syn"] * params["f_poi"]
        objects.extend([gen, link])
    elif args.mode == "poisson":
        pois, neurons = upstream.poi(neurons, [args.drive_index], [], params)
        objects.extend(pois)
    else:  # pragma: no cover - argparse restricts this
        raise ValueError(args.mode)

    net = Network(*objects)
    net.run(args.duration_ms * ms)

    trains = spikes.spike_trains()
    seconds = args.duration_ms / 1000.0
    per_neuron = {}
    for index in sorted(trains):
        t_ms = [round(float(t / ms), 6) for t in trains[index]]
        per_neuron[str(int(index))] = {
            "n_spikes": len(t_ms),
            "rate_hz": len(t_ms) / seconds if seconds > 0 else float("nan"),
            "first_spike_ms": t_ms[0] if t_ms else None,
            "spike_times_ms": t_ms[: args.max_times],
        }

    def version(name):
        try:
            return md.version(name)
        except Exception:
            return "unknown"

    payload = {
        "env": {
            "python": platform.python_version(),
            "executable": sys.executable,
            "brian2": version("Brian2"),
            "numpy": version("numpy"),
            "pandas": version("pandas"),
            "pyarrow": version("pyarrow"),
            "codegen_target": str(prefs.codegen.target),
        },
        "run": {
            "mode": args.mode,
            "dt_ms": args.dt_ms,
            "duration_ms": args.duration_ms,
            "seed": args.seed,
            "drive_index": args.drive_index,
            "n_drive_spikes": len(drive_ms) if args.mode == "deterministic" else None,
            "comp": str(args.comp),
            "con": str(args.con),
            "n_neurons": int(len(neurons)),
            "n_synapses": int(len(synapses)),
        },
        "neurons": per_neuron,
        "total_spikes": int(spikes.num_spikes),
    }
    text = json.dumps(payload, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


# --------------------------------------------------------------------------- #
# driver: runs both environments and tabulates the difference
# --------------------------------------------------------------------------- #
def run_driver(args):
    import pandas as pd

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.comp and args.con:
        path_comp, path_con = Path(args.comp), Path(args.con)
    else:
        path_comp, path_con = write_fixture(out_dir)

    environments = {
        "main": Path(args.main_python),
        "repro": Path(args.repro_python),
    }
    results = {}
    for label, interpreter in environments.items():
        if not interpreter.is_file():
            raise SystemExit(f"interpreter not found: {interpreter}")
        out_json = out_dir / f"{label}_{args.mode}_dt{args.dt_ms}.json"
        cmd = [
            str(interpreter), str(Path(__file__).resolve()),
            "--worker",
            "--mode", args.mode,
            "--comp", str(path_comp),
            "--con", str(path_con),
            "--dt-ms", str(args.dt_ms),
            "--duration-ms", str(args.duration_ms),
            "--seed", str(args.seed),
            "--drive-index", str(args.drive_index),
            "--drive-ms", args.drive_ms,
            "--out", str(out_json),
        ]
        env = {"PATH": "/usr/bin:/bin", "HOME": str(Path.home())}
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout[-4000:] + "\n" + proc.stderr[-4000:] + "\n")
            raise SystemExit(f"{label} run failed (exit {proc.returncode})")
        results[label] = json.loads(out_json.read_text(encoding="utf-8"))

    main, repro = results["main"], results["repro"]
    indices = sorted(set(main["neurons"]) | set(repro["neurons"]), key=int)
    rows = []
    for index in indices:
        a = main["neurons"].get(index, {"n_spikes": 0, "rate_hz": 0.0, "first_spike_ms": None})
        b = repro["neurons"].get(index, {"n_spikes": 0, "rate_hz": 0.0, "first_spike_ms": None})
        first_a, first_b = a["first_spike_ms"], b["first_spike_ms"]
        rows.append(
            {
                "neuron_index": int(index),
                "spikes_main": a["n_spikes"],
                "spikes_repro": b["n_spikes"],
                "d_spikes": a["n_spikes"] - b["n_spikes"],
                "rate_main_hz": round(a["rate_hz"], 4),
                "rate_repro_hz": round(b["rate_hz"], 4),
                "d_rate_hz": round(a["rate_hz"] - b["rate_hz"], 6),
                "first_spike_main_ms": first_a,
                "first_spike_repro_ms": first_b,
                "d_first_spike_ms": (
                    round(first_a - first_b, 6) if (first_a is not None and first_b is not None) else None
                ),
            }
        )
    table = pd.DataFrame(rows)

    report = {
        "note": (
            "[확실] differences only; no tolerance applied and no pass/fail "
            "判定 is made here"
        ),
        "environments": {"main": main["env"], "repro": repro["env"]},
        "run": {"main": main["run"], "repro": repro["run"]},
        "totals": {
            "total_spikes_main": main["total_spikes"],
            "total_spikes_repro": repro["total_spikes"],
            "n_neurons_compared": int(len(table)),
            "n_neurons_with_rate_difference": int((table["d_rate_hz"] != 0).sum()),
            "max_abs_d_rate_hz": float(table["d_rate_hz"].abs().max()) if len(table) else None,
            "max_abs_d_first_spike_ms": (
                float(table["d_first_spike_ms"].dropna().abs().max())
                if table["d_first_spike_ms"].notna().any() else None
            ),
        },
        "rows": rows,
    }

    csv_path = out_dir / f"rate_comparison_{args.mode}_dt{args.dt_ms}.csv"
    json_path = out_dir / f"rate_comparison_{args.mode}_dt{args.dt_ms}.json"
    table.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"mode={args.mode}  dt={args.dt_ms} ms  duration={args.duration_ms} ms  seed={args.seed}")
    print(f"main : python {main['env']['python']}  brian2 {main['env']['brian2']}  numpy {main['env']['numpy']}")
    print(f"repro: python {repro['env']['python']}  brian2 {repro['env']['brian2']}  numpy {repro['env']['numpy']}")
    print()
    print(table.to_string(index=False))
    print()
    print(f"total spikes: main {main['total_spikes']}  repro {repro['total_spikes']}")
    print(f"written: {csv_path}")
    print(f"         {json_path}")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--worker", action="store_true", help="run one environment and emit JSON")
    parser.add_argument("--mode", default="deterministic", choices=["deterministic", "poisson"])
    parser.add_argument("--comp", default=None, help="completeness csv (default: generated fixture)")
    parser.add_argument("--con", default=None, help="connectivity parquet (default: generated fixture)")
    parser.add_argument("--dt-ms", type=float, default=0.1)
    parser.add_argument("--duration-ms", type=float, default=DEFAULT_DURATION_MS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--drive-index", type=int, default=0)
    parser.add_argument("--drive-ms", default=",".join(str(t) for t in DEFAULT_DRIVE_MS))
    parser.add_argument("--max-times", type=int, default=50, help="spike times kept per neuron in the JSON")
    parser.add_argument("--out", default=None, help="worker: write JSON here instead of stdout")
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    parser.add_argument("--main-python", default=str(MAIN_PYTHON))
    parser.add_argument("--repro-python", default=str(REPRO_PYTHON))
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.worker:
        if not args.comp or not args.con:
            raise SystemExit("--worker needs --comp and --con")
        return run_worker(args)
    return run_driver(args)


if __name__ == "__main__":
    sys.exit(main())
