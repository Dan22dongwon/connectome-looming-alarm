# Interactive GF-to-G1 Robot Dodge Laboratory

[확실] A local, working prototype. You place a ball in a 3D editor, fire it, and watch one real closed-loop
episode per condition:

```
RTX head camera → grey crop → encoder → LC4/LPLC2 input rates → GF circuit (brian2, 345 neurons, 1,160 edges)
  → condition's alarm decoder + threshold + 2-frame confirmation → direction decoder → L4 DodgeCommander
  → Unitree G1 R0clip policy (sha f7d9a189…) → PhysX → ball-contact hit judgment
```

Every box is **the frozen research code** (`~/connectome_pilot`, HEAD `53c833f2`), imported read-only.
Nothing in this folder re-implements a neural model, a decoder or a controller.

## Run it

Requirements: the frozen research checkout with its `.venv` (brian2, pandas), the Isaac Lab conda
environment, an NVIDIA RTX GPU. Paths can be overridden with `CONNECTOME_PILOT_ROOT`,
`LAB_ISAAC_PYTHON`, `LAB_RUNS_DIR`.

```bash
python3 scripts/build_site.py
python3 lab/backend/lab_server.py          # prints http://127.0.0.1:8768/connectome-looming-alarm/#lab
```

The server binds to 127.0.0.1 only and starts one single-environment Isaac Lab process. It took about
12 s to become ready with a warm shader cache and several minutes on a cold one. It holds about 7 GB of
GPU memory while idle. Each condition costs about 38 s of physics plus about 22 s of CPU diagnostic replay.
Runs are written to `output/lab_runs/<run_id>/`, which is git-ignored. Ctrl-C stops the server and the engine.

## What is real, what is replayed, what is simplified

| Shown on the page | Kind | Source |
|---|---|---|
| Outcome, alarm time, decoded side, L4 command, robot body positions, ball, contact | **real computation, this run** | live Isaac episode + live research worker |
| Alarm score, latch, cumulative GF L/R feature | **real computation, this run** | live worker diagnostics (`last_diagnostics`) |
| Instantaneous LC4/LPLC2 rates and GF spikes per hemisphere | **diagnostic replay of this run** | `gf_replay.py` re-feeds the exact crops the worker received; shown only if the replay reproduces the live score (\|Δ\| ≤ 1e-4) and latch at every step, otherwise hidden |
| Robot figure | drawing of recorded state | skeleton through recorded body origins, not a mesh render |
| Static page without server | no computation | says so; launching is disabled |

Existing recordings stay in **Compare**. They are never presented as a new launch, and new launches are never
mixed into D450/D452 numbers. Each run is labelled *exploratory* and states whether its geometry lies
inside the D450 envelope (10 m/s, 6 m, |bearing| 0.25–26°, aim ±0.15 m on the approach side, launch 1.0–1.5 s).

## Conditions

| UI | Detector | Alarm decoder | Threshold file |
|---|---|---|---|
| G0 | `circuit_gf` | `reports/f3_alarm_decoders.json` (WorkerSignal default) | `reports/f3_alarm_timing_v5c_pooled_fa010.json` (0.210976) |
| G1sym | `circuit_gf` | `reports/d443/alarm_decoders_g1sym.json` | `reports/d443/alarm_timing_g1sym.json` |
| TTC ⑦-d321 | `ttc_integrator` | `reports/f3_alarm_decoders.json` | `reports/f3_alarm_timing_v5c_pooled_fa010_d321.json` (0.388309) |
| NO-DODGE | none | none | command 0 (contact reference) |

The engine refuses to start if these differ from `f4_d445_plan.ARMS` / `f4_d446_plan.TTC_ARM`, if
the R0clip profile check fails, if the TTC calibration gate fails, or if the research HEAD or any
closed-loop source file differs from the frozen commit. `config.json` of each run carries SHA-256
hashes of every decoder and threshold file used.

## Differences from the D450 runner (written into each run record)

* 1 environment instead of 32, and a fresh detector worker per run. This is the worker's first-episode RNG stream, so the same seed gives the same Poisson input noise.
* The ball plan comes from the user. `torch`/`numpy` are reseeded with the run seed before the reset.
* No gate/reset-check blocks and no budget logic. Body positions and the worker's crops are stored for display.
* Scene startup seed `20261130` (mass draw). The reserved final seed `20271119` is refused.

## Reproducibility (measured)

The same configuration was re-run with three conditions. Root and ball positions matched exactly through the launch, and the reset yaw was identical.
Outcome, decoded side and dodge direction matched for every condition. Alarm times moved by +0.02, −0.02 and +0.04 s.
The cause is the RTX renderer's temporal state: frames depend on the previous episode. The reset frame differed by up to 158 grey levels and pre-launch frames by up to 20. The research runner ran
episodes back-to-back in the same way, so the lab keeps that camera path unchanged and reports this limit.

## Tests

```bash
python3 -B -m unittest discover -s tests -p 'test_lab.py' -v     # geometry, validation, envelope, API refusals
npm run test:web                                                  # includes static-mode Lab checks (jsdom)
node lab/tests/chrome_check.mjs --launch --out /tmp/lab-chrome    # real Chrome, real launch (needs the server)
node lab/tests/chrome_check.mjs --static --url http://127.0.0.1:8767/connectome-looming-alarm/#lab
```

See [PAGES_FEASIBILITY.md](PAGES_FEASIBILITY.md) for why GitHub Pages cannot run the same computation.
