# Reproducibility scope and commands

[확실] No neural, GPU, PPO or robot experiment was executed to build this release. CPU work reaggregates stored data and renders saved states.

## Level definitions

L1 checks stored-file integrity and values bound to paper numbers. L2 requires original observation rows and a tested aggregation path. L3 reruns the neural model. L4 recreates the body/controller/simulator closed loop. PASS applies only to tested coverage; the presence of a script is not a PASS.

All 441 tracked result records have L1 PASS after hash verification. L2 is PARTIAL for the D450/D452 confirmation records because the specified endpoint and registered-statistic outputs were reproduced, while full mechanism pipelines were not. The other 439 records are BLOCKED for a release-supported, tested L2 adapter (some underlying rows exist in the archive; this is an adapter/validation gap, not a claim that data never existed). L3 is NOT TESTED for every record; some static audits do not involve a neural simulation at all. L4 is BLOCKED for turnkey execution: exact external policies/assets remain unavailable in this public package. These status counts describe records, not independent trials or science experiments.

## Tested CPU commands

From the repository root:

~~~bash
bash scripts/setup_cpu.sh
.venv/bin/python -I -B scripts/reproduce.py d450 --out output/d450.json
bash scripts/setup_cpu.sh --analysis
.venv/bin/python -I -B scripts/reproduce.py all --out output/all.json
.venv/bin/python -I -B scripts/plot_results.py
.venv/bin/python -I -B -m unittest discover -s tests -v
~~~

Existing output JSON is never overwritten. Choose a new output name for a second run. The full CPU dependency closure is pinned in requirements-analysis.txt. Recorded Python: 3.12.15. A fresh environment was created and packages installed before repeating both registered analyses.

D450 reaggregation validates the 1,536-row table (768 ball and 768 no-ball rows), forms 256 complete three-arm ball pairs, and recomputes the three paired 2×2 tables, exact McNemar tests, conditional CP and supplementary Newcombe intervals, and per-arm counts/CP intervals. D452 validates 576 ball rows / 96 mirror pairs and recomputes H1/H2 studentized sign flips (200,000 draws), Holm(2), exact supplementary sign flips, bootstrap/t and block intervals, side counts and asymmetry. Missing/duplicate rows are errors; they are not converted to successful episodes.

Coverage not rerun: D450 null-alarm timing and all type/block sensitivity tables; D452 detailed GF-threshold/latch/movement mechanism pipeline; D403 raw paired bootstrap; earlier neural/controller/training analyses. These remain archived with precise source files. The D403 and rewiring release plots redraw archived aggregates and explicitly say so. Conditional CP difference intervals fix the observed discordant-pair count; they are not unconditional population risk-difference intervals. Per-pair calculations do not remove block/type dependence.

## Recorded-state and recording verification

The D450 trajectory view includes every block-0 ball episode for each of three arms: 32 matched episodes, 96 traces, 300 samples each at 0.02 s. Display coordinates are rounded to six decimals; raw hit arrays and episode tables are checked before display extraction. It is a top-view marker animation of saved positions, not an Isaac render. It does not reconstruct missing collisions or body articulation.

The 110 original-speed D336/D341 videos are existing recording-only runs. All available clips in those six runs are included. Each clip is joined to its timeline and an unambiguous (detector, environment, bearing, outcome) record, then to the common plan index for comparison. Container metadata was stripped with stream copy, so frames were not regenerated. Conditions had been chosen after prior results, while scenes within conditions followed the preregistered rule. The recordings are illustrations, not the statistical D450/D452 sample. Both success and contact-failure clips are retained. The run checkpoint proves v1 despite old v5 directory/description labels.

## Neural rerun (not executed)

The archived entrypoints are reference/src/eval/e0.py, compare.py and ablations.py. Use only development data. The locked test split was not opened. Archived commands, **not executed or certified portable in this release**, are:

~~~bash
python -m src.eval.e0 --split dev --out-dir reports/new_e0
python -m src.eval.compare --split dev
python -m src.eval.ablations --split dev
~~~

These run from a separately prepared working copy of reference/, not from this release's immutable evidence directory. Obtain graph inputs, development clips and upstream model code described in EXTERNAL_ASSETS.md. The historical Python dependency pins are in reference/pyproject.toml. The reference archive is path-redacted: local paths appear as configured placeholders. Use scripts/prepare_rerun.py with a local configuration to make a separate working copy and substitute locations; its dry-run is the default. No test-split access or simulation occurs in preparation.

## Full robot rerun (not executed)

Historical environment: Isaac Sim 6.1.0.0; Isaac Lab commit 9f95f70efba082d2ccc7d94d3e58f68bd0126e99; torch 2.12.0+cu130; warp-lang 1.17.0; mujoco-warp 3.12.0; recorded driver 580.159.04. See reference/configs/simulator.yaml. Availability and compatibility on a new machine are NOT TESTED; do not silently substitute a newer version.

After obtaining and validating the exact required inputs and accepting the vendor terms yourself, the original D450/D452 runner families are:

~~~text
<ISAAC_PYTHON> scripts/f4_d450_confirm.py --label independent_reproduction --num_envs 32 --seed 20261201 --budget_s 3000 --headless --enable_cameras
<ISAAC_PYTHON> scripts/f4_d452_confirm.py --label independent_reproduction --num_envs 32 --seed 20261202 --budget_s 1380 --headless --enable_cameras
~~~

These commands are documentation of the archived interfaces, not a verified turnkey recipe. Preparation must recreate graph tables, decoder/calibration paths, R0clip checkpoint, pose1, G1 full-body asset, simulator environment, and code/provenance gates; the launchers refuse mismatched or missing inputs. Reference code contains historical default EULA acceptance; do not treat that default as your agreement. Review terms before execution. The release supplies no automatic GPU launcher and does not bypass any preregistered gate.

Original observed GPU wall times were 2,816 s (D450) and 1,102 s (D452). Original GPU had 32,607 MiB VRAM. Per-run minimum RAM/VRAM is unknown; these observations are not a hardware minimum or a promised budget on another system. Docker is not supplied because it would not resolve missing licensed assets/policies or certify simulator compatibility.

## Historical interpretation

The scientific baseline distinguishes marginal and joint GF distributions; changed multisets remove a sufficient invariance guarantee rather than implying necessarily changed outputs. D465 corrects the old share_49 preservation classification. D458/D463 mean checks are not distributional proofs. Wiring/readout/input-statistic changes remain mixed. Both first/second main studies use v1; v5 body-limit work and later R0clip work are separate. Failed gates, obsolete comparator calibrations and superseded analyses remain historical evidence and are not promoted to current conclusions.

[확실] Full numeric recordings for D450/D452 (66 NPZ, 106.1 MB) are available in data/recorded_npz/. Run `python -I -B scripts/verify_raw.py --out output/raw-hit-check.json` to verify all 2,112 contact outcomes, numeric-only payloads and safe member names. These are measurements, not simulator assets or weights.
