# A connectome-derived looming alarm in a humanoid dodging loop

**Alarm source, decoder symmetry, and the limits of a hemisphere-level input model.**
A pre-registered closed-loop study with a fixed readout *procedure*.

[확실] Research by **Dongwon Park, EMSYS Robotics** (author identity approved in the frozen D365 record). Scientific baseline: **53c833f23ec958aae718705f0c674b6f70a342a6**. This is a new, separate snapshot repository; the private repository's Git history is not included.

![Existing simulated GF dodge](media/poster.jpg)

[Watch an existing simulator recording](media/featured.mp4) · [Browse the local website](#website) · [한국어](README.ko.md)

[Open the public research atlas](https://dan22dongwon.github.io/connectome-looming-alarm/) · [GitHub repository](https://github.com/Dan22dongwon/connectome-looming-alarm) · [Immutable reviewed snapshot](https://github.com/Dan22dongwon/connectome-looming-alarm/releases/tag/v1.0.0).

## What the evidence says

- **D450 primary:** G0 avoided 178/256 balls; TTC 169/256. Exact McNemar p = 0.4261600154669939: no detected difference, not equivalence.
- **D450 registered secondary:** G1sym avoided 231/256. This compares decoders, not an independently identified wiring effect.
- **D452:** 96 mirror pairs support detector × side interactions; side, environment index and posture remain coupled.
- **D403 / P0.5:** the alarm-source axis bundles rule, threshold and timing. It is not an onset-time-only intervention.

All results are simulated and use the development split. There is no real-robot validation or general robot-superiority claim. Failure, negative and corrected results remain in the catalogue.

## Quick install and one experiment

Use Python **3.12.15** (the recorded runtime; CPU quick verification also tested on a clean Python 3.12 environment). From this project directory:

~~~bash
python3 -m venv .venv
.venv/bin/python -I -B scripts/doctor.py
.venv/bin/python -I -B scripts/verify.py
.venv/bin/python -I -B scripts/reproduce.py d450 --out output/d450.json
~~~

The D450 command uses **only Python's standard library**, recomputes all three paired tables, exact McNemar p values, conditional CP intervals, supplementary Newcombe intervals and per-arm counts/intervals, and asserts agreement with archived results. It refuses to overwrite an existing output. The difference convention is **second arm minus first**.

## Recalculate the supported CPU results and figures

~~~bash
.venv/bin/python -m pip install -r requirements-analysis.txt
.venv/bin/python -I -B scripts/reproduce.py all --out output/all.json
.venv/bin/python -I -B scripts/plot_results.py
.venv/bin/python -I -B -m unittest discover -s tests -v
~~~

This recalculates D450 endpoints and D452 registered statistics, including 200,000 Monte Carlo sign flips, Holm(2), bootstrap/t intervals and block sensitivity. It does **not** claim to reaggregate every historical result: archived aggregate figures, detailed mechanism outputs and other records have explicit coverage limits in [REPRODUCIBILITY](docs/REPRODUCIBILITY.md) and the [manifest](experiments/manifest.json). No new neural or robot simulation is invoked.

## Website

~~~bash
python3 scripts/build_site.py
python3 scripts/preview_site.py
~~~

Then open **http://127.0.0.1:8767/connectome-looming-alarm/**. Seven views: Home, Experiments, Compare, Results, Reproduce, Data & Code, Limitations. Compare includes 110 existing physics recordings and recorded-state visualizations of all 32 D450 block-0 ball pairs, each under G0/G1sym/TTC. The latter are clearly labelled trajectories, not simulator renders.

**Interactive Lab.** On any host, its default **Robot dodge** mode plays 15 precomputed real runs of the current setup (GF alarm → R0clip G1 policy, 6 m, 10 m/s): pick the ball's direction and aim and watch the recorded G1 skeleton dodge or get hit. They are exploratory, run once each, and not part of D450/D452. An eighth view, `#lab`, also lets you place and fire a ball in 3D and runs the real closed loop (Isaac Lab physics, research GF/TTC worker, R0clip G1 policy) on your own machine via `python3 lab/backend/lab_server.py`. Each launch is a labelled exploratory run, never merged with D450/D452 results. On any host, including a static one, its **Recorded replay** mode plays the archived per-step episodes of all 256 D450 balls and 96 D452 mirror pairs under G0/G1sym/TTC. Nothing is recomputed, and settings no recorded ball has are refused rather than substituted. Remote GPU computation is designed but not deployed. See [lab/README.md](lab/README.md), [lab/PAGES_FEASIBILITY.md](lab/PAGES_FEASIBILITY.md) and [lab/REMOTE_GPU_DESIGN.md](lab/REMOTE_GPU_DESIGN.md).

## Data → code → paper

- [441 tracked result records, 19 storage families](experiments/manifest.json); these are **not 441 independent experiments**.
- [1,554 complete report JSON/CSV files](experiments/report-inventory.json), including 62 early P1–P4 records. Lossless gzip copies retain failed runs and historical versions. The inventory records links when lineage is explicit; filename-only code candidates are labelled as such.
- [D450 episode table](data/d450_episodes.csv) and [D452 episode table](data/d452_episodes.csv); failures stay in denominators.
- [988 paper-number bindings](reference/paper/numbers.csv), [actual reaggregation output](validation/reproduction.json), [original/release SHA256 map](provenance/export-map.json).
- [Source snapshot](reference/), [historical decision log](reference/docs/decisions.md). Historical claims are not automatically current conclusions; see [limitations](docs/REPRODUCIBILITY.md).

The original raw NPZ files are identified by SHA256 in trajectory/validation records. Episode tables are unchanged copies of the existing review package, checked against raw hit arrays. Restricted connectome tables, simulator assets and policy binaries are not redistributed. Sanitised reference code is an archival source snapshot, **not a portable promise that every historical launcher runs unchanged**. Use supported commands above; external rerun preparation is documented separately.

## Four levels

| Level | Actual release status |
|---|---|
| L1: verify existing results | PASS for hashes and numeric bindings; not a scientific re-adjudication |
| L2: reaggregate raw records | PARTIAL overall; specified D450/D452 outputs reproduced, other adapters not executed |
| L3: rerun neural model | NOT TESTED; source present, graph/annotation inputs obtained separately |
| L4: full robot closed loop | BLOCKED for turnkey reproduction; exact policies/assets/simulator required; no GPU run attempted |

## Environment and hardware

[Recorded versions and external-input setup](docs/REPRODUCIBILITY.md). CPU verification needs no GPU. D450's original measured GPU wall time was 2,816 s; D452's was 1,102 s. These are historical observations, not runtime guarantees or newly executed experiments. The original platform used an RTX 5090 with about 32 GB VRAM; minimum VRAM/RAM per experiment was not measured.

## Citation, licenses and publication

See [CITATION.cff](CITATION.cff). No DOI/preprint URL is invented. Code: MIT. Research results/figures/videos: CC BY-NC 4.0 under the recorded release policy. [NOTICE](NOTICE) and [external assets](docs/EXTERNAL_ASSETS.md) state upstream terms and exclusions. Full manuscript PDFs are withheld pending publication/blind-review choice; the scientific manuscript remains untouched.

[Security/license review](docs/SECURITY_LICENSE_REVIEW.md) · [Publication checklist](docs/PUBLICATION_CHECKLIST.md). This release does not provide an independently timestamped public preregistration trail: original hashes are recorded, but original private commit history is absent.

[확실] The 66 original numeric NPZ recordings are also included under data/recorded_npz/ (106.1 MB, byte-identical). Verify every episode directly with:

~~~bash
.venv/bin/python -I -B scripts/verify_raw.py --out output/raw-hit-check.json
~~~

[확실] Verify the complete cloned release with `sha256sum --check --strict SHA256SUMS`. [Release checksums](SHA256SUMS) and the [latest local validation](validation/resume-20261129.json) accompany the snapshot. CPU and Pages workflows enforce checksums, full public-history scanning and artifact-link checks before passing.
