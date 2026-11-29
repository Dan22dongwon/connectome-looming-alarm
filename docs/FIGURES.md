# Figure inventory

[확실] Nine new plot specifications generate both SVG and PNG using scripts/plot_results.py. Read figures/index.json for each input, statistical unit, interval definition and aggregation status.

1. D450 per-arm avoidance with exact CP intervals (episode reaggregation).
2. D450 success/contact counts, all denominators retained (episode reaggregation).
3. D450 primary/secondary/exploratory paired differences (conditional CP intervals).
4. D450 command-lead distributions (available episode lead observations; missing count visible in legend).
5. D452 left/right avoidance (episode reaggregation).
6. D452 interactions (registered tests reaggregated; t intervals displayed).
7. D403/P0.5 alarm × direction source (archived cell means, not new raw bootstrap).
8. Wiring contrasts (archived cell means; five primary / two secondary hemisphere realisations).
9. Existing recorded GF readout, both GF output channels, latch and command timeline (first GF contact-failure clip in index).

The 17 existing English paper figure PNGs and their input metadata are byte-identical copies under figures/archive/. They include circuit architecture/extraction, E0 ROC, initial robot speed, detectors, learning curves, body limits, distance/wiring, first-study results, surrogate comparison, timelines, P4 negative results, episode frames and factorial analyses. They were not regenerated in this release and are not new observations. Earlier figure 9 has the two-realisation hemisphere subset; the new plot adds the complete primary five. The archived captions are interpreted with the current limitations.

All 110 mp4 files are existing D336/D341 physics recordings, not newly produced experiments. featured.mp4 is a convenience copy of the first indexed GF-avoid recording; poster.jpg is one frame 0.2 s after the first latched alarm (see media/poster-source.json). The 96 D450 traces are recorded numerical states, not simulator video. Detailed selection/provenance is in media/index.json and data/d450-trajectories.json.

[확실] Recreate the 96 displayed state traces byte-for-byte from included NPZ with `python -I -B scripts/extract_trajectories.py --out output/trajectories.json`. This command was executed and the resulting SHA256 matched data/d450-trajectories.json.
