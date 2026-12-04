# Final report

The report covers seed evaluation, BA schedules, calibration, image order,
COLMAP comparison and the sampled Truck sequence. It contains no writing
prompts or placeholder tables. The author line identifies Team SMS.

## Build

From the repository root:

    ./report/build_report.sh

This uses Tectonic from PATH or ~/.local/bin/tectonic and writes
report/SMS-Final.pdf. Only cited bibliography entries are included.

## Evidence and metrics

The current calibration/order files were recomputed with a common full-scan
Chamfer protocol. Both directions use the same full evaluation scan,
voxel-downsampled once at 0.05 m; no prediction crop is used.
fixed_reference_manifest.json records the reference count/hash, software
versions and immutable evaluation-run snapshot. Reconstruction checkpoints are
saved in the evaluation output directory for subsequent rescoring.

The earlier BA schedule and seed studies remain separate evidence files.
Their one-way scan medians refer to the original full-resolution scan, rather
than the voxelised Chamfer reference. Repeated-run camera summaries are medians
of per-run statistics, not pooled camera errors.

Truck position percentages now use the full 84-view reference extent across
all conditions. Pose errors for shuffled sequential Truck runs have three
valid runs out of five, explicitly marked in the paper. All five runs
contribute to registration statistics. COLMAP poses are a reference rather
than independent metric ground truth.

## Reproduction and integration

    python rescore_final_experiments.py --data-root /path/to/eth3d --output /path/to/fixed_reference --workers 4

The checked run used the cached NLTM paths that are defaults in the script.
integrate_final_report.py creates tables from the validated JSON and records
Truck normalisation. It is a one-time migration for the previous report
layout; edit the source normally for future prose changes.

Regenerate the BA plot with:

    python report/figures/make_ba_schedule.py

The plot environment needs matplotlib, numpy and cairosvg. The NLTM report
environment is ~/.local/share/sfm-report-venv/bin/python.

The seed evaluation preserves recorded midterm values. The saved midterm
summary has null angle fields; the 6.5 and 2.3 degree angles come from its
recorded table, with the selected-seed angle corroborated by diagnostics.

## Submission and updates

Keep A4, 11-point article and 2 cm margins, at most eight main pages excluding
references and up to two appendix pages. Limitations and Future Work must
immediately precede references and contain discussion only. Compile, inspect,
commit and push each completed report update, including its PDF and any
changed evidence. Keep reproduction notes in this README.
