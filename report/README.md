# Final report

The report evaluates incremental SfM on ETH3D courtyard: seed geometry,
BA schedules, BA versus seed quality, calibration and COLMAP, and image order.
It uses standard seed point-count and parallax checks. Truck is outside the
report's scope.

## Build and regenerate

From the repository root:

```bash
python3 report/generate_tables.py
python3 report/figures/make_ba_schedule.py
python3 report/figures/make_seed_figure.py
./report/build_report.sh
```

The table generator needs only the Python standard library. The figure scripts
need NumPy and Matplotlib; the BA figure also needs CairoSVG. The NLTM plotting
environment is `~/.local/share/sfm-report-venv/bin/python`.
The build script uses Tectonic from PATH or `~/.local/bin/tectonic` and writes
`report/SMS-Final.pdf`. Only cited bibliography entries appear in the PDF.

## Evidence and metrics

The current tables read the snapshots in `evidence/standard_checks/`.
The manifest records their source files, hashes and configuration. Earlier
files directly in `evidence/` record previous evaluations and are not inputs
to the current tables. Do not substitute them for the standard-check snapshots.

Camera centres and points use one Umeyama Sim(3) alignment. Rotation errors use
that alignment's rotation, rather than a separate orientation fit. Point-to-scan
distances use nearest neighbours in the original full-resolution aligned scan.
The report gives their median and mean, and accuracy within 2, 5 and 10 cm.
It does not use the symmetric, voxelised Chamfer metric still available in the
evaluation code.

Seed and schedule studies use a saved feature handoff and seed. The calibration
and order runners initialise their seeds again. Report each experiment's own
measurements; do not copy a row from a different experiment merely because its
setting has the same name.

The group table combines the ten-candidate study with the explicitly selected
seed-group study. The ten passing seeds replace rejected rank 6 with rank 11.
Each seed has three runs per schedule. Pose summaries use alignable runs; valid
seed counts retain failed seeds in the denominator. The groups use the first failed check: six point-count failures (angle not
evaluated) and five angle failures after passing the point-count check. These
group labels do not use reference poses. In contrast,
the separate pair (0, 24) was selected using the shortest reference baseline.

`seed_plot.npz` stores the plotted seed points and a subsample of the laser scan
in the selected seed camera's axes. The seed counts are 2,240 and 1,132 after
removing the extra seed checks. The historical midterm counts must not be reused.

The separate single-process runtime measurements use an earlier 2,194-point
seed for pair (26, 27), one run per schedule. Their terminal output is preserved
in `idle_runtime.txt`; they illustrate schedule cost, not final-rerun timings.
Timings from concurrent experiment workers are not used for runtime comparisons.

## Repeating experiments

Use the same saved features, reference poses and full-resolution scan. The
feature handoff prefix is `courtyard_scale0.25`. For example:

```bash
python3 run_seed_survey.py --out DATA --scene courtyard --scan-dir SCAN --results RESULTS
python3 run_ba_ablation.py --out DATA --scene courtyard --scan-dir SCAN --results RESULTS --runs 5
python3 run_ba_ablation.py --out DATA --scene courtyard --scan-dir SCAN --results RESULTS --runs 5 --seed-pair 0 24 --poor-seed --schedules none end every1
python3 run_seed_ba_ablation.py --out DATA --scene courtyard --scan-dir SCAN --results RESULTS --runs 3 --schedules none end every1
python3 run_seed_ba_ablation.py --out DATA --scene courtyard --scan-dir SCAN --results RESULTS --runs 3 --schedules none end every1 --name seed_groups --pairs 1 2 --pairs 0 24 --pairs 16 17 --pairs 18 19 --pairs 14 16 --pairs 15 16 --pairs 0 23 --pairs 36 37 --pairs 12 14 --pairs 25 35 --pairs 21 22
python3 run_intrinsics_experiment.py SCENE --out DATA --scan-dir SCAN --work COLMAP_WORK --results RESULTS --runs 5
python3 run_order_experiment.py --out DATA --scene courtyard --scan-dir SCAN --results RESULTS --runs 5 --window 3
python3 run_order_experiment.py --out DATA --scene courtyard --scan-dir SCAN --results RESULTS --runs 5 --window 5
```

Replace the capitalised paths with dataset/output directories. Set
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` when running multiple
workers. COLMAP comparison additionally needs pycolmap and OpenCV. Preserve
the complete JSON and logs before replacing a report evidence snapshot.

## Submission

Keep A4, 11-point text and 2 cm margins. Main text is at most eight pages,
excluding references and Limitations and Future Work; appendix is at most two
pages. Limitations immediately precede references and contain discussion only.
The author line identifies Team SMS. Check team author details before submission.
Compile, inspect, commit and push each completed report update, including the
PDF and changed evidence. The ignored local report guide stays outside Git.

Reference poses were also used when choosing the pixel-centre offset (0.0 vs
0.5 pixels). This setup choice is disclosed in the paper; it is not an input
to incremental registration or BA.
