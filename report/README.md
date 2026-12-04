# Final report

The report covers the implemented SfM pipeline, BA schedules and seed
comparisons. The PDF includes only completed comparisons. Estimated-intrinsics,
image-order, matched COLMAP and Chamfer evaluations are described as limitations,
with no placeholder tables. The author line currently identifies Team SMS.

## Build on NLTM

From the repository root:

    ./report/build_report.sh

The script uses Tectonic from PATH or ~/.local/bin/tectonic and writes
report/SMS-Final.pdf. Missing LaTeX packages are downloaded once and cached.
The bibliography is ../references.bib; only entries cited in the text are
included. Build instructions and preparation notes belong here, not in the PDF.

## Experiment evidence and reproduction

Per-run JSON snapshots and provenance.json are stored in evidence/. The
manifest records source locations, checksums and available version information.
Inspected-code hashes alone do not establish which historical code produced a
run. Preserve that distinction when extending the report.

The BA schedule study is run with run_ba_ablation.py. It loads the cached
feature handoff and seed, varies the PnP random seed, and supports schedules
none, end, every5 and every1. The poor-seed study also supplies a forced pair
and the relaxed admission configuration. The current top-ten results use
run_seed_ba_ablation.py and the track-linked-match candidate ordering.

Results are computed for each reconstruction and then summarised by the
median across runs. Appendix BA gains are ratios of the unrounded median
position errors. The report uses five runs for schedules/poor-seed comparisons
and three for the top-ten study. No experiments were relaunched for this
editorial cleanup.

Saved timings include competing jobs. If timing is added later, rerun with
controlled load and record hardware, timed stages, dependency versions and the
exact code revision. Timing is currently excluded from the paper.

## Updating and submitting

- Add estimated-intrinsics, image-order, COLMAP and Chamfer comparisons only
  when their measurements and common evaluation protocols are available.
- Confirm the author details before submission.
- Preserve A4, 11-point article, 2 cm margins, eight main pages excluding
  references, and up to two appendix pages.
- Keep Limitations and Future Work immediately before references and
  discussion-only.
- Compile, inspect and commit/push each completed report edit with the
  updated source and PDF. Stage report paths explicitly to preserve unrelated
  changes in the shared checkout.

## Report figures

The two-view seed table uses the saved midterm measurements, separate from
the repeated full-reconstruction experiments. Its evidence is recorded in
evidence/courtyard_seed_evaluation.json. The saved summary has null median-angle
fields; the reported 6.5 and 2.3 degree angles are the recorded midterm table
values, with the selected-seed angle also available in seed_diagnostics.json.

Regenerate the BA chart from the unchanged per-run evidence:

    python report/figures/make_ba_schedule.py

Use an environment with matplotlib, numpy and cairosvg. On NLTM the report environment is
~/.local/share/sfm-report-venv/bin/python. The plotting helper is vendored beside
the script. It outputs vector PDF and SVG. Dots show five individual PnP runs
per schedule; black marks show medians. The full schedule table is in the
appendix.

The reconstruction-overview image is retained in the appendix to leave main-text space for the other comparisons.
