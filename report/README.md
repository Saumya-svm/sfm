# Final report

The framework is in final_report.tex and follows the course format: A4,
11-point article, 2 cm margins. Red TODO markers and pending result entries
make this a draft, not a finished submission.

## Build on NLTM

From the repository root, run:

    ./report/build_report.sh

The script uses Tectonic from PATH or ~/.local/bin/tectonic. It creates
report/SMS-Final.pdf and keeps compiler logs. Missing LaTeX packages are
downloaded on first use and cached in the user's cache directory.
The bibliography is ../references.bib; nocite currently exposes the source
list and should become contextual citations during drafting.

## Complete the framework

- Replace TODO markers with final text and supported analysis.
- Recheck retained BA/seed numbers against outputs named in LaTeX comments.
- Fill the COLMAP, Chamfer, intrinsics and image-order results.
- Runtime entries await isolated timing measurements.
- Keep limitations and future work immediately before references with no results.
- Enforce eight main pages excluding references and up to two appendix pages.
- Compile and inspect the PDF, then commit and push each completed report edit
  with the source, bibliography if changed, and SMS-Final.pdf.
