#!/usr/bin/env bash
# Build from any working directory; no administrator privileges required.
set -euo pipefail
report_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
if command -v tectonic >/dev/null 2>&1; then
  compiler="$(command -v tectonic)"
elif [[ -x "$HOME/.local/bin/tectonic" ]]; then
  compiler="$HOME/.local/bin/tectonic"
else
  echo "Tectonic is required; install it or add it to PATH." >&2
  exit 1
fi
cd "$report_dir"
"$compiler" --keep-logs final_report.tex
cp final_report.pdf SMS-Final.pdf
echo "Built $report_dir/SMS-Final.pdf"
