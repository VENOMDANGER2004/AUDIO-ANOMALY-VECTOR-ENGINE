#!/usr/bin/env bash
# Public data used by the benchmarks (about 7 GB). Usage: bench/get_data.sh [folder]
set -euo pipefail
dir="${1:-bench_data}"; mkdir -p "$dir"; cd "$dir"
for repo in chiahsuan156/Spoken-SQuAD microsoft/MS-SNSD karolpiczak/ESC-50 jaywalnut310/vits google-deepmind/xquad; do
  [ -d "$(basename "$repo")" ] || git clone --depth 1 "https://github.com/$repo"
done
