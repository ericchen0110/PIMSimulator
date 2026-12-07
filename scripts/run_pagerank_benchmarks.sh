#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"
prefix="${1:-results/pagerank_stanford}"
mkdir -p "$(dirname "${prefix}")"
# Fetches/verifies the complete dataset; no sampling or graph generation.
python3 scripts/fetch_pagerank_data.py
if [[ "${PAGERANK_SKIP_BUILD:-0}" != 1 ]]; then
    build_args=(-j"${PAGERANK_BUILD_JOBS:-4}")
    [[ -z "${PAGERANK_GTEST_ROOT:-}" ]] || build_args+=("GTEST_ROOT=${PAGERANK_GTEST_ROOT}")
    scons "${build_args[@]}"
fi
python3 scripts/summarize_pagerank_results.py --manifest "${prefix}"
for mode in lockstep independent; do
    echo "Running full Stanford graph: ${mode}, ${PAGERANK_ITERATIONS:-3} iterations"
    PIM_FAST_STORAGE="${PIM_FAST_STORAGE:-1}" \
    PAGERANK_GRAPH="data/pagerank/web-Stanford.txt" \
    PAGERANK_CONTROL="${mode}" \
    PAGERANK_CSV="${prefix}_${mode}.csv" \
    PAGERANK_RANKS="${prefix}_${mode}.f32" \
    ./sim --gtest_filter=PageRankBenchmark.configured_graph
done
python3 scripts/summarize_pagerank_results.py "${prefix}"
