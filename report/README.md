# Accelerating Sparse Matrix–Vector Multiplication in HBM Processing-in-Memory

Upload the source ZIP to Overleaf as a new project. Choose pdfLaTeX and main.tex. The nine references are included at the end of main.tex. The six vector figures are already built. No Python or shell escape is needed for typesetting.

For a local build, run the following twice in this directory.

    pdflatex -halt-on-error main.tex

## Data and checks

Run `python3 verify.py` with Python 3.10 or later to check the packaged CSVs and reproduce the main statistics. Run `python3 figures.py` with Matplotlib to regenerate the vector PDFs. Edit the three schematic figures in that script. The other three figures read the packaged CSVs.

The report uses the combined_sparse_optimizations workspace at d56c92dcf4a558df6fff07f70504641286b5fd30. Matched runs used the existing simulator executable with SHA-256 4043e810cfeeedb9beb95f346b3f479e2cc7b741077c7c7686173f10eeb88424. The archived real-input runs used the same executable hash. Energy uses data/sparse_matrices/combined_energy_example.txt in the simulator repository and is illustrative.

- The eight synthetic profile files contain 240 new measurements using scripts/run_sparse_benchmarks.sh and data/sparse_matrices/benchmark_cases.csv. Each case uses the combined backend. Baseline, five individual changes, and combined correspond to PROFILES in scripts/run_real_sparse_benchmarks.py. The eighth profile changes only lane_predication to on in combined.
- data/sweep.csv is the saved results/combined_sparse.ranking.csv. The original results/combined_sparse_sweep.csv contains 1,440 observations from an earlier executable. All 30 cycle counts matched the new runs for each overlapping configuration. The archived sweep excluded predication.
- data/real.csv contains complete paired runs. Luxembourg and cant use results/real_sparse/20261207-171723-eb6108ch, with individual Luxembourg profiles from 20261207-174142-d4_7u8g_ and a matching baseline rerun. The mac_econ_fwd500 pair was run on the current binary with the benchmark runner's MATLAB conversion and settings. The baseline ran through the Python runner and the combined case used the same generated Matrix Market file directly with CombinedSparseBenchmark.configured_case. The broader batch terminated before all profiles completed. The incomplete pdb1HYS pair is excluded.
- data/pagerank.csv comes from results/real_sparse/20261207-171723-eb6108ch. Energy counters were unavailable for PageRank. No energy ratio was inferred for that dataset.
- The terms grouped bank-aware mapping and on-demand indexed gather correspond to the simulator settings simd-aware and adaptive. Individual mapping and gather use bank-aware and on. The combined profile has independent control, grouped placement, on-demand gather, sparse scheduling, and predication off.
- Table 2 uses the same 30 synthetic cases throughout. The earlier poster summarized a different set of runs. Its individual averages are not used here.

## Repeating the simulations

The following commands run from the simulator repository root with a data-enabled simulator already built. The real-input runner requires SciPy for MATLAB inputs. Use the repository's docs/real_sparse_benchmarks.md for build and input preparation.

    SPMV_BACKEND=combined SPMV_SKIP_BUILD=1 PIM_FAST_STORAGE=1 SPMV_SWEEP=0 SPMV_MAPPING=round-robin SPMV_CONTROL=lockstep SPMV_GATHER=off SPMV_SCHEDULER=baseline SPMV_LANE_PREDICATION=off scripts/run_sparse_benchmarks.sh /tmp/570-baseline.csv
    SPMV_BACKEND=combined SPMV_SKIP_BUILD=1 PIM_FAST_STORAGE=1 SPMV_SWEEP=0 SPMV_MAPPING=simd-aware SPMV_CONTROL=independent SPMV_GATHER=adaptive SPMV_SCHEDULER=sparse SPMV_LANE_PREDICATION=off scripts/run_sparse_benchmarks.sh /tmp/570-combined.csv
    python3 scripts/run_real_sparse_benchmarks.py --skip-build --case luxembourg_osm --case mac_econ_fwd500 --case cant --case web-Stanford --profile combined --iterations 3
    python3 scripts/run_real_sparse_benchmarks.py --skip-build --case luxembourg_osm --individual

For each other synthetic configuration, use the settings in its CSV header and first data row, changing the output filename. To reproduce the full sweep, use SPMV_SWEEP=1 with predication off.
