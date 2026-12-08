# Real sparse workloads

On another machine, clone the benchmark branch.

```bash
git clone --branch combined_sparse_optimizations git@github.com:ericchen0110/PIMSimulator.git
cd PIMSimulator
```

The runner builds the simulator with data storage enabled. It requires a C++
compiler, SCons, GoogleTest, Python 3.11 or newer, and SciPy for MATLAB inputs.
The first run downloads and verifies the Stanford and Luxembourg archives.
The six MATLAB matrices are already in `test_files/`.

Run the baseline and combined profiles from the repository root.

```bash
python3 -m venv /tmp/pimsimulator-real-venv
/tmp/pimsimulator-real-venv/bin/pip install scipy
/tmp/pimsimulator-real-venv/bin/python scripts/run_real_sparse_benchmarks.py --profile combined --parallel 4
```

Use `--list` to see the case names. For a shorter first run, select Luxembourg
and then reuse the executable for Stanford. The Stanford default is three
iterations over the full graph.

```bash
python3 scripts/run_real_sparse_benchmarks.py --case luxembourg_osm
python3 scripts/run_real_sparse_benchmarks.py --skip-build --case web-Stanford
```

Use `--case` repeatedly to select several cases or `--matrix path/to/input.mtx`
to add an FP16-compatible Matrix Market input. A SuiteSparse MATLAB
`Problem.A` file is also accepted with `--matrix`. Set `SPMV_GTEST_ROOT` if
GoogleTest is installed in a separate prefix.

## Individual optimizations

Use `--individual` to run all five single-optimization profiles. The runner
measures the baseline once per workload and uses it for all five comparisons.
With eight workloads, this launches 48 simulator runs.

```bash
/tmp/pimsimulator-real-venv/bin/python scripts/run_real_sparse_benchmarks.py --individual
python3 scripts/run_real_sparse_benchmarks.py --case luxembourg_osm --profile skip-inactive-lane
```

Repeat `--profile` to choose several profiles, including `combined`. The default
remains the baseline and combined pair. Each individual profile uses the branch's
optimization in the shared sparse SIMD engine with the other settings held at
baseline.

| Profile | Source branch | Setting enabled |
|---|---|---|
| `bank-aware-mapping` | `origin/bank-aware-mapping` (`bb21cba`) | Greedy bank-aware placement |
| `independent-pim-control` | `origin/independent_pim_control` (`a2e22af`) | Independent block control |
| `indexed-gather` | `origin/indexed_gather` (`f917691`) | Indexed gather with full 128-element tile loads |
| `sparse-aware-mem-scheduling` | `origin/sparse-aware-mem-scheduling` (`549e4c2`) | Sparse-aware transaction admission |
| `skip-inactive-lane` | `origin/skip-inactive-lane` (`acbaa75`) | Skip a lane MAC when either FP16 operand is zero |

## Parallel runs

Use `--parallel 4` to run up to four simulator processes concurrently. This
works across workloads and across profiles of a single workload. Choose the
limit based on available CPU cores and RAM, since each process loads its own
matrix and simulated memory. The default is one simulator process. `--jobs`
controls SCons build parallelism.

```bash
/tmp/pimsimulator-real-venv/bin/python scripts/run_real_sparse_benchmarks.py --individual --parallel 4
```

Simulator cycle counts use the same model under parallel execution. CSV rows
appear as runs finish, and a comparison appears when the baseline and its
candidate are both available. Failed runs are listed in the manifest while
other runs continue. Press Ctrl+C to stop active processes and keep completed
measurements.

## Results

Each run creates a directory under `results/real_sparse/`. Set `--output-dir`
to choose an empty destination. The runner flushes each measurement to its CSV
as it completes and writes each simulator process's output to a log. If a case
fails, use `--case` and a fresh output directory to retry it.

| File | Contents |
|---|---|
| `comparison.csv` | One row per successful workload and profile pair, with setup and recurring cycles, speedups, and executed lane MACs |
| `spmv.csv` | Per-profile cycles, memory traffic, and modeled energy |
| `pagerank.csv` | Per-profile, per-iteration staging, execution, readback, and numerical checks |
| `manifest.json` | Requested and completed cases, settings, input hashes, and simulator binary hash |
| `logs/` | Build log and raw simulator output by case and profile |

## Measurement

All profiles use the same tiled PIM engine, input and HBM configuration
within each pair. The all-off baseline follows the combined branch's benchmark
convention.

| Profile | Mapping | Control | Indexed gather | Memory scheduler | Lane predication |
|---|---|---|---|---|---|
| Baseline | Round-robin | Lockstep | Off | Baseline | Off |
| Combined | SIMD-aware | Independent | Adaptive | Sparse | Off |

Speedup is baseline cycles divided by combined cycles. SpMV uses 64 HBM channels
and includes device execution and readback in recurring time. PageRank uses the
16-channel configuration from `main` and includes staging the updated vector,
device execution and readback on each iteration. The `total_speedup` column also
includes the one-time simulated setup. Simulator wall time and host work such
as preprocessing and PageRank's dangling-node and damping updates are outside
those cycle counts. All profiles enable the simulator's host-side storage index
from `main` to reduce wall time.

Lane predication preserves vector MAC timing and traffic. The summary reports
its reduction in executed lane MACs. The SpMV energy model charges each
predication check at 10% of a lane MAC, following the source branch's relative
cost assumption. `useful_macs` counts structural entries, including entries with
a zero FP16 operand. `lane_macs` counts the arithmetic actually executed.

The Stanford benchmark ports the SNAP loader and fixed Jacobi recurrence from
`main` at `0efb9a4` to the combined branch's SIMD engine. It uses the same
directed graph, damping factor of 0.85 and uniform initial ranks. The original
`main` benchmark uses scalar FP32. This port scales ranks by the number of vertices
and uses FP16 operands and outputs with FP32 accumulation across profiles.
FP32 accumulation retains small contributions to vertices with many incoming
edges. The device output is checked against a mixed-precision CPU reference,
and each iteration must have an L1 error of at most 0.02 against the FP64
PageRank reference. All profiles use the same vector MAC latency. SpMV on the
real matrices uses FP16 accumulation.

For MATLAB inputs, the runner scales values by a power of two when the largest
absolute row sum exceeds 32,768 to leave room for FP16 accumulation. It records
the factor in the summary and uses the same matrix across profiles.

## Inputs

- Stanford web graph, 281,903 vertices and 2,312,497 directed edges. [Stanford SNAP](https://snap.stanford.edu/data/web-Stanford.html)
- Luxembourg road network, 114,599 vertices and 239,332 matrix nonzeros. [SuiteSparse DIMACS10](https://sparse.tamu.edu/DIMACS10/luxembourg_osm)
- `cant`, `consph`, `cop20k_A`, `mac_econ_fwd500`, `mc2depi`, and `pdb1HYS`. [SuiteSparse Williams collection](https://sparse.tamu.edu/Williams)
