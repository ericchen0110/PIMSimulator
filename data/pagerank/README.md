# Real Stanford web-graph PageRank

This is a separate workload from the SuiteSparse application matrices stored on
`indexed_gather`. It uses the complete directed Stanford web crawl from 2002:
281,903 vertices and 2,312,497 links, without sampling, symmetrizing, or dropping
self-links. Original vertex IDs are remapped in ascending order to zero-based
indices. Incoming links form CSR rows; matrix value A[dest,source] is
1/out_degree(source).

Source and citation:

- Dataset: https://snap.stanford.edu/data/web-Stanford.html
- Archive: https://snap.stanford.edu/data/web-Stanford.txt.gz
- Archive SHA-256: `49bfc0e366c3028dbd84e8557b09287cbd61051bde29d160c277688c727cb679`
- J. Leskovec, K. Lang, A. Dasgupta, M. Mahoney, *Community Structure in Large
  Networks: Natural Cluster Sizes and the Absence of Large Well-Defined Clusters*,
  Internet Mathematics 6(1), 2009.
- Algorithm reference: GAP Benchmark Suite's Jacobi-style SpMV PageRank,
  https://github.com/sbeamer/gapbs/blob/master/src/pr_spmv.cc . This implementation
  additionally redistributes dangling-node mass uniformly.

The download script verifies the compressed bytes before decompressing. The large
raw/download files are ignored by Git and can be reproduced. `tiny-directed.txt`
is only a parser unit-test fixture, not the measured workload.

## Run

From the repository root, with SCons and GoogleTest installed:

```bash
scripts/run_pagerank_benchmarks.sh results/pagerank_stanford
```

The default run performs three full-graph iterations as an initial service-time
comparison; set `PAGERANK_ITERATIONS=20` for a longer fixed run.
The runner verifies/downloads the full graph, builds, then runs matching lockstep
and independent policies. It writes one CSV row per iteration, binary final rank
vectors, and a JSON comparison. The final rank vectors must be byte-for-byte
identical across policies. The downloaded graph's header counts are also checked.
Set these environment variables to override the defaults:

| Variable | Default | Meaning |
| --- | --- | --- |
| `PAGERANK_ITERATIONS` | `3` | Fixed iteration count, identical for both policies |
| `PAGERANK_MAC_CYCLES` | `1` | Scalar FP32 MAC latency |
| `PAGERANK_SYSTEM_CONFIG` | `data/pagerank/system_hbm_16ch_quiet.ini` | 16 channels, one rank/channel, eight blocks/rank |
| `PAGERANK_ENERGY_MODEL` | `data/sparse_matrices/pim_energy_example.txt` | Explicitly uncalibrated example coefficients |
| `PAGERANK_SKIP_BUILD` | `0` | Set `1` to use an existing data-enabled binary |
| `PAGERANK_BUILD_JOBS` | `4` | SCons parallelism |
| `PAGERANK_GTEST_ROOT` | System search paths | Optional GoogleTest installation prefix |
| `PIM_FAST_STORAGE` | `1` in runner; otherwise disabled | Host-side functional-storage lookup index; no modeled hardware effect |

To run the correctness cases without downloading a dataset:

```bash
./sim --gtest_filter='PageRankControl.*'
```

The large configured test skips itself unless `PAGERANK_GRAPH` is explicitly set,
so an ordinary repository test run does not launch the full simulation or require
a network connection. The runner supplies that environment variable.

## Algorithm and validation

Each iteration computes `y = A * old_rank` on the existing sparse-PIM controller.
The next rank is `0.85*y + (0.15 + 0.85*dangling_mass)/N`. An isolated vertex or a
vertex with no outgoing links contributes its old score to dangling mass.

All blocks read the same previous iteration's scores. Only after all results are
read back does the host harness form the next vector, giving strict Jacobi
semantics. Blocks may execute ahead within an iteration, never across the
iteration's data dependency. Initial rank is uniformly 1/N. Fixed iteration counts
make both policies execute exactly the same work; these results are not a claim
of convergence. The CSV records the remaining L1 score change.

Every device score in every iteration must exactly match a separate CPU
reference implementing the specified FP32 weight, accumulation, and damping
semantics. Scores must also be finite/nonnegative. A separate FP64 reference uses
divisions by original out-degrees to report numerical-quality L1 error and rank
mass; its small differences from FP32 are not treated as scheduling errors.
The mass deviation is checked against that L1 error, since the FP64 reference
retains unit mass. MAC and row
completion counts must match every edge and vertex. Unit tests check a hand-worked
iteration, edge direction, remapping and self-links, dangling and isolated
vertices, the all-dangling case, and identical policy outputs.

## What timing and energy mean

Matrix metadata/normalized weights are loaded once and reported as `setup_cycles`.
Each iteration separately reports:

1. `staging_cycles`: real simulated writes refreshing the full per-block vector
   replicas, including padded final bursts.
2. `compute_cycles`: all sparse-controller execution through completed output
   writes, using the existing memory queues and DRAM timing.
3. `readback_cycles`: real simulated reads collecting every vertex result.

`recurring_cycles` sums these phases. The summary also reports one-time setup plus
the recurring total. Host file parsing, reference calculations, damping,
dangling-mass reductions, and vector arithmetic have **no modeled CPU execution
time**. Thus these are simulated DRAM/PIM service cycles, not full end-to-end
PageRank application latency. Neither a host CPU nor a reduction/broadcast
interconnect has been added to the timing model.

The baseline is this branch's sparse **lockstep** controller; the candidate is the
same controller with **independent** progress. Data, row-round-robin placement,
precision, MAC latency, and all iteration semantics are identical. Read/write/MAC
counts are checked between runs; ACT/PRE/refresh counts may change with scheduling.

Energy estimates use issued commands from all three recurring phases, modeled
MAC/instruction activity, and static rank/block power over those phases. They
exclude initial setup and unmodeled host computation. Average mW is total pJ/ns.
The example coefficients are **illustrative, not calibrated hardware power**.

This benchmark measures independent control on the existing **scalar FP32 CSR**
model. It does not invoke the other branches' SIMD indexed-gather or lane
predication implementations and does not implement direct inter-pair transfers.
All five features still need a common SIMD execution path before a combined
comparison is meaningful. The existing synthetic suite and legacy kernels are
unchanged.

## Simulator host-runtime acceleration

The runner enables `PIM_FAST_STORAGE=1` for both policies. This adds a hash index
to the simulator's existing linked-list bank contents, pointing to the same data
nodes. It accelerates host-side value lookup only; it is **not a simulated cache**,
has no simulated hit/miss latency, changes no requests, and receives no hardware
energy credit. The old lookup path remains the default outside this runner.

A targeted test runs the same multi-iteration workload with the index disabled
and enabled and requires identical score vectors and complete CSV records,
including setup/staging/compute/readback cycles, command counts, and estimated
energy. It makes the complete graph practical to simulate without changing the
modeled independent-control speedup.

## Saved full-graph comparison

The saved run uses all 281,903 nodes and 2,312,497 directed links, three fixed
Jacobi iterations, 16 channels, one rank/channel, 128 blocks, and a one-cycle MAC.
It compares the same scalar FP32 sparse executor under the two control policies.

| Measurement, summed over three iterations | Lockstep | Independent |
| --- | ---: | ---: |
| PIM compute cycles | 66,550,181 | 24,218,015 |
| Recurring cycles including vector staging/readback | 71,116,297 | 28,782,648 |
| One-time matrix setup cycles | 257,457 | 257,457 |
| MAC operations | 6,937,491 | 6,937,491 |
| Recurring DRAM reads | 23,349,600 | 23,349,600 |
| Recurring DRAM writes | 14,377,101 | 14,377,101 |
| Estimated recurring energy, example model (mJ) | 12.278885 | 11.848899 |
| Estimated recurring average power, example model (mW) | 172.659225 | 411.668151 |

Compute speedup is **2.74796x**; recurring service-time speedup is **2.47080x**.
Including the one-time matrix setup gives **2.45777x**. Estimated recurring energy
falls **3.50183%**, while estimated average power increases **138.42812%**. These
power/energy figures use the illustrative, uncalibrated coefficients and do not
establish hardware power savings.

Every iteration exactly matches the CPU FP32 reference. Final rank vectors are
byte-for-byte identical, with SHA-256
`267c792e05e735602b664e3b8e16b5f3dd977c10ca5320adc230bee85f740c57`.
The final FP64-reference L1 difference is `1.31246872242755e-5`; final rank mass is
`1.00000705262914`. The final iteration's L1 rank change is approximately 0.24367,
so these are **three measured PageRank iterations, not a converged PageRank run**.

Saved artifacts live in `results/pagerank_stanford_*`: per-iteration CSVs, manifest,
aggregate JSON, and the two successful full-run logs. The manifest pins the dataset,
configuration, coefficient file, executable, and implementation hashes. Its
`base_revision` records the base commit before these changes were committed.
The saved regression log records the original independent-branch validation:
15 passing tests and the intentional skip of the full-graph test when no graph
environment variable is supplied. Main has a separate integration check below.

The full-graph measurements above were produced on `independent_pim_control`
(commit `a2e22af`); the manifest preserves the original source/executable hashes.
The controller, memory completion path, energy model, and PageRank test on `main`
are copied from that validated implementation. The existing synthetic host
benchmark, canonical case list, saved baseline, C++17 setting, and Homebrew build
support on `main` are preserved.

Main integration is prepared in `/tmp/PIMSimulator-main-pagerank`; it can be used
without changing the active combined-optimization checkout. In this workspace,
temporary build dependencies are under `/tmp`:

```bash
PYTHONPATH=/tmp/pim-build-deps /tmp/pim-build-deps/bin/scons -j4 GTEST_ROOT=/tmp/pim-test-deps
PAGERANK_SKIP_BUILD=1 scripts/run_pagerank_benchmarks.sh results/pagerank_stanford
```

## Main integration checks

The executable, static library, and shared library build on `main` using its
existing C++17 setting. The integration check passes 12 tests (five PageRank
correctness tests, five legacy PIM kernel tests, and two original host sparse
checks); the full-graph test intentionally skips without `PAGERANK_GRAPH`.
See `results/pagerank_main_integration.log`. The previously measured full-graph
controller, energy-model, and PageRank sources are byte-identical on the two
branches. The original host runner, host test source, canonical cases, and saved
host baseline were checked for no changes during this integration.
