# Independent sparse PIM control

The `independent_pim_control` branch adds an opt-in, autonomous sparse execution
model. It preserves the existing host-traffic benchmark and legacy CRF/SIMD
execution path. Sparse benchmark inputs and the original runner were copied from
`origin/sparse-aware-mem-scheduling`; that branch's simulator optimizations were
not merged.

## Run and compare

With SCons and GoogleTest installed:

```bash
# Original host HBM-traffic baseline, same defaults and CSV schema:
scripts/run_sparse_benchmarks.sh

# Same cases, two PIM control policies, separate CSV schema and output:
SPMV_BACKEND=pim scripts/run_sparse_benchmarks.sh results/pim_paired.csv
python3 scripts/summarize_pim_results.py results/pim_paired.csv results/pim_summary.csv

# Correctness, independent progress, completion, and energy-unit tests:
./sim --gtest_filter='SparsePIMControl.*'
```

Optional environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `SPMV_BACKEND` | `host` | `host` or `pim` |
| `SPMV_PIM_CONTROL` | `both` in runner | `both`, `lockstep`, `independent` |
| `SPMV_PIM_MAC_CYCLES` | `1` | MAC latency, equal for both policies |
| `SPMV_ENERGY_MODEL` | `data/sparse_matrices/pim_energy_example.txt` | Energy coefficient file |
| `SPMV_CASE_FILE` | Original `benchmark_cases.csv` | Alternative case list |
| `SPMV_MAX_CYCLES` | `100000000` | Watchdog per setup/execution/readback phase |
| `SPMV_SKIP_BUILD` | `0` | Reuse an existing **data-enabled** binary |
| `SPMV_BUILD_JOBS` | `8` | Build parallelism |
| `SPMV_GTEST_ROOT` | System paths | Optional GoogleTest prefix; forwarded as `GTEST_ROOT` |

`NO_STORAGE=1` is deliberately rejected by the sparse engine: it cannot validate
or traverse sparse metadata without stored data. A standalone configured test
uses `SPMV_PIM_CONTROL=lockstep` by default; the script explicitly runs both.
The sparse datapath always uses FP32; `PIM_PRECISION` continues to control the
legacy SIMD datapath only.

In this workspace, validation dependencies were installed under `/tmp` rather
than changing the system installation. Rebuild with:

```bash
PYTHONPATH=/tmp/pim-build-deps /tmp/pim-build-deps/bin/scons -j4 GTEST_ROOT=/tmp/pim-test-deps
```

Use `SPMV_SKIP_BUILD=1` to run the already-built binary without SCons in `PATH`.

## Hardware/software boundary

The fixture generates the same seeded matrix as the host baseline, assigns rows
statically round-robin to block bank pairs, and loads actual FP32 values, CSR
indices, row pointers, and a replicated input vector. It submits one
`SparsePIMJob`, then only calls `memory.update()` until completion. It reads
actual simulated output and compares every row against a host reference.
There is no host-side per-block issue schedule, zero skipping, or runtime pause
logic. Setup and validation traffic are excluded from the timed execution region.

`SparsePIM` is owned and clocked by `MultiChannelMemorySystem`. Each participating
block has a PC, row and nonzero cursors, accumulator, operand buffer, outstanding
request flag, and MAC readiness cycle. Its fixed sparse microprogram is:

```
read row bounds -> read column -> read value -> read x[column] -> MAC
                                      ^                         |
                                      +------ next nonzero -----+
                   -> store row result -> next row -> done
```

Only one request is outstanding per block. Every request goes through the existing
transaction queues, command scheduler, bank timing, refresh, and data return path.
Queue backpressure leaves the issuing block's PC unchanged. Completion hooks
wake the correct block after a read returns or a write commits. Pending-work
checks include autonomous execution and queued transactions.

Lockstep policy synchronizes nonzero slots and row boundaries **within each
channel/rank**, masking exhausted rows until peers catch up. Independent policy
removes these barriers. Both policies use exactly the same mapping, memory
requests, FP32 arithmetic order, and MAC latency. Empty rows produce zero; blocks
with no assigned rows finish immediately. There is no work stealing, cross-block
reduction, automatic dependency discovery, or speculative execution. SpMV rows
are independent by construction; dependent kernels require another descriptor
and explicit synchronization semantics.

This is a new scalar FP32 sparse datapath/control model, not an implementation of
independently executing arbitrary legacy CRF instructions. Its PC is a sparse
microprogram state, not the legacy rank's CRF index. The original `PIMRank` shared
PC and SIMD behavior are untouched. Operand requests conservatively use the
existing memory-controller/data-bus path; this does not model a separate internal
bank-to-PIM interconnect or claim native PIM bandwidth. Absolute hardware timing
requires calibration and a more detailed datapath/interconnect model.

## Fair comparisons and integration

Use lockstep PIM as the denominator for the **control-only** speedup. The host
baseline measures HBM service traffic with no CPU computation timing; it is not
an end-to-end CPU SpMV baseline. The PIM path keeps one rank per channel as channel
count scales; the original host baseline keeps its original fixed total capacity.
Compare policies within the PIM path, not their raw cycles against host CPU time.

Every case currently executes CSR. `case_format` preserves the original case's
requested CSR/COO/ELL/BCSR label; `execution_format=csr` states the actual device
layout. Format cases reuse the same generated matrix but do not measure native
COO/ELL/BCSR execution or conversion costs. No format-specific speedup should be
inferred from these rows.

For combining branches:

- Mapping code can supply another static row assignment and the job's `address`
  adapter. Loading and runtime address generation must use the same adapter.
- Gather can replace the indexed-vector operand fetch behind the sparse engine's
  `Input` stage, keeping readiness/completion semantics.
- Memory scheduling continues to arbitrate the engine's ordinary requests. Keep
  transaction completion hooks and monotonic activity counters when merging.
- Compare each feature configuration with identical jobs, input placement, and
  energy coefficients before enabling combinations. A faster control policy does
  not guarantee lower energy or average power.

## Energy and power

The original `burstEnergy`/`actpreEnergy` counters are not populated in this
checkout. The new benchmark therefore uses separate monotonic **issued command**
counts and an explicit estimate:

```
DRAM pJ = sum(command count * command pJ) + runtime ns * ranks * rank mW
PIM pJ  = MACs * MAC pJ + instructions * instruction pJ
          + runtime ns * blocks * (block mW + independent-control mW when enabled)
average mW = total pJ / runtime ns
```

The model includes all physical block/rank static costs, including idle blocks,
and does not assume perfect clock/power gating. Instruction events are accepted
operand/output requests and completed MACs. Control flow costs beyond that are
represented only by static power; caches, DQ versus internal transfer distinctions,
and detailed control-area overhead require a calibrated model.

The bundled coefficients are **illustrative and uncalibrated**, not device
measurements. Replace every coefficient with supported values before reporting
hardware power savings. The CSV names all energy/power columns `estimated_*` and
records the model name, seed, MAC latency, physical block count, memory-wait and
barrier block-cycles, and maximum row progress difference. Give changed coefficient
sets distinct model names. Negative reductions in the summary mean regressions.

## Validation and saved results

`results/independent_pim_paired.csv` contains both policies for all 30 canonical
cases; `results/independent_pim_summary.csv` contains paired comparisons.
`results/independent_pim_host_baseline.csv` preserves the host baseline run.
The results use the bundled illustrative model and default one-cycle MAC latency.
Across the 30 cases, independent execution is faster in 29, with a geometric-mean
speedup of 1.1451x and a range of 0.9820x–1.4121x. Estimated energy is lower in 7
cases; energy reductions range from -7.192% to +0.882%. These figures describe
this model and its chosen coefficients, not measured hardware savings.
The targeted uneven-row test uses a three-cycle MAC and confirms that short-row
blocks execute multiple rows ahead, with equal results and read/write counts.
Additional tests cover empty rows, an all-zero matrix, partial final block waves,
signed arithmetic, duplicate-address read completions, job submission guards,
and energy unit conversion.

Legacy kernel correctness and performance tests were also run. The pre-existing
`PIMBenchFixture.add` threshold test reports 1.985965967x versus its required >2x;
a pristine `dev` build reproduces exactly the same failure and cycle count.


## Combined sparse SIMD experiment

The `combined_sparse_optimizations` branch merges these source revisions:

| Component | Source revision |
|---|---|
| Independent scalar control and harness | `76ce437` |
| Bank-aware mapping, matrix utilities, instrumentation | `bb21cba` |
| FP16 indexed gather and SPMAC | `f917691` |
| Sparse-aware transaction scheduling | `549e4c2` |

`dev` and `main` contain no hardware lane predication implementation in the
available revisions. Lane predication is intentionally excluded here: every
issued vector MAC executes all sixteen FP16 lanes, including padded lanes. The
`lane_macs` and `useful_macs` columns expose that difference. Index high bits mark
useful work for statistics only and do not gate execution.

A new `SparseSIMD` controller connects the merged components in one execution
path. Merely merging the source files would leave the original CRF-based gather
and scalar control engines separate. The combined controller uses the existing
`PIMBlock::gather` and FP16 `mac` arithmetic, with one independent state machine,
accumulator, index vector, and eight-register vector window per block. It reads
stored group/tile descriptors and packed index/value operands through the existing
DRAM queues and timing. A group holds up to sixteen rows, one per SIMD lane. A
vector tile spans 128 input elements. Tile registers belong to the block, so one
block's refill cannot overwrite another block's operands. There is one outstanding
request per block; all operand dependencies are enforced by actual callbacks.

The fixed microprogram supports lockstep group/tile/nonzero-pair barriers or
independent progress. It does not add arbitrary per-block execution of legacy CRF
programs or a new internal PIM interconnect. Operand requests conservatively use
the simulator's existing memory-controller/data-bus path. Legacy CRF execution,
scalar sparse execution, and their tests remain available separately. The device
layout is a tiled sparse representation compiled from CSR, not native execution
of the case list's COO/ELL/BCSR formats.

The fixture normalizes the seeded matrix to the shared FP16 CSR representation,
compiles its static placement, loads actual bytes, submits one job, and advances
time. It never selects a block's runtime instruction or issue cycle. Every output
is read from simulated memory and checked against a sequential FP16 reference,
with each original row owned exactly once. Useful MAC counts must equal nonzeros;
all policies for one mapping execute the same padded vector MAC work.

Four placement policies are tested: the bank branch's `contiguous`, `round-robin`,
and greedy `bank-aware`, plus a SIMD-aware adaptation. `simd-aware` sorts rows by
length, groups sixteen into lanes, and balances the groups using per-tile maximum
lane work plus refill cost. Channel-first tie breaking spreads small jobs across
channels. This avoids judging SIMD placement solely by summed scalar row costs.
Mapping/preprocessing wall time is not simulated CPU time; setup DRAM cycles are
recorded separately.

Gather has three policies:

- `off`: read the requested input elements from DRAM, coalescing duplicate burst
  addresses within each vector operand. It does not charge sixteen duplicate
  reads when lanes refer to the same burst.
- `on`: fetch a complete 128-element input window into local GRF_A, then gather
  per-lane operands using the merged hardware helper. A matching resident window
  is reused across groups.
- `adaptive`: retain the same 128-element capacity, but fetch only missing 32-byte
  pieces referenced by the current indices. An eight-bit validity map prevents
  reading unused pieces or refetching valid pieces. This is demand-loaded caching,
  not lane predication or a hindsight choice based on benchmark results.

The scheduler receives both the bank branch's `RequestClass` and the scheduler
branch's `SparseRequestType`/dependency IDs. Merge resolutions retain these fields
and per-request completion callbacks at every conversion to command/data packets.
Scheduling is restricted to classified data epochs: unlabelled requests, control
requests, and BAR tags fence transaction admission. Same-address writes cannot be
overtaken by later aliases. Dependency-progress bonuses remain hints; block
callbacks enforce real readiness. The gather branch's queue/barrier fixes and the
bank branch's destruction-order correction are retained.

Run the full sweep, assuming SCons and GoogleTest are installed:

```bash
SPMV_BACKEND=combined scripts/run_sparse_benchmarks.sh results/combined_sparse_sweep.csv
python3 scripts/summarize_combined_results.py results/combined_sparse_sweep.csv results/combined_sparse
```

The sweep covers four mappings, two control policies, three gather modes, and two
schedulers: 48 configurations per canonical case. `SPMV_SWEEP=0` runs one choice,
using `SPMV_MAPPING`, `SPMV_CONTROL`, `SPMV_GATHER`, and `SPMV_SCHEDULER`. The
single-run defaults are contiguous mapping, independent control, adaptive gather,
and the baseline scheduler; measured rankings below identify the best fixed
candidate across the canonical suite. `SPMV_GATHER_MODES=adaptive` restricts a
sweep to adaptive gather. The normal `host` and scalar `pim` backends remain
available. Host output now includes the scheduler branch's appended statistics;
its first eighteen columns retain the original meanings. Host scheduling defaults
to baseline in this integration and may be enabled explicitly.

Recurring SpMV `cycles` includes device execution and result readback, consistently
for all combined configurations; `setup_cycles` is separate. It assumes the
compiled matrix and input vector are resident in DRAM. Moving a changed vector
from the CPU and CPU preprocessing/reduction are not timed. Column partitioning
and host partial-sum reduction are not required by this row-owned combined layout.
The FP16 reference and timing boundary differ from the earlier scalar FP32
experiment, so their speedups must not be multiplied or directly compared.

`combined_energy_example.txt` adds explicit illustrative gather-per-lane and
scheduler-per-channel costs to the prior event/static model. FP16 MAC energy is
charged for all executed lanes, not just useful lanes. All physical block/rank
static costs are included; no automatic power gating is assumed. These costs
remain uncalibrated and cannot establish hardware power savings. The summary
reports speed, total estimated energy, and average estimated power separately.

The ranking uses round-robin/lockstep/no-gather/baseline-scheduler as a matched
FP16 denominator. Each configuration must be present for every case, useful work
must match, and arithmetic counts must remain constant when only control, gather,
or scheduling changes. Fixed candidates are ranked by geometric-mean speedup;
per-case winners are diagnostic and do not claim a free adaptive dispatcher.

The original bank-mapping CLI is buildable with `BUILD_SPARSE_BENCH=1`. It remains
a separate legacy FP16/host-gather baseline, not the combined engine. A missing
symmetric Matrix Market fixture was supplied so its imported unit test can run.


### Measured integration results

All 1,440 measurements (48 configurations times 30 canonical cases) passed numeric
output, row-ownership, and useful-MAC checks. The baseline is the combined FP16
model with round-robin placement, lockstep control, no gather cache, and baseline
memory scheduling. Ratios below use geometric means of per-case ratios.

| Fixed profile | Speedup | Estimated energy reduction | Estimated average-power reduction |
|---|---:|---:|---:|
| Contiguous / independent / adaptive gather / baseline scheduler | 2.839x | 48.69% | -45.66% |
| SIMD-aware / independent / adaptive gather / baseline scheduler | 2.686x | 70.56% | 20.94% |
| Original bank-aware / independent / full-tile gather / sparse scheduler | 1.812x | 9.50% | -63.99% |

The fastest fixed profile improved all thirty cases; individual speedups ranged
from 1.045x to 14.922x. It is the single-run default. The sparse scheduler tied its
execution time exactly and changed estimated energy only slightly, so baseline
scheduling remains the simpler default. Per-case winners vary; the fixed winner
does not win every case against every other candidate.

The fastest profile consumes higher average estimated power despite lower total
estimated energy. For the more favorable modeled energy/power tradeoff, run:

```bash
SPMV_BACKEND=combined SPMV_SWEEP=0 SPMV_MAPPING=simd-aware scripts/run_sparse_benchmarks.sh results/combined_energy_profile.csv
```

These energy/power values depend on uncalibrated coefficients and are not hardware
measurements. No global hardware optimum is claimed; this is the best fixed
configuration among the tested policies on this suite under the stated model.

Saved artifacts are `results/combined_sparse_sweep.csv` (all measurements),
`combined_sparse.ranking.csv` (fixed configurations), `combined_sparse.winners.csv`
(per-case diagnostic winners), `combined_sparse.recommended.csv` (fixed-default
comparisons), `combined_sparse.pareto.csv` (speed/estimated-energy frontier), and
`combined_sparse_manifest.json` (source revisions, source/binary/config hashes,
compiler, and measurement assumptions).

Validation also passed all 48 edge-case combinations, demonstrated SIMD blocks
advancing multiple groups ahead, and checked that control/barrier epochs are
preserved by scheduler admission. The full merged regression run passed 33 of 34
tests. The remaining `PIMBenchFixture.add` threshold failure is the same pre-existing
1.985965967x result (3,349 PIM cycles) documented for pristine dev. Binary, static
library, shared library, and the optional mapping CLI all build successfully.
