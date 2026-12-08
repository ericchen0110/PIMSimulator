#!/usr/bin/env python3
"""Run paired, data-enabled PIMSimulator benchmarks on real sparse inputs."""
import argparse
import asyncio
from contextlib import suppress
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
STANFORD = "web-Stanford"
LUXEMBOURG = "luxembourg_osm"
LOCAL_CASES = ("cant", "consph", "cop20k_A", "mac_econ_fwd500", "mc2depi", "pdb1HYS")
DEFAULT_CASES = (STANFORD, LUXEMBOURG, *LOCAL_CASES)
CONFIGS = {
    "PageRank": "data/pagerank/system_hbm_16ch_quiet.ini",
    "SpMV": "data/sparse_matrices/system_hbm_64ch_quiet.ini",
}
BASELINE = dict(mapping="round-robin", control="lockstep", gather="off",
                scheduler="baseline", lane_predication="off")
INDIVIDUAL = {
    "bank-aware-mapping": {"mapping": "bank-aware"},
    "independent-pim-control": {"control": "independent"},
    "indexed-gather": {"gather": "on"},
    "sparse-aware-mem-scheduling": {"scheduler": "sparse"},
    "skip-inactive-lane": {"lane_predication": "on"},
}
PROFILES = {
    "baseline": BASELINE,
    "combined": dict(BASELINE, mapping="simd-aware", control="independent",
                     gather="adaptive", scheduler="sparse"),
    **{name: dict(BASELINE, **changes) for name, changes in INDIVIDUAL.items()},
}
SPMV_FIELDS = (
    "group name pattern case_format execution_format precision system_config rows cols nnz seed "
    "mapping control gather scheduler mac_latency_cycles setup_cycles execution_cycles readback_cycles "
    "cycles runtime_ns reads writes activates precharges vector_macs lane_macs useful_macs "
    "memory_wait_block_cycles barrier_block_cycles queue_wait_block_cycles max_group_lead tile_loads "
    "tile_hits input_reads reordered estimated_dram_energy_pj estimated_pim_energy_pj "
    "estimated_total_energy_pj estimated_average_power_mw energy_model lane_predication predication_checks"
).split()
PAGERANK_FIELDS = (
    "name iteration nodes edges nnz mapping control gather scheduler setup_cycles staging_cycles "
    "execution_cycles readback_cycles cycles runtime_ns reference_l1_error rank_mass "
    "lane_predication vector_macs lane_macs predication_checks accumulation_precision"
).split()
SUMMARY_FIELDS = (
    "workload dataset profile rows cols input_edges_or_nnz iterations matrix_value_scale "
    "baseline_setup_cycles profile_setup_cycles baseline_recurring_cycles profile_recurring_cycles "
    "baseline_total_cycles profile_total_cycles recurring_speedup total_speedup "
    "baseline_lane_macs profile_lane_macs lane_macs_reduction_pct"
).split()


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="New or empty directory for CSVs and logs")
    parser.add_argument("--case", action="append", help="Run only this named case (repeatable)")
    parser.add_argument("--matrix", type=Path, action="append", default=[],
                        help="Add a Matrix Market .mtx or SuiteSparse MATLAB .mat input")
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument("--individual", action="store_true",
                          help="Compare all five individual optimizations against the baseline")
    profiles.add_argument("--profile", action="append", choices=list(PROFILES)[1:],
                          help="Select a comparison profile (repeatable, default combined)")
    parser.add_argument("--iterations", type=int, default=3, help="Stanford PageRank iterations (default 3)")
    parser.add_argument("--jobs", type=int, default=8, help="SCons build jobs (default 8)")
    parser.add_argument("--parallel", type=int, default=1, metavar="N",
                        help="Run up to N simulator processes at once (default 1)")
    parser.add_argument("--skip-build", action="store_true", help="Use the existing data-enabled ./sim")
    parser.add_argument("--list", action="store_true", help="Print the available case names and exit")
    args = parser.parse_args()
    inputs = {name: ROOT / f"test_files/{name}.mat" for name in LOCAL_CASES}
    inputs.update({
        STANFORD: ROOT / "data/pagerank/web-Stanford.txt",
        LUXEMBOURG: ROOT / "data/real_sparse/luxembourg_osm.mtx",
    })
    for matrix in args.matrix:
        if not matrix.is_file() or matrix.suffix.lower() not in (".mtx", ".mat"):
            parser.error(f"expected an existing .mtx or .mat file: {matrix}")
        if matrix.stem in inputs:
            parser.error(f"duplicate case name: {matrix.stem}")
        inputs[matrix.stem] = matrix.resolve()
    if min(args.iterations, args.jobs, args.parallel) < 1:
        parser.error("--iterations, --jobs, and --parallel must be positive")
    cases = list(dict.fromkeys(args.case or [*DEFAULT_CASES, *(m.stem for m in args.matrix)]))
    if unknown := set(cases) - inputs.keys():
        parser.error(f"unknown case(s): {', '.join(sorted(unknown))}")
    return args, inputs, cases


def prepare_input(name, source, scratch):
    if name == STANFORD:
        subprocess.run([sys.executable, "scripts/fetch_pagerank_data.py"], cwd=ROOT, check=True)
    elif name == LUXEMBOURG:
        subprocess.run(["scripts/get_real_matrices.sh"], cwd=ROOT, check=True)
    if source.suffix.lower() != ".mat":
        return source, 1.0

    try:
        import numpy as np
        from scipy.io import loadmat, mmwrite
        from scipy.sparse import issparse
    except ImportError as error:
        raise RuntimeError("MATLAB inputs require SciPy") from error

    problem = loadmat(source, simplify_cells=True).get("Problem")
    matrix = problem.get("A") if isinstance(problem, dict) else None
    if not issparse(matrix) or np.iscomplexobj(matrix.data) or not np.isfinite(matrix.data).all():
        raise ValueError(f"{source} must contain a finite, real sparse Problem.A")
    matrix = matrix.astype(np.float64).tocsr()
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    max_row_sum = float(np.max(np.asarray(abs(matrix).sum(axis=1))))
    # A power-of-two scale leaves the pattern intact and bounds products and sums
    # even when every operand has magnitude 1. The margin allows for FP16 rounding.
    scale = 1.0
    if max_row_sum > 32768:
        scale = math.ldexp(1.0, -math.ceil(math.log2(max_row_sum / 32768)))
        matrix.data *= scale
    output = scratch / f"{name}.mtx"
    mmwrite(output, matrix, symmetry="general")
    return output, scale


async def run_profile(name, workload, matrix, profile, args, output):
    prefix, test, fields = (
        ("PAGERANK_COMBINED_RESULT,", "CombinedPageRankBenchmark.configured_graph", PAGERANK_FIELDS)
        if workload == "PageRank" else
        ("SPMV_COMBINED_RESULT,", "CombinedSparseBenchmark.configured_case", SPMV_FIELDS)
    )
    settings = PROFILES[profile]
    # Keep unrelated tuning overrides from the caller's shell out of a paired run.
    env = {key: value for key, value in os.environ.items() if not key.startswith(("SPMV_", "PAGERANK_"))}
    env.update({
        "PIM_FAST_STORAGE": "1",
        "SPMV_NAME": name,
        "SPMV_SYSTEM_CONFIG": CONFIGS[workload],
        "SPMV_GROUP": "real_sparse",
        "SPMV_PATTERN": "real",
        "SPMV_SWEEP": "0",
        "SPMV_PIM_MAC_CYCLES": "1",
        "SPMV_MAX_CYCLES": "1000000000",
    })
    env.update({f"SPMV_{key.upper()}": value for key, value in settings.items()})
    if workload == "PageRank":
        env.update(PAGERANK_GRAPH=str(matrix), PAGERANK_ITERATIONS=str(args.iterations))
    else:
        env["SPMV_MATRIX_MARKET"] = str(matrix)

    log = output / "logs" / f"{name}.{profile}.log"
    print(f"Running {workload} {name} ({profile}) → {log}", flush=True)
    with log.open("w") as stream:
        run = await asyncio.create_subprocess_exec(
            str(ROOT / "sim"), f"--gtest_filter={test}", "--gtest_color=no",
            cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
        )
        try:
            returncode = await run.wait()
        except asyncio.CancelledError:
            with suppress(ProcessLookupError):
                run.terminate()
            await run.wait()
            raise
    if returncode:
        raise RuntimeError(f"{name} {profile} failed with exit code {returncode}. See {log}")
    with log.open() as stream:
        records = list(csv.reader(line[len(prefix):] for line in stream if line.startswith(prefix)))
    count = args.iterations if workload == "PageRank" else 1
    if len(records) != count or any(len(row) != len(fields) for row in records):
        raise RuntimeError(f"Expected {count} complete measurement rows in {log}")
    rows = [dict(zip(fields, record)) for record in records]
    for index, row in enumerate(rows, start=1):
        if row["name"] != name or any(row[key] != value for key, value in settings.items()):
            raise RuntimeError(f"Unexpected workload or profile settings in {log}")
        if workload == "PageRank" and int(row["iteration"]) != index:
            raise RuntimeError(f"Unexpected PageRank iteration in {log}")
        if workload == "PageRank" and row["accumulation_precision"] != "FP32":
            raise RuntimeError(f"Unexpected PageRank accumulator precision in {log}")
        measured = sum(int(row[key]) for key in ("execution_cycles", "readback_cycles"))
        if workload == "PageRank":
            measured += int(row["staging_cycles"])
        if int(row["cycles"]) != measured or measured <= 0:
            raise RuntimeError(f"Invalid cycle accounting in {log}")
        candidate_lanes = 16 * int(row["vector_macs"])
        executed_lanes = int(row["lane_macs"])
        checks = int(row["predication_checks"])
        if settings["lane_predication"] == "on":
            valid_lanes = 0 <= executed_lanes <= candidate_lanes and checks == candidate_lanes
        else:
            valid_lanes = executed_lanes == candidate_lanes and checks == 0
        if not valid_lanes:
            raise RuntimeError(f"Invalid lane MAC accounting in {log}")
    return rows


def summarize(name, workload, profile, scale, baseline, candidate):
    keys = ("nodes", "edges", "nnz") if workload == "PageRank" else ("rows", "cols", "nnz")
    for left, right in zip(baseline, candidate, strict=True):
        if any(left[key] != right[key] for key in keys):
            raise RuntimeError(f"Profiles executed different input sizes for {name}")
        if workload == "PageRank" and any(left[key] != right[key] for key in ("reference_l1_error", "rank_mass")):
            raise RuntimeError(f"PageRank profiles reported different numerical results for {name}")
        if profile == "skip-inactive-lane" and any(left[key] != right[key] for key in ("cycles", "vector_macs")):
            raise RuntimeError(f"Lane predication changed vector MAC or cycle counts for {name}")
    first = baseline[0]
    rows, cols, nnz = ((first["nodes"], first["nodes"], first["edges"]) if workload == "PageRank"
                       else (first["rows"], first["cols"], first["nnz"]))
    left_setup, right_setup = (int(rows[0]["setup_cycles"]) for rows in (baseline, candidate))
    left_cycles, right_cycles = (sum(int(row["cycles"]) for row in rows) for rows in (baseline, candidate))
    left_macs, right_macs = (sum(int(row["lane_macs"]) for row in rows) for rows in (baseline, candidate))
    left_total, right_total = left_setup + left_cycles, right_setup + right_cycles
    lane_reduction = 100 * (left_macs - right_macs) / left_macs if left_macs else 0.0
    return dict(zip(SUMMARY_FIELDS, (
        workload, name, profile, rows, cols, nnz, len(baseline), scale, left_setup, right_setup,
        left_cycles, right_cycles, left_total, right_total, left_cycles / right_cycles, left_total / right_total,
        left_macs, right_macs, lane_reduction,
    )))


def write_manifest(path, manifest):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(path)


async def benchmark_cases(cases, inputs, candidates, args, output, scratch, manifest, summary_csv, raw):
    profiles = ("baseline", *candidates)
    slots = asyncio.Semaphore(args.parallel)
    prepared = {}
    measurements = {name: {} for name in cases}
    failures = manifest["failures"]
    manifest_path = output / "manifest.json"

    def record_failure(name, profile, error):
        failures.setdefault(name, {})[profile] = str(error)
        print(f"{name} ({profile}): {error}", file=sys.stderr, flush=True)
        write_manifest(manifest_path, manifest)

    async def measure(name, profile):
        async with slots:
            if name not in prepared:
                try:
                    # Stage the dataset once before any of its processes open it.
                    workload = "PageRank" if name == STANFORD else "SpMV"
                    matrix, scale = prepare_input(name, inputs[name], scratch)
                    details = {
                        "source_sha256": sha256(inputs[name]),
                        "simulator_input_sha256": sha256(matrix),
                        "matrix_value_scale": scale,
                    }
                    prepared[name] = (workload, matrix, details)
                except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
                    prepared[name] = None
                    return name, "input", None, error
            if prepared[name] is None:
                return name, profile, None, None
            workload, matrix, _ = prepared[name]
            try:
                rows = await run_profile(name, workload, matrix, profile, args, output)
                return name, profile, rows, None
            except (OSError, ValueError, RuntimeError) as error:
                return name, profile, None, error

    # With multiple slots, start one profile across datasets before filling
    # spare slots with additional profiles from the same dataset.
    if args.parallel == 1:
        schedule = [(name, profile) for name in cases for profile in profiles]
    else:
        schedule = [(name, profile) for profile in profiles for name in cases]

    async with asyncio.TaskGroup() as workers:
        tasks = [workers.create_task(measure(name, profile)) for name, profile in schedule]
        for task in asyncio.as_completed(tasks):
            name, profile, rows, error = await task
            if error is not None:
                record_failure(name, profile, error)
            if rows is None:
                continue

            workload, matrix, details = prepared[name]
            case_rows = measurements[name]
            case_rows[profile] = rows
            writer, stream = raw[workload]
            writer.writerows({"profile": profile, **row} for row in rows)
            stream.flush()
            manifest["completed_profiles"].setdefault(name, []).append(profile)

            if "baseline" in case_rows:
                for candidate in candidates if profile == "baseline" else (profile,):
                    if candidate not in case_rows:
                        continue
                    try:
                        pair = summarize(name, workload, candidate, details["matrix_value_scale"],
                                         case_rows["baseline"], case_rows[candidate])
                    except (ValueError, RuntimeError) as error:
                        record_failure(name, candidate, error)
                        continue
                    summary_csv.writerow(pair)
                    print(f"{name} ({candidate}): {pair['recurring_speedup']:.3f}x recurring speedup",
                          flush=True)

            if len(case_rows) == len(profiles) and name not in failures:
                manifest["completed_cases"][name] = details
                if matrix.parent == scratch:
                    matrix.unlink()
            write_manifest(manifest_path, manifest)

    if failures:
        count = sum(len(case_failures) for case_failures in failures.values())
        raise RuntimeError(f"{count} benchmark failures. See {manifest_path} and {output / 'logs'}")


def main():
    args, inputs, cases = parse_args()
    if args.list:
        print(*cases, sep="\n")
        return
    candidates = list(INDIVIDUAL) if args.individual else list(dict.fromkeys(args.profile or ["combined"]))
    if args.output_dir:
        output = args.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=True)
        # Creating this directory also prevents a concurrent run from claiming the same output.
        if any(output.iterdir()):
            raise ValueError(f"Output directory must be empty: {output}")
    else:
        parent = ROOT / "results/real_sparse"
        parent.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=parent))
    (output / "logs").mkdir()
    print(f"Writing results to {output}", flush=True)
    if not args.skip_build:
        gtest = os.environ.get("SPMV_GTEST_ROOT")
        command = ["scons", "-j", str(args.jobs), "NO_STORAGE=0", "NO_LIBRARY=1", "sim"]
        if gtest:
            command.append(f"GTEST_ROOT={gtest}")
        build_log = output / "logs/build.log"
        with build_log.open("w") as log:
            build = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if build.returncode:
            raise RuntimeError(f"Simulator build failed. See {build_log}")

    manifest = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "sim_sha256": sha256(ROOT / "sim"),
        "device_config_sha256": sha256(ROOT / "ini/HBM2_samsung_2M_16B_x64.ini"),
        "system_configs": {workload: {"path": config, "sha256": sha256(ROOT / config)}
                           for workload, config in CONFIGS.items()},
        "profiles": {name: PROFILES[name] for name in ("baseline", *candidates)},
        "requested_cases": cases,
        "pagerank_iterations": args.iterations,
        "parallel_processes": args.parallel,
        "pagerank_accumulator": "FP32",
        "spmv_accumulator": "FP16",
        "mac_latency_cycles": 1,
        "host_storage_index": True,
        "completed_profiles": {},
        "completed_cases": {},
        "failures": {},
    }
    manifest_path = output / "manifest.json"
    write_manifest(manifest_path, manifest)
    with (output / "comparison.csv").open("w", newline="") as summary, \
         (output / "spmv.csv").open("w", newline="") as spmv, \
         (output / "pagerank.csv").open("w", newline="") as pagerank, \
         tempfile.TemporaryDirectory(prefix="pim-real-sparse-") as scratch:
        # Line buffering makes each comparison available while other runs continue.
        summary.reconfigure(line_buffering=True)
        summary_csv = csv.DictWriter(summary, SUMMARY_FIELDS)
        summary_csv.writeheader()
        raw = {}
        for workload, stream, fields in (("SpMV", spmv, SPMV_FIELDS), ("PageRank", pagerank, PAGERANK_FIELDS)):
            writer = csv.DictWriter(stream, ["profile", *fields])
            raw[workload] = (writer, stream)
            writer.writeheader()
            stream.flush()
        summary.flush()

        asyncio.run(benchmark_cases(cases, inputs, candidates, args, output, Path(scratch),
                                    manifest, summary_csv, raw))
    print(f"Paired comparison: {output / 'comparison.csv'}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        print("Benchmark run interrupted. Completed measurements are saved.", file=sys.stderr)
        sys.exit(130)
