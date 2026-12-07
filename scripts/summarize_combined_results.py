#!/usr/bin/env python3
"""Rank matched configurations; per-case winners are diagnostic, not free dispatch."""
import csv
import math
import sys
from pathlib import Path

CONFIG = ("mapping", "control", "gather", "scheduler")
CASE = ("group", "name", "pattern", "case_format", "execution_format", "precision",
        "system_config", "rows", "cols", "nnz", "seed", "mac_latency_cycles", "energy_model")
BASELINE = ("round-robin", "lockstep", "off", "baseline")


def summarize(source, prefix):
    cases = {}
    with open(source, newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in CASE)
            config = tuple(row[k] for k in CONFIG)
            bucket = cases.setdefault(key, {})
            if config in bucket:
                raise ValueError("Duplicate configuration for " + row["name"])
            if int(row["useful_macs"]) != int(row["nnz"]):
                raise ValueError("Incomplete arithmetic for " + row["name"])
            bucket[config] = row
    if not cases:
        raise ValueError("No cases")
    configs = set(next(iter(cases.values())))
    if BASELINE not in configs:
        raise ValueError("Sweep must include round-robin/lockstep/gather-off/baseline scheduler")
    for key, bucket in cases.items():
        if set(bucket) != configs:
            raise ValueError("Configurations differ across cases: " + key[1])
        # Within one placement, control, gather and scheduling must retain all
        # vector MACs. Different placements legitimately change padding work.
        work = {}
        for config, row in bucket.items():
            group = config[0]
            events = (row["vector_macs"], row["lane_macs"], row["useful_macs"])
            if group in work and work[group] != events:
                raise ValueError("Work differs between gather/scheduler settings")
            work[group] = events
    records = []
    for config in sorted(configs):
        speedups, energy_ratios, power_ratios = [], [], []
        total_cycles = 0
        for bucket in cases.values():
            baseline, row = bucket[BASELINE], bucket[config]
            speedups.append(float(baseline["cycles"]) / float(row["cycles"]))
            energy_ratios.append(float(row["estimated_total_energy_pj"]) / float(baseline["estimated_total_energy_pj"]))
            power_ratios.append(float(row["estimated_average_power_mw"]) / float(baseline["estimated_average_power_mw"]))
            total_cycles += int(row["cycles"])
        geometric = lambda values: math.exp(sum(math.log(v) for v in values) / len(values))
        records.append((*config, len(cases), geometric(speedups), min(speedups), max(speedups),
                        total_cycles, 100*(1-geometric(energy_ratios)), 100*(1-geometric(power_ratios))))
    records.sort(key=lambda r: (-r[5], r[8]))
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    with open(prefix + ".ranking.csv", "w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow((*CONFIG, "cases", "geomean_speedup", "min_speedup", "max_speedup", "total_cycles",
                         "estimated_geomean_energy_reduction_pct", "estimated_geomean_power_reduction_pct"))
        writer.writerows(records)
    with open(prefix + ".winners.csv", "w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("group", "name", *CONFIG, "cycles", "baseline_cycles", "speedup",
                         "estimated_energy_reduction_pct"))
        for key, bucket in cases.items():
            config, best = min(bucket.items(), key=lambda item: int(item[1]["cycles"]))
            baseline = bucket[BASELINE]
            writer.writerow((key[0], key[1], *config, best["cycles"], baseline["cycles"],
                             float(baseline["cycles"])/float(best["cycles"]),
                             100*(1-float(best["estimated_total_energy_pj"])/float(baseline["estimated_total_energy_pj"]))))
    with open(prefix + ".pareto.csv", "w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow((*CONFIG, "geomean_speedup", "estimated_geomean_energy_reduction_pct"))
        for candidate in records:
            dominated = any(other[5] >= candidate[5] and other[9] >= candidate[9] and
                            (other[5] > candidate[5] or other[9] > candidate[9]) for other in records)
            if not dominated:
                writer.writerow((*candidate[:4], candidate[5], candidate[9]))
    recommended = tuple(records[0][:4])
    with open(prefix + ".recommended.csv", "w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("group", "name", *CONFIG, "baseline_cycles", "recommended_cycles", "speedup",
                         "estimated_energy_reduction_pct", "estimated_power_reduction_pct"))
        for key, bucket in cases.items():
            baseline, row = bucket[BASELINE], bucket[recommended]
            writer.writerow((key[0], key[1], *recommended, baseline["cycles"], row["cycles"],
                             float(baseline["cycles"])/float(row["cycles"]),
                             100*(1-float(row["estimated_total_energy_pj"])/float(baseline["estimated_total_energy_pj"])),
                             100*(1-float(row["estimated_average_power_mw"])/float(baseline["estimated_average_power_mw"]))))
    print("Best tested fixed configuration:", "/".join(records[0][:4]))
    print(f"Geometric mean speedup: {records[0][5]:.4f}x across {len(cases)} cases")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: summarize_combined_results.py RESULTS.csv OUTPUT_PREFIX")
    summarize(*sys.argv[1:])
