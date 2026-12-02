"""Summarize the paired robustness experiment and paper comparison tables."""
import argparse
from collections import defaultdict
import csv
import json
from math import ceil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate_formal import write_table

METHODS = ["STAR_final", "IHT", "IHT 1 iter", "DUST", "DUST_V2", "OMP", "LASSO"]
COLORS = ["#236498", "#A45434", "#8794A0", "#8B66A9", "#577C64", "#67595A", "#202227"]


def read_table(file):
    with file.open(newline="") as handle:
        return list(csv.DictReader(handle))


def comparable_table(run, paper, output):
    rmse = read_table(run / "eval-paper/metrics.csv")
    f1 = read_table(run / "eval-paper/f1.csv")
    micro = {(row["method"], float(row["missing"])): float(row["micro"]) for row in f1
             if row["cnn"] == "registered" and row["pattern"] == "bernoulli"}
    report = []
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained")
    papers = read_table(paper)
    selectors = {"rmse": "RMSE", "ssim": "SSIM", "f1_micro": "Micro-F1"}
    for code, color in zip(METHODS, COLORS):
        sequence = sorted([row for row in rmse if row["method"] == code],
                          key=lambda row: float(row["missing"]))
        for row in sequence:
            point = float(row["missing"])
            report.append(dict(method=code, missing=point, rmse=row["rmse"], ssim=row["ssim"],
                               f1_micro=micro[code, point]))
        for metric, axis in zip(selectors, axes):
            xs = [float(row["missing"]) for row in sequence]
            ys = [micro[code, x] for x in xs] if metric == "f1_micro" else [float(r[metric]) for r in sequence]
            axis.plot([round(100 * x) for x in xs], ys, "o-", color=color, label=code,
                      lw=2.3 if code == "STAR_final" else 1, ms=4)
    for (metric, title), axis in zip(selectors.items(), axes):
        axis.plot([100 * float(r["missing"]) for r in papers], [float(r[metric]) for r in papers],
                  "x--", color="#2C2C2C", label="STAR in paper, Table IV")
        axis.set_title(title)
        axis.set_xlabel("Nominal missing measurements (%)")
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=.20)
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(output / "paper-results.pdf")
    fig.savefig(output / "paper-results.png", dpi=235)
    plt.close(fig)
    write_table(output / "paper-comparison.csv", report)

    parameters = []
    for file in sorted(run.glob("*.json")):
        data = json.loads(file.read_text())
        if "stored_trainable_parameters" not in data:
            continue
        config = data["config"]
        stored = data["stored_trainable_parameters"]
        active = stored
        if config["MODEL_TYPE"] == "LIHT":
            if not config["USE_ATTENTION"]:
                active -= 8256
            elif config["ONLY_ADD"]:
                active -= 4096
            elif config["ONLY_MULT"]:
                active -= 4160
        parameters.append(dict(model=file.stem, parameter_storage=stored, effective_parameters=active,
                               effective_fp32_bytes=active * 4))
    write_table(output / "complexity-parameters.csv", parameters)

    # Section VI-G's reference packet budget, with a declared simplified SC symbol calculation.
    nominal_packet_symbols = 4352 + 512 * ceil(4096 * 8 / (2 * 448 * (13 / 16)))
    overhead = []
    for model in METHODS:
        available = [(rate, f1) for (method, rate), f1 in micro.items()
                     if method == model and f1 >= .75]
        best = max(available, default=None)
        count = ceil(64 * (1 - best[0])) if best else None
        extra = count * 768 if count is not None else None
        ratio = 100 * extra / (10 * nominal_packet_symbols + extra) if extra is not None else None
        overhead.append(dict(method=model, micro_f1_threshold=.75, threshold_met=bool(best),
                             missing_grid_choice=best[0] if best else None,
                             micro_f1=best[1] if best else None, cir_samples_per_window=count,
                             nominal_symbols_per_packet=nominal_packet_symbols, extra_trn_symbols=extra,
                             approximate_symbol_overhead_pct=ratio))
    write_table(output / "communication-overhead.csv", overhead)


def paired_robustness(run, output):
    audit = read_table(run / "eval-exploration/sequence-metrics.csv")
    data = {(r["file"], r["pattern"], float(r["missing"]), int(r["seed"]), r["method"]): r
            for r in audit}
    groups = sorted({(pattern, rate) for _, pattern, rate, _, _ in data},
                    key=lambda item: (item[1], int(item[0].split("-")[-1])))
    results = []
    rng = np.random.default_rng(9027)
    for pattern, rate in groups:
        by_file = defaultdict(list)
        for (file, condition, missing, seed, method), row in data.items():
            if (condition, missing, method) != (pattern, rate, "STAR_burst16"):
                continue
            baseline = data[file, condition, missing, seed, "STAR_final"]
            by_file[file].append([float(row["rmse"]) - float(baseline["rmse"]),
                                  float(row["ssim"]) - float(baseline["ssim"]),
                                  float(row["empty_windows"])])
        subjects = {Path(file).parent.name for file in by_file}
        cluster = defaultdict(list)
        cluster_unit = "subject" if len(subjects) > 1 else "sequence"
        for file, trials in by_file.items():
            unit = Path(file).parent.name if cluster_unit == "subject" else file
            cluster[unit].append(np.mean(trials, axis=0))
        observations = np.stack([np.mean(a, axis=0) for a in cluster.values()])
        bootstrap = observations[rng.integers(len(observations), size=(4000, len(observations)))].mean(1)
        lo, hi = np.percentile(bootstrap, [2.5, 97.5], axis=0)
        mean = observations.mean(0)
        results.append(dict(pattern=pattern, missing=rate, sequences=len(by_file),
                            cluster_unit=cluster_unit, clusters=len(cluster),
                            rmse_delta=mean[0], rmse_lo=lo[0], rmse_hi=hi[0],
                            ssim_delta=mean[1], ssim_lo=lo[1], ssim_hi=hi[1],
                            empty_window_rate=mean[2]))
    write_table(output / "paired-robustness.csv", results)
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.4), layout="constrained")
    for rate, color in zip(sorted({row["missing"] for row in results}), ("#216691", "#B14B42")):
        points = [row for row in results if row["missing"] == rate]
        x = np.arange(len(points))
        for axis, metric in zip(axes, ("rmse", "ssim")):
            mean = np.asarray([r[f"{metric}_delta"] for r in points])
            lo = np.asarray([r[f"{metric}_lo"] for r in points])
            hi = np.asarray([r[f"{metric}_hi"] for r in points])
            axis.errorbar(x, mean, yerr=np.maximum([mean - lo, hi - mean], 0), marker="o",
                          color=color, capsize=3, label=f"{rate:.0%} missing")
            axis.set_xticks(x, [r["pattern"].split("-")[-1] for r in points])
    for axis, metric in zip(axes, ("RMSE", "SSIM")):
        axis.set_xlabel("Packet block size")
        axis.set_ylabel(f"Change in {metric}")
        axis.axhline(0, color="#222222", linewidth=.75, linestyle=":")
        axis.spines[["top", "right"]].set_visible(False)
    axes[1].legend(frameon=False)
    fig.savefig(output / "paired-robustness.pdf")
    fig.savefig(output / "paired-robustness.png", dpi=235)
    plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("--published-star", type=Path)
    cli.add_argument("--cross-room", type=Path)
    args = cli.parse_args()
    output = args.run / "analysis"
    output.mkdir(exist_ok=True)
    if args.published_star:
        comparable_table(args.run, args.published_star, output)
    if (args.run / "eval-exploration/sequence-metrics.csv").is_file():
        paired_robustness(args.run, output)
    if (args.run / "dataset-audit.json").is_file():
        from evidence_figures import make_figures

        project = Path(__file__).resolve().parents[1]
        make_figures(args.run.resolve(), project / "data/disc-zenodo",
                     (args.cross_room or project / "results/cross-room-full").resolve())


if __name__ == "__main__":
    main()
