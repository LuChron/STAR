"""Draw measured reconstruction and classification results."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

STYLES = {
    "IHT 1 iter": ("#737685", ":", "x"),
    "IHT": ("#A95137", "--", "s"),
    "STAR": ("#147A78", "-", "o"),
    "STAR mixed": ("#423C94", "-.", "D"),
}


def plot_spectra(spectra, step, destination):
    ncols = len(spectra)
    fig, axes = plt.subplots(1, ncols, figsize=(3 * ncols + 0.48, 2.8),
                             sharex=True, sharey=True, layout="constrained")
    for ax, (name, data) in zip(axes, spectra.items()):
        cadence = 0.00027
        times = np.arange(len(data)) * step * cadence
        freq = np.fft.fftshift(np.fft.fftfreq(data.shape[1], cadence))
        image = ax.pcolormesh(times, freq, data.T, shading="nearest", cmap="magma",
                              vmin=0, vmax=1, rasterized=True)
        ax.set_title(name, loc="left", fontweight="semibold")
        ax.set_xlabel("Time (s)")
    axes[0].set_ylabel("Doppler frequency (Hz)")
    colorbar = fig.colorbar(image, ax=axes, shrink=0.77, pad=0.015)
    colorbar.set_ticks([0, 0.5, 1])
    fig.savefig(destination, dpi=240, facecolor="white")
    plt.close(fig)


def plot_metrics(rows, destination):
    fig, axes = plt.subplots(2, 3, figsize=(9.8, 5.9), sharex=True, layout="constrained")
    measures = [("rmse", "RMSE (lower is better)"),
                ("ssim", "SSIM (higher is better)"),
                ("macro_f1", "Macro F1 (higher is better)")]
    for row_index, pattern in enumerate(("random", "burst")):
        for col, (measure, title) in enumerate(measures):
            ax = axes[row_index, col]
            for name, (color, style, marker) in STYLES.items():
                matched = sorted((float(row["missing"]), float(row[measure])) for row in rows
                                 if row["method"] == name and row["mask"] == pattern)
                if matched:
                    xs, ys = zip(*matched)
                    ax.plot(xs, ys, label=name, color=color, linestyle=style, marker=marker,
                            lw=1.8, ms=5)
            ax.grid(axis="y", color="#DADEE5", lw=0.6)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xticks([0.5, 0.75, 0.9])
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            if row_index == 0:
                ax.set_title(title, loc="left", fontweight="semibold")
            else:
                ax.set_xlabel("Nominal missing rate")
            if col == 0:
                ax.set_ylabel("Random" if row_index == 0 else "Burst")
            if measure != "rmse":
                ax.set_ylim(-0.03, 1.03)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(destination, dpi=240, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run
    summary = json.loads((run / "run-summary.json").read_text())
    with (run / "metrics.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    spectra = {
        label: np.load(run / f"spectrogram-{key}.npy", allow_pickle=False)
        for key, label in (("reference", "Full IHT reference"), ("IHT", "Sparse IHT"),
                           ("STAR", "STAR"))
    }
    plot_spectra(spectra, summary["config"]["step"], run / "demo-spectrogram.png")
    plot_metrics(rows, run / "metrics.png")


if __name__ == "__main__":
    main()
