"""Export source-traceable figures and paired error strata from STAR results."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from prepare_corpus import output_file

SAMPLE_INTERVAL = 0.00027
WINDOW_SHIFT = 32
MODELS = (
    ("STAR_final", "STAR (6 windows)"), ("Ablation_1Window", "1 history window"),
    ("Ablation_3Windows", "3 history windows"), ("Ablation_9Windows", "9 history windows"),
    ("Ablation_NoAtt", "No attention"), ("Ablation_LearnS", "Learned S"),
    ("Ablation_OnlyAdd", "Additive only"), ("Ablation_OnlyMult", "Multiplicative only"),
)
BINS = (("0", 0, 0), ("1–3", 1, 3), ("4–7", 4, 7), ("8–15", 8, 15), ("16+", 16, np.inf))
BLUE, ORANGE, GRAY = "#216691", "#A44729", "#5D6873"


def rows(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def save_figure(figure, directory, name):
    figure.savefig(directory / f"{name}.pdf", facecolor="white")
    figure.savefig(directory / f"{name}.png", facecolor="white", dpi=235)
    plt.close(figure)


def clean_axis(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="x", color="#DBE2E8", linewidth=.75, zorder=0)
    axis.set_axisbelow(True)


def observation_deltas(target, standard, mixed, mask):
    if target.shape != standard.shape or target.shape != mixed.shape or len(target) != len(mask):
        raise ValueError("Spectra must have matching shapes and the mask must cover the same windows")
    standard_rmse = np.sqrt(np.square(standard - target).mean(axis=1))
    mixed_rmse = np.sqrt(np.square(mixed - target).mean(axis=1))
    difference = mixed_rmse - standard_rmse
    observations = mask.sum(axis=1)
    result = {}
    for label, low, high in BINS:
        selected = difference[(observations >= low) & (observations <= high)]
        if len(selected):
            result[label] = (float(selected.mean()), len(selected))
    return result


def plot_ablation(run, output, label):
    source = run / "eval-paper/metrics.csv"
    entries = {r["method"]: r for r in rows(source)
               if r["pattern"] == "bernoulli" and float(r["missing"]) == .9}
    displayed = [(key, name) for key, name in MODELS if key in entries]
    if len(displayed) < 2:
        return None
    figure, axes = plt.subplots(1, 2, figsize=(8.9, 4.1), sharey=True, layout="constrained")
    ticks = list(range(len(displayed)))
    for ax, metric, metric_label in zip(axes, ("rmse", "ssim"), ("RMSE (lower is better)", "SSIM (higher is better)")):
        clean_axis(ax)
        for y, (key, _) in enumerate(displayed):
            row = entries[key]
            color, marker = (BLUE, "D") if key == "STAR_final" else (GRAY, "o")
            error = float(row[f"{metric}_sem"]) if row[f"{metric}_sem"] else None
            ax.errorbar(float(row[metric]), y, xerr=error, color=color,
                        fmt=marker, capsize=3, markersize=5)
        ax.set_xlabel(metric_label)
    axes[0].set_yticks(ticks, [name for _, name in displayed])
    axes[0].invert_yaxis()
    counts = sorted({int(entries[key]["sequences"]) for key, _ in displayed})
    n = "–".join(map(str, (counts[0], counts[-1]))) if len(counts) > 1 else str(counts[0])
    figure.suptitle(f"{label} · STAR ablation at 90% nominal missingness\n"
                    f"Sequence mean ± SEM, n = {n}", x=.01, ha="left", fontweight="semibold")
    save_figure(figure, output, "ablation-90")
    return {"source": str(source), "uncertainty": "standard error across test sequences",
            "nominal_missing": .9, "models": [key for key, _ in displayed], "scope": label}


def plot_spectra(run, corpus, output, label):
    evaluation = run / "eval-paper"
    summary = json.loads((evaluation / "summary.json").read_text())
    relative = summary["example"]
    feature = output_file(corpus, relative)
    cache = evaluation / f"seq-{Path(relative).stem}.npz"
    with np.load(feature, allow_pickle=False) as values:
        reference = values["target"]
    methods = [("Full IHT reference", reference)]
    with np.load(cache, allow_pickle=False) as predictions:
        for name, title in (("STAR_final", "STAR"), ("DUST", "DUST"),
                            ("DUST_V2", "DUST-V2"), ("IHT", "IHT"),
                            ("IHT 1 iter", "IHT (1 step)"), ("OMP", "OMP"), ("LASSO", "LASSO")):
            methods.append((title, predictions[f"bernoulli__0.9__0__{name}"]))
        mask = predictions["bernoulli__0.9__0__masks"]
    observed = float(1 - mask.mean())
    width = reference.shape[1]
    frequency = np.fft.fftshift(np.fft.fftfreq(width, SAMPLE_INTERVAL))
    step = WINDOW_SHIFT * SAMPLE_INTERVAL
    dy = (frequency[1] - frequency[0]) / 2
    extent = (-step / 2, (len(reference) - .5) * step, frequency[0] - dy, frequency[-1] + dy)
    figure, axes = plt.subplots(2, 4, figsize=(11.5, 5.05), sharex=True, sharey=True, layout="constrained")
    for ax, (name, values) in zip(axes.flat, methods):
        plotted = ax.imshow(values.T, extent=extent, origin="lower", aspect="auto",
                            interpolation="nearest", cmap="magma", vmin=0, vmax=1)
        ax.set_title(name, loc="left", fontsize=10)
        ax.axhline(0, color="white", linewidth=.45, alpha=.35)
    figure.supxlabel("Time from first window (s)")
    figure.supylabel("Doppler frequency (Hz)")
    figure.suptitle(f"{label} · {Path(relative).stem} · 90% nominal missingness ({observed:.1%} realized)",
                    x=.03, ha="left", fontweight="semibold")
    figure.colorbar(plotted, ax=axes, label="Window-normalized spectral power", shrink=.88)
    save_figure(figure, output, "spectra-90")
    return {"source": [str(feature), str(cache), str(evaluation / "summary.json")],
            "sequence": relative, "selection": "Evaluator's first test sequence with HANDS label",
            "nominal_missing": .9, "realized_missing": observed, "seed": 0,
            "sample_interval_s": SAMPLE_INTERVAL, "window_shift_samples": WINDOW_SHIFT,
            "color_limits": [0, 1], "scope": label}


def plot_room(room, output, label):
    metrics_path, f1_path = room / "metrics.csv", room / "f1.csv"
    reconstruction = {r["room"]: r for r in rows(metrics_path) if r["method"] == "STAR 90%"}
    classification = {(r["room"], r["cnn"], r["method"]): r for r in rows(f1_path)}
    figure, axes = plt.subplots(1, 3, figsize=(11.0, 3.65), width_ratios=(1, 1, 1.65), layout="constrained")
    room_ids = ("training", "unseen")
    for ax, key, name in zip(axes, ("rmse", "ssim"), ("RMSE", "SSIM")):
        clean_axis(ax)
        for y, room_id in enumerate(room_ids):
            row = reconstruction[room_id]
            ax.errorbar(float(row[key]), y, xerr=float(row[f"{key}_sem"]), fmt=("o", "s")[y],
                        color=(BLUE, ORANGE)[y], capsize=3)
        ax.set_yticks(range(2), [f"{name}\n{reconstruction[r]['trials']} trials"
                      for r, name in zip(room_ids, ("Seen", "Unseen"))])
        ax.set_ylim(1.45, -.45)
        ax.set_xlabel(name)
        ax.set_title(f"STAR reconstruction · {name}", loc="left", fontsize=10)
    ax = axes[2]
    clean_axis(ax)
    groups = (("training", "DISC trained", "Seen · DISC CNN"),
              ("unseen", "DISC trained", "Unseen · DISC CNN"),
              ("unseen", "seen room trained", "Unseen · seen-room CNN"))
    for i, (room_id, cnn, _) in enumerate(groups):
        for shift, method, color, hatch in ((-.15, "Full IHT", GRAY, "//"),
                                             (.15, "STAR 90%", BLUE, "")):
            result = classification[room_id, cnn, method]
            ax.barh(i + shift, float(result["micro"]), height=.26, color=color,
                    edgecolor="white", hatch=hatch)
    ax.set_yticks(range(len(groups)), [name for _, _, name in groups])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Activity micro-F1 (crop-level)")
    ax.set_title("Activity classification", loc="left", fontsize=10)
    ax.legend(handles=[Patch(facecolor=GRAY, hatch="//", label="Full IHT"),
                       Patch(facecolor=BLUE, label="STAR (90%)")], frameon=False, loc="best")
    figure.suptitle(f"{label} · Cross-room transfer · reconstruction error bars show trial SEM",
                    x=.02, ha="left", fontweight="semibold")
    save_figure(figure, output, "cross-room")
    return {"source": [str(metrics_path), str(f1_path)],
            "uncertainty": "standard error over trial means", "scope": label}


def plot_observations(run, corpus, output, label):
    evaluation = run / "eval-exploration"
    split_path = run / "split.json"
    files = json.loads(split_path.read_text())["test"]
    by_sequence = defaultdict(list)
    rate, pattern = .9, "block-16"
    conditions = {(r["pattern"], float(r["missing"]), int(r["seed"]))
                  for r in rows(evaluation / "metrics.csv")}
    seeds = sorted(seed for name, missing, seed in conditions if name == pattern and missing == rate)
    for relative in files:
        cache = evaluation / f"seq-{Path(relative).stem}.npz"
        with np.load(output_file(corpus, relative), allow_pickle=False) as features:
            target = features["target"]
        with np.load(cache, allow_pickle=False) as predictions:
            for seed in seeds:
                prefix = f"{pattern}__{rate}__{seed}__"
                deltas = observation_deltas(target, predictions[prefix + "STAR_final"],
                    predictions[prefix + "STAR_burst16"], predictions[prefix + "masks"])
                for name, (delta, count) in deltas.items():
                    by_sequence[relative, name].append((delta, count))
    detail = [dict(sequence=seq, bin=category, mean_delta=float(np.mean([value for value, _ in replicates])),
                   seeds=len(replicates), window_seed_pairs=sum(count for _, count in replicates))
              for (seq, category), replicates in by_sequence.items()]
    output_file_path = output / "observation-strata.csv"
    with output_file_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(detail[0]))
        writer.writeheader()
        writer.writerows(detail)
    groups = [(name, [item["mean_delta"] for item in detail if item["bin"] == name]) for name, *_ in BINS]
    figure, ax = plt.subplots(figsize=(7.2, 4.05), layout="constrained")
    rng = np.random.default_rng(231)
    for i, (name, values) in enumerate(groups):
        if not values:
            continue
        ax.scatter(i + rng.uniform(-.13, .13, len(values)), values, color=GRAY, alpha=.44, s=16, zorder=2)
        ax.scatter(i, np.mean(values), color=BLUE, marker="D", s=42, zorder=3)
    ax.axhline(0, color="#333333", linestyle=":", linewidth=1)
    ax.set_xticks(range(len(groups)), [f"{name}\nn = {len(values)}" for name, values in groups])
    ax.set_xlabel("Observed CIR samples per 64-point window")
    ax.set_ylabel("Window RMSE change\nBurst-trained STAR − standard STAR")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"{label} · 90% missingness, 16-packet blocks\n"
                 "Dots show sequence means. Diamonds show group means",
                 loc="left", fontweight="semibold")
    save_figure(figure, output, "observation-strata")
    return {"source": [str(split_path), str(evaluation)], "table": str(output_file_path),
            "nominal_missing": rate, "block": 16, "seeds": seeds,
            "estimator": "mean window-wise paired RMSE change per sequence, first averaged within each mask seed",
            "scope": label}


def empty_window_strata(mask, history):
    no_indices = np.array([], dtype=int)
    if len(mask) <= history:
        return {"observed history": no_indices, "empty history": no_indices}
    rolling = np.lib.stride_tricks.sliding_window_view(mask.any(axis=1), history + 1)
    empty = ~rolling[:, -1]
    observed_history = rolling[:, :-1].any(axis=1)
    return {"observed history": np.flatnonzero(empty & observed_history) + history,
            "empty history": np.flatnonzero(empty & ~observed_history) + history}


def use_gap_prior(spectrum, mask, history, prior):
    output = spectrum.copy()
    output[empty_window_strata(mask, history)["empty history"]] = prior
    return output


def training_mean_profile(corpus, names):
    total = 0
    windows = 0
    for name in names:
        with np.load(output_file(corpus, name), allow_pickle=False) as data:
            spectra = data["target"]
            total += spectra.sum(axis=0, dtype=np.float64)
            windows += len(spectra)
    return total / windows


def plot_gap_history(run, corpus, output, label, seeds):
    split_path = run / "split.json"
    split = json.loads(split_path.read_text())
    evaluation = run / "eval-exploration"
    model_ids = ("STAR_final", "STAR_burst16")
    label_for = dict(zip(model_ids, ("Standard STAR", "Burst-trained STAR")))
    model_histories = {json.loads((run / f"{model}.json").read_text())["config"]["N_PAST_WINDOWS"]
                       for model in model_ids}
    if len(model_histories) != 1:
        raise ValueError("The two STAR models must use the same history for this comparison")
    history = model_histories.pop()
    training_profile = training_mean_profile(corpus, split["train"])
    data_by_sequence = defaultdict(list)
    fixed_profiles = {}
    variation = defaultdict(float)
    for name in split["test"]:
        with np.load(output_file(corpus, name), allow_pickle=False) as features:
            target = features["target"]
        with np.load(evaluation / f"seq-{Path(name).stem}.npz", allow_pickle=False) as predictions:
            for seed in seeds:
                prefix = f"block-16__0.9__{seed}__"
                mask = predictions[prefix + "masks"]
                spectra = {key: predictions[prefix + key] for key in model_ids}
                spectra["training mean"] = np.broadcast_to(training_profile, target.shape)
                for group, indices in empty_window_strata(mask, history).items():
                    if not len(indices):
                        continue
                    for key, estimate in spectra.items():
                        observed = estimate[indices]
                        error = np.sqrt(np.square(observed - target[indices]).mean(axis=1))
                        data_by_sequence[name, group, key].append((float(error.mean()), len(indices)))
                        if group == "empty history" and key in model_ids:
                            if key not in fixed_profiles:
                                fixed_profiles[key] = observed[0].copy()
                            deviation = float(np.max(np.abs(observed - fixed_profiles[key])))
                            variation[key] = max(variation[key], deviation)
    detail = [dict(sequence=name, stratum=group, model=model,
                   rmse=float(np.mean([score for score, _ in stats])),
                   window_seed_pairs=sum(count for _, count in stats), seeds=len(stats))
              for (name, group, model), stats in data_by_sequence.items()]
    if not detail:
        return None
    table = output / "gap-history.csv"
    with table.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(detail[0]))
        writer.writeheader()
        writer.writerows(detail)
    figure, axis = plt.subplots(figsize=(7.2, 3.9), layout="constrained")
    rng = np.random.default_rng(322)
    key_names = model_ids + ("training mean",)
    for offset, model, color, marker in zip((-.22, 0, .22), key_names, (GRAY, BLUE, ORANGE), ("o", "D", "s")):
        for x, group in enumerate(("observed history", "empty history")):
            scores = [row["rmse"] for row in detail if row["stratum"] == group and row["model"] == model]
            if scores:
                axis.scatter(x + offset + rng.uniform(-.055, .055, len(scores)), scores,
                             color=color, marker=marker, alpha=.29, s=17)
                axis.scatter(x + offset, np.mean(scores), color=color, edgecolor="white",
                             marker=marker, s=90, zorder=3)
        axis.scatter([], [], color=color, marker=marker,
                     label=label_for.get(model, "Training-spectrum mean"))
    axis.set_xticks((0, 1), ("At least one observation\nin history", "No observations\nin history"))
    axis.set_xlim(-.5, 1.5)
    axis.set_ylabel("RMSE per empty current window")
    axis.set_xlabel(f"Availability in previous {history} windows")
    axis.set_title(f"{label} · Zero observations in the current window\n"
                   "90% nominal missingness, 16-packet blocks", loc="left", fontweight="semibold")
    axis.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.23), ncols=3, fontsize=8)
    axis.spines[["top", "right"]].set_visible(False)
    save_figure(figure, output, "gap-history")
    return {"source": [str(split_path), str(evaluation)], "table": str(table), "scope": label,
            "baseline": "Per-Doppler-bin arithmetic mean of Full-IHT reference windows in training only",
            "history_windows": history, "nominal_missing": .9, "block": 16, "seeds": seeds,
            "empty_history_max_spectral_deviation": dict(variation)}


def evaluate_gap_prior(run, corpus, output, history, seeds):
    from evaluate_formal import crop_predictions, write_table
    from formal_reproduction import PaperCNN, class_index
    from ignite.metrics import SSIM
    import torch

    checkpoint = run / "cnn-registered.pt"
    if not checkpoint.is_file():
        return None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cnn = PaperCNN(device=device, registered=True).to(device)
    cnn.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    cnn.eval()
    evaluation = run / "eval-exploration"
    split = json.loads((run / "split.json").read_text())
    profile = training_mean_profile(corpus, split["train"])
    measures = []
    with torch.inference_mode():
        for relative in split["test"]:
            with np.load(output_file(corpus, relative), allow_pickle=False) as features:
                target = features["target"].astype(np.float32)
            with np.load(evaluation / f"seq-{Path(relative).stem}.npz", allow_pickle=False) as predictions:
                for seed in seeds:
                    prefix = f"block-16__0.9__{seed}__"
                    mask = predictions[prefix + "masks"]
                    standard, mixed = (predictions[prefix + key] for key in ("STAR_final", "STAR_burst16"))
                    gated = use_gap_prior(mixed, mask, history, profile)
                    triggered = len(empty_window_strata(mask, history)["empty history"])
                    for model, spectrum in (("STAR_final", standard), ("STAR_burst16", mixed),
                                            ("STAR_burst16 + gap prior", gated)):
                        predicted = crop_predictions(cnn, spectrum, device)
                        correct = sum(value == class_index(relative) for value in predicted)
                        ssim = ""
                        if len(target) > 5:
                            metric = SSIM(data_range=1.0)
                            metric.update((torch.from_numpy(spectrum)[None, None],
                                           torch.from_numpy(target)[None, None]))
                            ssim = metric.compute()
                        measures.append(dict(sequence=relative, seed=seed, model=model,
                            rmse=float(np.sqrt(np.square(spectrum - target).mean())), ssim=ssim,
                            crop_correct=correct, crop_count=len(predicted),
                            replaced_windows=triggered if model.endswith("prior") else 0))
    write_table(output / "gap-prior-per-sequence.csv", measures)
    estimates = []
    conditions = defaultdict(list)
    for row in measures:
        conditions[row["model"], row["seed"]].append(row)
    for (method, seed), records in conditions.items():
        crops = sum(row["crop_count"] for row in records)
        ssim_values = [row["ssim"] for row in records if row["ssim"] != ""]
        estimates.append(dict(model=method, seed=seed, sequences=len(records),
            rmse=float(np.mean([row["rmse"] for row in records])),
            ssim=float(np.mean(ssim_values)) if ssim_values else "", crops=crops,
            micro_f1=sum(row["crop_correct"] for row in records) / crops if crops else "",
            replaced_windows=sum(row["replaced_windows"] for row in records)))
    summary = output / "gap-prior-summary.csv"
    write_table(summary, estimates)
    return {"table": str(summary), "classifier": str(checkpoint), "source": str(evaluation),
            "nominal_missing": .9, "block": 16, "seeds": seeds, "history_windows": history,
            "trigger": "zero observations in the current and all preceding history windows"}


def make_figures(run, corpus, room=None, ablation_run=None):
    output = run / "analysis" / "evidence"
    output.mkdir(exist_ok=True, parents=True)
    label = "Full DISC release" if (run / "dataset-audit.json").is_file() else "Pilot"
    ablation_label = "Protocol smoke test" if ablation_run and ablation_run != run else label
    provenance = {"ablation": plot_ablation(ablation_run or run, output, ablation_label),
                  "spectra": plot_spectra(run, corpus, output, label)}
    if room:
        provenance["cross_room"] = plot_room(room, output, label)
    if (run / "eval-exploration/metrics.csv").is_file():
        provenance["strata"] = plot_observations(run, corpus, output, label)
        provenance["gap_history"] = plot_gap_history(run, corpus, output, label,
                                                       provenance["strata"]["seeds"])
        gap = provenance["gap_history"]
        if gap:
            provenance["gap_prior"] = evaluate_gap_prior(
                run, corpus, output, gap["history_windows"], gap["seeds"])
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--cross-room", type=Path)
    parser.add_argument("--ablation-run", type=Path)
    args = parser.parse_args()
    make_figures(args.run.resolve(), args.corpus.resolve(),
                 args.cross_room.resolve() if args.cross_room else None,
                 args.ablation_run.resolve() if args.ablation_run else None)
