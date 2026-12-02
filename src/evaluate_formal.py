"""Evaluate all paper baselines and the shared-timeline exploration."""
from collections import defaultdict
import csv
from pathlib import Path
import time

from ignite.metrics import SSIM
import numpy as np
from sklearn.metrics import f1_score
import torch

from formal_reproduction import (
    class_index, deterministic_seed, fit_cnn, forward_sequence, labelled_crops,
    record, save_json,
)
from protocol import LABELS, PAPER_RATES, orthogonal_lasso, packet_trace_masks, window_masks


def spectra_from_coefficients(coefficients):
    power = np.fft.fftshift(np.square(np.abs(coefficients)).sum(axis=1), axes=-1)
    shifted = power - power.min(axis=1, keepdims=True)
    return (shifted / (shifted.max(axis=1, keepdims=True) + 1e-8)).astype(np.float32)


def iht_spectrum(chunks, masks, fixed):
    from utils import real_to_complex_vector

    raw = real_to_complex_vector(chunks).astype(np.complex128)
    observations = raw * masks[:, None] * np.hanning(masks.shape[1])
    spectrum = np.zeros_like(observations)
    remaining = np.flatnonzero(masks.any(axis=1))
    masked = masks[:, None]
    ambiguous = np.zeros(len(masks), dtype=bool)
    for _ in range(1 if fixed else 300):
        if not len(remaining):
            break
        previous = spectrum[remaining]
        error = observations[remaining] - masked[remaining] * np.fft.ifft(previous, norm="ortho")
        step = previous + np.fft.fft(error, norm="ortho")
        magnitude = np.abs(step)
        ranking = np.argpartition(magnitude, -5, axis=-1)
        remove, retain = ranking[..., :-5], ranking[..., -5:]
        bottom = np.take_along_axis(magnitude, remove, axis=-1).max(axis=-1)
        top = np.take_along_axis(magnitude, retain, axis=-1).min(axis=-1)
        tied = np.any((top > 1e-12) & (top - bottom <= 1e-11 * np.maximum(top, 1)), axis=1)
        ambiguous[remaining[tied]] = True
        np.put_along_axis(step, remove, 0, axis=-1)
        spectrum[remaining] = step
        converged = np.all(
            np.linalg.norm(step - previous, axis=-1) < 0.01 * np.linalg.norm(step, axis=-1),
            axis=1)
        remaining = remaining[~(converged | tied)]
    if ambiguous.any():
        from md_extraction.sparsity_based import iht, partial_fourier

        dictionary = partial_fourier(masks.shape[1], np.arange(masks.shape[1]))
        for index in np.flatnonzero(ambiguous):
            active = masks[index]
            retained = dictionary[active]
            repeated = np.broadcast_to(retained, (raw.shape[1], *retained.shape))
            spectrum[index] = iht(repeated, observations[index][:, active], fixed, n_iters=1)[..., 0]
    return spectra_from_coefficients(spectrum)


def lasso_and_omp(chunks, masks, include_omp=True):
    from md_extraction.sparsity_based import partial_fourier
    from utils import complex_to_real_matrix, real_to_complex_vector

    width = masks.shape[1]
    masked = chunks * np.tile(masks, (1, 2))[:, None]
    fourier = partial_fourier(width, np.arange(width))
    dictionary = complex_to_real_matrix(fourier)
    lasso = orthogonal_lasso(dictionary, masked, penalty=5)
    result = {"LASSO": spectra_from_coefficients(real_to_complex_vector(lasso))[:, ::-1].copy()}
    if include_omp:
        from baselines import omp

        complex_samples = real_to_complex_vector(masked)
        flattened = complex_samples.reshape(-1, width)
        coefficients = np.asarray([omp(fourier, y) if y.any() else np.zeros(width)
                                   for y in flattened]).reshape(complex_samples.shape)
        result["OMP"] = spectra_from_coefficients(coefficients)[:, ::-1].copy()
    return result


def conditions(mode):
    if mode == "paper":
        return [("bernoulli", p, 0, 0) for p in (0.1, 0.3, *PAPER_RATES)]
    return [(f"block-{run}", p, run, seed) for p in (0.75, 0.9)
            for run in (1, 4, 16, 32) for seed in (17, 52, 83)]


def crop_predictions(cnn, spectrum, device):
    crops = labelled_crops(spectrum, 200)
    if not crops:
        return []
    batch = torch.as_tensor(np.stack(crops), device=device).float()[:, None]
    return cnn(batch).argmax(1).cpu().tolist()


def write_table(destination, rows):
    temporary = destination.with_suffix(".tmp")
    with temporary.open("w", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(destination)


def summarize(measures, predictions):
    groups = defaultdict(list)
    for row in measures:
        key = row["pattern"], row["missing"], row["seed"], row["method"]
        groups[key].append(row)
    classified = defaultdict(list)
    for row in predictions:
        key = row["pattern"], row["missing"], row["seed"], row["method"], row["cnn"]
        classified[key].append(row)
    metrics = []
    for (pattern, rate, seed, method), rows in groups.items():
        rmse = np.array([r["rmse"] for r in rows])
        ssim = np.array([r["ssim"] for r in rows])
        metrics.append(dict(pattern=pattern, missing=rate, seed=seed, method=method,
                            sequences=len(rows), rmse=rmse.mean(),
                            rmse_sem=rmse.std(ddof=1) / np.sqrt(len(rows)) if len(rows) > 1 else "",
                            ssim=ssim.mean(),
                            ssim_sem=ssim.std(ddof=1) / np.sqrt(len(rows)) if len(rows) > 1 else "",
                            achieved_missing=np.mean([r["achieved_missing"] for r in rows]),
                            empty_windows=np.mean([r["empty_windows"] for r in rows])))
    f1 = []
    for (pattern, rate, seed, method, cnn), rows in classified.items():
        actual = [r["actual"] for r in rows]
        predicted = [r["predicted"] for r in rows]
        f1.append(dict(pattern=pattern, missing=rate, seed=seed, method=method, cnn=cnn,
                       crops=len(rows),
                       macro=f1_score(actual, predicted, labels=LABELS, average="macro", zero_division=0),
                       weighted=f1_score(actual, predicted, labels=LABELS, average="weighted", zero_division=0),
                       micro=f1_score(actual, predicted, labels=LABELS, average="micro", zero_division=0),
                       **dict(zip(LABELS, f1_score(actual, predicted, labels=LABELS,
                                                  average=None, zero_division=0)))))
    return metrics, f1


def evaluate(args, split, configs, device):
    from models import init_model

    root = args.output / f"eval-{args.eval_mode}"
    root.mkdir(exist_ok=True)
    signature = {"models": sorted(configs), "seed": args.seed, "mode": args.eval_mode,
                 "implementation": 2}
    descriptor = root / "cache-settings.json"
    if descriptor.exists():
        import json
        if json.loads(descriptor.read_text()) != signature:
            raise ValueError("Use a new output directory for a different evaluation configuration")
    save_json(descriptor, signature)
    models = {}
    ablations = {}
    for name, config in configs.items():
        model = init_model(config).to(device)
        model.load_state_dict(torch.load(args.output / f"{name}.pt", map_location=device, weights_only=True))
        model.eval()
        if args.eval_mode == "paper" and name in ("STAR_final", "DUST", "DUST_V2"):
            models[name] = model
        elif args.eval_mode == "paper" and name != "STAR_burst16":
            ablations[name] = model
        elif args.eval_mode == "exploration" and name in ("STAR_final", "STAR_burst16"):
            models[name] = model
    cnns = {}
    if not args.without_cnn:
        for registered in (True, False) if args.with_release_cnn else (True,):
            label = "registered" if registered else "release"
            cnns[label] = fit_cnn(args.corpus, split, args.output, device, args.seed,
                                   args.cnn_epochs, registered)
    measure = []
    classified = []
    configs_for_conditions = conditions(args.eval_mode)
    example = next((name for name in split["test"] if "HANDS_" in name), split["test"][0])
    for index, name in enumerate(split["test"], 1):
        cache = root / f"seq-{Path(name).stem}.npz"
        chunks, unused, target = record(args.corpus, name)
        if not cache.exists():
            staged = {}
            for pattern, rate, run, seed in configs_for_conditions:
                seed_for_seq = deterministic_seed(name, seed + 7200)
                width = target.shape[1]
                masks = (window_masks(len(chunks), width, rate, seed_for_seq) if run == 0
                         else packet_trace_masks(len(chunks), width, width // 2, rate, seed_for_seq, run))
                stem = f"{pattern}__{rate}__{seed}__"
                staged[stem + "masks"] = masks
                predictions = {"IHT": iht_spectrum(chunks, masks, fixed=False)}
                if run == 0:
                    predictions["IHT 1 iter"] = iht_spectrum(chunks, masks, fixed=True)
                    predictions.update(lasso_and_omp(chunks, masks))
                learned = models | (ablations if rate in PAPER_RATES else {})
                with torch.inference_mode():
                    for method, model in learned.items():
                        predictions[method] = forward_sequence(model, chunks, masks, device,
                            configs[method]["N_PAST_WINDOWS"]).cpu().numpy()
                for method, spectrum in predictions.items():
                    staged[stem + method] = spectrum
            temp = cache.with_suffix(".part.npz")
            np.savez_compressed(temp, **staged)
            temp.replace(cache)
        group_truth = LABELS[class_index(name)]
        all_pred = [("complete", 0., 0, "Full IHT", target)]
        with np.load(cache, allow_pickle=False) as saved:
            for key in saved.files:
                pattern, rate, seed, method = key.split("__")
                if method == "masks":
                    continue
                masks = saved[f"{pattern}__{rate}__{seed}__masks"]
                prediction = saved[key]
                if len(target) > 5:
                    ssim = SSIM(data_range=1.0)
                    ssim.update((torch.from_numpy(prediction)[None, None], torch.from_numpy(target)[None, None]))
                    measure.append(dict(file=name, pattern=pattern, missing=float(rate), seed=int(seed),
                        method=method, rmse=float(np.sqrt(np.mean((prediction - target) ** 2))),
                        ssim=float(ssim.compute()), empty_windows=(masks.sum(1) == 0).mean(),
                        achieved_missing=1 - masks.mean()))
                if cnns:
                    all_pred.append((pattern, float(rate), int(seed), method, prediction))
        for pattern, rate, seed, method, prediction in all_pred:
            with torch.inference_mode():
                for cnn_key, cnn in cnns.items():
                    for crop, predicted in enumerate(crop_predictions(cnn, prediction, device)):
                        classified.append(dict(file=name, crop=crop, pattern=pattern, missing=rate,
                            seed=seed, method=method, cnn=cnn_key, actual=group_truth,
                            predicted=LABELS[predicted]))
        print(f"{args.eval_mode} evaluation {index}/{len(split['test'])}: {name}", flush=True)
    metrics, f1 = summarize(measure, classified)
    write_table(root / "sequence-metrics.csv", measure)
    write_table(root / "metrics.csv", metrics)
    if classified:
        write_table(root / "crop-predictions.csv", classified)
        write_table(root / "f1.csv", f1)
    save_json(root / "summary.json", dict(mode=args.eval_mode, example=example,
        aggregate_records=len(metrics), crop_metric_records=len(f1),
        evaluated_test_sequences=len(split["test"])))
