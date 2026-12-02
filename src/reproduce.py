"""Train and evaluate the authors' STAR and IHT on a sequence-level DISC split."""
import argparse
from collections import deque
import csv
import json
from pathlib import Path
import sys

import numpy as np


LABELS = ("HANDS", "RUNNING", "SITTING", "WALKING")
RATES = (0.50, 0.75, 0.90)


def measurement_masks(windows, width, missing, pattern, seed):
    rng = np.random.default_rng(seed)
    kept = max(3, round(width * (1 - missing)))
    if pattern == "random":
        scores = rng.random((windows, width))
        return scores.argsort(axis=1).argsort(axis=1) < kept
    starts = rng.integers(width, size=(windows, 1))
    return (np.arange(width) - starts) % width < kept


def preprocess(raw, cached, width, step):
    from md_extraction.sparsity_based import mD_spectrum_
    from utils import get_cir

    if cached.exists():
        return
    cir = get_cir(raw, (10, 120))[:, :, 0].copy()
    cir -= cir.mean(axis=1, keepdims=True)
    chunks, iht, target = mD_spectrum_(cir, width, step, n_kept_bins=10)
    if len(target) < 32 or not np.isfinite(target).all():
        raise ValueError(f"Invalid reference for {raw.name}")
    temporary = cached.with_suffix(".part.npz")
    np.savez_compressed(
        temporary, chunks=chunks.astype("complex64"), iht=iht.astype("complex64"),
        target=target.astype("float32")
    )
    temporary.replace(cached)
    print(f"Prepared {raw.name}: {len(target)} windows", flush=True)


def load_records(data, width, step):
    from utils import complex_to_real_vector

    with (data / "manifest.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    cache = data / f"processed-{width}-{step}"
    cache.mkdir(exist_ok=True)
    records = []
    for row in rows:
        name = Path(row["file"])
        cached = cache / name.with_suffix(".npz")
        preprocess(data / "raw" / name, cached, width, step)
        with np.load(cached, allow_pickle=False) as arrays:
            record = dict(
                row, complex=arrays["chunks"], target=arrays["target"],
                chunks=np.clip(complex_to_real_vector(arrays["chunks"]), -150, 150),
                coefficients=complex_to_real_vector(arrays["iht"]),
            )
        records.append(record)
    return {split: [r for r in records if r["split"] == split]
            for split in ("train", "valid", "test")}


def infer(model, record, masks, device, history):
    import torch

    chunks = torch.as_tensor(record["chunks"], device=device)
    masks = torch.as_tensor(np.tile(masks, (1, 2)), device=device)
    with torch.inference_mode():
        past = deque(maxlen=history)
        columns = []
        for chunk, mask in zip(chunks, masks):
            column, coefficients = model(chunk * mask, torch.stack(list(past)) if past else [])
            past.append(coefficients)
            columns.append(column)
        spectrum = torch.stack(columns).cpu().numpy()
    return np.fft.fftshift(spectrum, axes=-1)


def train_star(records, epochs, device, seed, history, mixed):
    import torch
    from models import STAR

    torch.manual_seed(seed)
    model = STAR(1, omega=10, learn_S=False, learn_attention=False,
                 init_W_d_as_fourier=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0002)
    rng = np.random.default_rng(seed)
    best = float("inf")
    checkpoint = None
    logs = []
    for epoch in range(1, epochs + 1):
        model.train()
        totals = []
        for idx in rng.permutation(len(records["train"])):
            record = records["train"][idx]
            chunks = torch.as_tensor(record["chunks"], device=device)
            wanted_z = torch.as_tensor(record["coefficients"], device=device)
            wanted_md = torch.as_tensor(np.fft.ifftshift(record["target"], axes=-1), device=device)
            width = chunks.shape[-1] // 2
            masks = []
            for _ in range(len(chunks)):
                rate = rng.uniform(0, 0.9)
                pattern = "burst" if mixed and rng.random() < 0.5 else "random"
                if pattern == "burst":
                    mask = measurement_masks(1, width, rate, pattern, rng.integers(2**32))[0]
                else:
                    mask = rng.random(width) >= rate
                    if mask.sum() < 3:
                        mask[rng.choice(width, 3, replace=False)] = True
                masks.append(mask)
            mask_tensor = torch.as_tensor(np.tile(masks, (1, 2)), device=device)
            past = deque(maxlen=history)
            sequence_losses = []
            for chunk, mask, z_ref, md_ref in zip(chunks, mask_tensor, wanted_z, wanted_md):
                spectrum, coeff = model(chunk * mask, torch.stack(list(past)) if past else [])
                past.append(coeff.detach())
                loss = 0.9 * (spectrum - md_ref).square().mean() + 0.1 * (coeff - z_ref).square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                sequence_losses.append(loss.detach())
            totals.append(torch.stack(sequence_losses).mean().item())
        model.eval()
        validation = []
        patterns = ("random", "burst") if mixed else ("random",)
        for idx, record in enumerate(records["valid"]):
            target = record["target"]
            for pattern in patterns:
                masks = measurement_masks(*target.shape, 0.75, pattern, 1900 + idx)
                pred = infer(model, record, masks, device, history)
                validation.append(np.sqrt(np.mean((pred - target) ** 2)))
        score = float(np.mean(validation))
        logs.append(dict(epoch=epoch, train_loss=float(np.mean(totals)), validation_rmse=score))
        print(f"{'mixed' if mixed else 'STAR'} epoch {epoch}/{epochs}: "
              f"loss={logs[-1]['train_loss']:.5f}, validation RMSE={score:.5f}", flush=True)
        if score < best:
            best = score
            checkpoint = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(checkpoint)
    return model, logs


def reconstruct_iht(record, masks, fixed_iters=False):
    from md_extraction.sparsity_based import iht, partial_fourier
    from md_extraction.utils_jp import min_max_freq
    from utils import real_to_complex_vector, process_cpx_crop

    width = masks.shape[1]
    full_dictionary = partial_fourier(width, np.arange(width))
    chunks = real_to_complex_vector(record["chunks"])
    window = np.hanning(width)
    columns = []
    for chunk, mask in zip(chunks, masks):
        dictionary = np.broadcast_to(full_dictionary[mask], (len(chunk), mask.sum(), width))
        coefficients = iht(dictionary, chunk[:, mask] * window[mask], fixed_iters, n_iters=1)
        columns.append(process_cpx_crop(coefficients.squeeze(-1)))
    return min_max_freq(np.asarray(columns)).astype("float32")


def crops(spectrum, length=64, step=16):
    starts = list(range(0, len(spectrum) - length + 1, step))
    if not starts:
        return np.pad(spectrum, ((0, length - len(spectrum)), (0, 0)))[None]
    return np.stack([spectrum[start:start + length] for start in starts])


def train_classifier(records, device, seed):
    import torch
    from torch import nn

    def batch(records_subset):
        samples = [crops(record["target"]) for record in records_subset]
        tensors = torch.tensor(np.concatenate(samples), device=device).unsqueeze(1)
        labels = torch.tensor(
            [LABELS.index(record["activity"]) for record, sample in zip(records_subset, samples)
             for _ in sample], device=device)
        return tensors, labels

    torch.manual_seed(seed + 1)
    classifier = nn.Sequential(
        nn.Conv2d(1, 12, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(12, 24, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(24, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((4, 8)),
        nn.Flatten(), nn.Linear(1024, 4),
    ).to(device)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    train_x, train_y = batch(records["train"])
    valid_x, valid_y = batch(records["valid"])
    best = float("inf")
    for _ in range(20):
        classifier.train()
        for indices in torch.randperm(len(train_x), device=device).split(16):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(classifier(train_x[indices]), train_y[indices])
            loss.backward()
            optimizer.step()
        classifier.eval()
        with torch.inference_mode():
            validation = criterion(classifier(valid_x), valid_y).item()
        if validation < best:
            best = validation
            checkpoint = {key: value.detach().cpu().clone()
                          for key, value in classifier.state_dict().items()}
    classifier.load_state_dict(checkpoint)
    print(f"Downstream CNN: {len(train_x)} training crops, {len(valid_x)} validation crops", flush=True)
    return classifier


def classify(classifier, spectrum, device):
    import torch

    with torch.inference_mode():
        batch = torch.tensor(crops(spectrum), dtype=torch.float32, device=device).unsqueeze(1)
        return int(classifier(batch).mean(dim=0).argmax().item())


def evaluate(records, models, classifier, device, history, output):
    import torch
    from ignite.metrics import SSIM
    from sklearn.metrics import f1_score

    test = records["test"]
    truth = [LABELS.index(record["activity"]) for record in test]
    ref_preds = [classify(classifier, record["target"], device) for record in test]
    reference_f1 = float(f1_score(truth, ref_preds, average="macro", zero_division=0))
    results = []
    detailed = []
    conditions = [("random", rate) for rate in RATES] + [("burst", rate) for rate in RATES]
    for pattern, rate in conditions:
        keys = ["IHT 1 iter", "IHT", *models]
        measurements = {key: [] for key in keys}
        for idx, record in enumerate(test):
            target = record["target"]
            masks = measurement_masks(*target.shape, rate, pattern, 7200 + idx)
            spectra = {
                "IHT 1 iter": reconstruct_iht(record, masks, fixed_iters=True),
                "IHT": reconstruct_iht(record, masks),
            }
            for name, model in models.items():
                spectra[name] = infer(model, record, masks, device, history)
            for name, pred in spectra.items():
                ssim = SSIM(data_range=1.0)
                ssim.update((torch.from_numpy(pred)[None, None], torch.from_numpy(target)[None, None]))
                rmse = float(np.sqrt(np.mean((pred - target) ** 2)))
                measurements[name].append(
                    (rmse, float(ssim.compute()), classify(classifier, pred, device))
                )
                if pattern == "random" and rate == 0.9 and idx == 0:
                    np.save(output / f"spectrogram-{name.replace(' ', '_')}.npy", pred)
            if pattern == "random" and rate == 0.9 and idx == 0:
                np.save(output / "spectrogram-reference.npy", target)
        for name, observations in measurements.items():
            rmse, ssim, preds = zip(*observations)
            results.append(dict(
                mask=pattern, missing=rate, method=name, rmse=float(np.mean(rmse)),
                ssim=float(np.mean(ssim)),
                macro_f1=float(f1_score(truth, preds, average="macro", zero_division=0)),
            ))
            for record, expected, (err, sim, pred) in zip(test, truth, observations):
                detailed.append(dict(mask=pattern, missing=rate, method=name, file=record["file"],
                                     rmse=err, ssim=sim, actual=LABELS[expected], predicted=LABELS[pred]))
        print(f"Evaluated {pattern} missing={rate:.0%}", flush=True)
    for filename, rows in (("metrics.csv", results), ("sequence-metrics.csv", detailed)):
        with (output / filename).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return dict(reference_macro_f1=reference_f1, example=test[0]["file"],
                reference_predictions=dict(zip((r["file"] for r in test),
                                               (LABELS[p] for p in ref_preds))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--step", type=int, default=32)
    parser.add_argument("--history", type=int, default=6)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.upstream.resolve()))

    import torch
    import hyperparams as hpm

    torch.set_num_threads(2)
    hpm.W = args.width
    args.output.mkdir(parents=True, exist_ok=True)
    if args.prepare_only:
        cache = args.data / f"processed-{args.width}-{args.step}"
        cache.mkdir(exist_ok=True)
        for raw in sorted((args.data / "raw").glob("*.mat")):
            preprocess(raw, cache / raw.with_suffix(".npz").name, args.width, args.step)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {torch.cuda.get_device_name() if device.type == 'cuda' else 'CPU'}", flush=True)
    records = load_records(args.data, args.width, args.step)
    models = {}
    training = {}
    for name, mixed in (("STAR", False), ("STAR mixed", True)):
        model, log = train_star(records, args.epochs, device, args.seed, args.history, mixed)
        models[name] = model
        training[name] = log
        torch.save(model.state_dict(), args.output / f"{name.replace(' ', '_')}.pt")
    classifier = train_classifier(records, device, args.seed)
    torch.save(classifier.state_dict(), args.output / "classifier.pt")
    summary = evaluate(records, models, classifier, device, args.history, args.output)
    summary.update(config=dict(epochs=args.epochs, seed=args.seed, width=args.width,
                               step=args.step, history=args.history, torch=torch.__version__,
                               device=str(device)),
                   sequence_counts={k: len(v) for k, v in records.items()},
                   window_counts={k: sum(len(r["target"]) for r in v) for k, v in records.items()},
                   training=training)
    (args.output / "run-summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
