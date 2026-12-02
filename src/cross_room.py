"""Evaluate author-released cross-room traces without updating STAR on the target room."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import io
from pathlib import Path
import pickle
import re
import sys
import zipfile

from ignite.metrics import SSIM
import numpy as np
from sklearn.metrics import f1_score
import torch

from evaluate_formal import crop_predictions, write_table
from formal_reproduction import deterministic_seed, forward_sequence, record, save_json
from prepare_corpus import output_file
from protocol import LABELS, window_masks

PATTERN = re.compile(r"TEST([1-4])_(\d+)_US_F2_track_(\d+)\.obj")
ACTIVITY = {1: "WALKING", 2: "RUNNING", 3: "HANDS", 4: "SITTING"}


class TraceUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
            ("numpy.core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
        }
        try:
            return allowed[module, name]
        except KeyError as error:
            raise pickle.UnpicklingError(f"Unsupported trace dtype/global {module}.{name}") from error


def room_inventory(archive_path):
    rooms = []
    with zipfile.ZipFile(archive_path) as archive:
        for file in archive.namelist():
            if not (match := PATTERN.fullmatch(Path(file).name)):
                continue
            activity, trial, track = map(int, match.groups())
            if not 1 <= trial <= 45:
                continue
            room = "unseen" if 24 <= trial <= 38 else "training"
            label = ACTIVITY[activity]
            relative = f"{room}/{label}_1_{trial}-{track}.obj"
            rooms.append((file, relative, label, trial, track, room))
    return sorted(rooms)


def process(archive_path, corpus, member, relative):
    from md_extraction.sparsity_based import mD_spectrum_

    target_path = output_file(corpus, relative)
    if target_path.is_file():
        return
    with zipfile.ZipFile(archive_path) as archive:
        traces = TraceUnpickler(io.BytesIO(archive.read(member))).load()
    if not isinstance(traces, list) or not traces:
        raise ValueError(f"Invalid trace list {member}")
    pieces = []
    for chunk in traces:
        if (not isinstance(chunk, np.ndarray) or chunk.ndim != 2 or chunk.shape[0] != 64
                or not 1 <= chunk.shape[1] <= 8 or chunk.dtype.kind != "c"):
            raise ValueError(f"Invalid trace matrix in {member}")
        pieces.append(np.pad(chunk, ((0, 0), (0, 8 - chunk.shape[1]))))
    cir = np.concatenate(pieces, axis=0).T.copy()
    if cir.shape[1] <= 64:
        raise ValueError(f"Trace lacks a sliding window: {member}")
    cir -= cir.mean(1, keepdims=True)
    chunks, coefficients, target = mD_spectrum_(cir, 64, 32, n_kept_bins=8)
    if not np.isfinite(target).all():
        raise ValueError(f"Non-finite target: {member}")
    target_path.parent.mkdir(exist_ok=True, parents=True)
    pending = target_path.with_suffix(".part.npz")
    np.savez_compressed(pending, chunks=chunks, coefficients=coefficients, target=target)
    pending.replace(target_path)


def summarize(rows, classified):
    metrics = []
    f1 = []
    for room in ("training", "unseen"):
        for method in ("Full IHT", "STAR 90%"):
            group = [row for row in rows if row["room"] == room and row["method"] == method]
            errors = [row["rmse"] for row in group]
            similarities = [row["ssim"] for row in group]
            if group:
                by_trial = defaultdict(list)
                for row in group:
                    by_trial[row["activity"], row["trial"]].append([row["rmse"], row["ssim"]])
                trial_means = np.stack([np.mean(values, axis=0) for values in by_trial.values()])
                uncertainty = trial_means.std(axis=0, ddof=1) / np.sqrt(len(trial_means))
                metrics.append(dict(room=room, method=method, tracks=len(group),
                    rmse=np.mean(errors), rmse_sem=uncertainty[0],
                    ssim=np.mean(similarities), ssim_sem=uncertainty[1], trials=len(trial_means)))
            for protocol in ("DISC trained", "seen room trained"):
                sample = [row for row in classified if row["room"] == room and row["method"] == method
                          and row["cnn"] == protocol]
                if not sample:
                    continue
                y, p = [row["actual"] for row in sample], [row["predicted"] for row in sample]
                f1.append(dict(room=room, method=method, cnn=protocol, crops=len(sample),
                    macro=f1_score(y, p, average="macro", labels=LABELS, zero_division=0),
                    weighted=f1_score(y, p, average="weighted", labels=LABELS, zero_division=0),
                    micro=f1_score(y, p, average="micro", labels=LABELS, zero_division=0),
                    **dict(zip(LABELS, f1_score(y, p, average=None, labels=LABELS, zero_division=0)))))
    return metrics, f1


def main():
    from formal_reproduction import PaperCNN, fit_cnn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--classifier", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cnn-epochs", type=int, default=200)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    sys.path.insert(0, str(args.upstream.resolve()))
    from models import STAR

    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    archive = args.corpus / "data_jstsp_2024.zip"
    rows = room_inventory(archive)
    write_table(args.output / "inventory.csv", [dict(
        archive_entry=member, feature_path=path, activity=activity,
        trial=trial, track=track, room=room) for member, path, activity, trial, track, room in rows])
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        jobs = [(relative, workers.submit(process, archive, args.corpus, member, relative))
                for member, relative, *_ in rows]
        for idx, (relative, job) in enumerate(jobs, 1):
            job.result()
            if idx % 20 == 0 or idx == len(jobs):
                print(f"Cross-room prepared {idx}/{len(jobs)}: {relative}", flush=True)
    if args.prepare_only:
        return
    if args.weights is None:
        parser.error("--weights is required for evaluation")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = STAR(1, omega=10, learn_S=False, learn_attention=False,
                 init_W_d_as_fourier=True).to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
    model.eval()
    cnns = {}
    if args.classifier:
        cnn = PaperCNN(device, registered=True).to(device)
        cnn.load_state_dict(torch.load(args.classifier, map_location=device, weights_only=True))
        cnns["DISC trained"] = cnn.eval()
        room_cnn_path = args.output / "seen-room-cnn"
        room_cnn_path.mkdir(exist_ok=True)
        training = {"train": [relative for _, relative, *_, room in rows if room == "training"]}
        cnns["seen room trained"] = fit_cnn(args.corpus, training, room_cnn_path, device,
                                             seed=0, epochs=args.cnn_epochs, registered=True)
    metrics = []
    classified = []
    with torch.inference_mode():
        for _, relative, activity, trial, track, room in rows:
            raw, _, reference = record(args.corpus, relative)
            keep = window_masks(*reference.shape, 0.9, deterministic_seed(relative, 7200))
            recon = forward_sequence(model, raw, keep, device, 6).cpu().numpy()
            for label, predicted in (("Full IHT", reference), ("STAR 90%", recon)):
                if len(reference) > 5:
                    ssim = SSIM(data_range=1.0)
                    ssim.update((torch.from_numpy(predicted)[None, None],
                                 torch.from_numpy(reference)[None, None]))
                    metrics.append(dict(room=room, activity=activity, trial=trial, track=track,
                        method=label, rmse=float(np.sqrt(np.mean((reference - predicted) ** 2))),
                        ssim=float(ssim.compute()), windows=len(reference)))
                for protocol, cnn in cnns.items():
                    if protocol == "seen room trained" and room == "training":
                        continue
                    classified.extend(dict(room=room, trial=trial, track=track, crop=index,
                        method=label, cnn=protocol, actual=activity, predicted=LABELS[prediction])
                        for index, prediction in enumerate(crop_predictions(cnn, predicted, device)))
    aggregates, f1 = summarize(metrics, classified)
    write_table(args.output / "per-track.csv", metrics)
    write_table(args.output / "metrics.csv", aggregates)
    if classified:
        write_table(args.output / "crop-predictions.csv", classified)
        write_table(args.output / "f1.csv", f1)
    save_json(args.output / "summary.json", {"tracks": len(rows), "checkpoint": str(args.weights),
        "classifier": str(args.classifier) if args.classifier else None, "pretrained_zero_shot": True})


if __name__ == "__main__":
    main()
