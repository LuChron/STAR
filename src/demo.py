"""Run STAR and IHT on a chosen held-out DISC sample and save a comparison."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import torch
from ignite.metrics import SSIM

from figures import plot_spectra
from reproduce import infer, measurement_masks, reconstruct_iht, preprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--file", default="HANDS_4_13.mat")
    parser.add_argument("--missing", type=float, choices=(0.5, 0.75, 0.9), default=0.9)
    parser.add_argument("--pattern", choices=("random", "burst"), default="random")
    args = parser.parse_args()
    sys.path.insert(0, str(args.upstream.resolve()))
    from models import STAR
    from utils import complex_to_real_vector

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    with (args.data / "manifest.csv").open(newline="") as file:
        test_order = [row["file"] for row in csv.DictReader(file) if row["split"] == "test"]
    if args.file not in test_order:
        parser.error("Select a test sequence listed in manifest.csv")
    file = Path(args.file)
    cache = args.data / "processed-64-32"
    cache.mkdir(exist_ok=True)
    prepared = cache / file.with_suffix(".npz")
    preprocess(args.data / "raw" / file, prepared, 64, 32)
    with np.load(prepared, allow_pickle=False) as data:
        record = {"target": data["target"],
                  "chunks": np.clip(complex_to_real_vector(data["chunks"]), -150, 150)}
    model = STAR(1, omega=10, learn_S=False, learn_attention=False,
                 init_W_d_as_fourier=True).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    model.eval()
    target = record["target"]
    masks = measurement_masks(*target.shape, args.missing, args.pattern, 7200 + test_order.index(file.name))
    spectra = {"Full IHT reference": target, "Sparse IHT": reconstruct_iht(record, masks),
               "STAR": infer(model, record, masks, device, 6)}
    print(f"{file.name} | {args.pattern} | kept {masks[0].sum()}/{masks.shape[1]}")
    for name, reconstruction in list(spectra.items())[1:]:
        rmse = np.sqrt(np.mean((target - reconstruction) ** 2))
        ssim = SSIM(data_range=1.0)
        ssim.update((torch.from_numpy(reconstruction)[None, None], torch.from_numpy(target)[None, None]))
        print(f"{name:>10}  RMSE={rmse:.4f}  SSIM={ssim.compute():.4f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plot_spectra(spectra, 32, args.output)


if __name__ == "__main__":
    main()
