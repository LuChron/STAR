"""Build ordered STAR windows from CRC-verified DISC MAT files as they arrive."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import json
import sys
import time

import numpy as np

WIDTH = 64
STEP = 32


def prepare_one(raw, output):
    from md_extraction.sparsity_based import mD_spectrum_
    from utils import get_cir

    output.parent.mkdir(exist_ok=True, parents=True)
    cir = get_cir(raw, (10, 120))[:, :, 0].copy()
    if cir.shape[1] <= WIDTH:
        reason = {"file": raw.name, "samples": int(cir.shape[1]),
                  "reason": "The author's window loop requires more than 64 samples."}
        rejected = output.with_suffix(".excluded.json")
        temporary = rejected.with_suffix(".tmp")
        temporary.write_text(json.dumps(reason) + "\n")
        temporary.replace(rejected)
        return reason
    cir -= cir.mean(axis=1, keepdims=True)
    chunks, coefficients, target = mD_spectrum_(cir, WIDTH, STEP, n_kept_bins=10)
    if not np.isfinite(target).all():
        raise ValueError(f"Non-finite targets in {raw}")
    temporary = output.with_suffix(".part.npz")
    np.savez_compressed(temporary, chunks=chunks, coefficients=coefficients, target=target)
    temporary.replace(output)
    return {"file": raw.name, "windows": len(target)}


def output_file(corpus, relative):
    return corpus / "features-64-32" / Path(relative).with_suffix(".npz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.upstream.resolve()))
    import torch
    torch.set_num_threads(1)
    corpus = args.corpus
    with (corpus / "archive-inventory.csv").open() as source:
        index = list(csv.DictReader(source))

    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        while True:
            pending = []
            waiting = 0
            for row in index:
                relative = row["relative_file"]
                raw = corpus / "raw" / relative
                out = output_file(corpus, relative)
                if out.is_file() or out.with_suffix(".excluded.json").is_file():
                    continue
                if raw.is_file():
                    pending.append(workers.submit(prepare_one, raw, out))
                else:
                    waiting += 1
            for job in pending:
                print(json.dumps(job.result()), flush=True)
            if not waiting or not args.watch:
                print(f"{len(index) - waiting}/{len(index)} sequences indexed for processing", flush=True)
                break
            time.sleep(20)


if __name__ == "__main__":
    main()
