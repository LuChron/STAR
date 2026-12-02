"""Train the published STAR configurations and evaluate a fixed DISC corpus."""
import argparse
from collections import deque
import csv
import json
from pathlib import Path
import sys
import time
from zlib import crc32

import numpy as np
import torch
from torch import nn

from prepare_corpus import output_file
from protocol import LABELS, PAPER_RATES, packet_trace_masks, sequence_split, window_masks


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def save_weights(path, value):
    temporary = path.with_suffix(".building")
    torch.save(value, temporary)
    temporary.replace(path)


def read_split(corpus, out, split_file):
    if split_file:
        split = json.loads(split_file.read_text())
    else:
        with (corpus / "archive-inventory.csv").open() as source:
            names = [x["relative_file"] for x in csv.DictReader(source)]
        excluded = [name for name in names
                    if output_file(corpus, name).with_suffix(".excluded.json").is_file()]
        eligible = [name for name in names if name not in excluded]
        missing = [name for name in eligible if not output_file(corpus, name).is_file()]
        if missing:
            raise RuntimeError(f"Waiting for {len(missing)} preprocessed sequences")
        split = sequence_split(eligible)
        save_json(out / "dataset-audit.json", dict(inventory=len(names),
            eligible=len(eligible), excluded=excluded, paper_reported=416))
    saved = out / "split.json"
    if saved.exists() and json.loads(saved.read_text()) != split:
        raise ValueError("Use a new output directory for a different split")
    save_json(saved, split)
    return split


def record(corpus, name, targets_only=False):
    from utils import complex_to_real_vector

    with np.load(output_file(corpus, name), allow_pickle=False) as data:
        target = data["target"].astype(np.float32)
        if targets_only:
            return target
        chunks = np.clip(complex_to_real_vector(data["chunks"]), -150, 150).astype(np.float32)
        coefficients = complex_to_real_vector(data["coefficients"]).astype(np.float32)
    return chunks, coefficients, target


def forward_sequence(model, chunks, masks, device, history):
    x = torch.as_tensor(chunks, device=device)
    keep = torch.as_tensor(np.tile(masks, (1, 2)), device=device)
    recent = deque(maxlen=history)
    columns = []
    for window in x * keep[:, None]:
        prediction, coeff = model(window, torch.stack(tuple(recent)) if recent else [])
        columns.append(prediction)
        recent.append(coeff.detach())
    return torch.stack(columns).roll(chunks.shape[-1] // 4, dims=-1)


def deterministic_seed(name, seed):
    return crc32(name.encode(), seed)


def train_variant(corpus, split, config, root, epochs, device, seed, burst, cuda_graphs):
    from models import init_model

    path = root / f"{config['MODEL_NAME']}.pt"
    log_path = root / f"{config['MODEL_NAME']}.json"
    training_state = root / f"{config['MODEL_NAME']}.resume.pt"
    if path.is_file() and log_path.is_file():
        return
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = init_model(config).to(device)
    # DUST amplifies the minute rounding difference of Adam's capturable algebra.
    cuda_graphs = cuda_graphs and config["MODEL_TYPE"] != "DUST"
    parameters = list(model.parameters())
    optimizer = torch.optim.Adam(parameters, lr=config["ADAM_LR"], capturable=cuda_graphs)
    graph = None
    logs = []
    if training_state.is_file():
        state = torch.load(training_state, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["rng"]
        logs = state["logs"]
    train = list(split["train"])
    balance_rng = np.random.default_rng(123)
    running = [name for name in train if Path(name).name.startswith("RUNNING_")]
    walking = [name for name in train if Path(name).name.startswith("WALKING_")]
    if running and len(walking) > len(running):
        train.extend(balance_rng.choice(running, len(walking) - len(running)).tolist())
    for epoch in range(len(logs) + 1, epochs + 1):
        started = time.monotonic()
        model.train()
        train_sum = 0.0
        train_windows = 0
        for index, name in enumerate(rng.permutation(train), 1):
            x, y_coeff, y_spectrum = record(corpus, name)
            width = y_spectrum.shape[1]
            mask_seed = int(rng.integers(2**32))
            if burst and rng.random() < 0.5:
                masks = packet_trace_masks(len(x), width, width // 2, rng.uniform(0, 0.9),
                                           mask_seed, run=16)
            else:
                masks = window_masks(len(x), width, rng.uniform(0, 0.9, len(x)), mask_seed)
            masked = torch.as_tensor(x, device=device) * torch.as_tensor(
                np.tile(masks, (1, 2))[:, None, :], device=device)
            target_z = torch.as_tensor(y_coeff, device=device)
            target_md = torch.as_tensor(np.fft.ifftshift(y_spectrum, axes=-1), device=device)
            if cuda_graphs:
                from cuda_step import WindowGraph
                if graph is None:
                    graph = WindowGraph(model, optimizer, masked[0], target_md[0],
                                        config["N_PAST_WINDOWS"], config["L_IHT_WEIGHT"],
                                        config["L_MD_WEIGHT"])
                graph.start_sequence()
                for window_index, (chunk, z, spectrum) in enumerate(zip(masked, target_z, target_md)):
                    graph.update(window_index, chunk, z, spectrum)
                train_sum += graph.loss_sum.item()
            else:
                past = deque(maxlen=config["N_PAST_WINDOWS"])
                sequence_loss = torch.zeros((), device=device)
                for chunk, z, spectrum in zip(masked, target_z, target_md):
                    predicted, coeff = model(chunk, torch.stack(tuple(past)) if past else [])
                    past.append(coeff.detach())
                    loss = (config["L_IHT_WEIGHT"] * (coeff - z).square().mean()
                            + config["L_MD_WEIGHT"] * (predicted - spectrum).square().mean())
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(parameters, 5.0)
                    optimizer.step()
                    sequence_loss += loss.detach()
                train_sum += sequence_loss.item()
            train_windows += len(x)
            if index % 40 == 0:
                print(f"{path.stem} epoch {epoch}: {index}/{len(train)} sequences", flush=True)
        model.eval()
        validation = []
        with torch.inference_mode():
            for name in split["valid"]:
                x, _, truth = record(corpus, name)
                mask_seed = deterministic_seed(name, 7561)
                masks = window_masks(len(x), truth.shape[1], 0.75, mask_seed)
                pred = forward_sequence(model, x, masks, device, config["N_PAST_WINDOWS"])
                validation.append(np.sqrt(np.mean((pred.cpu().numpy() - truth) ** 2)))
        logs.append(dict(epoch=epoch, train_loss=train_sum / train_windows,
                         validation_rmse=float(np.mean(validation)),
                         seconds=time.monotonic() - started))
        print(f"{path.stem}: {logs[-1]}", flush=True)
        save_weights(training_state, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                          rng=rng.bit_generator.state, logs=logs))
    save_weights(path, model.state_dict())
    save_json(log_path, {"config": {key: config[key] for key in
              ("MODEL_NAME", "MODEL_TYPE", "N_PAST_WINDOWS", "LEARN_LIHT_S",
               "USE_ATTENTION", "ONLY_ADD", "ONLY_MULT", "LIHT_OMEGA",
               "ADAM_LR", "L_IHT_WEIGHT", "L_MD_WEIGHT")},
              "epochs": logs, "weight_selection": "final epoch",
              "stored_trainable_parameters": sum(p.numel() for p in parameters if p.requires_grad),
              "burst_augmented": burst, "cuda_graph_optimizer": cuda_graphs})
    training_state.unlink(missing_ok=True)


class PaperCNN(nn.Module):
    def __init__(self, device, registered):
        super().__init__()
        channels = (1, 8, 16, 32, 64, 128, 128)
        conv = [nn.Conv2d(a, b, 3, stride=2, padding=1, bias=False).to(device)
                for a, b in zip(channels, channels[1:])]
        self.layers = nn.ModuleList(conv) if registered else conv
        if not registered:
            for item in conv:
                item.requires_grad_(False)
        self.fc1 = nn.Linear(512, 64)
        self.fc2 = nn.Linear(64, 4)
        self.drop = nn.Dropout(0.2)

    def forward(self, x):
        for layer in self.layers:
            x = nn.functional.leaky_relu(layer(x))
        x = nn.functional.leaky_relu(self.fc1(x.flatten(1)))
        return self.fc2(self.drop(x))


def labelled_crops(spectrum, length):
    return [spectrum[start:start + length] for start in range(0, len(spectrum) - length, 50)]


def class_index(name):
    return LABELS.index(Path(name).name.split("_")[0])


def fit_cnn(corpus, split, root, device, seed, epochs, registered):
    key = "cnn-registered" if registered else "cnn-release"
    path = root / f"{key}.pt"
    torch.manual_seed(seed)
    model = PaperCNN(device, registered).to(device)
    if path.is_file():
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        return model.eval()
    samples = []
    for name in split["train"]:
        samples.extend((view, class_index(name)) for view in labelled_crops(
            record(corpus, name, targets_only=True), 200))
    existing = set(label for _, label in samples)
    if len(existing) != 4:
        raise ValueError(f"200-window training crops lack classes: {existing}")
    dl = torch.utils.data.DataLoader(samples, batch_size=32, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-6)
    for epoch in range(1, epochs + 1):
        accum = 0.0
        for x, y in dl:
            loss = nn.functional.cross_entropy(model(x[:, None].to(device)), y.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            accum += loss.item()
        if epoch == 1 or epoch % 20 == 0:
            print(f"{key} {epoch}/{epochs}: crop loss {accum / len(dl):.5f}", flush=True)
    save_weights(path, model.state_dict())
    save_json(root / f"{key}.json", {"training_crops": len(samples), "epochs": epochs,
            "trainable_parameters": sum(p.numel() for p in model.parameters())})
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--cnn-epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--stage", choices=("train", "evaluate", "both"), default="both")
    parser.add_argument("--eval-mode", choices=("paper", "exploration"), default="paper")
    parser.add_argument("--cuda-graphs", action="store_true")
    parser.add_argument("--without-cnn", action="store_true")
    parser.add_argument("--with-release-cnn", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.upstream.resolve()))
    import hyperparams as hpm
    from utils import parse_grid_search_csv

    torch.set_num_threads(2)
    hpm.DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.cuda_graphs and hpm.DEVICE.type != "cuda":
        parser.error("--cuda-graphs requires CUDA")
    args.output.mkdir(exist_ok=True, parents=True)
    run_config = dict(seed=args.seed, star_epochs=args.epochs, cnn_epochs=args.cnn_epochs,
                      release_cnn=args.with_release_cnn, cuda_graphs=args.cuda_graphs, upstream=args.upstream.name,
                      torch=torch.__version__, device=str(hpm.DEVICE))
    config_path = args.output / "settings.json"
    if config_path.is_file() and json.loads(config_path.read_text()) != run_config:
        raise ValueError("Use a new output directory for other settings")
    save_json(config_path, run_config)
    split = read_split(args.corpus, args.output, args.split)
    grid = parse_grid_search_csv(str(args.upstream / "ablation_runs.csv"))
    configs = {name: dict(hpm.CONFIG, **{key: values[i] for key, values in grid.items()})
               for i, name in enumerate(grid["MODEL_NAME"])}
    configs["STAR_burst16"] = dict(configs["STAR_final"], MODEL_NAME="STAR_burst16")
    if args.models:
        configs = {name: configs[name] for name in args.models}
    if args.stage in ("train", "both"):
        for name, conf in configs.items():
            train_variant(args.corpus, split, conf, args.output, args.epochs, hpm.DEVICE,
                          args.seed, burst=name == "STAR_burst16", cuda_graphs=args.cuda_graphs)
        if not args.without_cnn:
            fit_cnn(args.corpus, split, args.output, hpm.DEVICE, args.seed, args.cnn_epochs, True)
            if args.with_release_cnn:
                fit_cnn(args.corpus, split, args.output, hpm.DEVICE, args.seed, args.cnn_epochs, False)
    if args.stage in ("evaluate", "both"):
        from evaluate_formal import evaluate
        evaluate(args, split, configs, hpm.DEVICE)


if __name__ == "__main__":
    main()
