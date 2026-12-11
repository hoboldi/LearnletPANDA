"""Train a model on the tile task (benign / Gleason 3 / 4 / 5), from WaveletPANDA's
scripts/training/train.py

uv run python scripts/training/train.py configs/<dir>/<run>.yaml           # start (over): a new MLflow run
uv run python scripts/training/train.py configs/<dir>/<run>.yaml resume    # continue the config's latest run from its last.pt
uv run python scripts/training/train.py configs/<dir>/<run>.yaml epoch0    # only score the untrained model, then stop

Training loop: score the untrained model (epoch 0), then per epoch one pass over every tile of
the config's `data.folds` in a new random order (class-weighted cross-entropy, augmentation, AdamW),
then validate on every tile of `train.val_folds`. The lr drops (ReduceLROnPlateau) when `lr_metric`
(val loss or balanced accuracy) stalls, training stops after `patience` epochs without a better
val balanced accuracy, and model.pt keeps the best epoch. Losses are class-balanced (mean over
classes); val accuracy is weighted to the class frequencies of the val folds. Optional: `accumulate`
(batches per optimiser step), `seed`, `samples_per_epoch` (fixed subset, for debugging). With
`freeze: true` only the head is trained (linear, or an MLP with `model.head_hidden`).

MLflow: every run is named after the config (tag mode = train / epoch0) in the experiment
$MLFLOW_EXPERIMENT_NAME (default LearnletPANDA), stored in $MLFLOW_TRACKING_URI (default the
SQLite file mlflow.db in the project root, artifacts in mlruns/). It logs the config as
parameters, per-epoch metrics (step = epoch, 0 = untrained), system metrics, and as artifacts the
config, confusion/epoch_<n>.json, model.pt (best) and last.pt (resume checkpoint, also written
every `save_minutes` and on SIGTERM / Ctrl-C, which marks the run KILLED). Dashboard:
`mlflow ui --backend-store-uri sqlite:///$PWD/mlflow.db --port 5137`.
"""
import os
import signal
import sys
import time
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")  # MLflow prints a hint for coding agents on import otherwise

import mlflow
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from src.data import build_dataset
from src.data.tiles import LABELS
from src.models import build_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLASS_NAMES = [label if label == "benign" else f"G{label}" for label in LABELS]  # benign, G3, G4, G5


def labels_of(tiles) -> torch.Tensor:
    return torch.tensor(tiles.cells.label.map(LABELS).values)


def class_weights(tiles, num_classes) -> torch.Tensor:
    """N / (num_classes · n_class): with these weights the cross-entropy counts every class the same."""
    counts = torch.bincount(labels_of(tiles), minlength=num_classes)
    return len(tiles) / (num_classes * counts.clamp(min=1).float())


def confusion_of(y, pred, num_classes) -> torch.Tensor:
    return torch.bincount(y * num_classes + pred, minlength=num_classes ** 2).view(num_classes, -1)


def balanced_accuracy(confusion) -> float:
    """Mean recall over the classes that occur (rows = true class)."""
    counts = confusion.sum(1)
    return (confusion.diag()[counts > 0] / counts[counts > 0]).mean().item()


def evaluate(model, loader, device, num_classes):
    """Accuracy, balanced accuracy (mean per-class recall), the confusion matrix and the
    class-balanced cross-entropy (mean over classes of the mean loss of their tiles)."""
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)
    loss = torch.zeros(num_classes, dtype=torch.float64)
    model.eval()
    with torch.no_grad():
        for x, y, _ in loader:
            logits = model(x.to(device)).float().cpu()
            loss += torch.bincount(y, nn.functional.cross_entropy(logits, y, reduction="none").double(),
                                   minlength=num_classes)
            confusion += confusion_of(y, logits.argmax(1), num_classes)
    counts = confusion.sum(1)
    return ((confusion.diag().sum() / confusion.sum()).item(), balanced_accuracy(confusion), confusion,
            (loss[counts > 0] / counts[counts > 0]).mean().item())


def setup_mlflow() -> str:
    """Point MLflow at the tracking store and experiment; returns the experiment's name."""
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"))
    experiment = os.environ.get("MLFLOW_EXPERIMENT_NAME", "LearnletPANDA")
    if mlflow.get_experiment_by_name(experiment) is None:  # artifacts next to mlflow.db, wherever the job starts
        mlflow.create_experiment(experiment, artifact_location=(PROJECT_ROOT / "mlruns").as_uri())
    mlflow.set_experiment(experiment)
    return experiment


def artifact_folder() -> Path:
    """The active run's artifact folder (a local folder: checkpoints are written into it directly)."""
    uri = mlflow.get_artifact_uri()
    if urlparse(uri).scheme != "file":
        sys.exit(f"checkpoints need a local artifact store, not {uri}")
    folder = Path(url2pathname(urlparse(uri).path))
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save_artifact(obj, name: str):
    """torch.save `obj` as the artifact `name` of the active run, replacing the old one, never half-written."""
    tmp = artifact_folder() / f"{name}.tmp"
    torch.save(obj, tmp)
    tmp.replace(tmp.with_name(name))


if __name__ == "__main__":
    config_path = Path(sys.argv[1])
    mode = sys.argv[2] if len(sys.argv) > 2 else "train"
    if mode not in ("train", "resume", "epoch0"):
        sys.exit(f"second argument: resume or epoch0, not {mode!r}")
    cfg = yaml.safe_load(config_path.read_text())
    train = cfg["train"]
    experiment = setup_mlflow()
    resume_run = None
    if mode == "resume":
        runs = mlflow.search_runs(experiment_names=[experiment], output_format="list", max_results=1,
                                  filter_string=f"attributes.run_name = '{cfg['name']}' and tags.mode = 'train'",
                                  order_by=["attributes.start_time DESC"])
        if not runs:
            sys.exit(f"nothing to resume: no training run named {cfg['name']} in {experiment}")
        resume_run = runs[0].info.run_id
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)
    seed = train.get("seed", 0)

    num_classes = cfg["model"]["num_classes"]

    val_set = build_dataset(**{**cfg["data"], "folds": train["val_folds"]})
    val_labels = labels_of(val_set)
    prior = torch.bincount(val_labels, minlength=num_classes) / len(val_labels)
    val_loader = DataLoader(val_set, train["batch_size"], num_workers=train["num_workers"])  # in order: slide by slide

    def validate(epoch):
        """Val loss, accuracy (weighted to the val folds' class frequencies), balanced accuracy and
        recall per class, logged at step `epoch` with the confusion matrix; returns the metrics and the matrix."""
        _, balanced, confusion, loss = evaluate(model, val_loader, device, num_classes)
        recall = confusion.diag() / confusion.sum(1).clamp(min=1)
        metrics = {"val_loss": loss, "val_accuracy": (prior * recall).sum().item(), "val_balanced_accuracy": balanced,
                   **{f"val_recall_{name}": r for name, r in zip(CLASS_NAMES, recall.tolist())}}
        mlflow.log_metrics(metrics, step=epoch)
        mlflow.log_dict({"rows (true)": CLASS_NAMES, "columns (predicted)": CLASS_NAMES,
                         "confusion": confusion.tolist()}, f"confusion/epoch_{epoch:02d}.json")
        return metrics, confusion

    def show(metrics):
        return ", ".join(f"{k} {v:.3f}" for k, v in metrics.items())

    def start_run(**params):
        """A new MLflow run of this config with its parameters and config file."""
        run = mlflow.start_run(run_name=cfg["name"], tags={"mode": mode}, log_system_metrics=True)
        mlflow.log_params({f"{section}.{k}": v for section in ("data", "model", "train")
                           for k, v in cfg.get(section, {}).items()} | params)
        mlflow.log_artifact(str(config_path))
        return run

    if seed:
        torch.manual_seed(seed)

    model = build_model(**cfg["model"]).to(device)

    if mode == "epoch0":
        with start_run(val_tiles=len(val_set)):
            metrics, confusion = validate(0)
        print(f"{cfg['name']} epoch 0 (untrained): {show(metrics)}"
              f"\nconfusion (rows true {'/'.join(CLASS_NAMES)}):\n{confusion}")
        sys.exit(0)

    train_set = build_dataset(**cfg["data"], augment=True)
    if train.get("samples_per_epoch"):  # a fixed subset, for debugging and quick runs
        train_set.cells = train_set.cells.sample(n=train["samples_per_epoch"], random_state=seed).reset_index(drop=True)
    weight = class_weights(train_set, num_classes).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=train["lr"], weight_decay=train["weight_decay"])
    lr_metric = train.get("lr_metric", "balanced_accuracy")  # or "loss": the val loss, smoother
    if lr_metric not in ("balanced_accuracy", "loss"):
        sys.exit(f"lr_metric must be balanced_accuracy or loss, not {lr_metric!r}")
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min" if lr_metric == "loss" else "max", factor=train.get("lr_factor", 0.1),
        patience=train.get("lr_patience", 2))

    accumulate = train.get("accumulate", 1)
    patience = train.get("patience")
    save_seconds = 60 * train.get("save_minutes", 30)
    log_every = train.get("log_every", 50)

    # where training stands; last.pt holds exactly this plus the model, optimiser and scheduler
    no_totals = (0.0, 0.0, [[0] * num_classes for _ in range(num_classes)])  # weighted loss, weights, confusion
    pos = {"epoch": 0, "batch": 0, "totals": no_totals, "best": -1.0, "best_epoch": 0, "finished": False}

    def save():
        save_artifact({**pos, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                       "scheduler": scheduler.state_dict(), "rng": torch.get_rng_state()}, "last.pt")

    if resume_run:
        run = mlflow.start_run(run_id=resume_run, log_system_metrics=True)
        last = artifact_folder() / "last.pt"
        if not last.exists():
            sys.exit(f"nothing to resume: run {resume_run} has no last.pt")
        state = torch.load(last, map_location=device)
        model.load_state_dict(state.pop("model"))
        optimizer.load_state_dict(state.pop("optimizer"))
        scheduler.load_state_dict(state.pop("scheduler"))
        torch.set_rng_state(state.pop("rng").cpu())
        pos.update(state)
        del state
        if pos["finished"]:
            mlflow.end_run()
            print(f"{cfg['name']} already finished: best val balanced accuracy {pos['best']:.3f} (epoch {pos['best_epoch']})")
            sys.exit(0)
        print(f"resumed run {resume_run} at epoch {pos['epoch'] + 1}, batch {pos['batch']}, best so far "
              f"{pos['best']:.3f} (epoch {pos['best_epoch']})", flush=True)
    else:
        run = start_run(val_tiles=len(val_set), train_tiles=len(train_set))
        metrics, _ = validate(0)
        print(f"MLflow run {run.info.run_id}\nepoch 0 (untrained): {show(metrics)}", flush=True)

    with run:
        stop = []  # set by kill / Ctrl-C; acted on after the next optimiser step
        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, lambda s, _: stop.append(s))

        def stop_now():
            save()
            print(f"stopped by signal {stop[0]} at epoch {pos['epoch'] + 1}, batch {pos['batch']}; "
                  f"saved last.pt, continue with: resume", flush=True)
            mlflow.end_run("KILLED")
            sys.exit(128 + stop[0])

        saved_at = time.time()
        for epoch in range(pos["epoch"], train["epochs"]):
            g = torch.Generator().manual_seed(1000 * seed + epoch)
            order = torch.randperm(len(train_set), generator=g).tolist()
            n_batches = -(-len(order) // train["batch_size"])
            skip = pos["batch"]
            loader = DataLoader(train_set, train["batch_size"], sampler=order[skip * train["batch_size"]:],
                                num_workers=train["num_workers"])
            total, weights, train_confusion = pos["totals"]
            train_confusion = torch.tensor(train_confusion)
            logged = (total, weights)  # totals at the last batch-loss log
            started = waited = time.time()  # waited: when the last batch was done, to time waiting for the next one
            waiting = 0.0
            model.train()
            optimizer.zero_grad()
            for i, (x, y, _) in enumerate(loader, start=skip):
                waiting += time.time() - waited
                x_dev, y_dev = x.to(device), y.to(device)
                if hasattr(model, "forward_with_aux"):
                    logits, aux_loss, aux_w = model.forward_with_aux(x_dev, y_dev)
                else:
                    logits, aux_loss, aux_w = model(x_dev), None, 0.0
                w = weight[y_dev]
                weighted = (w * nn.functional.cross_entropy(logits, y_dev, reduction="none")).sum()
                bag_loss = weighted / w.sum()
                loss_step = (1.0 - aux_w) * bag_loss + aux_w * aux_loss if aux_loss is not None else bag_loss
                (loss_step / accumulate).backward()  # = nn.CrossEntropyLoss(weight=weight) when aux_loss is None
                total += weighted.item()
                weights += w.sum().item()
                train_confusion += confusion_of(y, logits.argmax(1).cpu(), num_classes)
                if (i + 1) % log_every == 0:
                    mlflow.log_metric("batch_train_loss", (total - logged[0]) / (weights - logged[1]),
                                      step=epoch * n_batches + i + 1)
                    logged = (total, weights)
                if (i + 1) % accumulate == 0:
                    optimizer.step()
                    optimizer.zero_grad()
                    if stop or time.time() - saved_at > save_seconds:
                        pos.update(batch=i + 1, totals=(total, weights, train_confusion.tolist()))
                        if stop:
                            stop_now()
                        save()
                        saved_at = time.time()
                        print(f"  epoch {epoch + 1}: batch {i + 1}/{n_batches}, train loss {total / weights:.3f}, "
                              f"saved last.pt {time.strftime('%H:%M')}", flush=True)
                waited = time.time()
            minutes = (time.time() - started) / 60
            train_balanced = balanced_accuracy(train_confusion)
            lr = optimizer.param_groups[0]["lr"]  # the lr this epoch was trained with (the scheduler steps below)
            metrics, confusion = validate(epoch + 1)
            print(f"epoch {epoch + 1}: lr {lr:.1e}, train loss {total / weights:.3f}, "
                  f"train balanced accuracy {train_balanced:.3f}, {show(metrics)} ({minutes:.0f} min)", flush=True)
            balanced = metrics["val_balanced_accuracy"]
            scheduler.step(metrics["val_loss"] if lr_metric == "loss" else balanced)
            if balanced > pos["best"]:
                pos.update(best=balanced, best_epoch=epoch + 1)
                save_artifact(model.state_dict(), "model.pt")
            elif patience is not None and epoch + 1 - pos["best_epoch"] >= patience:
                print(f"early stop: no better balanced accuracy for {patience} epochs")
                pos["finished"] = True
            mlflow.log_metrics({"lr": lr, "train_loss": total / weights, "train_balanced_accuracy": train_balanced,
                                "best_val_balanced_accuracy": pos["best"], "epoch_minutes": minutes,
                                "data_wait_fraction": waiting / 60 / minutes}, step=epoch + 1)
            mlflow.set_tag("best_epoch", pos["best_epoch"])
            pos.update(epoch=epoch + 1, batch=0, totals=no_totals)
            pos["finished"] = pos["finished"] or epoch + 1 == train["epochs"]
            save()
            saved_at = time.time()
            if pos["finished"]:
                break
            if stop:
                stop_now()
        print(f"best val balanced accuracy {pos['best']:.3f} (epoch {pos['best_epoch']}); "
              f"confusion (rows true {'/'.join(CLASS_NAMES)}) of last epoch:\n{confusion}")
