"""Trains the 3D CNN that the backend uses (NoduleMNIST3D, benign / malignant).

Run from the project root:

    pip install -r scripts/requirements-train.txt
    python scripts/train_nodule_model.py

Rules followed by this script:
  * official MedMNIST split; training uses only `train`
  * the best epoch and the decision threshold are chosen only on `val`
  * `test` is used one time, at the end, for the numbers in the metrics file

`--no-test` stops before the test step (use it while trying out settings).

Outputs: backend/app/model_files/nodule_cnn.onnx and nodule_cnn_metrics.json
"""

import argparse
import copy
import datetime
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.ml.nodule_preprocessing import CROP_SIZE, grey_to_unit  # noqa: E402

CLASSES = ["Benign", "Malignant"]
MODEL_NAME = "NoduleCNN3D"
MODEL_VERSION = "v2.0.0"


def block(c_in, c_out, stride=1):
    return nn.Sequential(
        nn.Conv3d(c_in, c_out, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm3d(c_out),
        nn.ReLU(inplace=True),
    )


class NoduleCNN3D(nn.Module):
    """Small 3D CNN: convolutions -> global average pooling -> one linear layer.

    Because of this simple head, the class activation map (CAM) is exact: the logit is
    the mean of the map plus the bias. The map shows which regions raise the malignant score.
    """

    def __init__(self, mean=0.0, std=1.0, dropout=0.3):
        super().__init__()
        self.register_buffer("mean", torch.tensor(float(mean)))
        self.register_buffer("std", torch.tensor(float(std)))
        self.features = nn.Sequential(
            block(1, 16),
            block(16, 32, stride=2),
            block(32, 32),
            block(32, 64, stride=2),
            block(64, 64),
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(64, 1)

    def forward(self, x):
        """x: (batch, 1, 28, 28, 28) with values 0-1. Returns malignant logit and CAM (7x7x7)."""
        f = self.features((x - self.mean) / self.std)
        logit = self.head(self.dropout(f.mean(dim=(2, 3, 4))))
        cam = (f * self.head.weight.view(1, -1, 1, 1, 1)).sum(dim=1)
        return logit.squeeze(1), cam


def augment(x, rng):
    """Random flips, axis swaps, shifts up to 2 voxels and small brightness changes."""
    out = torch.empty_like(x)
    for i in range(len(x)):
        v = x[i, 0]
        v = v.permute(*rng.permutation(3).tolist())
        flips = [d for d in range(3) if rng.random() < 0.5]
        if flips:
            v = v.flip(flips)
        v = torch.roll(v, shifts=rng.integers(-2, 3, size=3).tolist(), dims=(0, 1, 2))
        out[i, 0] = v * float(rng.uniform(0.9, 1.1)) + float(rng.uniform(-0.05, 0.05))
    return out


@torch.no_grad()
def predict(model, x, batch=64):
    model.eval()
    return torch.cat([torch.sigmoid(model(x[i:i + batch])[0]) for i in range(0, len(x), batch)]).numpy()


def compute_metrics(y, p, threshold):
    pred = (p >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    sensitivity = tp / (tp + fn)
    f1 = 2 * precision * sensitivity / (precision + sensitivity) if precision + sensitivity else 0.0
    return {
        "samples": len(y),
        "accuracy": round((tp + tn) / len(y), 4),
        "auc": round(float(roc_auc_score(y, p)), 4),
        "sensitivity": round(sensitivity, 4),
        "specificity": round(tn / (tn + fp), 4),
        "precision": round(precision, 4),
        "f1": round(f1, 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "majority_class_baseline_accuracy": round(float(max(y.mean(), 1 - y.mean())), 4),
    }


def bootstrap_auc_interval(y, p, seed, rounds=2000):
    rng = np.random.default_rng(seed)
    values = []
    while len(values) < rounds:
        idx = rng.integers(0, len(y), len(y))
        if 0 < y[idx].sum() < len(y):
            values.append(roc_auc_score(y[idx], p[idx]))
    return [round(float(v), 4) for v in np.percentile(values, [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "nodulemnist3d.npz")
    ap.add_argument("--out", type=Path, default=ROOT / "backend" / "app" / "model_files")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--no-test", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(args.seed)

    data = np.load(args.data)

    def split(name):
        x = torch.from_numpy(grey_to_unit(data[f"{name}_images"])).unsqueeze(1)
        return x, data[f"{name}_labels"].reshape(-1).astype(np.int64)

    x_train, y_train = split("train")
    x_val, y_val = split("val")
    yt = torch.from_numpy(y_train).float()

    model = NoduleCNN3D(mean=x_train.mean(), std=x_train.std())
    model = model.to(memory_format=torch.channels_last_3d)  # faster on CPU
    # Malignant is the smaller class (about 25 %), so its errors count more.
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps = args.epochs * int(np.ceil(len(x_train) / args.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)

    best = {"auc": -1.0}
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(x_train))
        total = 0.0
        for i in range(0, len(order), args.batch_size):
            idx = order[i:i + args.batch_size]
            opt.zero_grad()
            loss = loss_fn(model(augment(x_train[idx], rng))[0], yt[idx])
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        auc = roc_auc_score(y_val, predict(model, x_val))
        if auc > best["auc"]:
            best = {"auc": auc, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
        print(f"epoch {epoch:02d}  train loss {total / len(order):.4f}  val AUC {auc:.4f}  {time.time() - start:.0f}s",
              flush=True)

    model.load_state_dict(best["state"])
    model = model.to(memory_format=torch.contiguous_format).eval()

    # Decision threshold: best balance of sensitivity and specificity on `val` (Youden index).
    p_val = predict(model, x_val)
    fpr, tpr, thresholds = roc_curve(y_val, p_val)
    threshold = round(float(thresholds[int(np.argmax(tpr - fpr))]) - 5e-5, 4)
    val_metrics = compute_metrics(y_val, p_val, threshold)
    print("val:", json.dumps(val_metrics))
    if args.no_test:
        return

    args.out.mkdir(parents=True, exist_ok=True)
    onnx_path = args.out / "nodule_cnn.onnx"
    torch.onnx.export(
        model,
        (torch.zeros(2, 1, CROP_SIZE, CROP_SIZE, CROP_SIZE),),
        str(onnx_path),
        input_names=["crop"],
        output_names=["malignant_logit", "activation_map"],
        dynamic_axes={"crop": {0: "batch"}, "malignant_logit": {0: "batch"}, "activation_map": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    # The test split is used only here, with the exported file that the backend loads.
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    x_test, y_test = split("test")
    logits = np.concatenate([
        session.run(["malignant_logit"], {"crop": x_test[i:i + 32].numpy()})[0] for i in range(0, len(x_test), 32)
    ])
    p_test = 1.0 / (1.0 + np.exp(-logits))
    test_metrics = compute_metrics(y_test, p_test, threshold)
    test_metrics["auc_95_interval_bootstrap"] = bootstrap_auc_interval(y_test, p_test, args.seed)
    print("test:", json.dumps(test_metrics))

    report = {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "task": "Classify one 28x28x28 lung nodule crop as benign or malignant",
        "classes": CLASSES,
        "input": "float32 (batch, 1, 28, 28, 28), 1 mm voxels, grey values 0-255 divided by 255",
        "decision_threshold": threshold,
        "threshold_rule": "maximum of sensitivity + specificity on the validation split",
        "dataset": "NoduleMNIST3D (MedMNIST v2), official split",
        "samples_per_split": {"train": len(y_train), "val": len(y_val), "test": len(y_test)},
        "malignant_per_split": {"train": int(y_train.sum()), "val": int(y_val.sum()), "test": int(y_test.sum())},
        "training": {
            "seed": args.seed,
            "epochs": args.epochs,
            "best_epoch_on_val": best["epoch"],
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "positive_class_weight": round(pos_weight, 4),
            "parameters": sum(p.numel() for p in model.parameters()),
            "torch": torch.__version__,
            "seconds": round(time.time() - start),
        },
        "date": datetime.date.today().isoformat(),
        "validation": val_metrics,
        "test": test_metrics,
        "first_test_probabilities": [round(float(p), 4) for p in p_test[:12]],
    }
    (args.out / "nodule_cnn_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"saved {onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
