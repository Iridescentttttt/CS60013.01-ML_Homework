"""MNIST 手写数字分类：补齐 Logistic Regression 与 Vision Transformer，并汇总已有结果。

已完成的支持向量机、多层感知机和卷积神经网络实验放在相邻目录里。
本脚本只训练缺的两类方法，再把全部方法的测试指标画到同一组图上。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from joblib import dump, load
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm

from model import VIT_PRESETS, build_model, count_parameters


ROOT = Path(__file__).resolve().parent
HOMEWORK = ROOT.parent
MNIST_MEAN, MNIST_STD = (0.1307,), (0.3081,)
DIGIT_NAMES = [str(i) for i in range(10)]
LOGISTIC_C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)

EXISTING = {
    "svm_linear": HOMEWORK / "SVM for classification and regression" / "outputs" / "mnist_linear",
    "svm_rbf": HOMEWORK / "SVM for classification and regression" / "outputs" / "mnist_rbf",
    "mlp_linear": HOMEWORK / "MLP for classification and regression" / "outputs" / "mnist_linear",
    "mlp_shallow": HOMEWORK / "MLP for classification and regression" / "outputs" / "mnist_mlp_shallow",
    "mlp_deep": HOMEWORK / "MLP for classification and regression" / "outputs" / "mnist_mlp_deep",
    "lenet": HOMEWORK / "CNN for classification" / "outputs" / "mnist_lenet",
    "small_cnn": HOMEWORK / "CNN for classification" / "outputs" / "mnist_small_cnn",
}

DISPLAY = {
    "logistic": "Logistic",
    "svm_linear": "Linear SVM",
    "svm_rbf": "RBF SVM",
    "mlp_linear": "Softmax",
    "mlp_shallow": "MLP-shallow",
    "mlp_deep": "MLP-deep",
    "lenet": "LeNet",
    "small_cnn": "CNN",
    "vit_tiny": "ViT-Tiny",
    "vit": "ViT",
    "mlp_compact": "MLP-8k",
    "cnn_compact": "CNN-8k",
    "vit_compact": "ViT-8k",
}

COMPACT_MODELS = ("mlp_compact", "cnn_compact", "vit_compact")
MATCHED_ORDER = ("logistic", "svm_linear", "mlp_compact", "cnn_compact", "vit_compact")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def default_data_root() -> Path:
    cached = HOMEWORK / "SVM for classification and regression" / "data"
    if (cached / "MNIST").exists():
        return cached
    return ROOT / "data"


def split_indices(n: int, val_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    n_val = int(n * val_ratio)
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=generator).tolist()
    return perm[n_val:], perm[:n_val]


def save_confusion(cm: np.ndarray, class_names: list[str], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_curves(history: dict, path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="val")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].set_title("Cross-entropy loss")
    axes[0].legend()
    axes[1].plot(epochs, history["train_acc"], label="train")
    axes[1].plot(epochs, history["val_acc"], label="val")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].set_title("Accuracy")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_weight_images(weights: np.ndarray, path: Path) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.2))
    for digit, axis in enumerate(axes.ravel()):
        image = weights[digit].reshape(28, 28)
        limit = float(np.max(np.abs(image))) or 1.0
        axis.imshow(image, cmap="coolwarm", vmin=-limit, vmax=limit)
        axis.set_title(str(digit))
        axis.axis("off")
    fig.suptitle("Multinomial logistic weights in pixel space")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_c_curve(trials: list[dict], path: Path) -> None:
    ordered = sorted(trials, key=lambda item: item["C"])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([item["C"] for item in ordered], [item["train_acc"] for item in ordered], marker="o", label="train")
    ax.plot([item["C"] for item in ordered], [item["val_acc"] for item in ordered], marker="o", label="val")
    ax.set_xscale("log")
    ax.set_xlabel("C")
    ax.set_ylabel("accuracy")
    ax.set_title("Logistic regression vs C")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def load_sibling_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@torch.no_grad()
def predict_nn_from_checkpoint(builder, ckpt_path: Path, loader, device: torch.device) -> np.ndarray:
    model = builder().to(device)
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    preds = []
    for images, _ in loader:
        preds.append(model(images.to(device)).argmax(dim=1).cpu())
    return torch.cat(preds).numpy()


def choose_by_ink(indices: np.ndarray, images: np.ndarray) -> int | None:
    if len(indices) == 0:
        return None
    ink = images[indices].reshape(len(indices), -1).sum(axis=1)
    return int(indices[int(np.argsort(ink)[len(indices) // 2])])


def save_capability_gallery(images, y_true, preds: dict[str, np.ndarray], cases: list[dict], path: Path) -> None:
    n = len(cases)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig = plt.figure(figsize=(3.15 * cols, 4.35 * rows))
    outer = fig.add_gridspec(rows, cols, hspace=0.38, wspace=0.22, top=0.93, bottom=0.04, left=0.03, right=0.99)
    names = list(preds)
    for i, case in enumerate(cases):
        inner = outer[i // cols, i % cols].subgridspec(2, 1, height_ratios=(3.0, 1.55), hspace=0.08)
        ax_img = fig.add_subplot(inner[0])
        ax_txt = fig.add_subplot(inner[1])
        idx = case["index"]
        ax_img.imshow(images[idx], cmap="gray")
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        ax_img.set_title(f"{case['title']}  |  true {int(y_true[idx])}", fontsize=9, pad=4)
        ax_txt.set_xlim(0, 1)
        ax_txt.set_ylim(0, 1)
        ax_txt.axis("off")
        for k, name in enumerate(names):
            pred = int(preds[name][idx])
            ok = pred == int(y_true[idx])
            color = "#1b7f3a" if ok else "#c0392b"
            mark = "ok" if ok else "err"
            ax_txt.text(
                0.5,
                0.92 - k * 0.24,
                f"{name}: {pred}  {mark}",
                ha="center",
                va="top",
                fontsize=8.5,
                color=color,
                family="DejaVu Sans",
            )
    fig.suptitle("Test digits where methods disagree", fontsize=12)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def collect_capability_examples(args, out_dir: Path) -> Path | None:
    device = torch.device(args.device) if getattr(args, "device", None) else get_device()
    data_root = Path(args.data_root) if getattr(args, "data_root", None) else default_data_root()
    raw = datasets.MNIST(data_root, train=False, download=True)
    images = raw.data.numpy()
    y_true = raw.targets.numpy()
    _, _, test_loader, _ = mnist_loaders(data_root, 256, 0.1, 42, augment=False)

    logistic_path = Path(args.output) / "logistic" / "model.joblib"
    if not logistic_path.exists():
        print("跳过能力样例图：还没有 logistic 模型")
        return None
    x_test = images.reshape(len(images), -1).astype(np.float64) / 255.0
    logistic = load(logistic_path).predict(x_test)

    mlp_mod = load_sibling_module("mlp_hw_model", HOMEWORK / "MLP for classification and regression" / "model.py")
    cnn_mod = load_sibling_module("cnn_hw_model", HOMEWORK / "CNN for classification" / "model.py")
    mlp_ckpt = EXISTING["mlp_deep"] / "best.pt"
    cnn_ckpt = EXISTING["small_cnn"] / "best.pt"
    vit_ckpt = Path(args.output) / "vit" / "best.pt"
    if not (mlp_ckpt.exists() and cnn_ckpt.exists() and vit_ckpt.exists()):
        print("跳过能力样例图：缺少 MLP / CNN / ViT 权重")
        return None

    mlp_pred = predict_nn_from_checkpoint(
        lambda: mlp_mod.build_model("mnist", "mlp_deep", in_dim=28 * 28, out_dim=10),
        mlp_ckpt,
        test_loader,
        device,
    )
    vit_pred = predict_nn_from_checkpoint(lambda: build_model("vit"), vit_ckpt, test_loader, device)
    cnn_pred = predict_nn_from_checkpoint(
        lambda: cnn_mod.build_model("small_cnn", in_channels=1, num_classes=10),
        cnn_ckpt,
        test_loader,
        device,
    )
    preds = {"Logistic": logistic, "MLP": mlp_pred, "ViT": vit_pred, "CNN": cnn_pred}

    stories = [
        {"title": "clear 1", "mask": (y_true == 1) & (logistic == 1) & (cnn_pred == 1) & (vit_pred == 1)},
        {"title": "2 -> 8", "mask": (y_true == 2) & (logistic == 8) & (cnn_pred == 2)},
        {"title": "5 -> 3", "mask": (y_true == 5) & (logistic == 3) & (cnn_pred == 5)},
        {"title": "4 -> 9", "mask": (y_true == 4) & (logistic == 9) & (cnn_pred == 4) & (vit_pred == 4)},
        {"title": "ViT 4 -> 9", "mask": (y_true == 4) & (vit_pred == 9) & (cnn_pred == 4)},
        {"title": "7 -> 9", "mask": (y_true == 7) & (logistic == 9) & (cnn_pred == 7)},
        {"title": "8 -> 3", "mask": (y_true == 8) & (logistic == 3) & (cnn_pred == 8)},
        {"title": "hard leftover", "mask": (cnn_pred != y_true)},
    ]
    cases = []
    used = set()
    for story in stories:
        idx = choose_by_ink(np.flatnonzero(story["mask"] & ~np.isin(np.arange(len(y_true)), list(used))), images)
        if idx is None:
            continue
        used.add(idx)
        cases.append({"title": story["title"], "index": idx, "true": int(y_true[idx])})
    if not cases:
        print("跳过能力样例图：没有找到对照样本")
        return None

    path = out_dir / "capability_examples.png"
    save_capability_gallery(images, y_true, preds, cases, path)
    compact = {}
    for name, ckpt, builder in (
        ("MLP-8k", Path(args.output) / "mlp_compact" / "best.pt", lambda: build_model("mlp_compact")),
        ("ViT-8k", Path(args.output) / "vit_compact" / "best.pt", lambda: build_model("vit_compact")),
        ("CNN-8k", Path(args.output) / "cnn_compact" / "best.pt", lambda: build_model("cnn_compact")),
    ):
        if ckpt.exists():
            compact[name] = predict_nn_from_checkpoint(builder, ckpt, test_loader, device)
    if compact:
        compact_preds = {"Logistic": logistic, **compact}
        compact_stories = [
            {"title": "clear 1", "mask": (y_true == 1) & (logistic == 1) & (compact.get("CNN-8k", logistic) == 1)},
            {"title": "2 -> 8", "mask": (y_true == 2) & (logistic == 8) & (compact.get("CNN-8k", logistic) == 2)},
            {"title": "5 -> 3", "mask": (y_true == 5) & (logistic == 3) & (compact.get("CNN-8k", logistic) == 5)},
            {"title": "4 -> 9", "mask": (y_true == 4) & (logistic == 9) & (compact.get("CNN-8k", logistic) == 4)},
            {
                "title": "ViT-8k 4 -> 9",
                "mask": (y_true == 4)
                & (compact.get("ViT-8k", logistic) == 9)
                & (compact.get("CNN-8k", logistic) == 4),
            },
            {"title": "7 -> 9", "mask": (y_true == 7) & (logistic == 9) & (compact.get("CNN-8k", logistic) == 7)},
            {
                "title": "MLP-8k fails",
                "mask": (compact.get("MLP-8k", logistic) != y_true) & (compact.get("CNN-8k", logistic) == y_true),
            },
            {"title": "hard leftover", "mask": compact.get("CNN-8k", logistic) != y_true},
        ]
        compact_cases = []
        used = set()
        for story in compact_stories:
            idx = choose_by_ink(np.flatnonzero(story["mask"] & ~np.isin(np.arange(len(y_true)), list(used))), images)
            if idx is None:
                continue
            used.add(idx)
            compact_cases.append({"title": story["title"], "index": idx, "true": int(y_true[idx])})
        if compact_cases:
            matched_dir = Path(args.output) / "matched"
            matched_dir.mkdir(parents=True, exist_ok=True)
            save_capability_gallery(
                images,
                y_true,
                compact_preds,
                compact_cases,
                matched_dir / "capability_examples.png",
            )
    print(f"能力样例图已写入 {path}")
    return path


def save_examples(data_root: Path, path: Path) -> None:
    dataset = datasets.MNIST(data_root, train=True, download=True)
    fig, axes = plt.subplots(2, 10, figsize=(12, 2.8))
    for digit in range(10):
        idx = [i for i, label in enumerate(dataset.targets.tolist()) if label == digit][:2]
        for row, index in enumerate(idx):
            axes[row, digit].imshow(dataset.data[index], cmap="gray")
            axes[row, digit].axis("off")
            if row == 0:
                axes[row, digit].set_title(str(digit))
    fig.suptitle("MNIST training examples")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def f1_from_report(text: str) -> list[float]:
    scores = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or not stripped[0].isdigit() or "avg" in stripped:
            continue
        tokens = stripped.split()
        try:
            _precision, _recall, f1, support = map(float, tokens[-4:])
        except ValueError:
            continue
        if support >= 100:
            scores.append(f1)
    return scores[:10]


def top_confusions(cm: np.ndarray, limit: int = 5) -> list[dict]:
    pairs = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), DIGIT_NAMES[i], DIGIT_NAMES[j]))
    pairs.sort(reverse=True)
    return [{"count": count, "true": true, "pred": pred} for count, true, pred in pairs[:limit]]


def load_mnist_arrays(data_root: Path, seed: int, val_ratio: float):
    train_set = datasets.MNIST(data_root, train=True, download=True)
    test_set = datasets.MNIST(data_root, train=False, download=True)
    x_all = train_set.data.numpy().reshape(len(train_set), -1).astype(np.float64) / 255.0
    y_all = train_set.targets.numpy().astype(np.int64)
    x_test = test_set.data.numpy().reshape(len(test_set), -1).astype(np.float64) / 255.0
    y_test = test_set.targets.numpy().astype(np.int64)
    train_idx, val_idx = split_indices(len(y_all), val_ratio, seed)
    pixel_std = x_all[train_idx].std(axis=0)
    return {
        "x_train": x_all[train_idx],
        "y_train": y_all[train_idx],
        "x_val": x_all[val_idx],
        "y_val": y_all[val_idx],
        "x_test": x_test,
        "y_test": y_test,
        "n_constant_pixels": int(np.sum(pixel_std == 0)),
        "n_low_variance_pixels": int(np.sum(pixel_std < 0.05)),
    }


def mnist_loaders(data_root: Path, batch_size: int, val_ratio: float, seed: int, augment: bool):
    train_ops = []
    if augment:
        train_ops.append(transforms.RandomAffine(degrees=8, translate=(0.08, 0.08)))
    train_ops.extend([transforms.ToTensor(), transforms.Normalize(MNIST_MEAN, MNIST_STD)])
    train_tf = transforms.Compose(train_ops)
    eval_tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(MNIST_MEAN, MNIST_STD),
        ]
    )
    full_train = datasets.MNIST(data_root, train=True, download=True, transform=train_tf)
    full_eval = datasets.MNIST(data_root, train=True, download=True, transform=eval_tf)
    test_set = datasets.MNIST(data_root, train=False, download=True, transform=eval_tf)
    train_idx, val_idx = split_indices(len(full_train), val_ratio, seed)
    train_loader = DataLoader(Subset(full_train, train_idx), batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(Subset(full_eval, val_idx), batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader, [str(c) for c in test_set.classes]


def run_epoch(model, loader, criterion, device, optimizer=None) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * images.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += images.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def predict_classes(model, loader, device):
    model.eval()
    preds, targets = [], []
    for images, labels in loader:
        logits = model(images.to(device))
        preds.append(logits.argmax(dim=1).cpu())
        targets.append(labels)
    return torch.cat(targets).numpy(), torch.cat(preds).numpy()


def cls_key(trial: dict) -> tuple:
    return (trial["val_acc"], -trial["C"])


def train_logistic(args) -> Path:
    data = load_mnist_arrays(Path(args.data_root), args.seed, args.val_ratio)
    out_dir = Path(args.output) / "logistic"
    out_dir.mkdir(parents=True, exist_ok=True)

    best_clf, best = None, None
    trials = []
    for c_value in LOGISTIC_C_GRID:
        clf = LogisticRegression(
            C=c_value,
            solver="lbfgs",
            max_iter=200,
            tol=1e-4,
            random_state=args.seed,
        )
        clf.fit(data["x_train"], data["y_train"])
        train_acc = float((clf.predict(data["x_train"]) == data["y_train"]).mean())
        val_acc = float((clf.predict(data["x_val"]) == data["y_val"]).mean())
        trial = {
            "C": c_value,
            "train_acc": train_acc,
            "val_acc": val_acc,
            "n_iter": int(np.max(clf.n_iter_)),
        }
        trials.append(trial)
        print(f"C={c_value:g}  train_acc={train_acc:.4f}  val_acc={val_acc:.4f}  n_iter={trial['n_iter']}")
        if best is None or cls_key(trial) > cls_key(best):
            best, best_clf = trial, clf

    y_pred = best_clf.predict(data["x_test"])
    test_acc = float((y_pred == data["y_test"]).mean())
    report = classification_report(data["y_test"], y_pred, target_names=DIGIT_NAMES, digits=4, zero_division=0)
    cm = confusion_matrix(data["y_test"], y_pred)

    dump(best_clf, out_dir / "model.joblib")
    save_confusion(cm, DIGIT_NAMES, out_dir / "confusion_matrix.png")
    save_weight_images(best_clf.coef_, out_dir / "weights.png")
    save_c_curve(trials, out_dir / "c_curve.png")
    summary = {
        "model": "logistic",
        "n_parameters": int(best_clf.coef_.size + best_clf.intercept_.size),
        "best": best,
        "train_acc": best["train_acc"],
        "best_val_acc": best["val_acc"],
        "test_acc": test_acc,
        "trials": trials,
        "top_confusions": top_confusions(cm),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "n_constant_pixels": data["n_constant_pixels"],
        "n_low_variance_pixels": data["n_low_variance_pixels"],
        "split": {"train": int(len(data["y_train"])), "val": int(len(data["y_val"])), "test": int(len(data["y_test"]))},
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out_dir / "classification_report.txt").write_text(report)
    print(report)
    print(f"test_acc={test_acc:.4f}  best_val_acc={best['val_acc']:.4f}  C={best['C']}")
    print(f"结果已写入 {out_dir}")
    return out_dir


def train_nn(args, name: str, device: torch.device, augment: bool) -> Path:
    train_loader, val_loader, test_loader, classes = mnist_loaders(
        Path(args.data_root), args.batch_size, args.val_ratio, args.seed, augment=augment
    )
    model = build_model(name).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    out_dir = Path(args.output) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={device}  model={name}  params={count_parameters(model):,}")

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc = -1.0
    best_epoch = 0
    best_path = out_dir / "best.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(
            model, tqdm(train_loader, desc=f"{name} {epoch}"), criterion, device, optimizer
        )
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(
            f"epoch {epoch:02d}  "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f}  "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            torch.save({"model": model.state_dict(), "classes": classes, "args": vars(args)}, best_path)

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    y_true, y_pred = predict_classes(model, test_loader, device)
    test_acc = float((y_true == y_pred).mean())
    report = classification_report(y_true, y_pred, target_names=classes, digits=4, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    save_curves(history, out_dir / "curves.png")
    save_confusion(cm, DIGIT_NAMES, out_dir / "confusion_matrix.png")
    summary = {
        "model": name,
        "params": count_parameters(model),
        "preset": VIT_PRESETS.get(name),
        "augment": augment,
        "best_val_acc": best_acc,
        "best_epoch": best_epoch,
        "test_acc": test_acc,
        "epochs": args.epochs,
        "history": history,
        "top_confusions": top_confusions(cm),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out_dir / "classification_report.txt").write_text(report)
    print(report)
    print(f"test_acc={test_acc:.4f}  best_val_acc={best_acc:.4f} @ epoch {best_epoch}")
    print(f"结果已写入 {out_dir}")
    return out_dir


def load_metrics(path: Path) -> dict:
    return json.loads((path / "metrics.json").read_text())


def collect_row(name: str, metrics: dict, source: str) -> dict:
    report = metrics.get("classification_report", "")
    params = metrics.get("params", metrics.get("n_parameters", metrics.get("n_support")))
    return {
        "name": name,
        "display": DISPLAY[name],
        "params": params,
        "best_val_acc": metrics.get("best_val_acc", metrics.get("best", {}).get("val_acc")),
        "test_acc": metrics["test_acc"],
        "f1": f1_from_report(report),
        "source": source,
    }


def save_accuracy_bar(rows: list[dict], path: Path) -> None:
    labels = [row["display"] for row in rows]
    accs = [row["test_acc"] for row in rows]
    fig, ax = plt.subplots(figsize=(max(7.6, 0.85 * len(labels) + 2.0), 4.8))
    colors = []
    for row in rows:
        if row["name"] == "svm_rbf":
            colors.append("#6B7FD7")
        elif row["name"].startswith("svm") or row["name"] == "logistic":
            colors.append("#4C78A8")
        elif row["name"].startswith("mlp"):
            colors.append("#F58518")
        elif "cnn" in row["name"] or row["name"] == "lenet":
            colors.append("#54A24B")
        else:
            colors.append("#B279A2")
    bars = ax.bar(labels, accs, color=colors)
    lo, hi = min(accs), max(accs)
    pad = max(0.006, (hi - lo) * 0.08)
    ax.set_ylim(lo - pad, hi + max(0.01, (hi - lo) * 0.18))
    ax.set_ylabel("Test accuracy")
    ax.set_title("MNIST test accuracy")
    ax.tick_params(axis="x", rotation=25)
    label_offset = max(0.0015, (hi - lo) * 0.03)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, acc + label_offset, f"{acc:.4f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_f1_heatmap(rows: list[dict], path: Path) -> None:
    usable = [row for row in rows if len(row["f1"]) == 10 and min(row["f1"]) >= 0.5]
    grid = np.array([row["f1"] for row in usable], dtype=np.float64)
    fig, ax = plt.subplots(figsize=(8.5, max(5.2, 0.38 * len(usable) + 1.8)))
    image = ax.imshow(grid, vmin=max(0.85, float(grid.min()) - 0.02), vmax=1.0, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(10))
    ax.set_xticklabels(DIGIT_NAMES)
    ax.set_yticks(range(len(usable)))
    ax.set_yticklabels([row["display"] for row in usable])
    ax.set_xlabel("Digit")
    ax.set_title("Per-digit F1")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_params_scatter(rows: list[dict], path: Path) -> None:
    offsets = {
        "logistic": (10, 12),
        "svm_linear": (10, -14),
        "mlp_linear": (28, -2),
        "mlp_compact": (14, 6),
        "mlp_shallow": (8, -12),
        "svm_rbf": (16, -14),
        "mlp_deep": (8, -12),
        "vit_compact": (14, 4),
        "vit_tiny": (8, -14),
        "vit": (-18, 10),
        "cnn_compact": (10, 12),
        "lenet": (8, 8),
        "small_cnn": (8, 8),
    }
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for row in rows:
        params = row["params"]
        if params is None:
            continue
        ax.scatter(params, row["test_acc"], s=55)
        dx, dy = offsets.get(row["name"], (6, 4))
        ax.annotate(row["display"], (params, row["test_acc"]), textcoords="offset points", xytext=(dx, dy), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Parameters or support vectors")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Capacity vs accuracy")
    ys = [row["test_acc"] for row in rows if row["params"] is not None]
    ax.set_ylim(min(ys) - 0.03, 1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_matched_curves(histories: dict[str, dict], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, history in histories.items():
        epochs = range(1, len(history["val_acc"]) + 1)
        axes[0].plot(epochs, history["val_loss"], label=DISPLAY.get(name, name))
        axes[1].plot(epochs, history["val_acc"], label=DISPLAY.get(name, name))
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("val loss")
    axes[0].set_title("Validation cross-entropy")
    axes[0].legend()
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("val accuracy")
    axes[1].set_title("Validation accuracy")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def collect_matched(args) -> Path:
    out_dir = Path(args.output) / "matched"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    histories = {}
    sources = {
        "logistic": Path(args.output) / "logistic",
        "svm_linear": EXISTING["svm_linear"],
        "mlp_compact": Path(args.output) / "mlp_compact",
        "cnn_compact": Path(args.output) / "cnn_compact",
        "vit_compact": Path(args.output) / "vit_compact",
    }
    for name in MATCHED_ORDER:
        path = sources[name]
        if not (path / "metrics.json").exists():
            print(f"跳过 {name}：找不到 {path / 'metrics.json'}")
            continue
        metrics = load_metrics(path)
        rows.append(collect_row(name, metrics, "matched"))
        if "history" in metrics:
            histories[name] = metrics["history"]
    save_accuracy_bar(rows, out_dir / "accuracy_bar.png")
    save_f1_heatmap(rows, out_dir / "f1_heatmap.png")
    if histories:
        save_matched_curves(histories, out_dir / "val_curves.png")
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print(f"容量对齐对比图已写入 {out_dir}")
    for row in rows:
        print(
            f"{row['display']:10s}  params={row['params']}  "
            f"test={row['test_acc']:.4f}  val={row['best_val_acc']}"
        )
    return out_dir


def collect_results(args) -> Path:
    out_dir = Path(args.output) / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    local = {
        "logistic": Path(args.output) / "logistic",
        "vit_tiny": Path(args.output) / "vit_tiny",
        "vit": Path(args.output) / "vit",
        "mlp_compact": Path(args.output) / "mlp_compact",
        "cnn_compact": Path(args.output) / "cnn_compact",
        "vit_compact": Path(args.output) / "vit_compact",
    }
    for name, path in {**EXISTING, **local}.items():
        if not (path / "metrics.json").exists():
            print(f"跳过 {name}：找不到 {path / 'metrics.json'}")
            continue
        source = "existing" if name in EXISTING else "this_run"
        rows.append(collect_row(name, load_metrics(path), source))
    order = [
        "logistic",
        "svm_linear",
        "mlp_linear",
        "mlp_compact",
        "mlp_shallow",
        "svm_rbf",
        "mlp_deep",
        "vit_compact",
        "vit_tiny",
        "vit",
        "cnn_compact",
        "lenet",
        "small_cnn",
    ]
    index = {row["name"]: row for row in rows}
    rows = [index[name] for name in order if name in index]

    save_accuracy_bar(rows, out_dir / "overview_accuracy.png")
    save_accuracy_bar(rows, out_dir / "overview_all.png")
    save_accuracy_bar(rows, out_dir / "accuracy_bar.png")
    save_f1_heatmap(rows, out_dir / "f1_heatmap.png")
    save_f1_heatmap(rows, out_dir / "f1_heatmap_all.png")
    save_params_scatter(rows, out_dir / "params_vs_acc.png")
    save_params_scatter(rows, out_dir / "capacity_vs_accuracy.png")
    save_params_scatter(rows, out_dir / "capacity_vs_accuracy_all.png")
    collect_capability_examples(args, out_dir)
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print(f"对比图已写入 {out_dir}")
    for row in rows:
        print(f"{row['display']:14s}  test={row['test_acc']:.4f}  val={row['best_val_acc']}")
    return out_dir


def parse_args():
    parser = argparse.ArgumentParser(description="Logistic / ViT on MNIST, then compare with existing methods")
    parser.add_argument(
        "--model",
        choices=["logistic", "vit_tiny", "vit", "mlp_compact", "cnn_compact", "vit_compact", "matched", "collect", "all"],
        default="matched",
    )
    parser.add_argument("--data-root", default=str(default_data_root()))
    parser.add_argument("--output", default=str(ROOT / "outputs"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    Path(args.output).mkdir(parents=True, exist_ok=True)
    example_src = HOMEWORK / "SVM for classification and regression" / "outputs" / "mnist_examples.png"
    example_dst = Path(args.output) / "mnist_examples.png"
    if example_src.exists() and not example_dst.exists():
        shutil.copy(example_src, example_dst)
    else:
        save_examples(Path(args.data_root), example_dst)

    if args.model == "all":
        models = ["logistic", "vit_tiny", "vit", "collect"]
    elif args.model == "matched":
        models = list(COMPACT_MODELS) + ["matched"]
    else:
        models = [args.model]
    device = torch.device(args.device) if args.device else get_device()
    for name in models:
        if name == "logistic":
            train_logistic(args)
        elif name in COMPACT_MODELS:
            train_nn(args, name, device, augment=False)
        elif name in VIT_PRESETS:
            train_nn(args, name, device, augment=True)
        elif name == "matched":
            collect_matched(args)
        elif name == "collect":
            collect_results(args)


if __name__ == "__main__":
    main()
