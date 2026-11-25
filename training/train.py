"""Train and compare waste classifiers, then export the selected model."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import onnx
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, models, transforms

SIZE = 128
SEED = 42
ROOT = Path(__file__).resolve().parents[1]
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def cnn(classes):
    return nn.Sequential(
        nn.Conv2d(3, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(24, 48, 3, padding=1), nn.BatchNorm2d(48), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(48, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(),
        nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Dropout(0.25), nn.Linear(1536, classes),
    )


@torch.no_grad()
def predict(model, batches, device):
    model.eval()
    labels, predictions = [], []
    for images, batch_labels in batches:
        labels.extend(batch_labels.tolist())
        predictions.extend(model(images.to(device)).argmax(1).cpu().tolist())
    return labels, predictions


def fit(name, model, train, val, device, epochs, lr):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    best_score, best_state, history = -1, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        for images, labels in train:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
        truth, predicted = predict(model, val, device)
        score = f1_score(truth, predicted, average="macro", zero_division=0)
        history.append(round(float(score), 4))
        print(f"{name} epoch {epoch}/{epochs} validation macro F1 {score:.3f}", flush=True)
        if score > best_score:
            best_score, best_state = score, deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return best_score, history


@torch.no_grad()
def features(extractor, batches, device):
    vectors, labels = [], []
    for images, batch_labels in batches:
        vectors.append(extractor(images.to(device)).cpu())
        labels.append(batch_labels)
    return TensorDataset(torch.cat(vectors), torch.cat(labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/dataset-resized")
    parser.add_argument("--cnn-epochs", type=int, default=12)
    parser.add_argument("--transfer-epochs", type=int, default=20)
    args = parser.parse_args()
    if min(args.cnn_epochs, args.transfer_epochs) < 1:
        parser.error("Epoch counts must be positive.")
    torch.manual_seed(SEED)
    torch.set_num_threads(min(6, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training on {device}", flush=True)
    preprocess = transforms.Compose([
        transforms.Resize((SIZE, SIZE)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)
    ])
    training_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(), transforms.RandomRotation(12),
        transforms.ColorJitter(brightness=0.15, contrast=0.15), preprocess,
    ])
    clean = datasets.ImageFolder(args.data, transform=preprocess)
    augmented = datasets.ImageFolder(args.data, transform=training_transform)
    train_ids, other_ids = train_test_split(
        np.arange(len(clean)), test_size=0.30, random_state=SEED, stratify=clean.targets
    )
    val_ids, test_ids = train_test_split(
        other_ids, test_size=0.5, random_state=SEED, stratify=np.asarray(clean.targets)[other_ids]
    )
    assert len(set(train_ids) | set(val_ids) | set(test_ids)) == len(clean)

    def batches(dataset, indices, shuffle=False):
        return DataLoader(Subset(dataset, indices), batch_size=64, shuffle=shuffle)

    val, test = batches(clean, val_ids), batches(clean, test_ids)
    names = clean.classes
    backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    extractor = nn.Sequential(backbone.features, nn.AdaptiveAvgPool2d(1), nn.Flatten()).to(device).eval()
    extractor.requires_grad_(False)
    head = nn.Linear(backbone.last_channel, len(names))
    cached_train = features(extractor, batches(clean, train_ids), device)
    cached_val = features(extractor, val, device)
    transfer_score, transfer_history = fit(
        "MobileNetV2", head, DataLoader(cached_train, batch_size=64, shuffle=True),
        DataLoader(cached_val, batch_size=64), device, args.transfer_epochs, 0.002,
    )
    transfer = nn.Sequential(extractor, head)
    baseline = cnn(len(names))
    baseline_score, baseline_history = fit(
        "Custom CNN", baseline, batches(augmented, train_ids, shuffle=True), val,
        device, args.cnn_epochs, 0.001,
    )
    experiments = [
        ("Custom CNN", baseline, baseline_score, baseline_history),
        ("MobileNetV2", transfer, transfer_score, transfer_history),
    ]
    winner = max(experiments, key=lambda experiment: experiment[2])
    metrics = []
    for name, model, score, history in experiments:
        truth, predictions = predict(model, test, device)
        if name == winner[0]:
            selected_predictions = dict(zip(test_ids, predictions))
        metrics.append({
            "name": name, "validationMacroF1": score, "validationHistory": history,
            "accuracy": accuracy_score(truth, predictions),
            "macroF1": f1_score(truth, predictions, average="macro", zero_division=0),
            "confusionMatrix": confusion_matrix(truth, predictions, labels=range(len(names))).tolist(),
        })
    output = ROOT / "public"
    (output / "models").mkdir(parents=True, exist_ok=True)
    model_path = output / "models/waste.onnx"
    torch.onnx.export(
        winner[1].cpu().eval(), torch.zeros(1, 3, SIZE, SIZE), str(model_path),
        input_names=["image"], output_names=["logits"], opset_version=17, dynamo=False,
    )
    onnx.checker.check_model(str(model_path))
    (output / "samples").mkdir(exist_ok=True)
    for label in ("plastic", "paper", "metal"):
        matching = [index for index in test_ids if names[clean.targets[index]] == label]
        # Curate demo inputs from correctly classified test photos when available.
        sample = clean.samples[next(
            (index for index in matching if selected_predictions[index] == clean.targets[index]),
            matching[0],
        )][0]
        copyfile(sample, output / f"samples/{label}.jpg")
    report = {
        "classes": names, "imageSize": SIZE, "mean": MEAN, "std": STD, "seed": SEED,
        "split": {"train": len(train_ids), "validation": len(val_ids), "test": len(test_ids)},
        "selectedModel": winner[0], "models": metrics,
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Exported {winner[0]} and measured results.", flush=True)


if __name__ == "__main__":
    main()
