# -*- coding: utf-8 -*-
"""
CNN pour reconnaître des nombres composés de plusieurs chiffres MNIST.

Le réseau est entraîné uniquement avec les images officielles MNIST.
Les exemples multi-chiffres sont fabriqués par ce programme à partir des
images du jeu d'entraînement : aucun autre dataset ni OCR n'est utilisé.
"""

import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from PIL import Image


# Reproductibilité : les résultats peuvent varier légèrement selon le matériel.
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
FAIL_DIR = OUT_DIR / "failures"


class DigitCNN(nn.Module):
    """Petit CNN qui reçoit une image MNIST 1x28x28 et prédit un chiffre."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        # Les logits sont convertis en probabilités avec softmax lors de la prédiction.
        return self.classifier(self.features(x))


def get_datasets():
    """Charge MNIST officiel. L'augmentation ne concerne que l'expérience 2."""
    plain = transforms.Compose([transforms.ToTensor()])
    augmented = transforms.Compose([
        transforms.RandomAffine(
            degrees=12,
            translate=(0.10, 0.10),
            scale=(0.90, 1.10),
            shear=8,
        ),
        transforms.ToTensor(),
    ])

    train_plain = datasets.MNIST(DATA_DIR, train=True, download=True, transform=plain)
    train_aug = datasets.MNIST(DATA_DIR, train=True, download=True, transform=augmented)
    test = datasets.MNIST(DATA_DIR, train=False, download=True, transform=plain)

    # Séparation du jeu d'entraînement officiel :
    # 0-49999 pour apprendre, 50000-59999 pour fabriquer des exemples multi-chiffres
    # d'évaluation. Aucun chiffre du test officiel n'est utilisé pour l'entraînement.
    train_indices = list(range(0, 50000))
    heldout_indices = list(range(50000, 60000))
    return train_plain, train_aug, test, train_indices, heldout_indices


def train_model(dataset, indices, epochs, device, batch_size=128):
    """Entraîne le CNN sur les seules images MNIST indiquées."""
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    model = DigitCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        seen = 0

        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            # Propagation avant : le CNN calcule les scores des 10 classes.
            logits = model(images)
            loss = loss_fn(logits, labels)

            # Rétropropagation : calcul des gradients puis mise à jour des poids.
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            seen += labels.size(0)

        print(
            f"Époque {epoch + 1}/{epochs} - "
            f"loss={total_loss / seen:.4f} - accuracy train={correct / seen:.4f}"
        )

    return model


@torch.no_grad()
def evaluate_single_digits(model, test_dataset, device):
    """Mesure l'exactitude sur le jeu officiel MNIST de test."""
    loader = DataLoader(test_dataset, batch_size=256, shuffle=False, num_workers=0)
    model.eval()
    correct, total = 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        predictions = model(images).argmax(1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return correct / total


def make_multidigit_image(source_dataset, min_digits=2, max_digits=5):
    """
    Compose un nombre sur fond noir à partir d'images MNIST.
    Les chiffres sont agrandis légèrement et placés de gauche à droite.
    """
    count = random.randint(min_digits, max_digits)
    canvas_h = 64
    gap = random.randint(2, 7)
    pieces = []
    labels = []

    for _ in range(count):
        index = random.randrange(len(source_dataset))
        digit_tensor, label = source_dataset[index]
        digit = (digit_tensor.squeeze(0).numpy() * 255).astype(np.uint8)

        # Petite variation de taille pour éviter des compositions identiques.
        scale = random.uniform(0.90, 1.15)
        new_w = max(18, int(28 * scale))
        new_h = max(18, int(28 * scale))
        digit = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

        # Une légère rotation crée une variation réaliste sans changer le label.
        angle = random.uniform(-7, 7)
        matrix = cv2.getRotationMatrix2D((new_w / 2, new_h / 2), angle, 1.0)
        digit = cv2.warpAffine(digit, matrix, (new_w, new_h))

        pieces.append(digit)
        labels.append(str(int(label)))

    total_w = sum(piece.shape[1] for piece in pieces) + gap * (len(pieces) - 1) + 12
    canvas = np.zeros((canvas_h, total_w), dtype=np.uint8)
    x = 6

    for piece in pieces:
        h, w = piece.shape
        y = (canvas_h - h) // 2 + random.randint(-2, 2)
        y = max(0, min(canvas_h - h, y))
        # Maximum pixel : les chiffres sont dessinés en blanc sur fond noir.
        region = canvas[y:y + h, x:x + w]
        canvas[y:y + h, x:x + w] = np.maximum(region, piece)
        x += w + gap

    return canvas, "".join(labels)


def build_multidigit_set(source_dataset, amount):
    return [make_multidigit_image(source_dataset) for _ in range(amount)]


def segment_simple(image):
    """Segmentation de base : une boîte par composante blanche détectée."""
    _, binary = cv2.threshold(image, 25, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w >= 3 and h >= 5:
            boxes.append((x, y, w, h))

    return sorted(boxes, key=lambda box: box[0])


def segment_improved(image):
    """
    Segmentation améliorée : composantes connexes + projection verticale.
    Si une boîte est anormalement large, on cherche une vallée dans la projection
    pour essayer de la diviser en plusieurs chiffres.
    """
    boxes = segment_simple(image)
    refined = []

    for x, y, w, h in boxes:
        crop = image[y:y + h, x:x + w]
        projection = np.count_nonzero(crop > 25, axis=0)

        # Un chiffre isolé est généralement moins large que cette limite.
        if w > 0.85 * h and w >= 30:
            middle_start = max(1, int(w * 0.25))
            middle_end = min(w - 1, int(w * 0.75))
            if middle_end > middle_start:
                valley = middle_start + int(np.argmin(projection[middle_start:middle_end]))
                if projection[valley] <= max(1, int(0.08 * h)):
                    refined.append((x, y, valley, h))
                    refined.append((x + valley, y, w - valley, h))
                    continue

        refined.append((x, y, w, h))

    return sorted(
        [b for b in refined if b[2] >= 3 and b[3] >= 5],
        key=lambda box: box[0],
    )


def crop_to_mnist(image, box):
    """Recadre un chiffre, le centre dans un carré et le redimensionne en 28x28."""
    x, y, w, h = box
    crop = image[y:y + h, x:x + w]
    side = max(w, h) + 8
    square = np.zeros((side, side), dtype=np.uint8)
    offset_x = (side - w) // 2
    offset_y = (side - h) // 2
    square[offset_y:offset_y + h, offset_x:offset_x + w] = crop
    resized = cv2.resize(square, (28, 28), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(resized.astype(np.float32) / 255.0)
    return tensor.unsqueeze(0).unsqueeze(0)


@torch.no_grad()
def predict_number(model, image, device, improved=False):
    """Segmente une image de nombre puis prédit chaque chiffre de gauche à droite."""
    boxes = segment_improved(image) if improved else segment_simple(image)
    if not boxes:
        return "", [], boxes

    model.eval()
    predictions = []
    probabilities = []

    for box in boxes:
        digit_tensor = crop_to_mnist(image, box).to(device)
        probs = torch.softmax(model(digit_tensor), dim=1)[0]
        predicted = int(probs.argmax().item())
        predictions.append(str(predicted))
        probabilities.append(float(probs.max().item()))

    return "".join(predictions), probabilities, boxes


def evaluate_multidigit(model, examples, device, improved=False, save_failures=False, prefix=""):
    """Calcule exactitude chiffre par chiffre et exactitude du nombre entier."""
    digit_correct = 0
    digit_total = 0
    number_correct = 0
    failures_saved = 0

    if save_failures:
        FAIL_DIR.mkdir(parents=True, exist_ok=True)

    for index, (image, truth) in enumerate(examples):
        prediction, _, _ = predict_number(model, image, device, improved)
        matched = sum(a == b for a, b in zip(prediction, truth))
        digit_correct += matched
        # Les chiffres manquants ou supplémentaires comptent comme des erreurs.
        digit_total += max(len(prediction), len(truth))
        is_correct = prediction == truth
        number_correct += int(is_correct)

        if save_failures and not is_correct and failures_saved < 10:
            path = FAIL_DIR / f"{prefix}_failure_{failures_saved + 1}.png"
            cv2.imwrite(str(path), image)
            with open(path.with_suffix(".txt"), "w", encoding="utf-8") as file:
                file.write(
                    f"Vérité terrain : {truth}\n"
                    f"Prédiction : {prediction}\n"
                    "Cause probable à vérifier : segmentation imparfaite, "
                    "chiffres proches ou écriture ambiguë, ou mauvaise classification.\n"
                )
            failures_saved += 1

    digit_accuracy = digit_correct / digit_total if digit_total else 0.0
    exact_accuracy = number_correct / len(examples) if examples else 0.0
    return digit_accuracy, exact_accuracy


def save_metrics(rows):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "metrics.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["experiment", "single_digit_accuracy",
                        "multidigit_digit_accuracy", "exact_number_accuracy"]
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--multi-test", type=int, default=500)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FAIL_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Appareil utilisé : {device}")

    train_plain, train_aug, official_test, train_indices, heldout_indices = get_datasets()

    print("\nCréation des exemples multi-chiffres à partir de MNIST train...")
    # Les compositions d'entraînement et de test utilisent deux sous-ensembles
    # distincts du MNIST train pour limiter la réutilisation des mêmes écritures.
    multi_test = build_multidigit_set(
        Subset(train_plain, heldout_indices), args.multi_test
    )

    # Sauvegarde d'un exemple pour l'animation Manim.
    cv2.imwrite(str(OUT_DIR / "sample_multidigit.png"), multi_test[0][0])

    rows = []

    # EXPÉRIENCE 1 : baseline sans augmentation.
    print("\n=== EXPÉRIENCE 1 : CNN baseline ===")
    baseline = train_model(train_plain, train_indices, args.epochs, device)
    single_acc = evaluate_single_digits(baseline, official_test, device)
    multi_digit_acc, exact_acc = evaluate_multidigit(
        baseline, multi_test, device, improved=False,
        save_failures=True, prefix="baseline"
    )
    rows.append({
        "experiment": "Baseline : CNN + segmentation simple",
        "single_digit_accuracy": round(single_acc, 4),
        "multidigit_digit_accuracy": round(multi_digit_acc, 4),
        "exact_number_accuracy": round(exact_acc, 4),
    })
    torch.save(baseline.state_dict(), OUT_DIR / "baseline.pt")

    # EXPÉRIENCE 2 : même architecture, seule l'augmentation change.
    print("\n=== EXPÉRIENCE 2 : CNN avec augmentation ===")
    augmented = train_model(train_aug, train_indices, args.epochs, device)
    single_acc = evaluate_single_digits(augmented, official_test, device)
    multi_digit_acc, exact_acc = evaluate_multidigit(
        augmented, multi_test, device, improved=False,
        save_failures=True, prefix="augmentation"
    )
    rows.append({
        "experiment": "Amélioration 1 : augmentation + segmentation simple",
        "single_digit_accuracy": round(single_acc, 4),
        "multidigit_digit_accuracy": round(multi_digit_acc, 4),
        "exact_number_accuracy": round(exact_acc, 4),
    })
    torch.save(augmented.state_dict(), OUT_DIR / "augmentation.pt")

    # EXPÉRIENCE 3 : mêmes poids augmentés, seule la segmentation change.
    print("\n=== EXPÉRIENCE 3 : augmentation + segmentation améliorée ===")
    multi_digit_acc, exact_acc = evaluate_multidigit(
        augmented, multi_test, device, improved=True,
        save_failures=True, prefix="segmentation"
    )
    rows.append({
        "experiment": "Amélioration 2 : augmentation + segmentation améliorée",
        "single_digit_accuracy": round(single_acc, 4),
        "multidigit_digit_accuracy": round(multi_digit_acc, 4),
        "exact_number_accuracy": round(exact_acc, 4),
    })

    save_metrics(rows)
    print("\n=== RÉSULTATS ===")
    for row in rows:
        print(row)
    print(f"\nTableau sauvegardé dans : {OUT_DIR / 'metrics.csv'}")
    print(f"Exemples d'échecs sauvegardés dans : {FAIL_DIR}")


if __name__ == "__main__":
    main()
