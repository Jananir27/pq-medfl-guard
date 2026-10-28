import numpy as np
import torch

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
)


def evaluate_model(model, test_loader, device):
    model.eval()

    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)

            labels = (
                labels.squeeze()
                .long()
                .to(device)
            )

            outputs = model(images)

            probabilities = torch.softmax(
                outputs,
                dim=1,
            )

            predictions = outputs.argmax(dim=1)

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

    accuracy = accuracy_score(
        all_labels,
        all_predictions,
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0,
    )

    try:
        auroc = roc_auc_score(
            all_labels,
            np.asarray(all_probabilities),
            multi_class="ovr",
            average="macro",
        )
    except ValueError:
        auroc = float("nan")

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "auroc": auroc,
    }
