import argparse
import csv

import medmnist
import numpy as np
import torch
from medmnist import INFO
from torch.utils.data import DataLoader
from torchvision import transforms

from compare_classical_qnn_multiseed import ClassicalCNN
from federated_qnn_teacher_guided import TeacherGuidedQNN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-checkpoint", required=True)
    parser.add_argument("--student-checkpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--prefix", default="qnn_classwise_seed42")
    args = parser.parse_args()

    torch.set_num_threads(2)

    info = INFO["pathmnist"]
    dataset_class = getattr(medmnist, info["python_class"])

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])

    dataset = dataset_class(
        split="val", transform=transform, download=True
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=0
    )

    teacher = ClassicalCNN()
    teacher.load_state_dict(
        torch.load(args.teacher_checkpoint,
                   map_location="cpu", weights_only=True)
    )
    teacher.eval()

    student = TeacherGuidedQNN(teacher)
    student.load_state_dict(
        torch.load(args.student_checkpoint,
                   map_location="cpu", weights_only=True)
    )
    student.eval()

    num_classes = len(info["label"])
    matrices = {
        "teacher": np.zeros((num_classes, num_classes), dtype=int),
        "student": np.zeros((num_classes, num_classes), dtype=int),
    }

    with torch.no_grad():
        for batch_index, (images, labels) in enumerate(loader):
            actual = labels.reshape(-1).long().numpy()

            for name, model in [
                ("teacher", teacher),
                ("student", student),
            ]:
                predicted = model(images).argmax(1).numpy()
                np.add.at(matrices[name], (actual, predicted), 1)

            if (batch_index + 1) % 100 == 0:
                print(
                    f"Processed {(batch_index + 1) * args.batch_size} images",
                    flush=True
                )

    for name, matrix in matrices.items():
        filename = f"{args.prefix}_{name}_confusion.csv"
        np.savetxt(filename, matrix, delimiter=",", fmt="%d")

        total = matrix.sum()
        accuracy = 100 * np.trace(matrix) / total
        print(f"\n{name.upper()} accuracy: {accuracy:.4f}%")

        rows = []
        for index in range(num_classes):
            count = matrix[index].sum()
            correct = matrix[index, index]
            recall = 100 * correct / count if count else float("nan")

            rows.append({
                "class_id": index,
                "class_name": str(info["label"][str(index)]),
                "support": int(count),
                "correct": int(correct),
                "recall_percent": round(recall, 4),
                "predicted_count": int(matrix[:, index].sum()),
            })

            print(
                f"Class {index}: "
                f"support={count}, "
                f"recall={recall:.2f}%, "
                f"predicted={matrix[:, index].sum()}"
            )

        with open(
            f"{args.prefix}_{name}_classwise.csv",
            "w", newline=""
        ) as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    print("\nClass-wise analysis completed.", flush=True)


if __name__ == "__main__":
    main()
