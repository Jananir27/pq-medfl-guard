import copy

import torch
import torch.nn as nn

from config import LOCAL_EPOCHS, LEARNING_RATE


class FLClient:
    def __init__(self, client_id, train_loader):
        self.client_id = client_id
        self.train_loader = train_loader

    def train(self, global_model, device):
        local_model = copy.deepcopy(
            global_model
        ).to(device)

        local_model.train()

        optimizer = torch.optim.Adam(
            local_model.parameters(),
            lr=LEARNING_RATE,
        )

        criterion = nn.CrossEntropyLoss()

        total_loss = 0.0
        total_processed_samples = 0

        for _ in range(LOCAL_EPOCHS):
            for images, labels in self.train_loader:
                images = images.to(device)
                labels = (
                    labels.squeeze()
                    .long()
                    .to(device)
                )

                optimizer.zero_grad()

                predictions = local_model(images)
                loss = criterion(predictions, labels)

                loss.backward()
                optimizer.step()

                batch_size = images.size(0)

                total_loss += (
                    loss.item() * batch_size
                )

                total_processed_samples += batch_size

        average_loss = (
            total_loss / total_processed_samples
        )

        model_parameters = copy.deepcopy(
            local_model.state_dict()
        )

        number_of_samples = len(
            self.train_loader.dataset
        )

        return {
            "client_id": self.client_id,
            "model_parameters": model_parameters,
            "number_of_samples": number_of_samples,
            "loss": average_loss,
        }
