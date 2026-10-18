import copy

import torch
import torch.nn as nn


class QNNClient:
    def __init__(
        self,
        client_id,
        train_loader,
        learning_rate=0.003,
        local_epochs=1,
    ):
        self.client_id = client_id
        self.train_loader = train_loader
        self.learning_rate = learning_rate
        self.local_epochs = local_epochs

    def train(self, global_model, device):

        # PennyLane lightning.qubit contains a C++ state-vector
        # object that cannot be copied using copy.deepcopy().
        #
        # Models implementing clone_for_client() create a fresh
        # quantum simulator and load the global model weights.
        #
        # Preserve the original behavior for other model types.
        if hasattr(global_model, "clone_for_client"):
            local_model = global_model.clone_for_client().to(device)
        else:
            local_model = copy.deepcopy(global_model).to(device)

        local_model.train()

        # Train only parameters that are not frozen.
        trainable_parameters = [
            p for p in local_model.parameters()
            if p.requires_grad
        ]

        if not trainable_parameters:
            raise ValueError("No trainable parameters in client model")

        optimizer = torch.optim.Adam(
            trainable_parameters,
            lr=self.learning_rate,
        )

        criterion = nn.CrossEntropyLoss()

        total_loss = 0.0
        total_processed_samples = 0

        for _ in range(self.local_epochs):
            for images, labels in self.train_loader:

                images = images.to(device)
                labels = labels.view(-1).long().to(device)

                optimizer.zero_grad()

                predictions = local_model(images)
                loss = criterion(predictions, labels)

                loss.backward()
                optimizer.step()

                batch_size = images.size(0)

                total_loss += loss.item() * batch_size
                total_processed_samples += batch_size

        if total_processed_samples == 0:
            raise ValueError("Client training loader is empty")

        average_loss = (
            total_loss / total_processed_samples
        )

        model_parameters = {
            name: parameter.detach().cpu().clone()
            for name, parameter
            in local_model.state_dict().items()
        }

        number_of_samples = len(
            self.train_loader.dataset
        )

        return {
            "client_id": self.client_id,
            "model_parameters": model_parameters,
            "number_of_samples": number_of_samples,
            "loss": average_loss,
        }
