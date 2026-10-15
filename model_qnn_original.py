
import torch
import torch.nn as nn
import pennylane as qml

N_QUBITS = 4
N_LAYERS = 2
NUM_CLASSES = 9

device = qml.device("default.qubit", wires=N_QUBITS)

@qml.qnode(device, interface="torch", diff_method="best")
def quantum_circuit(inputs, weights):
    qml.AngleEmbedding(
        inputs,
        wires=range(N_QUBITS),
        rotation="Y"
    )

    qml.StronglyEntanglingLayers(
        weights,
        wires=range(N_QUBITS)
    )

    return [
        qml.expval(qml.PauliZ(i))
        for i in range(N_QUBITS)
    ]


class HybridQNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.pre_quantum = nn.Linear(
            16 * 7 * 7, N_QUBITS
        )

        weight_shapes = {
            "weights": (N_LAYERS, N_QUBITS, 3)
        }

        self.quantum = qml.qnn.TorchLayer(
            quantum_circuit,
            weight_shapes
        )

        self.classifier = nn.Linear(
            N_QUBITS, NUM_CLASSES
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, start_dim=1)
        x = torch.tanh(self.pre_quantum(x)) * torch.pi
        x = self.quantum(x)
        x = self.classifier(x)
        return x

