
import torch
import torch.nn as nn
import pennylane as qml

# --------------------------------------------------
# Configuration
# --------------------------------------------------

N_QUBITS = 4
N_LAYERS = 2
NUM_CLASSES = 9

# --------------------------------------------------
# Quantum simulator
# --------------------------------------------------

# Optimized CPU simulator for Gorina11
device = qml.device("lightning.qubit", wires=N_QUBITS)


# --------------------------------------------------
# Quantum circuit
# --------------------------------------------------

@qml.qnode(device, interface="torch", diff_method="adjoint")
def quantum_circuit(inputs, weights):
    # Encode classical features into quantum rotations
    qml.AngleEmbedding(
        inputs,
        wires=range(N_QUBITS),
        rotation="Y"
    )

    # Trainable quantum circuit
    qml.StronglyEntanglingLayers(
        weights,
        wires=range(N_QUBITS)
    )

    # Measure expectation values
    return [
        qml.expval(qml.PauliZ(i))
        for i in range(N_QUBITS)
    ]


# --------------------------------------------------
# Hybrid quantum neural network
# --------------------------------------------------

class HybridQNN(nn.Module):

    def __init__(self):
        super().__init__()

        # Classical CNN feature extractor
        self.features = nn.Sequential(
            nn.Conv2d(
                3, 8,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(
                8, 16,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # Map CNN features to four quantum inputs
        self.pre_quantum = nn.Linear(
            16 * 7 * 7,
            N_QUBITS
        )

        # Quantum neural network layer
        self.quantum = qml.qnn.TorchLayer(
            quantum_circuit,
            weight_shapes={
                "weights": (
                    N_LAYERS,
                    N_QUBITS,
                    3
                )
            }
        )

        # Final classification layer
        self.classifier = nn.Linear(
            N_QUBITS,
            NUM_CLASSES
        )

    def forward(self, x):

        # Classical feature extraction
        x = self.features(x)

        # Flatten CNN output
        x = torch.flatten(x, start_dim=1)

        # Scale quantum inputs to [-pi, pi]
        x = torch.tanh(
            self.pre_quantum(x)
        ) * torch.pi

        # Quantum circuit
        x = self.quantum(x)

        # Nine-class classification
        x = self.classifier(x)

        return x

