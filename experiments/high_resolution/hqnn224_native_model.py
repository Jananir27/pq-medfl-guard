"""HQNN operating on original 224x224 PathMNIST images.

No explicit input resizing.
Keeps the original CNN and four-qubit quantum circuit.
"""

import torch.nn as nn
from model_qnn import HybridQNN, N_QUBITS


class HQNN224Native(HybridQNN):

    def __init__(self):
        super().__init__()

        # Original CNN: 224 -> 112 -> 56
        # Output: 16 feature maps of size 56x56.
        #
        # Replace only the linear input dimension.
        self.pre_quantum = nn.Linear(
            16 * 56 * 56,
            N_QUBITS
        )
