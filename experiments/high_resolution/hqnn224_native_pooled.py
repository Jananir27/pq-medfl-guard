"""Native 224x224 HQNN with CNN feature pooling.

No explicit input-image resizing.
Preserves the original four-qubit quantum circuit.
"""

import torch.nn as nn
from model_qnn import HybridQNN


class HQNN224NativePooled(HybridQNN):
    def __init__(self):
        super().__init__()

        # Input: original 3 x 224 x 224
        # Existing CNN -> 16 x 56 x 56
        # Pool learned feature maps -> 16 x 7 x 7
        # Original projection -> four quantum inputs.
        self.features.add_module(
            "feature_pool",
            nn.AdaptiveAvgPool2d((7, 7))
        )
