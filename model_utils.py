from collections import OrderedDict

import numpy as np
import torch


def flatten_state_dict(state_dict):
    vectors = []
    metadata = []

    for name, tensor in state_dict.items():
        array = tensor.detach().cpu().numpy()

        vectors.append(
            array.reshape(-1).astype(np.float64)
        )

        metadata.append({
            "name": name,
            "shape": array.shape,
            "number_of_values": array.size,
            "dtype": tensor.dtype,
        })

    flattened_vector = np.concatenate(vectors)

    return flattened_vector, metadata


def restore_state_dict(vector, metadata):
    restored_state = OrderedDict()
    current_position = 0

    for item in metadata:
        number_of_values = item[
            "number_of_values"
        ]

        values = vector[
            current_position:
            current_position + number_of_values
        ]

        values = values.reshape(item["shape"])

        restored_tensor = torch.tensor(
            values,
            dtype=item["dtype"],
        )

        restored_state[
            item["name"]
        ] = restored_tensor

        current_position += number_of_values

    return restored_state
