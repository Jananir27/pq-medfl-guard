from collections import OrderedDict

import numpy as np
import torch


def _exclude_from_federated_vector(name, tensor):
    """
    Return True for state entries that should not participate in
    floating-point FedAvg / CKKS aggregation.

    BatchNorm num_batches_tracked is an integer bookkeeping counter,
    not a continuous model parameter or running statistic.
    """
    return (
        name.endswith("num_batches_tracked")
        or not torch.is_floating_point(tensor)
    )


def flatten_state_dict(state_dict):
    vectors = []
    metadata = []

    for name, tensor in state_dict.items():

        # Preserve non-aggregated state so that the complete state_dict
        # can still be reconstructed later.
        if _exclude_from_federated_vector(name, tensor):
            metadata.append({
                "name": name,
                "shape": tuple(tensor.shape),
                "number_of_values": 0,
                "dtype": tensor.dtype,
                "aggregated": False,
                "preserved_value": tensor.detach().cpu().clone(),
            })
            continue

        array = tensor.detach().cpu().numpy()

        vectors.append(
            array.reshape(-1).astype(np.float64)
        )

        metadata.append({
            "name": name,
            "shape": array.shape,
            "number_of_values": array.size,
            "dtype": tensor.dtype,
            "aggregated": True,
        })

    if vectors:
        flattened_vector = np.concatenate(vectors)
    else:
        flattened_vector = np.array([], dtype=np.float64)

    return flattened_vector, metadata


def restore_state_dict(vector, metadata):
    restored_state = OrderedDict()
    current_position = 0

    for item in metadata:

        # Restore excluded bookkeeping state without passing it through
        # FedAvg or CKKS.
        if not item.get("aggregated", True):
            restored_state[item["name"]] = (
                item["preserved_value"].clone()
            )
            continue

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

    if current_position != len(vector):
        raise ValueError(
            "Vector length does not match metadata: "
            f"consumed {current_position}, "
            f"received {len(vector)}."
        )

    return restored_state
