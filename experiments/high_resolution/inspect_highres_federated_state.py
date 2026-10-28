"""Step 8E: inspect HighResMedicalCNN state used by federated vectorization.

This is diagnostic only. It does not train, encrypt, or modify project files.
It distinguishes trainable parameters from registered buffers and identifies
non-floating BatchNorm bookkeeping state that should not be averaged with
ordinary floating-point model parameters.
"""

import torch

from src.cnn.model_highres import HighResMedicalCNN


def main():
    model = HighResMedicalCNN()

    parameter_names = {name for name, _ in model.named_parameters()}
    buffer_names = {name for name, _ in model.named_buffers()}

    print("=" * 104)
    print("Step 8E - High-Resolution CNN Federated State Inspection")
    print("=" * 104)

    trainable_count = sum(p.numel() for p in model.parameters())
    state_count = sum(t.numel() for t in model.state_dict().values())
    buffer_count = sum(b.numel() for b in model.buffers())

    print(f"Trainable parameter values : {trainable_count}")
    print(f"Registered buffer values   : {buffer_count}")
    print(f"Full state_dict values     : {state_count}")
    print(f"Difference state-params    : {state_count - trainable_count}")
    print()

    print(
        f"{'State key':48s} {'Role':12s} {'Shape':18s} "
        f"{'dtype':14s} {'Values':>8s} {'Float?':>7s}"
    )
    print("-" * 112)

    nonfloating = []
    bn_buffers = []

    for name, tensor in model.state_dict().items():
        if name in parameter_names:
            role = "parameter"
        elif name in buffer_names:
            role = "buffer"
        else:
            role = "other"

        is_float = bool(torch.is_floating_point(tensor))

        print(
            f"{name:48s} {role:12s} {str(tuple(tensor.shape)):18s} "
            f"{str(tensor.dtype):14s} {tensor.numel():8d} "
            f"{str(is_float):>7s}"
        )

        if not is_float:
            nonfloating.append((name, tensor.dtype, tensor.numel()))

        if (
            "running_mean" in name
            or "running_var" in name
            or "num_batches_tracked" in name
        ):
            bn_buffers.append((name, tensor.dtype, tensor.numel()))

    print()
    print("BatchNorm-related buffers")
    print("-" * 104)
    for name, dtype, count in bn_buffers:
        print(f"  {name:48s} dtype={str(dtype):12s} values={count}")

    print()
    print("Non-floating state")
    print("-" * 104)
    if nonfloating:
        for name, dtype, count in nonfloating:
            print(f"  {name:48s} dtype={str(dtype):12s} values={count}")
    else:
        print("  None")

    print()
    print("Interpretation")
    print("-" * 104)
    print(
        "Trainable parameters are ordinary model weights/biases. BatchNorm "
        "running_mean and running_var are floating-point buffers, while "
        "num_batches_tracked is integer bookkeeping state. If the current FL "
        "flattening function serializes the complete state_dict, all of these "
        "enter the federated vector unless explicitly filtered."
    )


if __name__ == "__main__":
    main()

