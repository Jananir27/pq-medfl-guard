
import torch
import pennylane as qml

torch.set_num_threads(2)

n_qubits = 4
device = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(device, interface="torch", diff_method="best")
def quantum_circuit(inputs, weights):
    for i in range(n_qubits):
        qml.RY(inputs[i], wires=i)

    qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))

    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

# Four input features
inputs = torch.tensor([0.1, 0.2, 0.3, 0.4])

# Two quantum layers, four qubits, three rotations per qubit
weights = torch.nn.Parameter(
    torch.randn(2, n_qubits, 3) * 0.1
)

outputs = quantum_circuit(inputs, weights)
outputs = torch.stack(outputs)

loss = outputs.sum()
loss.backward()

print("Quantum outputs:", outputs.detach())
print("Gradient shape:", weights.grad.shape)
print("Gradient norm:", weights.grad.norm().item())
print("Quantum circuit gradient test successful!")

