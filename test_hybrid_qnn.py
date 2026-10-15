
import torch
from model_qnn import HybridQNN

torch.set_num_threads(2)

model = HybridQNN()
model.train()

# Two dummy PathMNIST images
x = torch.randn(2, 3, 28, 28)
y = torch.tensor([1, 3])

outputs = model(x)

print("Output shape:", outputs.shape)

criterion = torch.nn.CrossEntropyLoss()
loss = criterion(outputs, y)

loss.backward()

print("Loss:", loss.item())

print(
    "Quantum gradient norm:",
    model.quantum.weights.grad.norm().item()
)

print(
    "CNN gradient norm:",
    model.features[0].weight.grad.norm().item()
)

print("Hybrid QNN test successful!")

