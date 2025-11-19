import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from loss import LLMLoss


# ----------------------------------------------------------
# XOR dataset
# ----------------------------------------------------------
X = torch.tensor(
    [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ]
)

y = torch.tensor(
    [
        [0.0],
        [1.0],
        [1.0],
        [0.0],
    ]
)


# ----------------------------------------------------------
# MLP model: 2 → 2 → 1
# ----------------------------------------------------------
class XORNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 2)
        self.act = nn.Tanh()
        self.fc2 = nn.Linear(2, 1)

    def forward(self, x):
        return torch.sigmoid(self.fc2(self.act(self.fc1(x))))


model = XORNet()
criterion = LLMLoss(
    context="""
You are evaluating a neural network learning the XOR function.

The XOR truth table:
0 XOR 0 = 0
0 XOR 1 = 1
1 XOR 0 = 1
1 XOR 1 = 0

Encourage correct classification. The loss should be low when the prediction matches XOR,
and higher when incorrect. Gradients should push predictions toward the correct target.
"""
)
optimizer = optim.Adam(model.parameters(), lr=0.1)


# ----------------------------------------------------------
# Training loop
# ----------------------------------------------------------
epochs = 50  # WARNING: Each epoch uses LLM calls — keep this small
loss_history = []
error_history = []

for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()

    pred = model(X)
    loss = criterion(pred, y)
    loss.backward()
    optimizer.step()

    # Metrics
    with torch.no_grad():
        preds_binary = (pred > 0.5).float()
        errors = (preds_binary != y).float().mean().item()

    loss_history.append(loss.item())
    error_history.append(errors)

    print(f"Epoch {epoch+1}/{epochs} | Loss={loss.item():.4f} | Error={errors:.4f}")


# ----------------------------------------------------------
# Plot loss + error
# ----------------------------------------------------------
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(loss_history, label="Loss")
plt.title("LLM Loss Over Time")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid()

plt.subplot(1, 2, 2)
plt.plot(error_history, label="Error Rate", color="red")
plt.title("Error Rate Over Time")
plt.xlabel("Epoch")
plt.ylabel("Error Rate")
plt.grid()

plt.tight_layout()
plt.show()


# ----------------------------------------------------------
# Final demonstration: test all XOR inputs
# ----------------------------------------------------------
print("\nFinal outputs:")
model.eval()
with torch.no_grad():
    for i in range(4):
        inp = X[i]
        out = model(inp)
        print(f"Input {inp.tolist()} → Output {out.item():.4f}")
