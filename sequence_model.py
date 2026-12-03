
import torch
import torch.nn as nn

# Training data
x = torch.tensor([
    [[1.0], [2.0], [3.0]],
    [[2.0], [3.0], [4.0]],
    [[3.0], [4.0], [5.0]],
    [[4.0], [5.0], [6.0]],
])

# Expected next numbers
y = torch.tensor([
    [4.0],
    [5.0],
    [6.0],
    [7.0]
])

# Create RNN model
class SequenceModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.rnn = nn.RNN(
            input_size=1,
            hidden_size=16,
            batch_first=True
        )

        self.fc = nn.Linear(16, 1)

    def forward(self, x):
        output, hidden = self.rnn(x)

        last_output = output[:, -1, :]

        prediction = self.fc(last_output)

        return prediction


# Initialize model
model = SequenceModel()

# Loss and optimizer
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)

# Training
for epoch in range(1000):

    prediction = model(x)

    loss = loss_fn(prediction, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 200 == 0:
        print(
            "Epoch:", epoch + 1,
            "Loss:", loss.item()
        )

# Test the model
test_input = torch.tensor([
    [[5.0], [6.0], [7.0]]
])

model.eval()

with torch.no_grad():
    result = model(test_input)

print("Predicted next number:", result.item())
