
import torch
import torch.nn as nn

# 1. Training data
x = torch.tensor([
    [[1.0], [2.0], [3.0]],
    [[2.0], [3.0], [4.0]],
    [[3.0], [4.0], [5.0]],
    [[4.0], [5.0], [6.0]]
])

y = torch.tensor([
    [4.0],
    [5.0],
    [6.0],
    [7.0]
])

# 2. Create RNN model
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


# 3. Initialize model
model = SequenceModel()

# 4. Loss and optimizer
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)

# 5. Training loop
for epoch in range(1000):

    prediction = model(x)

    loss = loss_fn(prediction, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 200 == 0:
        print("Epoch:", epoch + 1,
              "Loss:", loss.item())


# 6. Test the model
test_input = torch.tensor([
    [[5.0], [6.0], [7.0]]
])

model.eval()

with torch.no_grad():
    result = model(test_input)

print("Predicted next number:", result.item())
