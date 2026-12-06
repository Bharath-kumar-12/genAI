import torch
import torch.nn.functional as F

logits = torch.tensor([2.0, 1.0, 0.5])

# Low temperature
low = F.softmax(logits / 0.2, dim=0)

# High temperature
high = F.softmax(logits / 1.5, dim=0)

print("Low temperature:", low)
print("High temperature:", high)