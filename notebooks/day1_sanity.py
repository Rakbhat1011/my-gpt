import torch

# 1. Check the setup
print("PyTorch:", torch.__version__)
print("Mac GPU available:", torch.backends.mps.is_available())

# 2. Matrix multiplication: the core operation inside every transformer
A = torch.randn(2, 3)   # 2 rows, 3 columns of random numbers
B = torch.randn(3, 4)   # 3 rows, 4 columns
C = A @ B               # (2x3) @ (3x4) -> (2x4)
print("A @ B shape:", C.shape)

# 3. Softmax: turns any list of numbers into probabilities that add up to 1
#    (GPT uses this to pick the next word, and inside attention)
x = torch.tensor([2.0, 1.0, 0.1])
manual = torch.exp(x) / torch.exp(x).sum()
print("manual softmax :", manual)
print("pytorch softmax:", torch.softmax(x, dim=0))
print("adds up to:", manual.sum().item())