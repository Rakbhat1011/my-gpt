import torch

torch.manual_seed(42)
T, C = 4, 2               # 4 tokens, each described by a vector of 2 numbers
x = torch.randn(T, C)     # pretend these are 4 token vectors
print("x (one row per token):\n", x)


# ---------- VERSION 1: plain loops (easy to read, slow) ----------
out1 = torch.zeros(T, C)
for t in range(T):
    past = x[:t + 1]          # rows 0..t: this token and everything before it
    out1[t] = past.mean(dim=0)             # hint: average down the rows -> .mean(dim=0)
print("\nVersion 1 (loops):\n", out1)


# ---------- VERSION 2: one matrix multiplication (fast) ----------
weights = torch.tril(torch.ones(T, T))                 # lower triangle of 1s
print("\nLower-triangle of ones:\n", weights)
weights = weights / weights.sum(dim=1, keepdim=True)   # make each row add up to 1
print("\nWeights (each row = how much each token looks at the others):\n", weights)
out2 = weights @ x
print("\nVersion 2 (matrix):\n", out2)
print("Same as version 1?", torch.allclose(out1, out2))


# ---------- VERSION 3: softmax + mask (the form real attention uses) ----------
scores = torch.zeros(T, T)                              # "how interesting is each token" -- all equal for now
mask = torch.tril(torch.ones(T, T))
scores = scores.masked_fill(mask == 0, float("-inf"))  # block the future
print("\nScores with future blocked:\n", scores)
weights3 = torch.softmax(scores, dim=1)               # hint: each ROW should add up to 1 -- same dim as in version 2
print("\nWeights after softmax:\n", weights3)
out3 = weights3 @ x
print("Same as version 1?", torch.allclose(out1, out3))