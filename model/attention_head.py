import torch
import torch.nn as nn

torch.manual_seed(42)
torch.set_printoptions(precision=2, sci_mode=False)


class Head(nn.Module):
    """One head of causal self-attention."""

    def __init__(self, embed_size, head_size):
        super().__init__()
        # The three learned weight tables: W_q, W_k, W_v
        self.query = nn.Linear(embed_size, head_size, bias=False)
        self.key   = nn.Linear(embed_size, head_size, bias=False)
        self.value = nn.Linear(embed_size, head_size, bias=False)
        self.head_size = head_size

    def forward(self, x):
        T = x.shape[0]                      # number of tokens

        # 1. Every token makes its query, key and value
        q = self.query(x)                   # (T, head_size)
        k = self.key(x)                          # same pattern, using self.key
        v = self.value(x)                           # same pattern, using self.value

        # 2. Scores: every query · every key, then scale down
        scores = q @ k.T                            # hint: exactly as in Part 1
        scores = scores / self.head_size ** 0.5

        # 3. Block the future, then softmax each row
        mask = torch.tril(torch.ones(T, T))
        scores = scores.masked_fill(mask == 0, float("-inf"))
        weights = torch.softmax(scores, dim=1)   # hint: each ROW adds up to 1

        # 4. Mix the values
        out = weights @ v                           # exactly as in Part 1
        return out, weights


if __name__ == "__main__":
    T, embed_size, head_size = 5, 16, 8
    x = torch.randn(T, embed_size)          # 5 tokens, 16 numbers each

    head = Head(embed_size, head_size)
    out, weights = head(x)

    print("x shape:      ", x.shape)
    print("output shape: ", out.shape)
    print("\nAttention weights:\n", weights)
    print("\nEach row adds up to:", weights.sum(dim=1))