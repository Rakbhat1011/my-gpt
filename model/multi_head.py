import torch
import torch.nn as nn
from attention_head import Head

torch.manual_seed(42)
torch.set_printoptions(precision=2, sci_mode=False)


class MultiHeadAttention(nn.Module):
    """Several attention heads running in parallel."""

    def __init__(self, embed_size, num_heads):
        super().__init__()
        head_size =  embed_size // num_heads                           # split embed_size evenly between the heads
        self.heads = nn.ModuleList(
            [Head(embed_size, head_size) for _ in range(num_heads)]
        )
        self.proj = nn.Linear(embed_size, embed_size)     # mixes the heads' outputs

    def forward(self, x):
        outs = []
        all_weights = []
        for head in self.heads:
            out, weights = head(x)
            outs.append(out)
            all_weights.append(weights)

        joined = torch.cat(outs, dim=1)                 # side by side = along the columns (the last dimension)
        return self.proj(joined), all_weights                 #  pass `joined` through the projection


if __name__ == "__main__":
    T, embed_size, num_heads = 5, 16, 4
    x = torch.randn(T, embed_size)

    mha = MultiHeadAttention(embed_size, num_heads)
    out, all_weights = mha(x)

    print("x shape:     ", x.shape)
    print("output shape:", out.shape)

    for i, w in enumerate(all_weights):
        print(f"\nHead {i} attention weights:\n", w)

    total = sum(p.numel() for p in mha.parameters())
    print("\nLearnable numbers in this layer:", total)