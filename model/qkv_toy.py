import torch
torch.set_printoptions(precision=2, sci_mode=False)

# One row per token: the, cat, sat  (hand-designed, like our example)
Q = torch.tensor([[0., 0.], [0., 0.], [3., 0.]])   # what I'm looking for (a Noun)
K = torch.tensor([[0., 0.], [1., 0.], [0., 1.]])   # what I am   [noun, verb]
V = torch.tensor([[0., 0.], [1., 0.], [0., 1.]])   # what I hand over [animal, action]

T = 3
scores = Q @ K.T                                       # every query · every key
print("Scores:\n", scores)

mask = torch.tril(torch.ones(T, T))

scores = scores.masked_fill(mask == 0, float("-inf"))  # block the future


weights = torch.softmax(scores, dim=1)                 # each row adds up to 1


print("\nAttention weights:\n", weights)

out = weights @ V                                      # mix the values
print("\nOutput:\n", out)