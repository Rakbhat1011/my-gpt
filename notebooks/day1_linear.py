import torch

torch.manual_seed(42)  # makes the random numbers the same every run

# --- 1. DATA: 100 examples that follow y = 2x + 1, plus a little noise ---
x = torch.randn(100, 1)                    # 100 random inputs
y = (2*x) + 1 + 0.1 * torch.randn(100, 1)      # write the rule using x

# --- 2. MODEL: starts with random numbers for weight and bias ---
model = torch.nn.Linear(1, 1)
print("Before training:", model.weight.item(), model.bias.item())

# --- 3. LOSS + OPTIMIZER ---
loss_fn = torch.nn.MSELoss()               # measures how wrong the guesses are
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

# --- 4. THE TRAINING LOOP ---
for step in range(200):
    optimizer.zero_grad()           # clear old gradients
    prediction = model(x)           # give x to the model
    loss = loss_fn(prediction , y)  # compare prediction with y using loss_fn
    loss.backward()                 # work out which direction to nudge each number
    optimizer.step()                # nudge them

    if step % 20 == 0:
        print(f"step {step:3d} | loss {loss.item():.4f}")

# --- 5. RESULT ---
print("After training:", model.weight.item(), model.bias.item())