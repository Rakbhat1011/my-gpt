# my-gpt — Learning Notes

## Day 1 — Setup + first training loop (Dec 17, 2026)

### What I set up
- Installed Python 3.15 (macOS ships with 3.9.6, too old) and VS Code + Python extension
- Created the `my-gpt` repo on GitHub (Python .gitignore, MIT license) and cloned it to `~/Documents/gpt/my-gpt`
- Created a virtual environment (`.venv`) so this project's packages stay separate from the rest of my Mac
- Installed PyTorch 2.15, NumPy, Matplotlib, Jupyter; saved versions in `requirements.txt`
- My Mac has Apple Silicon (arm64), so PyTorch can use the GPU via MPS
- Every session: `cd ~/Documents/gpt/my-gpt` → `source .venv/bin/activate`

### Sanity check (`notebooks/day1_sanity.py`)
- Matrix multiplication: (2×3) @ (3×4) → (2×4). The inner sizes must match.
- Softmax turns any list of numbers into probabilities that add up to 1.
  My hand-written version matched PyTorch exactly: [0.659, 0.242, 0.099].
- 0.99999994 instead of 1.0 is just rounding.

### The training loop (`notebooks/day1_linear.py`)
Every model, including GPT, learns by repeating 5 steps:
1. **Guess**: `prediction = model(x)`
2. **Measure**: `loss = loss_fn(prediction, y)` gives one number for how wrong it was
3. **Blame**: `loss.backward()` works out which way to nudge each weight
4. **Nudge**: `optimizer.step()` moves each weight a small step
5. **Repeat** (and `optimizer.zero_grad()` clears the old gradients each time)

Result: the model found weight ≈ 2 and bias ≈ 1 by itself, without being told the rule.

### Weight vs bias
- **Weight** = slope (how much y changes when x changes)
- **Bias** = shift (the value of y when x = 0)
- Without a bias, the line must pass through (0, 0); the loss got stuck around 1
  because the model couldn't produce the +1


### What a GPT does (my current understanding)
A GPT predicts the next word (token) in a piece of text. It's trained with the
same 5-step loop as today, just with millions of weights instead of 2, and with
text instead of (x, y) pairs.
