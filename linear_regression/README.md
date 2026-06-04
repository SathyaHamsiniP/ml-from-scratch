# Linear Regression: Optimization Behavior from First Principles

I wanted to understand what gradient descent is actually doing — not just call `sklearn.fit()` and move on. So I built linear regression from scratch using only NumPy, ran a set of structured experiments on real data, and wrote down what I found — including the parts that surprised me.

The dataset is California Housing (20,640 samples, 8 features). The goal was never to beat sklearn. It was to break things intentionally and understand why.

---

## What I Found

These are the central results. Implementation details follow.

**Scaling your data can shift the stable learning rate by ~1000x.**
On raw California Housing data, learning rates above ~1e-9 cause divergence. After Z-score standardization, rates up to ~1e-2 remain stable. The model being learned is identical — only the optimization landscape changes. This was the clearest demonstration I found of why scaling matters: it's not about the model, it's about making gradient steps geometrically reasonable.

**Iteration count means almost nothing without the learning rate context.**
100 iterations at lr=0.1 outperformed 1000 iterations at lr=0.0001 on the same task. The iteration counter alone tells you very little about actual training progress.

**There's a threshold learning rate — and the best one sits just below it.**
Three distinct regimes showed up: smooth convergence, oscillation near the boundary, and divergence above it. The oscillating case is easy to misread as slow convergence when it's actually a sign to reduce the rate, not add more iterations.

**Most of the learning happens in the first 20% of iterations.**
The loss curve flattens early and stays flat. Running 500 iterations confirmed this — meaningful improvement essentially stops around iteration 100 for this dataset.

**Normal Equation matched sklearn exactly. Gradient Descent at 50 iterations didn't — and that's expected.**
Both implementations are correct. The gap (MSE 0.556 vs 2.43) just reflects that 50 iterations of gradient descent isn't enough to reach the analytical minimum. Which raised a question I haven't answered yet: *how many iterations would it actually take to close that gap, and how does that scale with feature count?*

---

## Experiments

### 1. Feature Scaling and the Optimization Landscape

**Question:** Does the numerical scale of features meaningfully affect how gradient descent behaves, beyond just requiring a smaller learning rate?

**Setup:** Trained on raw vs. Z-score standardized data, sweeping learning rates across several orders of magnitude.

**Finding:** Confirmed, and the effect is larger than expected. Features with mismatched scales create an elongated loss surface — some directions are very steep, others nearly flat. No single learning rate handles both well. Standardization makes the landscape more uniform, which is why a much larger learning rate suddenly becomes safe.

The model doesn't change. The optimization problem does.

![Scaling Effect](plots/scaling_effect.png)

**Why this happens (Trench vs. Bowl):**
When features have vastly different ranges, the loss contours are stretched into narrow "trenches." Gradient descent is therefore forced to take tiny steps to remain stable in steep directions, making progress in flatter directions extremely slow. Scaling transforms the landscape into a balanced "bowl," allowing a direct path to the minimum.

![Loss Landscape](plots/loss_landscape.png)

---

### 2. Learning Rate Sensitivity

**Question:** Are the three behavioral regimes (stable, oscillating, diverging) actually visible empirically, or is this mostly theoretical?

**Setup:** Trained on standardized data at lr ∈ {0.1, 0.01, 0.001}, tracking loss at each iteration.

**Finding:** All three regimes showed up clearly. The oscillating behavior at lr=0.1 was the most instructive — the loss alternately increases and decreases, which looks like noise but is actually the gradient overshooting the minimum on every step. The practical implication: oscillation is a diagnostic signal, not just bad luck.

![Stability Comparison](plots/stability_comparison.png)

---

### 3. Diminishing Returns on Iteration Count

**Question:** At what point do additional iterations stop contributing meaningfully?

**Finding:** Early. On this dataset, the loss curve essentially flattens after the first ~20% of iterations. This has a practical implication beyond just efficiency — early stopping often costs almost nothing in final performance, which reframes it less as a regularization trick and more as a basic observation about how optimization curves behave.

![Diminishing Returns](plots/diminishing_returns.png)

---

### 4. Gradient Descent vs. Normal Equation

**Question:** Given enough iterations, do both methods converge to the same answer?

**Finding:** The Normal Equation gets there immediately. Gradient Descent at 50 iterations doesn't — but this reflects the iteration budget, not a flaw in either approach. Both are correct; they're just solving the problem differently.

| Method | MSE | Training Time |
|:---|:---|:---|
| Normal Equation | 0.5559 | 0.040s |
| Scikit-Learn | 0.5559 | 0.005s |
| Gradient Descent (50 iter) | 2.430 | 0.048s |

sklearn's speed advantage comes from optimized C/Cython SVD backends — not a fundamentally different algorithm. The Normal Equation and sklearn agree exactly, which validates the implementation.

The open question: at what feature dimensionality does the Normal Equation's O(n³) matrix inversion become slower than gradient descent in wall-clock time? My guess is somewhere around 5,000–10,000 features. Haven't tested this yet.

![Algorithm Comparison](plots/algorithm_comparison.png)

---

## Implementation

Two files, one job each.

**`gradient_descent_optimization.py`** — iterative solver. Minimizes MSE by moving weights in the direction of the negative gradient at each step.

Loss: `J(w, b) = (1/m) Σ (ŷ - y)²`

Update rules:
- `w := w - α · (1/m) · Xᵀ(ŷ - y)`
- `b := b - α · (1/m) · Σ(ŷ - y)`

**`normal_equation.py`** — direct closed-form solution. Uses Moore-Penrose pseudoinverse rather than direct matrix inversion for numerical stability.

Solution: `w = (XᵀX)⁻¹ Xᵀy`

**`experimentation.py`** — runs all experiments and generates plots.

---

## Limitations and Open Questions

- Only batch gradient descent is implemented — gradients are computed over the full dataset every step. Mini-batch and stochastic variants would behave differently, and are worth implementing to see how the loss curve changes character.

- No regularization yet. L2 (Ridge) is the natural extension — it modifies the normal equation to `(XᵀX + λI)⁻¹ Xᵀy`, which also improves numerical stability when `XᵀX` is nearly singular.

- The exact iteration count needed for gradient descent to match the normal equation on this dataset is still an open question. Related: how does that count grow as feature dimensionality increases?

---

## How to Run

```bash
pip install numpy scikit-learn matplotlib pandas

# Full experiment suite
python linear_regression/experimentation.py

# Individual components
python linear_regression/gradient_descent_optimization.py
python linear_regression/normal_equation.py
```

---

## What's Next

This project is part of a series building ML from first principles — same optimization engine, progressively more complex models. Next: logistic regression, with a focus on understanding why the loss function is what it is and what the decision boundary geometrically encodes.
