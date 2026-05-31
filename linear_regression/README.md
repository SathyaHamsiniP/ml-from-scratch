# ML From Scratch: Linear Regression

A clean, modular implementation of Linear Regression using both iterative (Gradient Descent) and analytical (Normal Equation) approaches, benchmarked against the California Housing dataset and Scikit-Learn.

## Overview
This attempt explores the foundations of Linear Regression. I implemented the algorithm using two distinct methods and evaluated their performance on physical data. The project depicts a variety of experiments to understand the behavior of linear regression.

## Motivation
The goal of this "from scratch" project is to:
- Deeply understand the optimization engine behind linear models.
- Visualize the impact of feature scaling on gradient convergence.
- Compare the computational trade-offs between analytical solutions and iterative optimization.
- Validate custom implementations against industry-standard libraries (Sklearn).

## Mathematical Background
We implement Linear Regression using two primary frameworks:

### 1. Iterative: Gradient Descent
We minimize the Mean Squared Error (MSE) loss function:
$$ J(w, b) = \frac{1}{m} \sum_{i=1}^{m} (\hat{y}^{(i)} - y^{(i)})^2 $$
Using the gradients:
- $\frac{\partial J}{\partial w} = \frac{1}{m} X^T (\hat{y} - y)$
- $\frac{\partial J}{\partial b} = \frac{1}{m} \sum (\hat{y} - y)$

It involves moving to the global minimum by updating the weights and bias in the direction of the negative gradient.

- $$w := w - \alpha \nabla J(w)$$
- $$b := b - \alpha \nabla J(b)$$

where $\alpha$ is the learning rate and $\nabla J(w)$ and $\nabla J(b)$ are the gradients of the loss function with respect to the weights and bias, respectively.

### 2. Analytical: Normal Equation
The global minimum is found directly using the closed-form solution:

- $$w = (X^T X)^{-1} X^T y$$

*Note: Our implementation uses the Moore-Penrose pseudo-inverse for numerical stability.*

## Implementation
The repository is split into modular components:
- **`gradient_descent_optimization.py`**: Contains the iterative solver, cost function, and gradient calculations.
- **`normal_equation.py`**: Implements the direct matrix inversion method with bias augmentation.
- **`experimentation.py`**: The driver script for data loading, scaling, training, and visualization.

## Experiments
I conducted three primary experiments using the California Housing dataset ($20,640$ samples):
1. **Feature Scaling Study**: Comparison of training behavior on raw data vs. Z-score standardized data.
2. **Learning Rate Sensitivity**: Analyzing convergence paths for $LR \in \{0.1, 0.01, 0.001\}$.
3. **Algorithm Benchmarking**: Comparing training time and final MSE across Custom GD, Custom Normal Equation, and Sklearn.

## Insights
1. **Learning Rate and Iteration Count are Interdependent**

Gradient Descent progresses by repeatedly updating model parameters. The overall optimization depends on both:
      - The size of the steps taken (Learning Rate)
      - The number of steps taken (Iteration Count)

A model trained for 100 iterations with a learning rate of 0.1 may make significantly more progress than a model trained for 1000 iterations with a learning rate of 0.0001.

This demonstrates that iteration count alone is not a meaningful measure of training progress unless the learning rate is also considered.

![Learning Rate and Iteration Interdependence](plots/interdependence.png)

2. **Optimization requires both Speed and Stability**

Training speed is not the only consideration when selecting a learning rate.

Learning rate controls the magnitude of parameter updates. A very small learning rate leads to slow, but steady convergence, while an excessively large learning rate can destabilize training.

The experiments revealed three distinct behaviors:

**Stable Convergence: **
Loss decreases smoothly and consistently.

**Oscillation: **
Loss repeatedly increases and decreases because updates overshoot the minimum. This could happen if the learning rate is close to the threshold.

**Divergence: **
Loss increases indefinitely because updates overshoot the minimum. This could happen if the learning rate is much higher than the threshold.

These observations demonstrate that successful optimization requires balancing speed and stability.

![Stability Comparison](plots/stability_comparison.png)

3. **Largest Learning Rate Does Not Always Mean Fastest Learning**

A natural assumption is that larger learning rates always produce faster learning.

The experiments showed that this is not necessarily true.

A learning rate that is too large may:
   - Oscillate around the optimum
   - Diverge completely
   - Fail to converge

The most effective learning rate is therefore the largest learning rate that remains stable.

This principle extends beyond Linear Regression and appears throughout machine learning optimization.

![Speed vs Rate](plots/speed_vs_rate.png)

4. **Essence of Feature Scaling**

Feature scaling changes the optimization landscape from elongated to more circular, allowing gradient descent to converge much faster.

The California Housing dataset contains features with very different numerical ranges. For example:
- Median Income has relatively small values.
- Population can reach tens of thousands.

Without scaling, the optimization landscape becomes highly stretched. In this situation:
- Some directions are extremely steep.
- Other directions are relatively flat.

Gradient Descent struggles because a learning rate that is safe in steep directions becomes inefficient in flat directions.

After applying StandardScaler:
- Feature magnitudes become comparable.
- The optimization landscape becomes more balanced.
- Larger learning rates become stable.
Thus, model remains the same, but the optimization process becomes more efficient after scaling the data.

![Scaling Effect](plots/scaling_effect.png)

5. **More Iterations Do Not Always Improve Results**

Increasing iteration count does not guarantee meaningful performance gains.

In many cases:

- Early iterations produce large improvements.
- Later iterations produce only marginal gains.

Beyond a certain point, additional iterations increase computational cost while providing little benefit.

![Diminishing Returns](plots/diminishing_returns.png)

6. **Gradient Descent vs The Normal Equation**

Two fundamentally different optimization approaches were evaluated.

Gradient Descent
   - Iterative optimization process
   - Requires learning rate selection
   - Requires convergence monitoring
   - Approximates the optimum over time

Normal Equation
   - Analytical closed-form solution
   - No learning rate required
   - No iterative training process
   - Computes the optimum directly

Normal Equation reached the optimal least-squares solution immediately and matched sklearn's implementation. However, for datasets with a very large number of features, the Normal Equation becomes computationally expensive due to matrix inversion.

Gradient Descent takes more time to converge but remains important because many modern machine learning models do not possess closed-form solutions. It is also more scalable for large datasets.

![Algorithm Comparison](plots/algorithm_comparison.png)


## Results
*Results obtained after 50 iterations for Gradient Descent:*

| Method | Mean Squared Error (MSE) | Training Time |
| :--- | :--- | :--- |
| **Normal Equation** | **0.5559** | 0.040s |
| **Sklearn** | **0.5559** | 0.005s* |
| **Gradient Descent** | **2.4300** | 0.048s |

*\*Sklearn uses highly optimized C/Cython backends for svd-based solutions.*


## Key Findings
- **Scaling is Essential**: Raw California housing data required a learning rate of $1e-9$ to prevent divergence. Standardized data allowed for $1e-2$, leading to significantly faster progress.

- **Analytical Precision**: The Normal Equation achieved the theoretical minimum MSE instantly, whereas Gradient Descent requires significantly more than 50 iterations to reach the same local minimum.

- **Library Validation**: Our Normal Equation implementation produced results identical to Sklearn, confirming the library's underlying analytical approach for standard linear regression

![Actual vs Predicted Comparison](plots/actual_vs_predicted.png)

## Repository Structure
```text
linear_regression/
├── gradient_descent_optimization.py  # Iterative implementation
├── normal_equation.py                # Analytical implementation
├── experimentation.py                # Benchmarking & Visualization script
└── README.md                         # Project documentation
```

## How to Run
1. Ensure you have the dependencies installed:
   ```bash
   pip install numpy scikit-learn matplotlib pandas
   ```
2. Run the full experimentation suite:
   ```bash
   python linear_regression/experimentation.py
   ```
3. Run the individual tests for GD or Normal Equation:
   ```bash
   python linear_regression/gradient_descent_optimization.py
   python linear_regression/normal_equation.py
   ```

## Future Work
- Implement **Stochastic Gradient Descent (SGD)** for larger-than-memory datasets.
- Add **Regularization** (L1 Lasso / L2 Ridge) to prevent overfitting.
- Implement **Polynomial Features** to capture non-linear relationships in the housing data.
