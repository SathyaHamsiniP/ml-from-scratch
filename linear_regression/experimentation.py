import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from gradient_descent_optimization import fit, predict
from normal_equation import normal_equation, normal_equation_predict
import time
import os

# Create plots directory if not exists
if not os.path.exists('plots'):
    os.makedirs('plots')

# load data
data = fetch_california_housing()
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

def save_and_clear(filename):
    plt.savefig(f'plots/{filename}.png')
    plt.close()

# 1. Effect of Scaling
print("\n--- Running on Raw vs Scaled Data ---")
_, _, loss_raw = fit(1e-7, 1e-9, 50, X_train, y_train) 
_, _, loss_scaled = fit(1e-7, 0.01, 50, X_train_scaled, y_train)

plt.figure(figsize=(10, 5))
plt.plot(loss_raw[1:], label='Raw Data (lr=1e-9)')
plt.plot(loss_scaled[1:], label='Scaled Data (lr=0.01)')
plt.title('Effect of Scaling on Convergence')
plt.xlabel('Iterations')
plt.ylabel('MSE')
plt.legend()
save_and_clear('scaling_effect')

# 2. Learning Rate and Iteration Interdependence
print("\n--- Running Interdependence Experiment ---")
# Slow LR for many iterations
_, _, loss_slow = fit(1e-7, 0.0001, 1000, X_train_scaled, y_train)
# Fast LR for few iterations
_, _, loss_fast = fit(1e-7, 0.1, 100, X_train_scaled, y_train)

plt.figure(figsize=(10, 5))
plt.plot(loss_slow, label='Slow LR (0.0001) for 1000 iter')
plt.plot(loss_fast, label='Fast LR (0.1) for 100 iter')
plt.title('Interdependence of Learning Rate and Iterations')
plt.xlabel('Iteration')
plt.ylabel('MSE')
plt.legend()
save_and_clear('interdependence')

# 3. Speed vs Stability (Stable, Oscillation, Divergence)
print("\n--- Running Stability Experiment ---")
# Use tol=0 to ensure we see the full 100/15 iterations regardless of jitter
_, _, loss_stable = fit(0, 0.1, 100, X_train_scaled, y_train)
# High LR at the very edge of stability creates clear oscillation
_, _, loss_oscillate = fit(0, 0.98, 100, X_train_scaled, y_train)
# LR clearly above the threshold (approx 0.986) to ensure divergence
_, _, loss_diverge = fit(0, 1.1, 15, X_train_scaled, y_train)

plt.figure(figsize=(15, 6))
plt.subplot(1, 3, 1)
plt.plot(loss_stable, color='green')
plt.title('Stable Convergence (LR=0.1)')
plt.ylabel('MSE')

plt.subplot(1, 3, 2)
# Using markers to show the actual steps and zig-zagging better
plt.plot(loss_oscillate, 'o-', markersize=2, color='orange')
plt.title('Oscillation (LR=0.98)')
plt.xlabel('Iterations')

plt.subplot(1, 3, 3)
plt.plot(loss_diverge, 'o-', color='red')
plt.title('Divergence (LR=1.1)')
plt.xlabel('Iterations')
save_and_clear('stability_comparison')

# 4. Diminishing Returns (Large iterations)
print("\n--- Running Diminishing Returns Experiment ---")
_, _, loss_long = fit(1e-7, 0.01, 2000, X_train_scaled, y_train)
plt.figure(figsize=(10, 5))
plt.plot(loss_long)
plt.title('Diminishing Returns: Many Iterations')
plt.xlabel('Iterations')
plt.ylabel('MSE')
plt.axvline(x=200, color='r', linestyle='--', label='Early Gain Boundary')
plt.legend()
save_and_clear('diminishing_returns')

# 5. GD vs NE Benchmark
print("\n--- Running GD vs NE Benchmark ---")
start_ne = time.perf_counter()
z_ne = normal_equation(X_train_scaled, y_train)
time_ne = time.perf_counter() - start_ne
mse_ne = mean_squared_error(y_test, normal_equation_predict(X_test_scaled, z_ne))

start_gd = time.perf_counter()
w_gd, b_gd, _ = fit(1e-7, 0.01, 50, X_train_scaled, y_train)
time_gd = time.perf_counter() - start_gd
mse_gd = mean_squared_error(y_test, predict(X_test_scaled, w_gd, b_gd))

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.bar(['Normal Equation', 'Gradient Descent'], [time_ne, time_gd], color=['green', 'red'])
plt.title('Training Time Comparison')
plt.ylabel('Seconds')

plt.subplot(1, 2, 2)
plt.bar(['Normal Equation', 'Gradient Descent'], [mse_ne, mse_gd], color=['green', 'red'])
plt.title('MSE Comparison')
plt.ylabel('MSE')
save_and_clear('algorithm_comparison')

# 6. Actual vs Predicted Comparison
# train sklearn model
sk_model = LinearRegression()
sk_model.fit(X_train_scaled, y_train)
y_pred_sk = sk_model.predict(X_test_scaled)
y_pred_my_gd = predict(X_test_scaled, w_gd, b_gd)
y_pred_my_ne = normal_equation_predict(X_test_scaled, z_ne)

plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1)
plt.scatter(y_test, y_pred_sk, alpha=0.3, color='blue')
plt.plot([0, 5], [0, 5], 'r--')
plt.title('Sklearn: Actual vs Predicted')

plt.subplot(1, 3, 2)
plt.scatter(y_test, y_pred_my_gd, alpha=0.3, color='red')
plt.plot([0, 5], [0, 5], 'r--')
plt.title('My GD: Actual vs Predicted')

plt.subplot(1, 3, 3)
plt.scatter(y_test, y_pred_my_ne, alpha=0.3, color='green')
plt.plot([0, 5], [0, 5], 'r--')
plt.title('My NE: Actual vs Predicted')
save_and_clear('actual_vs_predicted')

# 7. Largest Learning Rate vs Faster Learning
print("\n--- Running Speed vs Rate Experiment ---")
# Optimal LR: Fast and smooth
_, _, loss_optimal = fit(0, 0.5, 100, X_train_scaled, y_train)
# Larger stable LR: Faster per step but oscillates, actually taking longer to settle
_, _, loss_large_stable = fit(0, 0.97, 100, X_train_scaled, y_train)

plt.figure(figsize=(10, 5))
plt.plot(loss_optimal, label='Optimal LR (0.5)', color='blue')
plt.plot(loss_large_stable, label='Large but Oscillating LR (0.97)', color='orange')
plt.title('Largest LR vs Fastest Learning')
plt.xlabel('Iterations')
plt.ylabel('MSE')
plt.legend()
save_and_clear('speed_vs_rate')

