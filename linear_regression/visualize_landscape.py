import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler


# Load and pick two dimensions to visualize (Income and HouseAge)
data = fetch_california_housing()
# Using a subset of data for faster calculation and clearer contours
X_raw = data.data[:500, [0, 1]] 
y = data.target[:500]

# Prepare Scaled data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

def get_loss_grid(X, y, center_w1=0, center_w2=0, r=5):
    # Create a grid of weights around a center
    w1_vals = np.linspace(center_w1 - r, center_w1 + r, 100)
    w2_vals = np.linspace(center_w2 - r, center_w2 + r, 100)
    W1, W2 = np.meshgrid(w1_vals, w2_vals)
    Z = np.zeros(W1.shape)
    
    # Calculate MSE for every combination of weights
    # Formula: MSE = mean((Xw - y)^2)
    for i in range(len(w1_vals)):
        for j in range(len(w2_vals)):
            w = np.array([W1[i,j], W2[i,j]])
            y_pred = X @ w
            Z[i,j] = np.mean((y_pred - y)**2)
    return W1, W2, Z

# Plotting
plt.figure(figsize=(15, 6))

# Plot 1: Unscaled (Stretched ellipses)
# For unscaled data, weights need to be much smaller because X is large
plt.subplot(1, 2, 1)
W1, W2, Z = get_loss_grid(X_raw, y, center_w1=0.4, center_w2=0.01, r=0.5)
plt.contour(W1, W2, Z, levels=30)
plt.title("Unscaled: Elongated 'Trench'\n(Gradient descent will bounce/oscillate)")
plt.xlabel("Weight for Income (Large Range)")
plt.ylabel("Weight for HouseAge")

# Plot 2: Scaled (Circular contours)
plt.subplot(1, 2, 2)
W1, W2, Z = get_loss_grid(X_scaled, y, center_w1=0.8, center_w2=0.2, r=2)
plt.contour(W1, W2, Z, levels=30)
plt.title("Scaled: Balanced 'Bowl'\n(Direct path to minimum)")
plt.xlabel("Weight 1 (Normalized)")
plt.ylabel("Weight 2 (Normalized)")

plt.tight_layout()
plt.savefig('plots/loss_landscape.png')
print("Successfully generated plots/loss_landscape.png")
