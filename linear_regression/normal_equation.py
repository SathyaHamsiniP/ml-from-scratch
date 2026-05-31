import numpy as np

def normal_equation(X, y):
    # Add a column of ones for the bias term (intercept)
    X_b = np.c_[np.ones((len(X), 1)), X]
    # Use pinv (pseudo-inverse) for better numerical stability
    return np.linalg.pinv(X_b.T @ X_b) @ X_b.T @ y

def normal_equation_predict(X, w):
    # Add a column of ones for the bias term to match weights
    X_b = np.c_[np.ones((len(X), 1)), X]
    return X_b @ w

if __name__ == "__main__":
    # Test with simple data: y = 2x + 1
    X = np.array([[1], [2], [3]])
    y = np.array([3, 5, 7])
    w = normal_equation(X, y)
    print("Weights (bias, w1):", w)
    print("Predictions:", normal_equation_predict(X, w))