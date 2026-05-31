import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def predict(X, w, b):
    return X @ w + b

def mse(y_true, y_pred):
    return np.mean(np.square(y_true - y_pred))

def error(y_true, y_pred):
    return y_pred - y_true

def gradients(X, y_true, y_pred):
    m = len(y_true)
    dw = (1/m) * X.T @ error(y_true, y_pred)
    db = (1/m) * np.sum(error(y_true, y_pred))
    return dw, db

def gradient_descent(lr, iter, X, y_true, w, b):
    y_pred = predict(X, w, b)
    dw, db = gradients(X, y_true, y_pred)
    w -= lr * dw
    b -= lr * db
    return w, b

def stopping_condition(tol, loss_history):
    if len(loss_history) < 2:
        return False

    return abs(loss_history[-1] - loss_history[-2]) <= tol

def fit(tol, lr, iter, X, y_true):
    w = np.zeros(X.shape[1])
    b = 0
    loss_history = [0]
    for i in range(iter):
        w,b = gradient_descent(lr, iter, X, y_true, w, b)
        y_pred = predict(X, w, b)
        loss = mse(y_true, y_pred)
        loss_history.append(loss)
        # print('w = ', w, 'b = ', b, 'loss = ', loss)
        if stopping_condition(tol, loss_history) == 1:
            break
    return w, b, loss_history

def linear_regression(X, y_true, iter, lr, tol):
    w, b, loss_history = fit(tol, lr, iter, X, y_true)
    return X @ w + b, loss_history

if __name__ == "__main__":
    X = np.array([[1],[2],[3],[4],[5]])
    y_true = np.array([3,5,7,9,11])

    y_pred, loss_history = linear_regression(X, y_true, 1000, 0.01, 0.0000001)

    # Loss vs Iterations
    plt.plot(loss_history[:50])
    plt.xlabel("Iterations")
    plt.ylabel("Mean Squared Error")
    plt.title("Loss vs Iterations")
    plt.show()

    # Actual vs Predicted
    plt.scatter(y_true, y_pred)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title("Actual vs Predicted")
    plt.show()
