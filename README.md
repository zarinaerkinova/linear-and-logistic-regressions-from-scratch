# Linear & Logistic Regression — From Scratch (No ML Libraries)

This repo implements **Linear Regression** and **Logistic Regression** training
loops by hand using only NumPy/Pandas for arrays and data handling.

## What's in here

| File | What it does |
|---|---|
| `logistic_regression.ipynb` | Trains a logistic regression classifier on Titanic (`Pclass`, `Sex`, `Age` → `Survived`) with gradient descent, then evaluates it with a hand-built ROC curve + AUC. |
| `linear_regression.ipynb` | Trains single-variable linear regression on Titanic (`Age` → `Fare`) with gradient descent and MSE loss. |
| `./data/train.csv` | The Titanic dataset for training. |

### Linear Regression
```
predict:   y_hat = w*x + b
loss:      MSE = mean((y_hat - y)^2)
gradient:  dw = mean(2*(y_hat - y)*x)
           db = mean(2*(y_hat - y))
update:    w -= lr*dw ;  b -= lr*db
repeat until convergence
```

### Logistic Regression
```
z = X @ w + b
p = sigmoid(z) = 1 / (1 + e^-z)
loss:      cross-entropy = -mean(y*log(p) + (1-y)*log(1-p))
gradient (chain rule dL/dp * dp/dz * dz/dw simplifies to):
           dz = p - y
           dw = (1/m) * X.T @ dz
           db = (1/m) * sum(dz)
update:    w -= lr*dw ;  b -= lr*db
repeat until convergence
```
