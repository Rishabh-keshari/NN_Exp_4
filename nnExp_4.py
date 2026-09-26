"""
Multilayer Perceptron (2 -> 2 -> 1) trained with Backpropagation
to solve the XOR and XNOR problems (classic non-linearly separable
problems that a single-layer perceptron cannot solve).

Architecture (matches the slides):
    Inputs   : x1, x2
    Hidden   : 2 neurons, sigmoid activation   ->  z1 = W1.x + b1,  o1 = sigma(z1)
    Output   : 1 neuron,  sigmoid activation   ->  z2 = W2^T.o1 + b2,  y_hat = sigma(z2)
    Loss     : L = sum(e_i^2),  e_i = (y_i - y_hat_i)
    Update   : W_new = W_old + eta * dL/dW_old   (since e_i = y_i - y_hat_i)
    eta (learning rate) = 0.5

Note on the hidden-layer gradient: the hidden-layer weight/bias updates
below use the standard backprop chain rule
    delta1 = (W2 * delta2) * sigma'(z1)
    dW1    = delta1 . x^T
which is the mathematically correct extension of the output-layer rule
shown on the slide (delta2 = e*sigma'(z2), dW2 = delta2*o1). Everything
else -- the forward-pass equations, the e_i = y - y_hat convention, the
"+" sign in the update rule, the given initial weights, eta = 0.5,
sigmoid activation and MSE loss -- follows the slides exactly.
"""

import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------
# Activation function and its derivative
# ---------------------------------------------------------------
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_derivative(a):
    """a is already sigma(z), i.e. a = sigmoid(z)."""
    return a * (1.0 - a)


# ---------------------------------------------------------------
# 2 -> 2 -> 1 Multilayer Perceptron
# ---------------------------------------------------------------
class MLP:
    def __init__(self, W1, b1, W2, b2, lr=0.5):
        self.W1_init = np.array(W1, dtype=float)                 # (2,2)
        self.b1_init = np.array(b1, dtype=float).reshape(-1, 1)  # (2,1)
        self.W2_init = np.array(W2, dtype=float).reshape(-1, 1)  # (2,1)
        self.b2_init = float(b2)                                 # scalar
        self.lr = lr
        self.reset()

    def reset(self):
        """Reset weights/biases back to the given initial values."""
        self.W1 = self.W1_init.copy()
        self.b1 = self.b1_init.copy()
        self.W2 = self.W2_init.copy()
        self.b2 = self.b2_init

    # ---------------- Forward pass ----------------
    def forward(self, x):
        x = np.array(x, dtype=float).reshape(-1, 1)          # (2,1)
        self.x = x
        self.z1 = self.W1 @ x + self.b1                       # (2,1)  -- layer 1
        self.o1 = sigmoid(self.z1)                            # (2,1)
        self.z2 = (self.W2.T @ self.o1)[0, 0] + self.b2       # scalar -- layer 2
        self.y_hat = sigmoid(self.z2)                         # scalar
        return self.y_hat

    # ---------------- Backward pass ----------------
    def backward(self, y):
        e = y - self.y_hat                                    # e_i = y_i - y_hat_i

        # ----- Output layer (exactly as on the slide) -----
        delta2 = e * sigmoid_derivative(self.y_hat)            # scalar
        dW2 = delta2 * self.o1                                 # (2,1)
        db2 = delta2                                           # scalar

        # ----- Hidden layer (standard backprop chain rule) -----
        delta1 = (self.W2 * delta2) * sigmoid_derivative(self.o1)   # (2,1)
        dW1 = delta1 @ self.x.T                                # (2,2)
        db1 = delta1                                           # (2,1)

        # ----- Update:  W_new = W_old + eta * dL/dW_old -----
        self.W2 += self.lr * dW2
        self.b2 += self.lr * db2
        self.W1 += self.lr * dW1
        self.b1 += self.lr * db1

        return e ** 2                                          # squared error, this sample

    # ---------------- Training loop ----------------
    def train(self, X, Y, epochs=10000, verbose_every=1000, log=True):
        loss_history = []
        for epoch in range(1, epochs + 1):
            total_loss = 0.0
            for x, y in zip(X, Y):
                self.forward(x)
                total_loss += self.backward(y)
            loss_history.append(total_loss)
            if log and (epoch == 1 or epoch % verbose_every == 0):
                print(f"  Epoch {epoch:5d}  |  Loss = {total_loss:.6f}")
        return loss_history

    def predict(self, X):
        return np.array([self.forward(x) for x in X])


# ---------------------------------------------------------------
# Decision-boundary plot (same style as the slide)
# ---------------------------------------------------------------
def plot_decision_boundary(model, X, Y, title, filename):
    xx, yy = np.meshgrid(np.linspace(-0.2, 1.2, 300), np.linspace(-0.2, 1.2, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]
    preds = np.array([model.forward(p) for p in grid]).reshape(xx.shape)

    plt.figure(figsize=(6, 5))
    plt.contourf(xx, yy, preds > 0.5, levels=1, alpha=0.4, cmap="coolwarm")
    for x, y in zip(X, Y):
        marker = 'o' if y == 1 else 'x'
        color = 'red' if y == 1 else 'blue'
        plt.scatter(x[0], x[1], c=color, marker=marker, s=180, linewidths=2, zorder=3)
    plt.title(title)
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.grid(alpha=0.3)
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------
# Given initial values (from the assignment)
# ---------------------------------------------------------------
W1_init = [[0.2, 0.4],
           [0.3, -0.5]]
b1_init = [[0.1],
           [0.1]]
W2_init = [[0.6],
           [-0.7]]
b2_init = 0.2
ETA = 0.5
EPOCHS = 10000

X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]])

Y_XOR = np.array([0, 1, 1, 0])     # x1 XOR x2
Y_XNOR = np.array([1, 0, 0, 1])    # x1 XNOR x2


def run(problem_name, Y, plot_filename):
    print("=" * 55)
    print(f"Training MLP for {problem_name}")
    print("=" * 55)
    model = MLP(W1_init, b1_init, W2_init, b2_init, lr=ETA)
    model.train(X, Y, epochs=EPOCHS, verbose_every=1000)

    print(f"\nFinal predictions for {problem_name}:")
    correct = 0
    for x, y in zip(X, Y):
        pred = model.forward(x)
        pred_class = round(pred)
        correct += int(pred_class == y)
        print(f"  x = {x}, target = {y}, y_hat = {pred:.4f}  ->  predicted class = {pred_class}")
    print(f"Accuracy: {correct}/{len(Y)}\n")

    plot_decision_boundary(model, X, Y, f"Decision Boundary for {problem_name}", plot_filename)
    return model


if __name__ == "__main__":
    mlp_xor = run("XOR", Y_XOR, "decision_boundary_xor.png")
    mlp_xnor = run("XNOR", Y_XNOR, "decision_boundary_xnor.png")
    print("Done. Decision boundary plots saved as PNG files.")