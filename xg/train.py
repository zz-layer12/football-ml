"""Train the episode's xG model two ways and compare: logistic regression by hand (gradient descent
on the cross-entropy loss) and scikit-learn's LogisticRegression.

Features: distance to goal, the angle the goal mouth subtends, header or not. Open-play shots
(penalties excluded) from StatsBomb open data; run `python -m xg.fetch_shots` first.

    uv run python -m xg.train
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from xg import data as D


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def descent(X, y, steps=1500, lr=0.5, l2=True):
    """Gradient descent on standardised features. Returns weights in the original units and the
    loss at every step. l2=True adds scikit-learn's default penalty (C = 1) so both fits agree."""
    mu, sd = X.mean(0), X.std(0)
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    w = np.zeros(Z.shape[1])
    losses = []
    for _ in range(steps):
        p = sigmoid(Z @ w)
        losses.append(float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))))
        g = Z.T @ (p - y) / len(y)
        if l2:
            g[1:] += w[1:] / sd ** 2 / len(y)
        w -= lr * g
    b = w[1:] / sd
    return np.r_[w[0] - (b * mu).sum(), b], np.array(losses)


def main():
    s = D.shots()
    s = s[s.shot_type != "Penalty"]
    X = s[["dist", "angle", "header"]].to_numpy(float)
    y = s.goal.to_numpy(float)

    w, losses = descent(X, y)
    settled = int(np.argmax(losses - losses[-1] < 1e-3))
    print(f"{len(y):,} shots, {int(y.sum()):,} goals")
    print(f"gradient descent: loss {losses[0]:.3f} -> {losses[-1]:.3f} (within 0.001 after {settled} steps)")
    names = ["w0 intercept", "w1 distance (per yard)", "w2 angle (per radian)", "w3 header"]
    sk = LogisticRegression().fit(X, y)
    ref = np.r_[sk.intercept_, sk.coef_[0]]
    for n, a, b in zip(names, w, ref):
        print(f"  {n:24s} by hand {a:+.4f}   sklearn {b:+.4f}")
    p = sigmoid(np.c_[np.ones(len(X)), X] @ w)
    print(f"log loss {log_loss(y, p):.4f}   AUC {roc_auc_score(y, p):.3f}")


if __name__ == "__main__":
    main()
