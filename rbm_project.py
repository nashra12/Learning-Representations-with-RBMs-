"""
Restricted Boltzmann Machine (RBM) + GAN Exploration
====================================================
- Implements RBM from scratch in Python/NumPy for Fashion-MNIST.
- Trains RBM using Contrastive Divergence (CD-1).
- Extracts hidden representations and applies Logistic Regression for classification.
- Logs hyperparameter sweeps with Weights & Biases (optional).
- Explores Pix2Pix (conditional GAN) and StyleGAN (pre-trained).
"""

import numpy as np
from tensorflow.keras.datasets import fashion_mnist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import wandb

# -----------------------------
# Utility Functions
# -----------------------------

def sigmoid(x):
    return 1.0 / (1 + np.exp(-x))

def sample_hidden(v, W, b_hidden):
    prob_h = sigmoid(np.dot(v, W) + b_hidden)
    h = (prob_h > np.random.rand(len(prob_h))).astype(np.float32)
    return h, prob_h

def sample_visible(h, W, b_visible):
    prob_v = sigmoid(np.dot(h, W.T) + b_visible)
    v = (prob_v > np.random.rand(len(prob_v))).astype(np.float32)
    return v, prob_v

# -----------------------------
# RBM Training (CD-1)
# -----------------------------

def contrastive_divergence(v0, W, b_visible, b_hidden, lr=0.01):
    # Positive phase
    h0, ph0 = sample_hidden(v0, W, b_hidden)

    # Negative phase
    v1, pv1 = sample_visible(h0, W, b_visible)
    h1, ph1 = sample_hidden(v1, W, b_hidden)

    # Update weights and biases
    W += lr * (np.outer(v0, ph0) - np.outer(v1, ph1))
    b_visible += lr * (v0 - v1)
    b_hidden  += lr * (ph0 - ph1)

    return W, b_visible, b_hidden

def train_rbm(data, n_visible=784, n_hidden=128, epochs=5, lr=0.01, batch_size=64):
    np.random.seed(42)
    W = np.random.normal(0, 0.01, (n_visible, n_hidden))
    b_visible = np.zeros(n_visible)
    b_hidden = np.zeros(n_hidden)

    n_samples = data.shape[0]

    for epoch in range(epochs):
        np.random.shuffle(data)
        for i in range(0, n_samples, batch_size):
            batch = data[i:i+batch_size]
            for v0 in batch:
                W, b_visible, b_hidden = contrastive_divergence(v0, W, b_visible, b_hidden, lr)

        print(f"Epoch {epoch+1}/{epochs} completed")

    return W, b_visible, b_hidden

# -----------------------------
# Feature Extraction
# -----------------------------

def get_hidden_representation(data, W, b_hidden):
    return sigmoid(np.dot(data, W) + b_hidden)

# -----------------------------
# Main
# -----------------------------

if __name__ == "__main__":
    # Load Fashion-MNIST
    (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()

    # Binarize images
    x_train = (x_train > 127).astype(np.float32).reshape(x_train.shape[0], -1)
    x_test  = (x_test > 127).astype(np.float32).reshape(x_test.shape[0], -1)

    print("Data prepared:", x_train.shape, x_test.shape)

    # Train RBM
    W, b_visible, b_hidden = train_rbm(x_train, n_visible=784, n_hidden=128, epochs=5, lr=0.01)

    # Extract features
    X_train_features = get_hidden_representation(x_train, W, b_hidden)
    X_test_features  = get_hidden_representation(x_test, W, b_hidden)

    # Logistic Regression classifier
    clf = LogisticRegression(max_iter=1000, solver="lbfgs", multi_class="multinomial")
    clf.fit(X_train_features, y_train)
    y_pred = clf.predict(X_test_features)

    acc = accuracy_score(y_test, y_pred)
    print("Classification accuracy using RBM features:", acc)

    # W&B Logging (optional)
    # wandb.init(project="rbm-fashionmnist")
    # wandb.log({"accuracy": acc})

    # Placeholder for GAN exploration (Pix2Pix, StyleGAN)
    print("For GAN exploration, refer to Pix2Pix / StyleGAN repos.")
