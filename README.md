# Restricted Boltzmann Machine (RBM) + GAN Exploration

This project implements an **RBM from scratch in Python/NumPy** for Fashion-MNIST and explores feature learning + generative models.

---

## 📌 Features
- Implemented **RBM** with 784 visible units (Fashion-MNIST pixels) and configurable hidden units.
- Trained using **Contrastive Divergence (CD-1)**.
- Extracted hidden features and applied **Logistic Regression** for classification.
- Logged experiments with **Weights & Biases (W&B)** for hyperparameter sweeps.
- Explored **Pix2Pix** (Conditional GAN for satellite → map translation).
- Explored **StyleGAN (pre-trained)** for realistic face generation and latent space interpolation.

---

## 📂 Project Structure
rbm_project.py # Main script with RBM implementation
README.md # This file
RUN
python rbm_project.py
