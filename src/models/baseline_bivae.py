# -*- coding: utf-8 -*-
"""
Baseline BiVAE: Gaussian-based Bilateral VAE

This is a copy of the original BiVAE model for comparison with QBM-BiVAE.
Fixed to work on CPU/GPU dynamically.
"""

import torch
import torch.nn as nn
import numpy as np
import math


EPS = 1e-10


class BaselineBiVAE(nn.Module):
    """Baseline BiVAE with Gaussian encoder (original implementation).

    Args:
        k (int): Latent dimension.
        compound_encoder_structure (list): Layer sizes for compound encoder.
        protein_encoder_structure (list): Layer sizes for protein encoder.
        likelihood (str): Likelihood function ('bern', 'gaus', 'pois').
        act_fn (str): Activation function name.
    """

    ACT = {
        "sigmoid": nn.Sigmoid(),
        "tanh": nn.Tanh(),
        "elu": nn.ELU(),
        "relu": nn.ReLU(),
        "relu6": nn.ReLU6(),
    }

    def __init__(
        self,
        k: int,
        compound_encoder_structure: list,
        protein_encoder_structure: list,
        likelihood: str = "pois",
        act_fn: str = "relu",
    ):
        super().__init__()
        self.k = k
        self.likelihood = likelihood
        self.act_fn = self.ACT.get(act_fn, nn.ReLU())

        # Latent representations
        self.mu_theta = torch.zeros((protein_encoder_structure[0], k))
        self.mu_beta = torch.zeros((compound_encoder_structure[0], k))
        self.theta = torch.randn(protein_encoder_structure[0], k) * 0.01
        self.beta = torch.randn(compound_encoder_structure[0], k) * 0.01
        nn.init.kaiming_uniform_(self.theta, a=np.sqrt(5))

        # Compound encoder
        self.compound_encoder = nn.Sequential()
        for i in range(len(compound_encoder_structure) - 1):
            self.compound_encoder.add_module(
                f"fc{i}",
                nn.Linear(compound_encoder_structure[i], compound_encoder_structure[i + 1]),
            )
            self.compound_encoder.add_module(f"act{i}", self.act_fn)
        self.compound_mu = nn.Linear(compound_encoder_structure[-1], k)
        self.compound_std = nn.Linear(compound_encoder_structure[-1], k)

        # Protein encoder
        self.protein_encoder = nn.Sequential()
        for i in range(len(protein_encoder_structure) - 1):
            self.protein_encoder.add_module(
                f"fc{i}",
                nn.Linear(protein_encoder_structure[i], protein_encoder_structure[i + 1]),
            )
            self.protein_encoder.add_module(f"act{i}", self.act_fn)
        self.protein_mu = nn.Linear(protein_encoder_structure[-1], k)
        self.protein_std = nn.Linear(protein_encoder_structure[-1], k)

    def encode_compound(self, x):
        """Encode compound features to Gaussian parameters."""
        h = self.compound_encoder(x)
        return self.compound_mu(h), torch.sigmoid(self.compound_std(h))

    def encode_protein(self, x):
        """Encode protein features to Gaussian parameters."""
        h = self.protein_encoder(x)
        return self.protein_mu(h), torch.sigmoid(self.protein_std(h))

    def decode_compound(self, theta, beta):
        """Decode to compound interaction matrix."""
        h = theta.mm(beta.t())
        return torch.sigmoid(h)

    def decode_protein(self, theta, beta):
        """Decode to protein interaction matrix."""
        h = beta.mm(theta.t())
        return torch.sigmoid(h)

    def reparameterize(self, mu, std):
        """Gaussian reparameterization trick."""
        eps = torch.randn_like(mu)
        return mu + eps * std

    def forward(self, x, compound=True, beta=None, theta=None):
        """Forward pass.

        Args:
            x: Input features.
            compound: Whether this is compound side.
            beta: Protein latent factors (for compound encoding).
            theta: Compound latent factors (for protein encoding).

        Returns:
            z: Latent variables.
            x_recon: Reconstructed interaction matrix.
            mu: Mean of Gaussian.
            std: Std of Gaussian.
        """
        if compound:
            mu, std = self.encode_compound(x)
            theta = self.reparameterize(mu, std)
            return theta, self.decode_compound(theta, beta), mu, std
        else:
            mu, std = self.encode_protein(x)
            beta = self.reparameterize(mu, std)
            return beta, self.decode_protein(theta, beta), mu, std

    def loss(self, x, x_recon, mu, std, kl_beta=1.0):
        """Compute loss for baseline BiVAE.

        Args:
            x: Original interaction matrix.
            x_recon: Reconstructed interaction matrix.
            mu: Mean of Gaussian.
            std: Std of Gaussian.
            kl_beta: Weight for KL term.

        Returns:
            loss: Total loss.
        """
        # Likelihood term
        ll_choices = {
            "bern": x * torch.log(x_recon + EPS) + (1 - x) * torch.log(1 - x_recon + EPS),
            "gaus": -(x - x_recon) ** 2,
            "pois": x * torch.log(x_recon + EPS) - x_recon,
        }
        ll = ll_choices.get(self.likelihood)
        if ll is None:
            raise ValueError(f"Supported likelihoods: {ll_choices.keys()}")
        ll = torch.sum(ll, dim=1)

        # KL divergence for Gaussian
        kld = -0.5 * (1 + 2.0 * torch.log(std) - mu.pow(2) - std.pow(2))
        kld = torch.sum(kld, dim=1)

        return torch.mean(kl_beta * kld - ll)


def train_baseline_bivae(
    bivae,
    data_matrix,
    epochs,
    batch_size,
    lr,
    beta_kl,
    device=torch.device("cpu"),
    dtype=torch.float32,
    verbose=True,
):
    """Train baseline BiVAE model.

    Args:
        bivae: BaselineBiVAE model instance.
        data_matrix: Compound-protein interaction matrix.
        epochs: Number of training epochs.
        batch_size: Batch size.
        lr: Learning rate.
        beta_kl: KL divergence weight.
        device: Device to use.
        dtype: Data type.
        verbose: Whether to print progress.

    Returns:
        best_model: Best trained model.
    """
    import itertools as it

    compound_params = it.chain(
        bivae.compound_encoder.parameters(),
        bivae.compound_mu.parameters(),
        bivae.compound_std.parameters(),
    )
    protein_params = it.chain(
        bivae.protein_encoder.parameters(),
        bivae.protein_mu.parameters(),
        bivae.protein_std.parameters(),
    )
    c_optimizer = torch.optim.Adam(params=compound_params, lr=lr)
    p_optimizer = torch.optim.Adam(params=protein_params, lr=lr)

    x = data_matrix
    tx = x.T
    c_idx = np.arange(x.shape[0])
    p_idx = np.arange(tx.shape[0])

    best_model = None
    best_loss = float('inf')

    for epoch in range(epochs):
        bivae.train()

        # Protein side
        p_sum_loss = 0
        for i in range(math.ceil(tx.shape[0] / batch_size)):
            p_ids = p_idx[i * batch_size:(i + 1) * batch_size]
            p_batch = tx[p_ids, :]
            p_batch = torch.tensor(p_batch, dtype=dtype, device=device)

            beta, p_batch_recon, p_mu, p_std = bivae(
                p_batch, compound=False, theta=bivae.theta.to(device)
            )

            p_loss = bivae.loss(p_batch, p_batch_recon, p_mu, p_std, beta_kl)

            p_optimizer.zero_grad()
            p_loss.backward()
            p_optimizer.step()

            p_sum_loss += p_loss.item()

            # Update latent factors
            with torch.no_grad():
                beta, _, p_mu, _ = bivae(
                    p_batch, compound=False, theta=bivae.theta.to(device)
                )
                bivae.beta.data[p_ids] = beta.data.cpu()
                bivae.mu_beta.data[p_ids] = p_mu.data.cpu()

        # Compound side
        c_sum_loss = 0
        for i in range(math.ceil(x.shape[0] / batch_size)):
            c_ids = c_idx[i * batch_size:(i + 1) * batch_size]
            c_batch = x[c_ids, :]
            c_batch = torch.tensor(c_batch, dtype=dtype, device=device)

            theta, c_batch_recon, c_mu, c_std = bivae(
                c_batch, compound=True, beta=bivae.beta.to(device)
            )

            c_loss = bivae.loss(c_batch, c_batch_recon, c_mu, c_std, beta_kl)

            c_optimizer.zero_grad()
            c_loss.backward()
            c_optimizer.step()

            c_sum_loss += c_loss.item()

            # Update latent factors
            with torch.no_grad():
                theta, _, c_mu, _ = bivae(
                    c_batch, compound=True, beta=bivae.beta.to(device)
                )
                bivae.theta.data[c_ids] = theta.data.cpu()
                bivae.mu_theta.data[c_ids] = c_mu.data.cpu()

        total_loss = p_sum_loss + c_sum_loss
        if total_loss < best_loss:
            best_loss = total_loss
            best_model = bivae

        if verbose and (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}/{epochs}, Loss: {total_loss:.4f}")

    # Final inference for mu_beta and mu_theta
    bivae.eval()
    with torch.no_grad():
        for i in range(math.ceil(tx.shape[0] / batch_size)):
            p_ids = p_idx[i * batch_size:(i + 1) * batch_size]
            p_batch = tx[p_ids, :]
            p_batch = torch.tensor(p_batch, dtype=dtype, device=device)
            beta, _, p_mu, _ = best_model(
                p_batch, compound=False, theta=bivae.theta.to(device)
            )
            best_model.mu_beta.data[p_ids] = p_mu.data.cpu()

        for i in range(math.ceil(x.shape[0] / batch_size)):
            c_ids = c_idx[i * batch_size:(i + 1) * batch_size]
            c_batch = x[c_ids, :]
            c_batch = torch.tensor(c_batch, dtype=dtype, device=device)
            theta, _, c_mu, _ = best_model(
                c_batch, compound=True, beta=bivae.beta.to(device)
            )
            best_model.mu_theta.data[c_ids] = c_mu.data.cpu()

    return best_model
