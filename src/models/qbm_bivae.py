# -*- coding: utf-8 -*-
"""
QBM-BiVAE: Quantum Boltzmann Machine based Bilateral VAE

This module replaces the Gaussian assumption in BiVAE with Boltzmann Machine distribution,
enabling quantum-enhanced sampling for compound-protein interaction prediction.

Key differences from classical BiVAE:
1. Encoder outputs logits for Boltzmann distribution instead of (μ, σ)
2. Sampling uses RBM/BM instead of Gaussian reparameterization
3. KL divergence computed using BM energy function
"""

import torch
import torch.nn as nn
import numpy as np

from kaiwu.torch_plugin import RestrictedBoltzmannMachine


EPS = 1e-10


class QBMBiVAE(nn.Module):
    """Quantum Boltzmann Machine based Bilateral VAE.

    Replaces Gaussian encoder in BiVAE with RBM-based encoder for
    better representation of complex biological data distributions.

    Args:
        k (int): Latent dimension.
        compound_encoder_structure (list): Layer sizes for compound encoder.
        protein_encoder_structure (list): Layer sizes for protein encoder.
        num_hidden (int): Number of hidden units in RBM.
        likelihood (str): Likelihood function ('bern', 'gaus', 'pois').
        act_fn (str): Activation function name.
        sampler: Sampler for BM (SA or quantum CIM).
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
        num_hidden: int = None,
        likelihood: str = "pois",
        act_fn: str = "relu",
        sampler=None,
        device=None,
    ):
        super().__init__()
        self.k = k
        self.likelihood = likelihood
        self.act_fn = self.ACT.get(act_fn, nn.ReLU())
        self.sampler = sampler
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Number of hidden units for RBM (default to k)
        self.num_hidden = num_hidden or k

        # Latent representations
        self.mu_theta = torch.zeros((protein_encoder_structure[0], k))
        self.mu_beta = torch.zeros((compound_encoder_structure[0], k))
        self.theta = torch.randn(protein_encoder_structure[0], k) * 0.01
        self.beta = torch.randn(compound_encoder_structure[0], k) * 0.01
        nn.init.kaiming_uniform_(self.theta, a=np.sqrt(5))

        # Compound encoder (outputs logits for BM)
        self.compound_encoder = nn.Sequential()
        for i in range(len(compound_encoder_structure) - 1):
            self.compound_encoder.add_module(
                f"fc{i}",
                nn.Linear(compound_encoder_structure[i], compound_encoder_structure[i + 1]),
            )
            self.compound_encoder.add_module(f"act{i}", self.act_fn)
        # Output layer for BM visible units
        self.compound_logits = nn.Linear(compound_encoder_structure[-1], k)

        # Protein encoder (outputs logits for BM)
        self.protein_encoder = nn.Sequential()
        for i in range(len(protein_encoder_structure) - 1):
            self.protein_encoder.add_module(
                f"fc{i}",
                nn.Linear(protein_encoder_structure[i], protein_encoder_structure[i + 1]),
            )
            self.protein_encoder.add_module(f"act{i}", self.act_fn)
        # Output layer for BM visible units
        self.protein_logits = nn.Linear(protein_encoder_structure[-1], k)

        # Restricted Boltzmann Machines for latent space
        self.compound_rbm = RestrictedBoltzmannMachine(
            num_visible=k,
            num_hidden=self.num_hidden,
            device=self.device,
        )
        self.protein_rbm = RestrictedBoltzmannMachine(
            num_visible=k,
            num_hidden=self.num_hidden,
            device=self.device,
        )

    def encode_compound(self, x):
        """Encode compound features to BM logits.

        Args:
            x: Input compound features.

        Returns:
            logits: Logits for Boltzmann distribution.
            probs: Probabilities (sigmoid of logits).
        """
        h = self.compound_encoder(x)
        logits = self.compound_logits(h)
        probs = torch.sigmoid(logits)
        return logits, probs

    def encode_protein(self, x):
        """Encode protein features to BM logits.

        Args:
            x: Input protein features.

        Returns:
            logits: Logits for Boltzmann distribution.
            probs: Probabilities (sigmoid of logits).
        """
        h = self.protein_encoder(x)
        logits = self.protein_logits(h)
        probs = torch.sigmoid(logits)
        return logits, probs

    def sample_from_rbm(self, probs, rbm, use_quantum=False):
        """Sample latent variables using RBM.

        Args:
            probs: Probabilities from encoder (visible units).
            rbm: The RBM to sample from.
            use_quantum: Whether to use quantum sampler.

        Returns:
            samples: Sampled latent variables.
        """
        if use_quantum and self.sampler is not None:
            # Use quantum/SA sampler
            samples = rbm.sample(self.sampler)
            # Only take visible units
            samples = samples[:, :self.k]
            # Expand to batch size if needed
            if samples.size(0) < probs.size(0):
                samples = samples.repeat(probs.size(0), 1)[:probs.size(0)]
        else:
            # Use Bernoulli sampling based on probabilities
            samples = (probs > torch.rand_like(probs)).float()

        return samples

    def reparameterize_bm(self, logits, rbm, training=True):
        """Reparameterization using Boltzmann Machine.

        Uses the Concrete/Gumbel-Softmax trick for differentiable sampling.

        Args:
            logits: Encoder output logits.
            rbm: The RBM for this encoder.
            training: Whether in training mode.

        Returns:
            z: Sampled latent variables (differentiable).
        """
        probs = torch.sigmoid(logits)

        if training:
            # Gumbel-Softmax trick for differentiable sampling
            # This allows gradients to flow through the sampling process
            temperature = 0.5
            gumbel_noise = -torch.log(-torch.log(torch.rand_like(probs) + EPS) + EPS)
            z_soft = torch.sigmoid((logits + gumbel_noise) / temperature)

            # Straight-through estimator: hard sample in forward, soft in backward
            z_hard = (probs > torch.rand_like(probs)).float()
            z = z_hard - z_soft.detach() + z_soft
        else:
            z = (probs > 0.5).float()

        return z

    def decode_compound(self, theta, beta):
        """Decode to compound interaction matrix."""
        h = theta.mm(beta.t())
        return torch.sigmoid(h)

    def decode_protein(self, theta, beta):
        """Decode to protein interaction matrix."""
        h = beta.mm(theta.t())
        return torch.sigmoid(h)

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
            logits: Encoder logits.
            probs: Encoder probabilities.
        """
        if compound:
            logits, probs = self.encode_compound(x)
            theta = self.reparameterize_bm(logits, self.compound_rbm, self.training)
            return theta, self.decode_compound(theta, beta), logits, probs
        else:
            logits, probs = self.encode_protein(x)
            beta = self.reparameterize_bm(logits, self.protein_rbm, self.training)
            return beta, self.decode_protein(theta, beta), logits, probs

    def compute_bm_kl(self, logits, probs, rbm):
        """Compute KL divergence for Boltzmann Machine distribution.

        KL(q(z|x) || p(z)) where:
        - q(z|x) is the encoder distribution (factorized Bernoulli)
        - p(z) is the RBM prior

        Args:
            logits: Encoder logits.
            probs: Encoder probabilities.
            rbm: The RBM prior.

        Returns:
            kl: KL divergence.
        """
        # Entropy of encoder distribution (factorized Bernoulli)
        entropy = -probs * torch.log(probs + EPS) - (1 - probs) * torch.log(1 - probs + EPS)
        entropy = torch.sum(entropy, dim=1)

        # Cross-entropy with RBM prior
        # E_q[log p(z)] ≈ -E_q[E(z)] + log Z
        # We approximate this using samples

        # Get full state (visible + hidden) for energy computation
        z_sample = (probs > torch.rand_like(probs)).float()
        z_all = rbm.get_hidden(z_sample)

        # Energy of samples under RBM
        energy = rbm(z_all)

        # Negative samples for partition function approximation
        if self.sampler is not None:
            z_neg = rbm.sample(self.sampler)
            energy_neg = rbm(z_neg).mean()
        else:
            energy_neg = 0

        cross_entropy = energy.mean() - energy_neg

        # KL = cross_entropy - entropy
        kl = cross_entropy - entropy.mean()

        return kl

    def loss(self, x, x_recon, logits, probs, rbm, kl_beta=1.0):
        """Compute loss for QBM-BiVAE.

        Args:
            x: Original interaction matrix.
            x_recon: Reconstructed interaction matrix.
            logits: Encoder logits.
            probs: Encoder probabilities.
            rbm: The RBM for this encoder.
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

        # KL term using BM
        kl = self.compute_bm_kl(logits, probs, rbm)

        return torch.mean(kl_beta * kl - ll)


def train_qbm_bivae(
    qbm_bivae,
    data_matrix,
    epochs,
    batch_size,
    lr,
    beta_kl,
    device=torch.device("cpu"),
    dtype=torch.float32,
    verbose=True,
):
    """Train QBM-BiVAE model.

    Args:
        qbm_bivae: QBMBiVAE model instance.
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
    import math

    compound_params = it.chain(
        qbm_bivae.compound_encoder.parameters(),
        qbm_bivae.compound_logits.parameters(),
        qbm_bivae.compound_rbm.parameters(),
    )
    protein_params = it.chain(
        qbm_bivae.protein_encoder.parameters(),
        qbm_bivae.protein_logits.parameters(),
        qbm_bivae.protein_rbm.parameters(),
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
        qbm_bivae.train()

        # Protein side
        p_sum_loss = 0
        for i in range(math.ceil(tx.shape[0] / batch_size)):
            p_ids = p_idx[i * batch_size:(i + 1) * batch_size]
            p_batch = tx[p_ids, :]
            p_batch = torch.tensor(p_batch, dtype=dtype, device=device)

            beta, p_batch_recon, p_logits, p_probs = qbm_bivae(
                p_batch, compound=False, theta=qbm_bivae.theta.to(device)
            )

            p_loss = qbm_bivae.loss(
                p_batch, p_batch_recon, p_logits, p_probs,
                qbm_bivae.protein_rbm, beta_kl
            )

            p_optimizer.zero_grad()
            p_loss.backward()
            p_optimizer.step()

            p_sum_loss += p_loss.item()

            # Update latent factors
            with torch.no_grad():
                beta, _, p_logits, _ = qbm_bivae(
                    p_batch, compound=False, theta=qbm_bivae.theta.to(device)
                )
                qbm_bivae.beta.data[p_ids] = beta.data.cpu()
                qbm_bivae.mu_beta.data[p_ids] = torch.sigmoid(p_logits).data.cpu()

        # Compound side
        c_sum_loss = 0
        for i in range(math.ceil(x.shape[0] / batch_size)):
            c_ids = c_idx[i * batch_size:(i + 1) * batch_size]
            c_batch = x[c_ids, :]
            c_batch = torch.tensor(c_batch, dtype=dtype, device=device)

            theta, c_batch_recon, c_logits, c_probs = qbm_bivae(
                c_batch, compound=True, beta=qbm_bivae.beta.to(device)
            )

            c_loss = qbm_bivae.loss(
                c_batch, c_batch_recon, c_logits, c_probs,
                qbm_bivae.compound_rbm, beta_kl
            )

            c_optimizer.zero_grad()
            c_loss.backward()
            c_optimizer.step()

            c_sum_loss += c_loss.item()

            # Update latent factors
            with torch.no_grad():
                theta, _, c_logits, _ = qbm_bivae(
                    c_batch, compound=True, beta=qbm_bivae.beta.to(device)
                )
                qbm_bivae.theta.data[c_ids] = theta.data.cpu()
                qbm_bivae.mu_theta.data[c_ids] = torch.sigmoid(c_logits).data.cpu()

        total_loss = p_sum_loss + c_sum_loss
        if total_loss < best_loss:
            best_loss = total_loss
            best_model = qbm_bivae

        if verbose and (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}/{epochs}, Loss: {total_loss:.4f}")

    # Final inference for mu_beta and mu_theta
    qbm_bivae.eval()
    with torch.no_grad():
        for i in range(math.ceil(tx.shape[0] / batch_size)):
            p_ids = p_idx[i * batch_size:(i + 1) * batch_size]
            p_batch = tx[p_ids, :]
            p_batch = torch.tensor(p_batch, dtype=dtype, device=device)
            beta, _, p_logits, _ = best_model(
                p_batch, compound=False, theta=qbm_bivae.theta.to(device)
            )
            best_model.mu_beta.data[p_ids] = torch.sigmoid(p_logits).data.cpu()

        for i in range(math.ceil(x.shape[0] / batch_size)):
            c_ids = c_idx[i * batch_size:(i + 1) * batch_size]
            c_batch = x[c_ids, :]
            c_batch = torch.tensor(c_batch, dtype=dtype, device=device)
            theta, _, c_logits, _ = best_model(
                c_batch, compound=True, beta=qbm_bivae.beta.to(device)
            )
            best_model.mu_theta.data[c_ids] = torch.sigmoid(c_logits).data.cpu()

    return best_model
