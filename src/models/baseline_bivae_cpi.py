# -*- coding: utf-8 -*-
"""
Baseline BiVAE-CPI: Gaussian-based Compound-Protein Interaction Prediction

This is a copy of the original BiBAECPI model for comparison with QBM-BiVAE-CPI.
Fixed to work on CPU/GPU dynamically.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import dgl
from dgl.nn.pytorch.conv import GINConv
from dgl.nn.pytorch.glob import SumPooling, AvgPooling, MaxPooling


class ApplyNodeFunc(nn.Module):
    """Apply MLP to node features."""

    def __init__(self, mlp):
        super().__init__()
        self.mlp = mlp
        self.bn = nn.InstanceNorm1d(self.mlp.output_dim)

    def forward(self, h):
        h = self.mlp(h)
        h = self.bn(h)
        h = F.relu(h)
        return h


class MLP(nn.Module):
    """Multi-layer Perceptron."""

    def __init__(self, num_layers, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.linear_or_not = True
        self.num_layers = num_layers
        self.output_dim = output_dim

        if num_layers < 1:
            raise ValueError("number of layers should be positive!")
        elif num_layers == 1:
            self.linear = nn.Linear(input_dim, output_dim)
        else:
            self.linear_or_not = False
            self.linears = nn.ModuleList()
            self.batch_norms = nn.ModuleList()

            self.linears.append(nn.Linear(input_dim, hidden_dim))
            for _ in range(num_layers - 2):
                self.linears.append(nn.Linear(hidden_dim, hidden_dim))
            self.linears.append(nn.Linear(hidden_dim, output_dim))

            for _ in range(num_layers - 1):
                self.batch_norms.append(nn.InstanceNorm1d(hidden_dim))

    def forward(self, x):
        if self.linear_or_not:
            return self.linear(x)
        else:
            h = x
            for i in range(self.num_layers - 1):
                h = F.relu(self.batch_norms[i](self.linears[i](h)))
            return self.linears[-1](h)


class GIN(nn.Module):
    """Graph Isomorphism Network for molecular graph encoding."""

    def __init__(
        self,
        num_layers,
        num_mlp_layers,
        input_dim,
        hidden_dim,
        output_dim,
        final_dropout,
        learn_eps,
        graph_pooling_type,
        neighbor_pooling_type,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.learn_eps = learn_eps

        self.ginlayers = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        for layer in range(self.num_layers - 1):
            if layer == 0:
                mlp = MLP(num_mlp_layers, input_dim, hidden_dim, hidden_dim)
            else:
                mlp = MLP(num_mlp_layers, hidden_dim, hidden_dim, hidden_dim)

            self.ginlayers.append(
                GINConv(ApplyNodeFunc(mlp), neighbor_pooling_type, 0, self.learn_eps)
            )
            self.batch_norms.append(nn.InstanceNorm1d(hidden_dim))

        self.linears_prediction = nn.ModuleList()
        for layer in range(num_layers):
            if layer == 0:
                self.linears_prediction.append(nn.Linear(input_dim, output_dim))
            else:
                self.linears_prediction.append(nn.Linear(hidden_dim, output_dim))

        self.drop = nn.Dropout(final_dropout)

        if graph_pooling_type == "sum":
            self.pool = SumPooling()
        elif graph_pooling_type == "mean":
            self.pool = AvgPooling()
        elif graph_pooling_type == "max":
            self.pool = MaxPooling()
        else:
            raise NotImplementedError

    def forward(self, g, h):
        hidden_rep = [h]

        for i in range(self.num_layers - 1):
            h = self.ginlayers[i](g, h)
            h = self.batch_norms[i](h)
            h = F.relu(h)
            hidden_rep.append(h)

        score_over_layer = 0
        for i, h in enumerate(hidden_rep):
            pooled_h = self.pool(g, h)
            score_over_layer += self.drop(self.linears_prediction[i](pooled_h))

        return score_over_layer


class ProteinEncoder(nn.Module):
    """CNN-based protein sequence encoder."""

    def __init__(self, protein_dim, hid_dim, n_layers, kernel_size, dropout, device):
        super().__init__()
        assert kernel_size % 2 == 1, "Kernel size must be odd"

        self.input_dim = protein_dim
        self.hid_dim = hid_dim
        self.kernel_size = kernel_size
        self.n_layers = n_layers
        self.device = device
        self.scale = nn.Parameter(torch.sqrt(torch.FloatTensor([0.5])), requires_grad=False)
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(hid_dim, 2 * hid_dim, kernel_size, padding=(kernel_size - 1) // 2)
                for _ in range(self.n_layers)
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(self.input_dim, self.hid_dim)

    def forward(self, protein):
        conv_input = self.fc(protein)
        conv_input = conv_input.permute(0, 2, 1)
        for conv in self.convs:
            conved = conv(self.dropout(conv_input))
            conved = F.glu(conved, dim=1)
            conved = (conved + conv_input) * self.scale
            conv_input = conved
        conved = conved.permute(0, 2, 1)
        return conved


class BaselineBiVAECPI(nn.Module):
    """Baseline BiVAE based Compound-Protein Interaction prediction model.

    Args:
        bivae: Trained BaselineBiVAE model.
        n_atom: Number of unique atom types.
        n_amino: Number of unique amino acid n-grams.
        params: Model hyperparameters.
    """

    def __init__(self, bivae, n_atom, n_amino, params, device=None):
        super().__init__()

        comp_dim = params.comp_dim
        prot_dim = params.prot_dim
        gin_layers = params.gin_layers
        num_mlp_layers = params.num_mlp_layers
        dropout = params.dropout
        alpha = params.alpha
        window = params.window
        layer_cnn = params.layer_cnn
        latent_dim = params.latent_dim
        hidden_dim = params.hidden_dim
        k = params.k
        neighbor_pooling_type = params.neighbor_pooling_type
        graph_pooling_type = params.graph_pooling_type

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.embedding_layer_atom = nn.Embedding(n_atom + 1, comp_dim)
        self.embedding_layer_amino = nn.Embedding(n_amino + 1, prot_dim)

        self.bivae = bivae
        self.dropout = dropout
        self.alpha = alpha
        self.layer_cnn = layer_cnn

        self.gin = GIN(
            num_layers=gin_layers,
            num_mlp_layers=num_mlp_layers,
            input_dim=comp_dim,
            hidden_dim=hidden_dim,
            output_dim=latent_dim,
            final_dropout=dropout,
            learn_eps=False,
            graph_pooling_type=graph_pooling_type,
            neighbor_pooling_type=neighbor_pooling_type,
        )

        self.encoder = ProteinEncoder(
            prot_dim,
            hid_dim=latent_dim,
            n_layers=layer_cnn,
            kernel_size=2 * window + 1,
            dropout=dropout,
            device=self.device,
        )

        self.fp0 = nn.Parameter(torch.empty(size=(1024, latent_dim)))
        nn.init.xavier_uniform_(self.fp0, gain=1.414)
        self.fp1 = nn.Parameter(torch.empty(size=(latent_dim, k)))
        nn.init.xavier_uniform_(self.fp1, gain=1.414)

        self.trans_comp = nn.Linear(latent_dim, k)
        self.trans_pro = nn.Linear(latent_dim, k)
        self.in_norm = nn.InstanceNorm1d(num_features=1)

        self.out = nn.Linear(k * 3, 2)
        self.drop_out = nn.Dropout(p=self.dropout)

    def comp_gin(self, atoms, adj, device):
        """Encode compound using GIN."""
        atoms_vector = self.embedding_layer_atom(atoms)
        adj = np.array(adj.cpu())
        a = np.nonzero(adj)
        g = dgl.graph(a).to(device)
        atoms_vector = self.gin(g, atoms_vector)
        return atoms_vector

    def prot_encoder(self, amino):
        """Encode protein sequence."""
        amino_vector = self.embedding_layer_amino(amino)
        amino_vector = self.encoder(amino_vector)
        amino_vector = F.leaky_relu(amino_vector, self.alpha)
        return amino_vector

    def forward(self, atoms, adjacency, amino, fps, c_id, p_id, device):
        """Forward pass for CPI prediction.

        Args:
            atoms: Atom features.
            adjacency: Adjacency matrix.
            amino: Amino acid sequence.
            fps: Morgan fingerprint.
            c_id: Compound ID in data matrix.
            p_id: Protein ID in data matrix.
            device: Device to use.

        Returns:
            result: Prediction logits (2 classes).
        """
        atoms_vector = self.comp_gin(atoms, adjacency, device)

        amino_vector = self.prot_encoder(amino)
        atoms_vector = self.in_norm(atoms_vector).squeeze(0)
        amino_vector = self.in_norm(amino_vector)
        amino_vector = torch.sum(amino_vector, dim=1).squeeze(0)

        atoms_vector = self.trans_comp(atoms_vector)
        amino_vector = self.trans_pro(amino_vector)

        # Use BiVAE latent factors (Gaussian)
        theta_c = self.bivae.mu_theta[c_id].to(device)
        beta_p = self.bivae.mu_beta[p_id].to(device)

        fea_com = theta_c * atoms_vector
        fea_pro = beta_p * amino_vector
        fea_com = F.leaky_relu(fea_com, 0.1)
        fea_pro = F.leaky_relu(fea_pro, 0.1)

        fps_vector = F.leaky_relu(torch.matmul(fps, self.fp0), 0.1)
        fps_vector = F.leaky_relu(torch.matmul(fps_vector, self.fp1), 0.1)

        fusion_feature = torch.cat((fea_com, fea_pro, fps_vector))
        result = self.out(fusion_feature)
        result = result.reshape(1, 2)
        return result
