# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a quantum computing hackathon project for replacing classical VAE algorithms with QBM-VAE (Quantum Boltzmann Machine VAE) in compound-protein interaction prediction. The goal is to demonstrate QBM-VAE's superiority over classical methods using coherent photonic quantum computers.

**Competition Task**: Replace the algorithms in BiVAE-CPI paper with QBM-VAE and validate results on the provided datasets.

## Repository Structure

- **src/**: Competition code (QBM-VAE implementation and experiments)
- **kaiwu-pytorch-plugin/**: Quantum computing library for training RBMs and BMs on photonic quantum computers
- **BiVAE-CPI/**: Compound-protein interaction prediction reference implementation
- **materials/**: Algorithm background documentation (QUBO, Ising models)

## Key Commands

### Kaiwu-PyTorch-Plugin

```bash
# Activate environment (already created)
conda activate quantum_env

# Install dependencies
cd kaiwu-pytorch-plugin
pip install -r requirements/requirements.txt
pip install .

# Run tests
make all_tests                    # Full test suite with pylint
pytest tests/ -v                  # Tests only
pytest tests/test_rbm.py -v       # Single test file

# Run examples
python example/run_rbm.py
python example/run_bm.py
jupyter notebook example/qvae_mnist/train_qvae.ipynb
```

### Competition Code (src/)

```bash
# Run QBM-BiVAE-CPI experiment
python src/experiments/train_qbm_cpi.py -dataset human -num_epochs 20 -bivae_epochs 100

# Run Baseline BiVAE-CPI experiment
python src/experiments/train_baseline_cpi.py -dataset human -num_epochs 20 -bivae_epochs 100

# Run comparison between both methods
python src/experiments/run_comparison.py -dataset human -num_epochs 10 -bivae_epochs 50
```

### BiVAE-CPI (Reference)

```bash
cd BiVAE-CPI

# Data preprocessing
python code/data_process.py

# Train model (example with hyperparameters)
python code/main.py -dataset human -lr 0.0005 -k 20 -encoder_structure=[40] -likelihood='pois' -gin_layers=3
```

## Architecture

### Quantum Computing Flow
```
Problem → QUBO/Ising Matrix → Sampler (SA or Quantum CIM) → Solution
```

### Core Classes (kaiwu-pytorch-plugin)

- `AbstractBoltzmannMachine`: Base class with energy function, objective, sampling
- `RestrictedBoltzmannMachine`: Bipartite visible-hidden layer model
- `BoltzmannMachine`: Fully connected stochastic network
- `QVAE`: VAE with Boltzmann distribution replacing Gaussian encoder

Key methods:
- `forward(s_all)`: Compute Hamiltonian energy
- `objective(s_positive, s_negative)`: Loss function
- `sample(sampler)`: Generate samples from model
- `get_ising_matrix()`: Convert to quantum-compatible format

### Competition Code (src/)

- `src/models/qbm_bivae.py`: QBM-BiVAE model (Boltzmann Machine encoder)
- `src/models/qbm_bivae_cpi.py`: Full QBM-BiVAE-CPI prediction model
- `src/models/baseline_bivae.py`: Baseline BiVAE (Gaussian encoder)
- `src/samplers/simulated_annealing.py`: SA sampler (kaiwu SDK compatible)
- `src/experiments/`: Training and comparison scripts

### BiVAE-CPI Model

- **Input**: SMILES strings (compounds) + amino acid sequences (proteins)
- **Architecture**: GIN layers → Bilateral encoder → Latent factors → Decoder
- **Output**: Interaction prediction (binary classification)
- **Metrics**: AUC, F1, AUPR

## Dependencies

- Python 3.10
- PyTorch 2.7.0
- NumPy 2.2.6
- Kaiwu SDK v1.2.0+ (requires registration at https://platform.qboson.com/)
- RDKit (for BiVAE-CPI molecular processing)

## Code Style

- PEP 8 compliance
- Pylint configured in `kaiwu-pytorch-plugin/pylintrc`
