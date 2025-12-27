# -*- coding: utf-8 -*-
"""
Training script for QBM-BiVAE-CPI.

This script trains the QBM-BiVAE model for compound-protein interaction prediction.
"""

import os
import sys
import random
import argparse
import pickle
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.qbm_bivae import QBMBiVAE, train_qbm_bivae
from models.qbm_bivae_cpi import QBMBiVAECPI
from utils.data_loader import (
    load_data,
    data2tensor,
    split_dataset,
    classification_scores,
    save_result,
)

# 使用真实的 kaiwu SDK 求解器
import kaiwu as kw
from kaiwu.classical import SimulatedAnnealingOptimizer
from kaiwu.cim import CIMOptimizer, PrecisionReducer
from samplers.hybrid_sampler import HybridQuantumSampler


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="QBM-BiVAE-CPI Training")

    # Dataset
    parser.add_argument("-dataset", type=str, default="human", help="Dataset name")
    parser.add_argument("-mode", type=str, default="gpu", help="gpu/cpu")
    parser.add_argument("-cuda", type=str, default="0", help="CUDA device")
    parser.add_argument("-verbose", type=int, default=1, help="Verbosity")

    # Training hyperparameters
    parser.add_argument("-lr", type=float, default=0.0005, help="Learning rate")
    parser.add_argument("-step_size", type=int, default=10, help="LR scheduler step size")
    parser.add_argument("-gamma", type=float, default=0.5, help="LR decay rate")
    parser.add_argument("-batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("-num_epochs", type=int, default=20, help="Number of epochs")
    parser.add_argument("-dropout", type=float, default=0.1, help="Dropout rate")
    parser.add_argument("-alpha", type=float, default=0.1, help="LeakyReLU alpha")

    # QBM-BiVAE parameters
    parser.add_argument("-k", type=int, default=20, help="Latent dimension")
    parser.add_argument(
        "-encoder_structure", type=list, default=[40], help="Encoder structure"
    )
    parser.add_argument("-likelihood", type=str, default="pois", help="Likelihood")
    parser.add_argument("-act_fn", type=str, default="relu", help="Activation function")
    parser.add_argument("-num_hidden", type=int, default=20, help="RBM hidden units")
    parser.add_argument("-bivae_epochs", type=int, default=100, help="BiVAE training epochs")
    parser.add_argument("-bivae_batch_size", type=int, default=100, help="BiVAE batch size")
    parser.add_argument("-bivae_lr", type=float, default=0.001, help="BiVAE learning rate")
    parser.add_argument("-kl_beta", type=float, default=1.0, help="KL weight")

    # GIN parameters
    parser.add_argument("-gin_layers", type=int, default=3, help="GIN layers")
    parser.add_argument("-num_mlp_layers", type=int, default=3, help="MLP layers in GIN")
    parser.add_argument("-hidden_dim", type=int, default=50, help="Hidden dimension")
    parser.add_argument(
        "-neighbor_pooling_type", type=str, default="mean", help="Neighbor pooling"
    )
    parser.add_argument(
        "-graph_pooling_type", type=str, default="sum", help="Graph pooling"
    )

    # Other parameters
    parser.add_argument("-comp_dim", type=int, default=80, help="Compound feature dim")
    parser.add_argument("-prot_dim", type=int, default=80, help="Protein feature dim")
    parser.add_argument("-latent_dim", type=int, default=80, help="Latent dimension")
    parser.add_argument("-window", type=int, default=5, help="CNN window size")
    parser.add_argument("-layer_cnn", type=int, default=3, help="CNN layers")

    # SA sampler parameters
    parser.add_argument("-sa_num_sweeps", type=int, default=1000, help="SA sweeps")
    parser.add_argument("-sa_num_reads", type=int, default=1, help="SA reads")

    # Quantum solver parameters
    parser.add_argument("-use_quantum", action="store_true", help="Use real quantum hardware (CIMOptimizer)")
    parser.add_argument("-task_prefix", type=str, default="qbm_bivae_cpi", help="Task name prefix for CIM")

    return parser.parse_known_args()[0]


def train_cpi(model, data_train, data_dev, data_test, compound_dict, protein_dict, device, params, save_path, filename):
    """Train CPI model."""
    criterion = nn.CrossEntropyLoss()
    best_res = 0
    optimizer = optim.Adam(model.parameters(), lr=params.lr, weight_decay=0, amsgrad=True)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=params.step_size, gamma=params.gamma)
    batch_size = params.batch_size

    for epoch in range(params.num_epochs):
        model.train()
        total_loss = 0
        pred_labels = []
        predictions = []
        labels = []
        optimizer.zero_grad()

        for no, data in enumerate(data_train):
            atoms, adj, fps, aminos, label = data[0], data[1], data[2], data[3].unsqueeze(0), data[4]
            c_id = compound_dict.get(no)
            p_id = protein_dict.get(no)
            pred = model(atoms, adj, aminos, fps, c_id, p_id, device)
            loss = criterion(pred.float(), label.view(label.shape[0]).long())
            loss = loss / batch_size
            ys = F.softmax(pred, 1).to("cpu").data.numpy()
            pred_labels += list(map(lambda x: np.argmax(x), ys))
            predictions += list(map(lambda x: x[1], ys))
            labels += label.cpu().numpy().reshape(-1).tolist()
            loss.backward()
            if no % batch_size == 0 or no == len(data_train):
                optimizer.step()
                optimizer.zero_grad()
            total_loss += loss.item()

        pred_labels = np.array(pred_labels)
        predictions = np.array(predictions)
        labels = np.array(labels)
        auc_train, f1_train, aupr_train, precision_train, recall_train = classification_scores(
            labels, predictions, pred_labels
        )
        text = f"Train auc:{auc_train}, f1:{f1_train}, aupr:{aupr_train}, precision:{precision_train}, recall:{recall_train}"
        print(text)
        save_result(save_path, filename, text)

        auc_dev, f1_dev, aupr_dev, precision_dev, recall_dev, _, _ = test_cpi(
            model, data_dev, compound_dict, protein_dict, len(data_train), device
        )
        text = f"Dev auc:{auc_dev}, f1:{f1_dev}, aupr:{aupr_dev}, precision:{precision_dev}, recall:{recall_dev}"
        print(text)
        save_result(save_path, filename, text)

        auc_test, f1_test, aupr_test, precision_test, recall_test, preds, labels = test_cpi(
            model, data_test, compound_dict, protein_dict, len(data_train) + len(data_dev), device
        )
        text = f"Test auc:{auc_test}, f1:{f1_test}, aupr:{aupr_test}, precision:{precision_test}, recall:{recall_test}"
        print(text)
        save_result(save_path, filename, text)

        if auc_dev > best_res:
            best_res = auc_dev
            res = [auc_test, f1_test, aupr_test, precision_test, recall_test, preds, labels]
            torch.save(model, os.path.join(save_path, "best_model.pt"))

        scheduler.step()
        if params.verbose:
            text = f"epoch{epoch + 1} loss:{total_loss}"
            print(text)
            save_result(save_path, filename, text)

    return res


def test_cpi(model, test_data, compound_dict, protein_dict, length, device):
    """Test CPI model."""
    model.eval()
    predictions = []
    pred_labels = []
    labels = []

    for no, data in enumerate(test_data):
        atoms, adj, fps, aminos, label = data[0], data[1], data[2], data[3].unsqueeze(0), data[4]
        c_id = compound_dict.get(no + length)
        p_id = protein_dict.get(no + length)
        with torch.no_grad():
            pred = model(atoms, adj, aminos, fps, c_id, p_id, device)
        ys = F.softmax(pred, 1).to("cpu").data.numpy()
        pred_labels += list(map(lambda x: np.argmax(x), ys))
        predictions += list(map(lambda x: x[1], ys))
        labels += label.cpu().numpy().reshape(-1).tolist()

    pred_labels = np.array(pred_labels)
    predictions = np.array(predictions)
    labels = np.array(labels)
    auc_value, f1_value, aupr_value, precision_value, recall_value = classification_scores(
        labels, predictions, pred_labels
    )
    return auc_value, f1_value, aupr_value, precision_value, recall_value, predictions, labels


def main():
    """Main function."""
    params = parse_args()
    print(f"Parameters: {params}")

    # Set random seeds
    torch.manual_seed(1234)
    random.seed(1234)
    np.random.seed(1234)

    # Setup device
    if params.mode == "gpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = params.cuda
        if torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            print("CUDA not available, using CPU")
            device = torch.device("cpu")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # Setup paths
    dataset = params.dataset
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_dir = os.path.join(base_dir, "BiVAE-CPI", "dataset", dataset, "origin/")
    save_path = os.path.join(base_dir, "src", "results", dataset + "/")
    filename = "qbm_bivae_cpi"

    os.makedirs(save_path, exist_ok=True)

    # Load data
    print("Loading data...")
    data = load_data(data_dir)
    data = data2tensor(data, device)
    train_data, data1 = split_dataset(data, 0.8)
    dev_data, test_data = split_dataset(data1, 0.5)
    print(f"Train: {len(train_data)}, Dev: {len(dev_data)}, Test: {len(test_data)}")

    # Load dictionaries
    atom_dict = pickle.load(open(data_dir + "atom_dict", "rb"))
    amino_dict = pickle.load(open(data_dir + "amino_dict", "rb"))
    compound_dict = pickle.load(open(data_dir + "compound_dict", "rb"))
    protein_dict = pickle.load(open(data_dir + "protein_dict", "rb"))

    # Load interaction matrix
    data_matrix = np.load(data_dir + "data_matrix.npy")
    compound_nums = data_matrix.shape[0]
    protein_nums = data_matrix.shape[1]
    print(f"Compounds: {compound_nums}, Proteins: {protein_nums}")

    # Setup encoder structures
    compound_encoder_structure = [protein_nums] + params.encoder_structure
    protein_encoder_structure = [compound_nums] + params.encoder_structure

    # 初始化 kaiwu SDK 授权
    print("Initializing kaiwu SDK license...")
    kw.license.init("130360330730622978", "C7wxAiYIfEQivH6HaCKwWIhmltX51l")

    # Create sampler (使用真实的 kaiwu 求解器)
    sa_sampler = SimulatedAnnealingOptimizer()

    if params.use_quantum:
        print("Creating kaiwu CIMOptimizer (Real Quantum Hardware - CPQC-550)...")
        # 设置中间文件保存路径
        checkpoint_dir = os.path.join(save_path, "quantum_checkpoints")
        os.makedirs(checkpoint_dir, exist_ok=True)
        kw.common.CheckpointManager.save_dir = checkpoint_dir
        print(f"Checkpoint directory: {checkpoint_dir}")
        # 使用 PrecisionReducer 包装 CIMOptimizer 以处理精度问题
        # 降低精度到 4 bits 以适应量子硬件限制
        cim_optimizer = CIMOptimizer(task_name_prefix=params.task_prefix, wait=True, interval=1)
        cim_with_precision = PrecisionReducer(cim_optimizer, precision=4, target_bits=500)
        # 使用混合采样器，配额用完后自动回退到 SA
        sampler = HybridQuantumSampler(cim_with_precision, sa_sampler)
        print("Using Hybrid Sampler: Quantum CIM + SA fallback!")
    else:
        print("Creating kaiwu SimulatedAnnealingOptimizer...")
        sampler = sa_sampler

    # Create QBM-BiVAE model
    print("Creating QBM-BiVAE model...")
    qbm_bivae = QBMBiVAE(
        k=params.k,
        compound_encoder_structure=compound_encoder_structure,
        protein_encoder_structure=protein_encoder_structure,
        num_hidden=params.num_hidden,
        likelihood=params.likelihood,
        act_fn=params.act_fn,
        sampler=sampler,
        device=device,
    )

    # Train QBM-BiVAE
    print("Training QBM-BiVAE...")
    start_time = time.time()
    qbm_bivae = train_qbm_bivae(
        qbm_bivae,
        data_matrix,
        epochs=params.bivae_epochs,
        batch_size=params.bivae_batch_size,
        lr=params.bivae_lr,
        beta_kl=params.kl_beta,
        device=device,
        verbose=params.verbose,
    )
    bivae_time = time.time() - start_time
    print(f"QBM-BiVAE training completed in {bivae_time:.2f}s")

    # Create QBM-BiVAE-CPI model
    print("Creating QBM-BiVAE-CPI model...")
    model = QBMBiVAECPI(qbm_bivae, len(atom_dict), len(amino_dict), params)
    model = model.to(device)

    # Train CPI model
    print("Training QBM-BiVAE-CPI...")
    start_time = time.time()
    res = train_cpi(
        model, train_data, dev_data, test_data, compound_dict, protein_dict, device, params, save_path, filename
    )
    cpi_time = time.time() - start_time

    # Print final results
    print("\n" + "=" * 60)
    solver_type = "Quantum CIM (Hybrid)" if params.use_quantum else "Simulated Annealing"
    print(f"FINAL RESULTS (QBM-BiVAE-CPI with {solver_type})")
    print("=" * 60)
    text = f"AUC: {res[0]}, F1: {res[1]}, AUPR: {res[2]}, Precision: {res[3]}, Recall: {res[4]}"
    print(text)
    print(f"QBM-BiVAE training time: {bivae_time:.2f}s")
    print(f"CPI training time: {cpi_time:.2f}s")
    print(f"Total time: {bivae_time + cpi_time:.2f}s")

    # Print hybrid sampler statistics if using quantum
    if params.use_quantum and hasattr(sampler, 'get_stats'):
        stats = sampler.get_stats()
        print(f"\n[Hybrid Sampler Statistics]")
        print(f"  Quantum CIM calls: {stats['quantum_calls']}")
        print(f"  Simulated Annealing calls: {stats['sa_calls']}")
        print(f"  Total sampling calls: {stats['total_calls']}")
        save_result(save_path, filename, f"Quantum calls: {stats['quantum_calls']}, SA calls: {stats['sa_calls']}")

    save_result(save_path, filename, "\n" + "=" * 60)
    save_result(save_path, filename, "FINAL RESULTS")
    save_result(save_path, filename, text)
    save_result(save_path, filename, f"Total time: {bivae_time + cpi_time:.2f}s")


if __name__ == "__main__":
    main()
