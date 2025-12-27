# -*- coding: utf-8 -*-
"""
Hybrid Sampler: Quantum CIM with fallback to Simulated Annealing.

This sampler tries to use quantum CIM first, and falls back to SA when quota is exhausted.
"""

import numpy as np


class HybridQuantumSampler:
    """Hybrid sampler that uses quantum CIM with SA fallback.

    Args:
        cim_sampler: CIMOptimizer or PrecisionReducer wrapped CIMOptimizer.
        sa_sampler: SimulatedAnnealingOptimizer as fallback.
    """

    def __init__(self, cim_sampler, sa_sampler):
        self.cim_sampler = cim_sampler
        self.sa_sampler = sa_sampler
        self.use_quantum = True
        self.quantum_calls = 0
        self.sa_calls = 0

    def solve(self, ising_matrix):
        """Solve the Ising problem.

        Args:
            ising_matrix: The Ising matrix to solve.

        Returns:
            Solution array.
        """
        if self.use_quantum:
            try:
                result = self.cim_sampler.solve(ising_matrix)
                self.quantum_calls += 1
                return result
            except ValueError as e:
                error_msg = str(e)
                if "配额不足" in error_msg:
                    print(f"[HybridSampler] Quantum quota exhausted after {self.quantum_calls} calls. Switching to Simulated Annealing.")
                    self.use_quantum = False
                else:
                    # Re-raise if it's not a quota error
                    raise

        # Use SA as fallback
        result = self.sa_sampler.solve(ising_matrix)
        self.sa_calls += 1
        return result

    def get_stats(self):
        """Get sampling statistics."""
        return {
            "quantum_calls": self.quantum_calls,
            "sa_calls": self.sa_calls,
            "total_calls": self.quantum_calls + self.sa_calls,
            "using_quantum": self.use_quantum
        }
