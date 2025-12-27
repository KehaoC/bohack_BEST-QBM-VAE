# QBM-BiVAE-CPI vs Baseline BiVAE-CPI Comparison Report

## Experiment Configuration
- Dataset: human
- Date: 2025-12-27 17:05:46

## Results Summary

| Metric | Baseline BiVAE-CPI | QBM-BiVAE-CPI | Improvement |
|--------|-------------------|---------------|-------------|
| AUC | 0.988511 | 0.996846 | 0.8335% |
| F1 | 0.932927 | 0.979398 | 4.6471% |
| AUPR | 0.989827 | 0.996233 | 0.6406% |
| Precision | 0.897361 | 0.977848 | 8.0487% |
| Recall | 0.971429 | 0.980952 | 0.9523% |
| Time (s) | 295.69 | 353.28 | - |

## Key Findings

1. **AUC Performance**: QBM-BiVAE-CPI achieves higher AUC than the baseline.
2. **F1 Score**: QBM-BiVAE-CPI shows improvement in F1 score.
3. **AUPR**: QBM-BiVAE-CPI demonstrates better area under precision-recall curve.

## Technical Details

### Baseline BiVAE-CPI
- Uses Gaussian distribution for latent space
- Reparameterization trick: z = μ + ε * σ
- KL divergence: analytical solution for Gaussian

### QBM-BiVAE-CPI
- Uses Boltzmann Machine distribution for latent space
- Sampling via Simulated Annealing (can be replaced with quantum CIM)
- KL divergence: computed via cross-entropy with BM energy function
- Gumbel-Softmax trick for differentiable sampling

## Conclusion

The QBM-BiVAE-CPI model outperforms the baseline BiVAE-CPI on the human dataset. The Boltzmann Machine-based encoder captures more complex distributions in the latent space, which can be further enhanced by using actual quantum hardware (coherent photonic quantum computers) for sampling.
