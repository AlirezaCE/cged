# CausalGeD: Blending Causality and Diffusion for Spatial Gene Expression Generation

PyTorch implementation of CausalGeD, a novel framework that combines diffusion models with causal relationships for integrating spatial transcriptomics (ST) and single-cell RNA sequencing (scRNA-seq) data.

## Overview

CausalGeD addresses the limitation of existing methods that fail to consider causal relationships between genes when integrating ST and scRNA-seq data. The model combines:

- **Two-headed Encoder**: Separate encoding for ST and scRNA-seq data
- **Diffusion Process**: Forward and reverse diffusion for generation
- **Causality Aware Transformer (CAT)**: Captures gene regulatory relationships
- **Autoregressive Steps**: Models sequential gene dependencies

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/CausalGeD.git
cd CausalGeD

# Install dependencies
pip install -r requirements.txt
```

## Project Structure

```
CausalGeD/
├── models/
│   ├── encoder.py          # Two-headed encoder
│   ├── diffusion.py        # Diffusion process
│   ├── cat_module.py       # Causality Aware Transformer
│   ├── causal_mask.py      # Causal attention mask generation
│   └── causalged.py        # Main model
├── data/
│   └── dataloader.py       # Data loading utilities
├── utils/
│   └── metrics.py          # Evaluation metrics
├── train.py                # Training script
├── evaluate.py             # Evaluation script
└── requirements.txt
```

## Quick Start

### Training with Demo Data

```bash
# Train with synthetic demo data
python train.py --use_demo_data --epochs 100 --batch_genes 32 --use_tensorboard

# Custom configuration
python train.py \
    --use_demo_data \
    --num_genes 200 \
    --num_spots 500 \
    --num_cells 1000 \
    --latent_dim 256 \
    --diffusion_steps 1000 \
    --transformer_blocks 3 \
    --lr 1e-4 \
    --epochs 100 \
    --output_dir output
```

### Evaluation

```bash
# Evaluate trained model
python evaluate.py \
    --checkpoint output/best_model.pt \
    --use_demo_data \
    --visualize \
    --save_predictions

# This will generate:
# - evaluation_metrics.json: All metrics (PCC, SSIM, RMSE, JS)
# - visualizations/: Plots comparing predictions vs ground truth
# - predictions.npy, targets.npy: Saved predictions (optional)
```

## Using Your Own Data

To use your own ST and scRNA-seq data, modify the data loading in `train.py` and `evaluate.py`:

```python
# Instead of using demo data
if not args.use_demo_data:
    # Load your data
    st_data = np.load('path/to/st_data.npy')  # Shape: [num_genes, num_spots]
    sc_data = np.load('path/to/sc_data.npy')  # Shape: [num_genes, num_cells]
```

Data format requirements:
- ST data: `[num_genes, num_spots]`
- scRNA-seq data: `[num_genes, num_cells]`
- Both datasets must have the same genes (first dimension)

## Model Architecture

### Key Components

1. **Two-Headed Encoder**
   - Separate encoding heads for ST and scRNA-seq
   - Maps to shared latent space

2. **Diffusion Process**
   - Variance schedules: linear, cosine, quadratic
   - Configurable timesteps (default: 1000)

3. **Causality Aware Transformer (CAT)**
   - Autoregressive gene processing
   - Causal attention masking
   - Decay factor for AR steps (default: 0.8)

### Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `latent_dim` | 256 | Latent space dimension |
| `diffusion_steps` | 1000 | Number of diffusion timesteps |
| `transformer_blocks` | 3 | Number of transformer blocks |
| `transformer_heads` | 8 | Number of attention heads |
| `ar_decay` | 0.8 | AR step decay factor |
| `batch_genes` | 32 | Genes per training batch |

## Metrics

The model is evaluated using four metrics:
- **PCC**: Pearson Correlation Coefficient (higher is better)
- **SSIM**: Structural Similarity Index (higher is better)
- **RMSE**: Root Mean Square Error (lower is better)
- **JS**: Jensen-Shannon Divergence (lower is better)

## Example Results

With demo data (100 genes, 500 ST spots, 1000 scRNA-seq cells):
- PCC: ~0.85-0.92
- SSIM: ~0.80-0.87
- RMSE: ~1.1-1.3
- JS: ~0.15-0.25

## Citation

If you use this code, please cite:

```bibtex
@article{sadia2025causalged,
  title={CausalGeD: Blending Causality and Diffusion for Spatial Gene Expression Generation},
  author={Sadia, Rabeya Tus and Ahamed, Md Atik and Cheng, Qiang},
  journal={arXiv preprint arXiv:2502.07751},
  year={2025}
}
```

## License

This project is licensed under the MIT License.

## Troubleshooting

### Out of Memory
- Reduce `batch_genes` parameter
- Reduce `diffusion_steps` for faster training
- Use gradient accumulation for larger effective batch size

### Poor Performance
- Increase training epochs
- Tune learning rate (try 1e-3 to 1e-5)
- Adjust `ar_decay` factor (0.7-0.9)
- Increase model capacity (more transformer blocks)

### Data Format Issues
- Ensure genes are consistent between ST and scRNA-seq
- Apply log transformation for highly skewed data
- Normalize data using StandardScaler

## Contact

For questions or issues, please open an issue on GitHub or contact the authors.