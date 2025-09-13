import torch
import numpy as np
import argparse
from pathlib import Path
import json
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

from models.causalged import CausalGeD
from data.dataloader import create_dataloaders, load_demo_data
from utils.metrics import calculate_all_metrics, gene_wise_metrics


def evaluate_model(model, dataloader, device):
    """
    Evaluate model on test set.
    
    Args:
        model: CausalGeD model
        dataloader: Test dataloader
        device: Device to use
        
    Returns:
        dict: Evaluation results
    """
    model.eval()
    
    all_predictions = []
    all_targets = []
    gene_metrics = []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Evaluating")
        for batch in pbar:
            # Move data to device
            st_data = batch['st_data'].squeeze(0).to(device)
            sc_data = batch['sc_data'].squeeze(0).to(device)
            
            # Generate predictions
            generated = model.generate(sc_data.unsqueeze(0))
            generated = generated.squeeze(0)
            
            # Store predictions and targets
            all_predictions.append(generated.cpu().numpy())
            all_targets.append(st_data.cpu().numpy())
            
            # Calculate metrics for this batch
            metrics = calculate_all_metrics(generated, st_data)
            gene_metrics.append(metrics)
            
            pbar.set_postfix(metrics)
    
    # Concatenate all predictions and targets
    all_predictions = np.concatenate(all_predictions, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    # Calculate overall metrics
    overall_metrics = calculate_all_metrics(all_predictions, all_targets)
    
    # Calculate gene-wise metrics
    mean_metrics, std_metrics = gene_wise_metrics(all_predictions, all_targets)
    
    results = {
        'overall': overall_metrics,
        'mean': mean_metrics,
        'std': std_metrics,
        'predictions': all_predictions,
        'targets': all_targets
    }
    
    return results


def visualize_results(results, output_dir):
    """
    Create visualizations of evaluation results.
    
    Args:
        results: Evaluation results dictionary
        output_dir: Directory to save visualizations
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    predictions = results['predictions']
    targets = results['targets']
    
    # 1. Scatter plot of predictions vs targets
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Overall scatter plot
    ax = axes[0, 0]
    ax.scatter(targets.flatten(), predictions.flatten(), alpha=0.5, s=1)
    ax.plot([targets.min(), targets.max()], [targets.min(), targets.max()], 'r--', lw=2)
    ax.set_xlabel('True Expression')
    ax.set_ylabel('Predicted Expression')
    ax.set_title(f"Overall (PCC: {results['overall']['pcc']:.3f})")
    
    # Distribution comparison
    ax = axes[0, 1]
    ax.hist(targets.flatten(), bins=50, alpha=0.5, label='True', density=True)
    ax.hist(predictions.flatten(), bins=50, alpha=0.5, label='Predicted', density=True)
    ax.set_xlabel('Expression Value')
    ax.set_ylabel('Density')
    ax.set_title('Expression Distribution')
    ax.legend()
    
    # Gene-wise correlation heatmap (sample of genes)
    ax = axes[1, 0]
    num_genes_to_show = min(20, predictions.shape[0])
    gene_corrs = []
    for i in range(num_genes_to_show):
        corr = np.corrcoef(predictions[i], targets[i])[0, 1]
        gene_corrs.append(corr if not np.isnan(corr) else 0)
    
    im = ax.imshow([gene_corrs], cmap='RdYlGn', vmin=0, vmax=1, aspect='auto')
    ax.set_xlabel('Gene Index')
    ax.set_title('Gene-wise Correlations (Sample)')
    ax.set_yticks([])
    plt.colorbar(im, ax=ax)
    
    # Metrics bar plot
    ax = axes[1, 1]
    metrics_names = list(results['mean'].keys())
    metrics_values = list(results['mean'].values())
    metrics_stds = list(results['std'].values())
    
    x_pos = np.arange(len(metrics_names))
    ax.bar(x_pos, metrics_values, yerr=metrics_stds, capsize=5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(metrics_names)
    ax.set_ylabel('Value')
    ax.set_title('Mean Metrics (with std)')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'evaluation_results.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. Expression heatmap comparison (sample of genes and samples)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    num_genes_show = min(50, predictions.shape[0])
    num_samples_show = min(100, predictions.shape[1])
    
    # True expression heatmap
    ax = axes[0]
    sns.heatmap(targets[:num_genes_show, :num_samples_show], 
                cmap='viridis', ax=ax, cbar=True)
    ax.set_title('True Expression')
    ax.set_xlabel('Sample')
    ax.set_ylabel('Gene')
    
    # Predicted expression heatmap
    ax = axes[1]
    sns.heatmap(predictions[:num_genes_show, :num_samples_show], 
                cmap='viridis', ax=ax, cbar=True)
    ax.set_title('Predicted Expression')
    ax.set_xlabel('Sample')
    ax.set_ylabel('Gene')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'expression_heatmaps.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Visualizations saved to {output_dir}")


def main(args):
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    if args.use_demo_data:
        print("Using demo/synthetic data...")
        st_data, sc_data = load_demo_data(
            num_genes=args.num_genes,
            num_spots=args.num_spots,
            num_cells=args.num_cells
        )
    else:
        # Load real data (implement based on your data format)
        raise NotImplementedError("Please implement data loading for your specific dataset")
    
    # Create dataloaders
    dataloaders = create_dataloaders(
        st_data, sc_data,
        batch_genes=args.batch_genes,
        train_ratio=0.7,
        val_ratio=0.2
    )
    
    # Initialize model
    model = CausalGeD(
        num_st_spots=args.num_spots,
        num_sc_cells=args.num_cells,
        num_genes=args.batch_genes,
        latent_dim=args.latent_dim,
        diffusion_timesteps=args.diffusion_steps,
        transformer_blocks=args.transformer_blocks,
        transformer_heads=args.transformer_heads,
        dropout=0.0,  # No dropout for evaluation
        ar_decay_factor=args.ar_decay
    ).to(device)
    
    # Load checkpoint
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    print(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if 'epoch' in checkpoint:
        print(f"Loaded model from epoch {checkpoint['epoch']}")
    if 'val_pcc' in checkpoint:
        print(f"Validation PCC: {checkpoint['val_pcc']:.4f}")
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    results = evaluate_model(model, dataloaders['test'], device)
    
    # Print results
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    
    print("\nOverall Metrics:")
    for metric, value in results['overall'].items():
        print(f"  {metric.upper()}: {value:.4f}")
    
    print("\nMean Metrics (across genes):")
    for metric, value in results['mean'].items():
        std = results['std'][metric]
        print(f"  {metric.upper()}: {value:.4f} ± {std:.4f}")
    
    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save metrics to JSON
    metrics_to_save = {
        'overall': results['overall'],
        'mean': results['mean'],
        'std': results['std']
    }
    
    with open(output_dir / 'evaluation_metrics.json', 'w') as f:
        json.dump(metrics_to_save, f, indent=2)
    
    print(f"\nMetrics saved to {output_dir / 'evaluation_metrics.json'}")
    
    # Save predictions if requested
    if args.save_predictions:
        np.save(output_dir / 'predictions.npy', results['predictions'])
        np.save(output_dir / 'targets.npy', results['targets'])
        print(f"Predictions saved to {output_dir}")
    
    # Create visualizations
    if args.visualize:
        print("\nCreating visualizations...")
        visualize_results(results, output_dir / 'visualizations')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate CausalGeD model")
    
    # Data arguments
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--use_demo_data', action='store_true', help='Use synthetic demo data')
    parser.add_argument('--num_genes', type=int, default=100, help='Number of genes (for demo data)')
    parser.add_argument('--num_spots', type=int, default=500, help='Number of ST spots')
    parser.add_argument('--num_cells', type=int, default=1000, help='Number of scRNA-seq cells')
    parser.add_argument('--batch_genes', type=int, default=32, help='Number of genes per batch')
    
    # Model arguments
    parser.add_argument('--latent_dim', type=int, default=256, help='Latent dimension')
    parser.add_argument('--diffusion_steps', type=int, default=1000, help='Number of diffusion steps')
    parser.add_argument('--transformer_blocks', type=int, default=3, help='Number of transformer blocks')
    parser.add_argument('--transformer_heads', type=int, default=8, help='Number of attention heads')
    parser.add_argument('--ar_decay', type=float, default=0.8, help='AR step decay factor')
    
    # Output arguments
    parser.add_argument('--output_dir', type=str, default='evaluation_output', help='Output directory')
    parser.add_argument('--save_predictions', action='store_true', help='Save predictions to file')
    parser.add_argument('--visualize', action='store_true', help='Create visualizations')
    
    args = parser.parse_args()
    
    main(args)