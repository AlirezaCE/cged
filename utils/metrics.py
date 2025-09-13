import torch
import numpy as np
from scipy.stats import pearsonr
from scipy.spatial.distance import jensenshannon
from skimage.metrics import structural_similarity as ssim
from typing import Union, Tuple


def pearson_correlation(pred: Union[torch.Tensor, np.ndarray], 
                        true: Union[torch.Tensor, np.ndarray]) -> float:
    """
    Calculate Pearson correlation coefficient.
    
    Args:
        pred: Predicted values
        true: True values
        
    Returns:
        float: Pearson correlation coefficient
    """
    if isinstance(pred, torch.Tensor):
        pred = pred.detach().cpu().numpy()
    if isinstance(true, torch.Tensor):
        true = true.detach().cpu().numpy()
    
    pred_flat = pred.flatten()
    true_flat = true.flatten()
    
    if len(pred_flat) == 0 or len(true_flat) == 0:
        return 0.0
    
    corr, _ = pearsonr(pred_flat, true_flat)
    return corr if not np.isnan(corr) else 0.0


def structural_similarity(pred: Union[torch.Tensor, np.ndarray],
                         true: Union[torch.Tensor, np.ndarray]) -> float:
    """
    Calculate Structural Similarity Index (SSIM).
    
    Args:
        pred: Predicted values
        true: True values
        
    Returns:
        float: SSIM value
    """
    if isinstance(pred, torch.Tensor):
        pred = pred.detach().cpu().numpy()
    if isinstance(true, torch.Tensor):
        true = true.detach().cpu().numpy()
    
    # Ensure 2D arrays for SSIM
    if pred.ndim == 1:
        pred = pred.reshape(-1, 1)
    if true.ndim == 1:
        true = true.reshape(-1, 1)
    
    # Normalize to [0, 1] range
    pred_norm = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)
    true_norm = (true - true.min()) / (true.max() - true.min() + 1e-8)
    
    return ssim(true_norm, pred_norm, data_range=1.0)


def root_mean_square_error(pred: Union[torch.Tensor, np.ndarray],
                           true: Union[torch.Tensor, np.ndarray]) -> float:
    """
    Calculate Root Mean Square Error (RMSE).
    
    Args:
        pred: Predicted values
        true: True values
        
    Returns:
        float: RMSE value
    """
    if isinstance(pred, torch.Tensor):
        pred = pred.detach().cpu().numpy()
    if isinstance(true, torch.Tensor):
        true = true.detach().cpu().numpy()
    
    return np.sqrt(np.mean((pred - true) ** 2))


def jensen_shannon_divergence(pred: Union[torch.Tensor, np.ndarray],
                              true: Union[torch.Tensor, np.ndarray]) -> float:
    """
    Calculate Jensen-Shannon divergence.
    
    Args:
        pred: Predicted values
        true: True values
        
    Returns:
        float: JS divergence value
    """
    if isinstance(pred, torch.Tensor):
        pred = pred.detach().cpu().numpy()
    if isinstance(true, torch.Tensor):
        true = true.detach().cpu().numpy()
    
    # Convert to probability distributions
    pred_prob = np.abs(pred) / (np.sum(np.abs(pred)) + 1e-8)
    true_prob = np.abs(true) / (np.sum(np.abs(true)) + 1e-8)
    
    return jensenshannon(pred_prob.flatten(), true_prob.flatten())


def calculate_all_metrics(pred: Union[torch.Tensor, np.ndarray],
                         true: Union[torch.Tensor, np.ndarray]) -> dict:
    """
    Calculate all evaluation metrics.
    
    Args:
        pred: Predicted values
        true: True values
        
    Returns:
        dict: Dictionary of all metrics
    """
    return {
        'pcc': pearson_correlation(pred, true),
        'ssim': structural_similarity(pred, true),
        'rmse': root_mean_square_error(pred, true),
        'js': jensen_shannon_divergence(pred, true)
    }


def gene_wise_metrics(pred: Union[torch.Tensor, np.ndarray],
                     true: Union[torch.Tensor, np.ndarray]) -> Tuple[dict, dict]:
    """
    Calculate metrics for each gene separately.
    
    Args:
        pred: Predicted values [num_genes, num_samples]
        true: True values [num_genes, num_samples]
        
    Returns:
        tuple: (mean_metrics, std_metrics) dictionaries
    """
    if isinstance(pred, torch.Tensor):
        pred = pred.detach().cpu().numpy()
    if isinstance(true, torch.Tensor):
        true = true.detach().cpu().numpy()
    
    num_genes = pred.shape[0]
    
    all_pcc = []
    all_ssim = []
    all_rmse = []
    all_js = []
    
    for i in range(num_genes):
        metrics = calculate_all_metrics(pred[i], true[i])
        all_pcc.append(metrics['pcc'])
        all_ssim.append(metrics['ssim'])
        all_rmse.append(metrics['rmse'])
        all_js.append(metrics['js'])
    
    mean_metrics = {
        'pcc': np.mean(all_pcc),
        'ssim': np.mean(all_ssim),
        'rmse': np.mean(all_rmse),
        'js': np.mean(all_js)
    }
    
    std_metrics = {
        'pcc': np.std(all_pcc),
        'ssim': np.std(all_ssim),
        'rmse': np.std(all_rmse),
        'js': np.std(all_js)
    }
    
    return mean_metrics, std_metrics