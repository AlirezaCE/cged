import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict
from sklearn.preprocessing import StandardScaler
import scipy.sparse as sp


class GeneExpressionDataset(Dataset):
    """
    Dataset for paired ST and scRNA-seq gene expression data.
    """
    
    def __init__(self,
                 st_data: np.ndarray,
                 sc_data: np.ndarray,
                 gene_names: Optional[list] = None,
                 normalize: bool = True,
                 log_transform: bool = True):
        """
        Initialize dataset.
        
        Args:
            st_data (np.ndarray): ST data [num_genes, num_spots]
            sc_data (np.ndarray): scRNA-seq data [num_genes, num_cells]
            gene_names (list, optional): List of gene names
            normalize (bool): Whether to normalize data
            log_transform (bool): Whether to apply log transformation
        """
        super(GeneExpressionDataset, self).__init__()
        
        # Handle sparse matrices
        if sp.issparse(st_data):
            st_data = st_data.toarray()
        if sp.issparse(sc_data):
            sc_data = sc_data.toarray()
        
        # Ensure same number of genes
        assert st_data.shape[0] == sc_data.shape[0], \
            f"Number of genes must match: ST {st_data.shape[0]} vs SC {sc_data.shape[0]}"
        
        self.num_genes = st_data.shape[0]
        self.num_spots = st_data.shape[1]
        self.num_cells = sc_data.shape[1]
        
        # Process data
        if log_transform:
            st_data = np.log1p(st_data)
            sc_data = np.log1p(sc_data)
        
        if normalize:
            # Normalize each gene across samples
            self.st_scaler = StandardScaler()
            self.sc_scaler = StandardScaler()
            
            st_data = self.st_scaler.fit_transform(st_data.T).T
            sc_data = self.sc_scaler.fit_transform(sc_data.T).T
        
        self.st_data = torch.FloatTensor(st_data)
        self.sc_data = torch.FloatTensor(sc_data)
        self.gene_names = gene_names or [f"Gene_{i}" for i in range(self.num_genes)]
        
    def __len__(self) -> int:
        return 1  # Single paired dataset
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get data sample.
        
        Returns:
            dict: Dictionary containing ST and scRNA-seq data
        """
        return {
            'st_data': self.st_data,
            'sc_data': self.sc_data
        }
    
    def get_gene_subset(self, gene_indices: list) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get subset of genes.
        
        Args:
            gene_indices (list): Indices of genes to retrieve
            
        Returns:
            tuple: (st_subset, sc_subset)
        """
        return self.st_data[gene_indices], self.sc_data[gene_indices]
    
    def split_genes(self, train_ratio: float = 0.7, val_ratio: float = 0.2) -> Dict[str, list]:
        """
        Split genes into train/val/test sets.
        
        Args:
            train_ratio (float): Ratio of training genes
            val_ratio (float): Ratio of validation genes
            
        Returns:
            dict: Dictionary with train/val/test gene indices
        """
        num_train = int(self.num_genes * train_ratio)
        num_val = int(self.num_genes * val_ratio)
        
        indices = np.random.permutation(self.num_genes)
        
        return {
            'train': indices[:num_train].tolist(),
            'val': indices[num_train:num_train + num_val].tolist(),
            'test': indices[num_train + num_val:].tolist()
        }


class BatchGeneDataset(Dataset):
    """
    Dataset that creates batches of genes for training.
    """
    
    def __init__(self,
                 st_data: torch.Tensor,
                 sc_data: torch.Tensor,
                 gene_indices: list,
                 batch_genes: int = 32):
        """
        Initialize batch dataset.
        
        Args:
            st_data (torch.Tensor): Full ST data
            sc_data (torch.Tensor): Full scRNA-seq data
            gene_indices (list): Indices of genes to use
            batch_genes (int): Number of genes per batch
        """
        self.st_data = st_data
        self.sc_data = sc_data
        self.gene_indices = gene_indices
        self.batch_genes = batch_genes
        
        # Create batches of gene indices
        self.batches = []
        for i in range(0, len(gene_indices), batch_genes):
            batch_idx = gene_indices[i:i + batch_genes]
            if len(batch_idx) == batch_genes:  # Only full batches
                self.batches.append(batch_idx)
    
    def __len__(self) -> int:
        return len(self.batches)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get batch of genes.
        
        Returns:
            dict: Batch of ST and scRNA-seq data
        """
        gene_idx = self.batches[idx]
        return {
            'st_data': self.st_data[gene_idx],
            'sc_data': self.sc_data[gene_idx],
            'gene_indices': torch.tensor(gene_idx)
        }


def create_dataloaders(st_data: np.ndarray,
                      sc_data: np.ndarray,
                      batch_genes: int = 32,
                      train_ratio: float = 0.7,
                      val_ratio: float = 0.2,
                      num_workers: int = 0) -> Dict[str, DataLoader]:
    """
    Create train/val/test dataloaders.
    
    Args:
        st_data (np.ndarray): ST data
        sc_data (np.ndarray): scRNA-seq data
        batch_genes (int): Number of genes per batch
        train_ratio (float): Training data ratio
        val_ratio (float): Validation data ratio
        num_workers (int): Number of dataloader workers
        
    Returns:
        dict: Dictionary with train/val/test dataloaders
    """
    # Create main dataset
    dataset = GeneExpressionDataset(st_data, sc_data)
    
    # Split genes
    splits = dataset.split_genes(train_ratio, val_ratio)
    
    # Create batch datasets
    train_dataset = BatchGeneDataset(
        dataset.st_data, dataset.sc_data, splits['train'], batch_genes
    )
    val_dataset = BatchGeneDataset(
        dataset.st_data, dataset.sc_data, splits['val'], batch_genes
    )
    test_dataset = BatchGeneDataset(
        dataset.st_data, dataset.sc_data, splits['test'], batch_genes
    )
    
    # Create dataloaders
    dataloaders = {
        'train': DataLoader(train_dataset, batch_size=1, shuffle=True, num_workers=num_workers),
        'val': DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=num_workers),
        'test': DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=num_workers)
    }
    
    return dataloaders


def load_demo_data(num_genes: int = 100,
                  num_spots: int = 500,
                  num_cells: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate demo/synthetic data for testing.
    
    Args:
        num_genes (int): Number of genes
        num_spots (int): Number of ST spots
        num_cells (int): Number of scRNA-seq cells
        
    Returns:
        tuple: (st_data, sc_data)
    """
    # Generate synthetic correlated data
    np.random.seed(42)
    
    # Generate base expression patterns
    base_expression = np.random.randn(num_genes, 10)
    
    # ST data with spatial patterns
    st_coeffs = np.random.randn(10, num_spots)
    st_data = np.dot(base_expression, st_coeffs)
    st_data = np.exp(st_data)  # Make positive
    st_data = st_data + np.random.exponential(0.1, (num_genes, num_spots))  # Add noise
    
    # scRNA-seq data with higher resolution
    sc_coeffs = np.random.randn(10, num_cells)
    sc_data = np.dot(base_expression, sc_coeffs)
    sc_data = np.exp(sc_data)  # Make positive
    sc_data = sc_data + np.random.exponential(0.1, (num_genes, num_cells))  # Add noise
    
    # Add dropout (zeros) to simulate real data
    st_dropout = np.random.random((num_genes, num_spots)) < 0.3
    sc_dropout = np.random.random((num_genes, num_cells)) < 0.4
    
    st_data[st_dropout] = 0
    sc_data[sc_dropout] = 0
    
    return st_data, sc_data