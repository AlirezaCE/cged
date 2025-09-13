import torch
import numpy as np
from typing import List, Tuple


class CausalMaskGenerator:
    """
    Generates causal attention masks for the Causality Aware Transformer.
    Implements the AR step generation and mask construction from the paper.
    """
    
    @staticmethod
    def generate_ar_steps(sample_length: int, decay_factor: float = 0.8) -> Tuple[List[int], List[int]]:
        """
        Generate AR steps with exponential decay as described in the paper.
        
        Args:
            sample_length (int): Total length of sample to split
            decay_factor (float): Exponential decay factor (alpha in paper)
            
        Returns:
            tuple: (split_sizes, cumulative_sums)
        """
        if decay_factor == 1.0:
            # Random number of splits
            num_splits = np.random.randint(1, sample_length + 1)
        else:
            # Exponential decay for probability distribution
            normalization = (1 - decay_factor) / (1 - decay_factor ** sample_length)
            probabilities = [normalization * (decay_factor ** i) for i in range(sample_length)]
            num_splits = np.random.choice(range(1, sample_length + 1), p=probabilities)
        
        # Generate random split points
        if num_splits == 1:
            split_sizes = [sample_length]
            cumulative_sums = [0, sample_length]
        else:
            # Random split points
            split_points = sorted(np.random.choice(range(1, sample_length), num_splits - 1, replace=False))
            cumulative_sums = [0] + split_points + [sample_length]
            split_sizes = [cumulative_sums[i + 1] - cumulative_sums[i] for i in range(num_splits)]
        
        return split_sizes, cumulative_sums
    
    @staticmethod
    def generate_causal_attention_mask(sample_length: int, 
                                      condition_length: int,
                                      split_sizes: List[int],
                                      cumulative_sums: List[int]) -> torch.Tensor:
        """
        Generate the causal attention mask as described in the paper.
        
        Args:
            sample_length (int): Length of sample
            condition_length (int): Length of conditioning tokens
            split_sizes (list): Sizes of each AR step
            cumulative_sums (list): Cumulative sum of split sizes
            
        Returns:
            torch.Tensor: Causal attention mask [seq_length, seq_length]
        """
        # Calculate dimensions
        visible_length = sample_length - split_sizes[-1]  # v = s - sz[-1]
        context_length = condition_length + visible_length  # ctx = c + v
        seq_length = context_length + sample_length  # seq = ctx + s
        
        # Initialize mask with ones (masked positions)
        mask = torch.ones(seq_length, seq_length)
        
        # Unmask condition tokens (first c columns)
        mask[:, :condition_length] = 0
        
        # Build partition masks
        # Visible to visible (v x v)
        v_to_v = torch.ones(visible_length, visible_length)
        
        # Sample to visible (s x v)
        s_to_v = torch.ones(sample_length, visible_length)
        
        # Sample to sample (s x s)
        s_to_s = torch.ones(sample_length, sample_length)
        
        # Apply causal masking for AR steps
        for i in range(len(split_sizes) - 1):
            # Visible tokens can see previous visible tokens
            v_to_v[cumulative_sums[i]:cumulative_sums[i + 1], :cumulative_sums[i + 1]] = 0
            # Sample tokens can see previous visible tokens
            s_to_v[cumulative_sums[i + 1]:cumulative_sums[i + 2], :cumulative_sums[i + 1]] = 0
        
        # Sample tokens can see tokens within the same AR step
        for i in range(len(split_sizes)):
            s_to_s[cumulative_sums[i]:cumulative_sums[i + 1], cumulative_sums[i]:cumulative_sums[i + 1]] = 0
        
        # Assemble the full mask
        # Visible to visible region
        mask[condition_length:context_length, condition_length:context_length] = v_to_v
        
        # Sample to visible region
        mask[context_length:, condition_length:context_length] = s_to_v
        
        # Sample to sample region
        mask[context_length:, context_length:] = s_to_s
        
        return mask
    
    @staticmethod
    def create_ar_causal_mask(num_genes: int, 
                             condition_genes: int = 0,
                             decay_factor: float = 0.8) -> torch.Tensor:
        """
        High-level function to create a causal mask for gene expression data.
        
        Args:
            num_genes (int): Number of genes to process
            condition_genes (int): Number of conditioning genes
            decay_factor (float): AR step decay factor
            
        Returns:
            torch.Tensor: Causal attention mask
        """
        # Generate AR steps
        split_sizes, cumulative_sums = CausalMaskGenerator.generate_ar_steps(
            num_genes, decay_factor
        )
        
        # Generate causal mask
        mask = CausalMaskGenerator.generate_causal_attention_mask(
            num_genes, condition_genes, split_sizes, cumulative_sums
        )
        
        return mask
    
    @staticmethod
    def visualize_mask(mask: torch.Tensor) -> np.ndarray:
        """
        Convert mask to numpy array for visualization.
        0 (unmasked) -> white, 1 (masked) -> black
        
        Args:
            mask (torch.Tensor): Attention mask
            
        Returns:
            np.ndarray: Mask as numpy array for visualization
        """
        return mask.cpu().numpy()


def test_causal_mask():
    """Test function to verify mask generation."""
    # Test parameters from paper example
    sample_length = 7
    condition_length = 2
    
    # Generate AR steps
    generator = CausalMaskGenerator()
    split_sizes, cumulative_sums = generator.generate_ar_steps(sample_length, decay_factor=0.8)
    
    print(f"Sample length: {sample_length}")
    print(f"Split sizes: {split_sizes}")
    print(f"Cumulative sums: {cumulative_sums}")
    
    # Generate mask
    mask = generator.generate_causal_attention_mask(
        sample_length, condition_length, split_sizes, cumulative_sums
    )
    
    print(f"Mask shape: {mask.shape}")
    print(f"Mask:\n{mask}")
    
    return mask


if __name__ == "__main__":
    test_causal_mask()