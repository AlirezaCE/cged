import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple
from einops import rearrange
from .causal_mask import CausalMaskGenerator


class MultiHeadCausalAttention(nn.Module):
    """
    Multi-head causal attention with support for causal masking.
    """
    
    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1):
        """
        Args:
            dim (int): Model dimension
            num_heads (int): Number of attention heads
            dropout (float): Dropout rate
        """
        super(MultiHeadCausalAttention, self).__init__()
        
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        # Linear projections for Q, K, V
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass of causal attention.

        Args:
            x (torch.Tensor): Input tensor [batch_size, seq_len, dim]
            mask (torch.Tensor, optional): Causal mask [seq_len, seq_len]

        Returns:
            torch.Tensor: Output tensor [batch_size, seq_len, dim]
        """
        batch_size, seq_len, _ = x.shape

        # Project to Q, K, V
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # Reshape for multi-head attention
        q = rearrange(q, 'b n (h d) -> b h n d', h=self.num_heads)
        k = rearrange(k, 'b n (h d) -> b h n d', h=self.num_heads)
        v = rearrange(v, 'b n (h d) -> b h n d', h=self.num_heads)

        # Compute attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # Apply causal mask if provided
        if mask is not None:
            # Ensure mask matches sequence length
            if mask.shape[0] != seq_len or mask.shape[1] != seq_len:
                # Resize mask to match current sequence length
                mask = mask[:seq_len, :seq_len]
            # Expand mask for batch and heads
            mask = mask.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, seq_len]
            scores = scores.masked_fill(mask == 1, float('-inf'))
        
        # Apply softmax
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        out = torch.matmul(attn_weights, v)
        
        # Reshape back
        out = rearrange(out, 'b h n d -> b n (h d)')
        
        # Final projection
        out = self.out_proj(out)
        
        return out


class TransformerBlock(nn.Module):
    """
    Transformer block with causal attention and feed-forward network.
    """
    
    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 4.0, dropout: float = 0.1):
        """
        Args:
            dim (int): Model dimension
            num_heads (int): Number of attention heads
            mlp_ratio (float): Ratio of MLP hidden dim to model dim
            dropout (float): Dropout rate
        """
        super(TransformerBlock, self).__init__()
        
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadCausalAttention(dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        
        # MLP
        mlp_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass of transformer block.
        
        Args:
            x (torch.Tensor): Input tensor [batch_size, seq_len, dim]
            mask (torch.Tensor, optional): Causal mask
            
        Returns:
            torch.Tensor: Output tensor [batch_size, seq_len, dim]
        """
        # Attention with residual
        x = x + self.attn(self.norm1(x), mask)
        
        # MLP with residual
        x = x + self.mlp(self.norm2(x))
        
        return x


class CausalityAwareTransformer(nn.Module):
    """
    Causality Aware Transformer (CAT) module for CausalGeD.
    Combines autoregression with diffusion for gene expression modeling.
    """
    
    def __init__(self, 
                 dim: int = 256,
                 num_blocks: int = 3,
                 num_heads: int = 8,
                 mlp_ratio: float = 4.0,
                 dropout: float = 0.1,
                 max_seq_len: int = 2048,
                 timesteps: int = 2000):
        """
        Args:
            dim (int): Model dimension
            num_blocks (int): Number of transformer blocks
            num_heads (int): Number of attention heads
            mlp_ratio (float): Ratio of MLP hidden dim to model dim
            dropout (float): Dropout rate
            max_seq_len (int): Maximum sequence length
            timesteps (int): Number of diffusion timesteps
        """
        super(CausalityAwareTransformer, self).__init__()
        
        self.dim = dim
        self.num_blocks = num_blocks
        
        # Time embedding for diffusion
        self.time_embed = nn.Sequential(
            nn.Linear(1, dim),
            nn.SiLU(),
            nn.Linear(dim, dim)
        )
        
        # Position embedding
        self.pos_embed = nn.Parameter(torch.randn(1, max_seq_len, dim) * 0.02)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(dim, num_heads, mlp_ratio, dropout)
            for _ in range(num_blocks)
        ])
        
        # Output projection
        self.norm_out = nn.LayerNorm(dim)
        self.out_proj = nn.Linear(dim, dim)
        
        # Mask generator
        self.mask_generator = CausalMaskGenerator()
        
    def forward(self, 
                noisy_latent: torch.Tensor,
                timestep: torch.Tensor,
                condition: Optional[torch.Tensor] = None,
                ar_step_sizes: Optional[list] = None,
                decay_factor: float = 0.8) -> torch.Tensor:
        """
        Forward pass of CAT module.
        
        Args:
            noisy_latent (torch.Tensor): Noisy latent representation [batch_size, num_genes, dim]
            timestep (torch.Tensor): Diffusion timestep [batch_size]
            condition (torch.Tensor, optional): Conditioning information [batch_size, num_cond, dim]
            ar_step_sizes (list, optional): Pre-computed AR step sizes
            decay_factor (float): AR step decay factor
            
        Returns:
            torch.Tensor: Predicted noise [batch_size, num_genes, dim]
        """
        batch_size, num_genes, _ = noisy_latent.shape
        device = noisy_latent.device
        
        # Time embedding
        t_emb = self.time_embed(timestep.float().unsqueeze(-1) / 1000.0)  # Normalize timestep
        t_emb = t_emb.unsqueeze(1)  # [batch_size, 1, dim]
        
        # Prepare input sequence
        if condition is not None:
            # Concatenate condition and noisy latent
            x = torch.cat([condition, noisy_latent], dim=1)
            condition_length = condition.shape[1]
        else:
            x = noisy_latent
            condition_length = 0
        
        # Add time embedding to all positions
        x = x + t_emb
        
        # Add position embedding
        seq_len = x.shape[1]
        x = x + self.pos_embed[:, :seq_len, :]
        
        # Generate causal mask
        if ar_step_sizes is None:
            # Generate new AR steps
            split_sizes, cumulative_sums = self.mask_generator.generate_ar_steps(
                num_genes, decay_factor
            )
        else:
            # Use provided AR steps
            split_sizes = ar_step_sizes
            cumulative_sums = [0] + [sum(split_sizes[:i+1]) for i in range(len(split_sizes))]
        
        # Create causal attention mask
        mask = self.mask_generator.generate_causal_attention_mask(
            num_genes, condition_length, split_sizes, cumulative_sums
        ).to(device)
        
        # Apply transformer blocks
        for block in self.blocks:
            x = block(x, mask)
        
        # Output processing
        x = self.norm_out(x)
        x = self.out_proj(x)
        
        # Extract only the gene predictions (remove condition if present)
        if condition is not None:
            x = x[:, condition_length:, :]
        
        return x
    
    def generate_with_ar(self,
                        initial_latent: torch.Tensor,
                        diffusion_module,
                        condition: Optional[torch.Tensor] = None,
                        decay_factor: float = 0.8) -> torch.Tensor:
        """
        Generate gene expression using AR steps and diffusion.
        
        Args:
            initial_latent (torch.Tensor): Initial latent representation
            diffusion_module: Diffusion process module
            condition (torch.Tensor, optional): Conditioning information
            decay_factor (float): AR step decay factor
            
        Returns:
            torch.Tensor: Generated gene expression
        """
        batch_size, num_genes, dim = initial_latent.shape
        device = initial_latent.device
        
        # Generate AR steps
        split_sizes, cumulative_sums = self.mask_generator.generate_ar_steps(
            num_genes, decay_factor
        )
        
        # Start with noise
        x = torch.randn_like(initial_latent)
        
        # Process each AR step
        for ar_step in range(len(split_sizes)):
            start_idx = cumulative_sums[ar_step]
            end_idx = cumulative_sums[ar_step + 1]
            
            # Get current subset of genes
            current_genes = x[:, start_idx:end_idx, :]
            
            # Reverse diffusion for current AR step
            for t in reversed(range(diffusion_module.timesteps)):
                timestep = torch.full((batch_size,), t, device=device, dtype=torch.long)
                
                # Predict noise
                predicted_noise = self.forward(
                    x, timestep, condition, split_sizes, decay_factor
                )
                
                # Denoise current genes
                x[:, start_idx:end_idx, :] = diffusion_module.p_sample(
                    predicted_noise[:, start_idx:end_idx, :],
                    current_genes,
                    timestep
                )
                
                current_genes = x[:, start_idx:end_idx, :]
        
        return x