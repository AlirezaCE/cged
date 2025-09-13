import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple
from .encoder import TwoHeadedEncoder
from .diffusion import DiffusionProcess
from .cat_module import CausalityAwareTransformer


class CausalGeD(nn.Module):
    """
    CausalGeD: Blending Causality and Diffusion for Spatial Gene Expression Generation.
    
    Main model that combines:
    - Two-headed encoder for ST and scRNA-seq data
    - Diffusion process for generation
    - Causality Aware Transformer (CAT) for capturing gene relationships
    """
    
    def __init__(self,
                 num_st_spots: int,
                 num_sc_cells: int,
                 num_genes: int,
                 latent_dim: int = 256,
                 encoder_hidden_dims: list = [512, 256],
                 diffusion_timesteps: int = 2000,
                 beta_schedule: str = 'linear',
                 transformer_blocks: int = 3,
                 transformer_heads: int = 8,
                 mlp_ratio: float = 4.0,
                 dropout: float = 0.1,
                 ar_decay_factor: float = 0.8):
        """
        Initialize CausalGeD model.
        
        Args:
            num_st_spots (int): Number of spots in ST data
            num_sc_cells (int): Number of cells in scRNA-seq data
            num_genes (int): Number of genes
            latent_dim (int): Dimension of latent representation
            encoder_hidden_dims (list): Hidden dimensions for encoder
            diffusion_timesteps (int): Number of diffusion timesteps
            beta_schedule (str): Variance schedule for diffusion
            transformer_blocks (int): Number of transformer blocks in CAT
            transformer_heads (int): Number of attention heads
            mlp_ratio (float): MLP expansion ratio in transformer
            dropout (float): Dropout rate
            ar_decay_factor (float): Decay factor for AR steps
        """
        super(CausalGeD, self).__init__()
        
        self.num_genes = num_genes
        self.latent_dim = latent_dim
        self.ar_decay_factor = ar_decay_factor
        
        # Two-headed encoder
        self.encoder = TwoHeadedEncoder(
            st_input_dim=num_st_spots,
            sc_input_dim=num_sc_cells,
            latent_dim=latent_dim,
            hidden_dims=encoder_hidden_dims
        )
        
        # Diffusion process
        self.diffusion = DiffusionProcess(
            timesteps=diffusion_timesteps,
            beta_start=1e-4,
            beta_end=0.02,
            schedule=beta_schedule
        )
        
        # Causality Aware Transformer
        self.cat = CausalityAwareTransformer(
            dim=latent_dim,
            num_blocks=transformer_blocks,
            num_heads=transformer_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            max_seq_len=num_genes + 100,  # Add buffer for conditioning
            timesteps=diffusion_timesteps
        )
        
        # Decoder (from latent to gene expression)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, latent_dim * 2),
            nn.LayerNorm(latent_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim * 2, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, 1)  # Output single expression value per gene
        )
        
    def encode_data(self, st_data: torch.Tensor, sc_data: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode ST and scRNA-seq data to latent representations.
        
        Args:
            st_data (torch.Tensor): ST data [batch_size, num_genes, num_spots]
            sc_data (torch.Tensor): scRNA-seq data [batch_size, num_genes, num_cells]
            
        Returns:
            tuple: (st_latent, sc_latent) both [batch_size, num_genes, latent_dim]
        """
        batch_size, num_genes = st_data.shape[:2]
        
        # Reshape for encoding
        st_flat = st_data.view(batch_size * num_genes, -1)
        sc_flat = sc_data.view(batch_size * num_genes, -1)
        
        # Encode
        st_latent = self.encoder(st_flat, modality='st')
        sc_latent = self.encoder(sc_flat, modality='sc')
        
        # Reshape back
        st_latent = st_latent.view(batch_size, num_genes, self.latent_dim)
        sc_latent = sc_latent.view(batch_size, num_genes, self.latent_dim)
        
        return st_latent, sc_latent
    
    def forward(self, 
                st_data: torch.Tensor,
                sc_data: torch.Tensor,
                timestep: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Forward pass for training.
        
        Args:
            st_data (torch.Tensor): ST data [batch_size, num_genes, num_spots]
            sc_data (torch.Tensor): scRNA-seq data [batch_size, num_genes, num_cells]
            timestep (torch.Tensor, optional): Diffusion timestep for training
            
        Returns:
            dict: Dictionary containing loss and predictions
        """
        batch_size = st_data.shape[0]
        device = st_data.device
        
        # Encode data
        st_latent, sc_latent = self.encode_data(st_data, sc_data)
        
        # Training mode: compute diffusion loss
        if self.training:
            # Sample random timesteps if not provided
            if timestep is None:
                timestep = torch.randint(0, self.diffusion.timesteps, (batch_size,), device=device)
            
            # Add noise to ST latent (forward diffusion)
            noise = torch.randn_like(st_latent)
            noisy_st = self.diffusion.q_sample(st_latent, timestep, noise)
            
            # Predict noise using CAT with scRNA-seq as condition
            predicted_noise = self.cat(
                noisy_latent=noisy_st,
                timestep=timestep,
                condition=sc_latent,
                decay_factor=self.ar_decay_factor
            )
            
            # Compute loss
            loss = F.mse_loss(predicted_noise, noise)
            
            return {
                'loss': loss,
                'predicted_noise': predicted_noise,
                'true_noise': noise
            }
        
        # Inference mode: generate ST from scRNA-seq
        else:
            generated_st = self.generate(sc_data)
            return {
                'generated_st': generated_st,
                'sc_latent': sc_latent
            }
    
    @torch.no_grad()
    def generate(self, 
                 sc_data: torch.Tensor,
                 num_inference_steps: Optional[int] = None) -> torch.Tensor:
        """
        Generate ST data from scRNA-seq data using reverse diffusion.
        
        Args:
            sc_data (torch.Tensor): scRNA-seq data [batch_size, num_genes, num_cells]
            num_inference_steps (int, optional): Number of denoising steps
            
        Returns:
            torch.Tensor: Generated ST expression [batch_size, num_genes, expression_value]
        """
        batch_size, num_genes, num_cells = sc_data.shape
        device = sc_data.device
        
        # Encode scRNA-seq data as conditioning
        sc_flat = sc_data.view(batch_size * num_genes, -1)
        sc_latent = self.encoder(sc_flat, modality='sc')
        sc_latent = sc_latent.view(batch_size, num_genes, self.latent_dim)
        
        # Start from random noise
        x_t = torch.randn(batch_size, num_genes, self.latent_dim, device=device)
        
        # Reverse diffusion process
        num_steps = num_inference_steps or self.diffusion.timesteps
        
        for t in reversed(range(num_steps)):
            timestep = torch.full((batch_size,), t, device=device, dtype=torch.long)
            
            # Predict noise
            predicted_noise = self.cat(
                noisy_latent=x_t,
                timestep=timestep,
                condition=sc_latent,
                decay_factor=self.ar_decay_factor
            )
            
            # Denoise one step
            x_t = self.diffusion.p_sample(predicted_noise, x_t, timestep)
        
        # Decode to gene expression values
        generated_expression = self.decoder(x_t)
        
        return generated_expression.squeeze(-1)
    
    def get_training_loss(self,
                         st_data: torch.Tensor,
                         sc_data: torch.Tensor) -> torch.Tensor:
        """
        Compute training loss for a batch.
        
        Args:
            st_data (torch.Tensor): ST data batch
            sc_data (torch.Tensor): scRNA-seq data batch
            
        Returns:
            torch.Tensor: Loss value
        """
        output = self.forward(st_data, sc_data)
        return output['loss']
    
    def configure_optimizers(self, lr: float = 1e-4, weight_decay: float = 1e-5):
        """
        Configure optimizer for training.
        
        Args:
            lr (float): Learning rate
            weight_decay (float): Weight decay for regularization
            
        Returns:
            torch.optim.Optimizer: Configured optimizer
        """
        return torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)