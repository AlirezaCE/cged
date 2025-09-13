import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple


class DiffusionProcess(nn.Module):
    """
    Implements the diffusion process for CausalGeD.
    Handles both forward diffusion (adding noise) and reverse diffusion (denoising).
    """
    
    def __init__(self, timesteps=2000, beta_start=1e-4, beta_end=0.02, schedule='linear'):
        """
        Args:
            timesteps (int): Number of diffusion timesteps
            beta_start (float): Starting value for variance schedule
            beta_end (float): Ending value for variance schedule
            schedule (str): Type of variance schedule ('linear', 'cosine', 'quadratic')
        """
        super(DiffusionProcess, self).__init__()
        
        self.timesteps = timesteps
        self.beta_start = beta_start
        self.beta_end = beta_end
        
        # Create variance schedule
        if schedule == 'linear':
            betas = torch.linspace(beta_start, beta_end, timesteps)
        elif schedule == 'cosine':
            steps = timesteps + 1
            x = torch.linspace(0, timesteps, steps)
            alphas_cumprod = torch.cos(((x / timesteps) + 0.008) / 1.008 * np.pi * 0.5) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            betas = torch.clip(betas, 0.0001, 0.9999)
        elif schedule == 'quadratic':
            betas = torch.linspace(beta_start ** 0.5, beta_end ** 0.5, timesteps) ** 2
        else:
            raise ValueError(f"Unknown schedule: {schedule}")
        
        # Pre-compute useful values
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        
        # Store as buffers (not trainable parameters)
        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        
        # Calculations for diffusion q(x_t | x_{t-1})
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - alphas_cumprod))
        
        # Calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer('posterior_variance', posterior_variance)
        self.register_buffer('posterior_log_variance', torch.log(torch.clamp(posterior_variance, min=1e-20)))
        self.register_buffer('posterior_mean_coef1', betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod))
        self.register_buffer('posterior_mean_coef2', (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod))
        
    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward diffusion process: q(x_t | x_0)
        Adds noise to x_start according to timestep t.
        
        Args:
            x_start (torch.Tensor): Clean input [batch_size, ...]
            t (torch.Tensor): Timesteps [batch_size]
            noise (torch.Tensor, optional): Pre-generated noise
            
        Returns:
            torch.Tensor: Noisy version of x_start
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        
        sqrt_alphas_cumprod_t = self._extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
    
    def q_posterior(self, x_start: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute the posterior distribution q(x_{t-1} | x_t, x_0).
        
        Args:
            x_start (torch.Tensor): Clean input [batch_size, ...]
            x_t (torch.Tensor): Noisy input at timestep t
            t (torch.Tensor): Timesteps [batch_size]
            
        Returns:
            tuple: (posterior_mean, posterior_variance, posterior_log_variance)
        """
        posterior_mean = (
            self._extract(self.posterior_mean_coef1, t, x_t.shape) * x_start +
            self._extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = self._extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance = self._extract(self.posterior_log_variance, t, x_t.shape)
        
        return posterior_mean, posterior_variance, posterior_log_variance
    
    def p_mean_variance(self, model_output: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor, 
                        clip_denoised: bool = True) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute the mean and variance for the reverse diffusion process p(x_{t-1} | x_t).
        
        Args:
            model_output (torch.Tensor): Predicted noise or x_start
            x_t (torch.Tensor): Noisy input at timestep t
            t (torch.Tensor): Timesteps [batch_size]
            clip_denoised (bool): Whether to clip the denoised image
            
        Returns:
            tuple: (model_mean, posterior_variance, posterior_log_variance)
        """
        # Predict x_0 from noise
        x_recon = self.predict_start_from_noise(x_t, t, model_output)
        
        if clip_denoised:
            x_recon = torch.clamp(x_recon, -1, 1)
        
        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(x_recon, x_t, t)
        
        return model_mean, posterior_variance, posterior_log_variance
    
    def predict_start_from_noise(self, x_t: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """
        Predict x_0 from x_t and predicted noise.
        
        Args:
            x_t (torch.Tensor): Noisy input at timestep t
            t (torch.Tensor): Timesteps [batch_size]
            noise (torch.Tensor): Predicted noise
            
        Returns:
            torch.Tensor: Predicted x_0
        """
        return (
            self._extract(1.0 / self.sqrt_alphas_cumprod, t, x_t.shape) * x_t -
            self._extract(self.sqrt_one_minus_alphas_cumprod / self.sqrt_alphas_cumprod, t, x_t.shape) * noise
        )
    
    def p_sample(self, model_output: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Single step of reverse diffusion: sample x_{t-1} from p(x_{t-1} | x_t).
        
        Args:
            model_output (torch.Tensor): Predicted noise
            x_t (torch.Tensor): Noisy input at timestep t
            t (torch.Tensor): Timesteps [batch_size]
            
        Returns:
            torch.Tensor: Denoised sample x_{t-1}
        """
        model_mean, _, model_log_variance = self.p_mean_variance(model_output, x_t, t)
        
        noise = torch.randn_like(x_t)
        # No noise when t == 0
        nonzero_mask = (t != 0).float().view(-1, *([1] * (len(x_t.shape) - 1)))
        
        return model_mean + nonzero_mask * torch.exp(0.5 * model_log_variance) * noise
    
    def p_sample_loop(self, model, shape: Tuple, condition: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Full reverse diffusion loop to generate samples.
        
        Args:
            model: The denoising model
            shape (tuple): Shape of samples to generate
            condition (torch.Tensor, optional): Conditioning information
            
        Returns:
            torch.Tensor: Generated samples
        """
        device = next(model.parameters()).device
        batch_size = shape[0]
        
        # Start from pure noise
        x_t = torch.randn(shape, device=device)
        
        for i in reversed(range(self.timesteps)):
            t = torch.full((batch_size,), i, device=device, dtype=torch.long)
            
            # Get model prediction
            if condition is not None:
                model_output = model(x_t, t, condition)
            else:
                model_output = model(x_t, t)
            
            # Denoise one step
            x_t = self.p_sample(model_output, x_t, t)
        
        return x_t
    
    def _extract(self, a: torch.Tensor, t: torch.Tensor, x_shape: Tuple) -> torch.Tensor:
        """
        Extract values from a 1D tensor according to indices t.
        
        Args:
            a (torch.Tensor): 1D tensor of values
            t (torch.Tensor): Indices [batch_size]
            x_shape (tuple): Shape to broadcast to
            
        Returns:
            torch.Tensor: Extracted and broadcasted values
        """
        batch_size = t.shape[0]
        out = a.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))
    
    def get_loss(self, model, x_start: torch.Tensor, condition: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Calculate the diffusion loss for training.
        
        Args:
            model: The denoising model
            x_start (torch.Tensor): Clean input data
            condition (torch.Tensor, optional): Conditioning information
            
        Returns:
            torch.Tensor: Loss value
        """
        batch_size = x_start.shape[0]
        device = x_start.device
        
        # Sample random timesteps
        t = torch.randint(0, self.timesteps, (batch_size,), device=device, dtype=torch.long)
        
        # Sample noise
        noise = torch.randn_like(x_start)
        
        # Forward diffusion
        x_noisy = self.q_sample(x_start, t, noise)
        
        # Predict noise
        if condition is not None:
            predicted_noise = model(x_noisy, t, condition)
        else:
            predicted_noise = model(x_noisy, t)
        
        # MSE loss
        loss = F.mse_loss(predicted_noise, noise)
        
        return loss