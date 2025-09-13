import torch
import torch.nn as nn
import torch.nn.functional as F


class TwoHeadedEncoder(nn.Module):
    """
    Two-headed encoder for processing ST and scRNA-seq data.
    One head (e1) for ST data, another head (e2) for scRNA-seq data.
    """
    
    def __init__(self, st_input_dim, sc_input_dim, latent_dim=256, hidden_dims=[512, 256]):
        """
        Args:
            st_input_dim (int): Input dimension for ST data (number of spots)
            sc_input_dim (int): Input dimension for scRNA-seq data (number of cells)
            latent_dim (int): Dimension of latent representation
            hidden_dims (list): Hidden layer dimensions
        """
        super(TwoHeadedEncoder, self).__init__()
        
        self.st_input_dim = st_input_dim
        self.sc_input_dim = sc_input_dim
        self.latent_dim = latent_dim
        
        # Head 1: For ST data
        st_layers = []
        prev_dim = st_input_dim
        for hidden_dim in hidden_dims:
            st_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            prev_dim = hidden_dim
        st_layers.append(nn.Linear(prev_dim, latent_dim))
        self.st_encoder = nn.Sequential(*st_layers)
        
        # Head 2: For scRNA-seq data
        sc_layers = []
        prev_dim = sc_input_dim
        for hidden_dim in hidden_dims:
            sc_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            prev_dim = hidden_dim
        sc_layers.append(nn.Linear(prev_dim, latent_dim))
        self.sc_encoder = nn.Sequential(*sc_layers)
        
    def forward(self, x, modality='st'):
        """
        Forward pass through encoder.
        
        Args:
            x (torch.Tensor): Input data [batch_size, input_dim]
            modality (str): 'st' for spatial transcriptomics or 'sc' for scRNA-seq
            
        Returns:
            torch.Tensor: Latent representation [batch_size, latent_dim]
        """
        if modality == 'st':
            return self.st_encoder(x)
        elif modality == 'sc':
            return self.sc_encoder(x)
        else:
            raise ValueError(f"Unknown modality: {modality}")
    
    def encode_both(self, st_data, sc_data):
        """
        Encode both ST and scRNA-seq data.
        
        Args:
            st_data (torch.Tensor): ST data [batch_size, st_input_dim]
            sc_data (torch.Tensor): scRNA-seq data [batch_size, sc_input_dim]
            
        Returns:
            tuple: (st_latent, sc_latent) both of shape [batch_size, latent_dim]
        """
        st_latent = self.st_encoder(st_data)
        sc_latent = self.sc_encoder(sc_data)
        return st_latent, sc_latent