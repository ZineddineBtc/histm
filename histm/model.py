import torch
import torch.nn as nn
from mamba_ssm import Mamba

# Define the TemporalAttention module to aggregate features across time steps
class TemporalAttention(nn.Module):
    def __init__(self, C):
        """
        Temporal attention module to weigh and combine features from all time steps.
        
        Args:
            C (int): Number of feature channels.
        """
        super().__init__()
        self.attn = nn.Linear(C, 1)  # Linear layer to compute attention scores

    def forward(self, x):
        """
        Forward pass to compute the weighted combination of time step features.
        
        Args:
            x (torch.Tensor): Input tensor of shape (B, T, C), where B is batch size,
                              T is the number of time steps, and C is channels.
        
        Returns:
            torch.Tensor: Weighted feature tensor of shape (B, C).
        """
        scores = self.attn(x)          # Compute attention scores: (B, T, 1)
        weights = torch.softmax(scores, dim=1)  # Normalize scores to weights: (B, T, 1)
        weighted = torch.sum(x * weights, dim=1)  # Weighted sum over time: (B, C)
        return weighted

# Define the EncoderLayer (unchanged from the original)
class EncoderLayer(nn.Module):
    def __init__(self, D_in, C):
        """
        Encoder layer with CNN for spatial features and Mamba for temporal processing.
        
        Args:
            D_in (int): Input channel dimension (1 for first layer, C for others).
            C (int): Output channel dimension.
        """
        super().__init__()
        self.cnn = nn.Conv2d(D_in, C, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.mamba = Mamba(d_model=C, d_state=16, d_conv=4, expand=2)

    def forward(self, x):
        """
        Forward pass of the encoder layer.
        
        Args:
            x (torch.Tensor): Input tensor of shape (B, T, H, W, D_in).
        
        Returns:
            torch.Tensor: Output tensor of shape (B, T, H, W, C).
        """
        B, T, H, W, D_in = x.shape
        x = x.reshape(B * T, H, W, D_in).permute(0, 3, 1, 2)  # (B*T, D_in, H, W)
        x_cnn = self.cnn(x)
        x_cnn = self.relu(x_cnn)  # (B*T, C, H, W)
        C = x_cnn.size(1)
        x_cnn = x_cnn.reshape(B, T, C, H, W)  # (B, T, C, H, W)
        x_cnn = x_cnn.permute(0, 3, 4, 1, 2).reshape(B * H * W, T, C)  # (B*H*W, T, C)
        x_mamba = self.mamba(x_cnn)  # (B*H*W, T, C)
        x_mamba = x_mamba.reshape(B, H, W, T, C).permute(0, 3, 1, 2, 4)  # (B, T, H, W, C)
        return x_mamba


class HiSTM(nn.Module):
    def __init__(self, kernel_size=11, lookback=6, C=32, num_layers=2, device='cuda'):
        """
        ST-MambaNet model for spatiotemporal forecasting, using all 6 time steps.
        
        Args:
            kernel_size (int): Size of the input kernel (default: 11).
            lookback (int): Number of time steps (default: 6).
            C (int): Channel dimension for features (default: 32).
            num_layers (int): Number of encoder layers (default: 2).
            device (str): Device for computation (default: 'cuda').
        """
        super().__init__()
        self.device = device
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(D_in=1 if i == 0 else C, C=C) for i in range(num_layers)
        ])
        self.center_idx = kernel_size // 2  # Center index of the spatial grid
        self.temporal_attention = TemporalAttention(C)  # Add temporal attention
        self.head = nn.Sequential(
            nn.Linear(C, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        """
        Forward pass using temporal attention to incorporate all time steps.
        
        Args:
            x (torch.Tensor): Input tensor of shape (B, T, H, W), e.g., (batch, 6, 11, 11).
        
        Returns:
            torch.Tensor: Prediction tensor of shape (B, 1).
        """
        x = x.to(self.device)  # Ensure input is on the correct device
        B, T, H, W = x.shape
        x = x.unsqueeze(-1)  # Add channel dim: (B, T, H, W, 1)

        # Process through encoder layers
        for layer in self.encoder_layers:
            x = layer(x)  # Output: (B, T, H, W, C)

        # Extract center features from all time steps
        x_center = x[:, :, self.center_idx, self.center_idx, :]  # (B, T, C)

        # Apply temporal attention to aggregate features across all time steps
        x_weighted = self.temporal_attention(x_center)  # (B, C)

        # Pass through the prediction head
        pred = self.head(x_weighted)  # (B, 1)
        return pred
