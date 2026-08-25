import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

# mamba_ssm compiles a CUDA kernel at install time and imports it unconditionally,
# so this import fails on any machine without a CUDA build available. The reason is
# kept so a silent downgrade to the slow path can be diagnosed.
try:
    from mamba_ssm import Mamba as _CudaMamba
    _CUDA_MAMBA_IMPORT_ERROR = None
except Exception as exc:  # noqa: BLE001 - ImportError, OSError and CUDA errors are all possible
    _CudaMamba = None
    _CUDA_MAMBA_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"


def cuda_mamba_import_error():
    """
    Why mamba_ssm could not be imported, if it could not be.

    Returns:
        str | None: The exception type and message, or None if the import worked.
    """
    return _CUDA_MAMBA_IMPORT_ERROR


class MambaBlock(nn.Module):
    """
    Pure-PyTorch Mamba block, parameter-compatible with mamba_ssm.Mamba.

    Computes the same function as the fused CUDA kernel via an explicit recurrence,
    which is one to two orders of magnitude slower but runs on any device. Parameter
    names and shapes match mamba_ssm.Mamba, so state dicts are interchangeable
    between the two implementations.

    Args:
        d_model (int): Model dimension.
        d_state (int): SSM state expansion factor.
        d_conv (int): Depthwise convolution width.
        expand (int): Inner dimension expansion factor.
        dt_min (float): Lower bound for the timestep initialization range.
        dt_max (float): Upper bound for the timestep initialization range.
        dt_init_floor (float): Minimum timestep used during initialization.
    """

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2,
                 dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = expand * d_model
        self.dt_rank = math.ceil(d_model / 16)

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner, kernel_size=d_conv,
            groups=self.d_inner, padding=d_conv - 1, bias=True,
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        dt_init_std = self.dt_rank ** -0.5
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        # Inverse of softplus, so that softplus(bias) starts at dt.
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.A_log._no_weight_decay = True
        self.D._no_weight_decay = True

    def forward(self, u):
        """
        Args:
            u (torch.Tensor): Input tensor of shape (B, L, d_model).

        Returns:
            torch.Tensor: Output tensor of shape (B, L, d_model).
        """
        B, L, _ = u.shape

        xz = self.in_proj(u)
        x, z = xz.chunk(2, dim=-1)

        x = self.conv1d(x.transpose(1, 2))[:, :, :L]
        x = F.silu(x).transpose(1, 2)  # (B, L, d_inner)

        dt, B_ssm, C_ssm = torch.split(
            self.x_proj(x), [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        delta = F.softplus(self.dt_proj(dt))  # (B, L, d_inner)
        A = -torch.exp(self.A_log)  # (d_inner, d_state)

        # Sequential selective scan. The step-wise form keeps peak memory at
        # O(B * d_inner * d_state) instead of materializing every timestep.
        h = x.new_zeros(B, self.d_inner, self.d_state)
        ys = []
        for i in range(L):
            delta_i = delta[:, i].unsqueeze(-1)  # (B, d_inner, 1)
            dA = torch.exp(delta_i * A)
            dBu = delta_i * B_ssm[:, i].unsqueeze(1) * x[:, i].unsqueeze(-1)
            h = dA * h + dBu
            ys.append((h * C_ssm[:, i].unsqueeze(1)).sum(dim=-1))

        y = torch.stack(ys, dim=1) + x * self.D
        return self.out_proj(y * F.silu(z))


def cuda_mamba_available():
    """
    Whether the fused mamba_ssm CUDA kernels can actually be used.

    Returns:
        bool: True if mamba_ssm imported successfully and a CUDA device is visible.
    """
    if os.environ.get("HISTM_FORCE_FALLBACK", "").lower() in ("1", "true", "yes"):
        return False
    return _CudaMamba is not None and torch.cuda.is_available()


def mamba_backend():
    """
    Name of the Mamba implementation that will be used.

    Returns:
        str: Either 'mamba-ssm-cuda' or 'pytorch-fallback'.
    """
    return "mamba-ssm-cuda" if cuda_mamba_available() else "pytorch-fallback"


def Mamba(d_model, d_state=16, d_conv=4, expand=2):
    """
    Build a Mamba block, preferring the fused CUDA kernels when they are usable.

    Args:
        d_model (int): Model dimension.
        d_state (int): SSM state expansion factor.
        d_conv (int): Depthwise convolution width.
        expand (int): Inner dimension expansion factor.

    Returns:
        nn.Module: Either mamba_ssm.Mamba or the pure-PyTorch MambaBlock.
    """
    if cuda_mamba_available():
        return _CudaMamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
    return MambaBlock(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)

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
    def __init__(self, kernel_size=11, lookback=6, C=32, num_layers=2, device=None):
        """
        ST-MambaNet model for spatiotemporal forecasting, using all 6 time steps.
        
        Args:
            kernel_size (int): Size of the input kernel (default: 11).
            lookback (int): Number of time steps (default: 6).
            C (int): Channel dimension for features (default: 32).
            num_layers (int): Number of encoder layers (default: 2).
            device (str): Device for computation. Defaults to 'cuda' when available,
                otherwise 'cpu'.
        """
        super().__init__()
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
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
