"""
SOEP (Small-target Object Enhanced P2-fusion) Module

Implementation of the SOEP module for RT-DETR, which enhances small object detection
by fusing P2 (stride=4) features with P3 (stride=8) features using:
  - SPDConv: Space-to-Depth Convolution for resolution alignment
  - CSP-OmniKernel: Cross-Stage Partial Network with OmniKernel processing

Critical fix: FFT operations cast to float32 to avoid cuFFT half-precision errors
on non-power-of-2 spatial sizes.

Reference: SOEP paper (Small-target Object Enhanced P2-fusion)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core import register


__all__ = ['SOEP']


# ---------------------------------------------------------------------------
# Helper: standard ConvBNAct block
# ---------------------------------------------------------------------------

class ConvBNAct(nn.Module):
    """Conv + BatchNorm + Activation"""
    def __init__(self, in_ch, out_ch, kernel_size=1, stride=1, padding=None, groups=1, act=True):
        super().__init__()
        if padding is None:
            padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


# ---------------------------------------------------------------------------
# SPDConv: Space-to-Depth Convolution
# ---------------------------------------------------------------------------

class SPDConv(nn.Module):
    """
    Space-to-Depth Convolution.

    Partitions the input feature map into s×s sub-features via strided slicing
    (scale factor = 2), concatenates them along the channel dimension (4× channels
    for scale=2), then applies a stride-1 convolution to reduce channels back.

    Input:  [B, C, H, W]
    Output: [B, out_ch, H/2, W/2]
    """
    def __init__(self, in_ch, out_ch, scale=2):
        super().__init__()
        self.scale = scale
        # After SPD: channels become in_ch * scale^2
        spd_ch = in_ch * (scale ** 2)
        self.conv = ConvBNAct(spd_ch, out_ch, kernel_size=1, stride=1)

    def forward(self, x):
        s = self.scale
        # Strided slicing: gather sub-pixels from each (i,j) offset position
        # Output shape: [B, C*s*s, H/s, W/s]
        chunks = []
        for i in range(s):
            for j in range(s):
                chunks.append(x[:, :, i::s, j::s])
        x = torch.cat(chunks, dim=1)
        return self.conv(x)


# ---------------------------------------------------------------------------
# DCAM: Dual-Domain Channel Attention Module
# ---------------------------------------------------------------------------

class DCAM(nn.Module):
    """
    Dual-Domain Channel Attention Module.

    FCA: X_FCA = IFFT(FFT(X) * W_1x1(GAP(X)))
    DCAM output: X_FCA * W_1x1(GAP(X_FCA))

    All FFT operations are performed in float32 to avoid cuFFT errors
    with non-power-of-2 sizes in AMP (half-precision) mode.
    """
    def __init__(self, channels):
        super().__init__()
        self.gap_conv1 = nn.Conv2d(channels, channels, 1, bias=True)
        self.gap_conv2 = nn.Conv2d(channels, channels, 1, bias=True)

    def forward(self, x):
        orig_dtype = x.dtype
        # Cast to float32 for FFT (required: cuFFT doesn't support fp16 for non-power-of-2)
        x_f = x.float()

        # FCA branch
        # Global Average Pooling -> 1x1 conv -> frequency domain weight
        gap = x_f.mean(dim=[-2, -1], keepdim=True)       # [B, C, 1, 1]
        w1 = self.gap_conv1(gap)                           # [B, C, 1, 1]

        x_fft = torch.fft.rfft2(x_f, norm='ortho')        # [B, C, H, W//2+1] complex
        w1_fft = w1.expand_as(x_f)
        # Broadcast weight in spatial domain — we modulate in frequency via element-wise multiplication
        # Simpler approach: modulate directly in spatial after IFFT
        x_fca = torch.fft.irfft2(x_fft * torch.fft.rfft2(w1_fft, s=x_f.shape[-2:], norm='ortho'),
                                  s=x_f.shape[-2:], norm='ortho')

        # SCA branch: spatial channel attention on x_fca
        gap2 = x_fca.mean(dim=[-2, -1], keepdim=True)
        w2 = self.gap_conv2(gap2.to(x.dtype)).float()
        x_dcam = x_fca * w2

        return x_dcam.to(orig_dtype)


# ---------------------------------------------------------------------------
# FSAM: Frequency-Based Spatial Attention Module
# ---------------------------------------------------------------------------

class FSAM(nn.Module):
    """
    Frequency-Based Spatial Attention Module.

    X_FSAM = IFFT(FFT(W_1x1(X)) * W_1x1(X))

    All FFT operations are performed in float32.
    """
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 1, bias=True)
        self.conv2 = nn.Conv2d(channels, channels, 1, bias=True)

    def forward(self, x):
        orig_dtype = x.dtype
        x_f = x.float()

        v1 = self.conv1(x).float()   # [B, C, H, W]
        v2 = self.conv2(x).float()   # [B, C, H, W]

        v1_fft = torch.fft.rfft2(v1, norm='ortho')
        v2_fft = torch.fft.rfft2(v2, norm='ortho')

        # Frequency domain element-wise product
        x_fsam = torch.fft.irfft2(v1_fft * v2_fft, s=x_f.shape[-2:], norm='ortho')

        return x_fsam.to(orig_dtype)


# ---------------------------------------------------------------------------
# OmniKernel Module
# ---------------------------------------------------------------------------

class OmniKernel(nn.Module):
    """
    OmniKernel with three branches:
      1. Local branch: 1×1 depthwise separable conv
      2. Large-kernel branch: 31×31, 1×31, 31×1 depthwise separable convs
      3. Global branch: DCAM + FSAM

    Input/output channels are the same (no projection inside).
    """
    def __init__(self, channels):
        super().__init__()

        # Local branch: 1×1 depthwise separable conv
        self.local_dw = nn.Conv2d(channels, channels, 1, groups=channels, bias=False)
        self.local_pw = nn.Conv2d(channels, channels, 1, bias=False)
        self.local_bn = nn.BatchNorm2d(channels)

        # Large-kernel branch: 31×31 + 1×31 + 31×1 depthwise separable convs
        self.large_dw31 = nn.Conv2d(channels, channels, 31, padding=15, groups=channels, bias=False)
        self.large_dw1_31 = nn.Conv2d(channels, channels, (1, 31), padding=(0, 15), groups=channels, bias=False)
        self.large_dw31_1 = nn.Conv2d(channels, channels, (31, 1), padding=(15, 0), groups=channels, bias=False)
        self.large_pw = nn.Conv2d(channels, channels, 1, bias=False)
        self.large_bn = nn.BatchNorm2d(channels)

        # Global branch: DCAM + FSAM
        self.dcam = DCAM(channels)
        self.fsam = FSAM(channels)
        self.global_bn = nn.BatchNorm2d(channels)

        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        # Local branch
        local_out = self.local_pw(self.local_dw(x))
        local_out = self.local_bn(local_out)

        # Large-kernel branch
        large_out = self.large_dw31(x) + self.large_dw1_31(x) + self.large_dw31_1(x)
        large_out = self.large_pw(large_out)
        large_out = self.large_bn(large_out)

        # Global branch (DCAM + FSAM)
        dcam_out = self.dcam(x)
        global_out = self.fsam(dcam_out)
        global_out = self.global_bn(global_out)

        # Fuse all three branches
        out = self.act(local_out + large_out + global_out)
        return out


# ---------------------------------------------------------------------------
# CSP-OmniKernel Module
# ---------------------------------------------------------------------------

class CSPOmniKernel(nn.Module):
    """
    CSP (Cross Stage Partial) architecture with OmniKernel.

    Splits input channels:
      - Pathway 1 (0.25 of channels): through OmniKernel processing
      - Pathway 2 (0.75 of channels): direct residual pass-through
    Then concatenated and fused with a final convolution.
    """
    def __init__(self, in_ch, out_ch, ratio=0.25):
        super().__init__()
        self.omni_ch = max(1, int(in_ch * ratio))
        self.residual_ch = in_ch - self.omni_ch

        # OmniKernel pathway
        self.omni_kernel = OmniKernel(self.omni_ch)

        # Fusion conv
        self.fuse = ConvBNAct(in_ch, out_ch, kernel_size=1)

    def forward(self, x):
        # Split channels
        x_omni = x[:, :self.omni_ch, :, :]
        x_res = x[:, self.omni_ch:, :, :]

        # Pathway 1: OmniKernel
        x_omni = self.omni_kernel(x_omni)

        # Concatenate and fuse
        out = torch.cat([x_omni, x_res], dim=1)
        out = self.fuse(out)
        return out


# ---------------------------------------------------------------------------
# SOEP: Small-target Object Enhanced P2-fusion Module
# ---------------------------------------------------------------------------

@register
class SOEP(nn.Module):
    """
    SOEP module for RT-DETR.

    Takes P2 (stride=4) and P3 (stride=8) features from the backbone.
    - P2 goes through SPDConv to match P3's spatial resolution (H/8, W/8)
    - SPDConv output is fused with P3 through CSP-OmniKernel
    - The enhanced P3 replaces the original P3 before entering the encoder

    Args:
        in_channels_p2 (int): Channels of P2 feature map (e.g. 256 for ResNet50)
        in_channels_p3 (int): Channels of P3 feature map (e.g. 512 for ResNet50)
        out_channels (int): Output channels (same as P3 by default)
    """

    def __init__(self, in_channels_p2: int = 256, in_channels_p3: int = 512, out_channels: int = 512):
        super().__init__()

        # SPDConv: P2 [B, C_p2, H/4, W/4] -> [B, out_channels, H/8, W/8]
        self.spd_conv = SPDConv(in_ch=in_channels_p2, out_ch=out_channels, scale=2)

        # Fusion: concatenate SPDConv output with P3, then CSP-OmniKernel
        # Input to CSP: out_channels (from spd) + in_channels_p3 (P3)
        fuse_in = out_channels + in_channels_p3
        self.csp_omni = CSPOmniKernel(in_ch=fuse_in, out_ch=out_channels)

    def forward(self, p2: torch.Tensor, p3: torch.Tensor) -> torch.Tensor:
        """
        Args:
            p2: P2 feature map [B, C_p2, H/4, W/4]
            p3: P3 feature map [B, C_p3, H/8, W/8]
        Returns:
            Enhanced P3: [B, out_channels, H/8, W/8]
        """
        # Downsample P2 to P3 resolution using SPDConv
        p2_down = self.spd_conv(p2)  # [B, out_channels, H/8, W/8]

        # Ensure spatial alignment (handle any off-by-one)
        if p2_down.shape[-2:] != p3.shape[-2:]:
            p2_down = F.interpolate(p2_down, size=p3.shape[-2:], mode='bilinear', align_corners=False)

        # Concatenate and enhance via CSP-OmniKernel
        fused = torch.cat([p2_down, p3], dim=1)  # [B, out_channels+C_p3, H/8, W/8]
        p3_enhanced = self.csp_omni(fused)         # [B, out_channels, H/8, W/8]

        return p3_enhanced
