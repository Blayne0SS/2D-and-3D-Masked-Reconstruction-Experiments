#!/usr/bin/env python3

import argparse, copy, csv, hashlib, json, math, os, random, sys, time
from pathlib import Path
from collections import OrderedDict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.checkpoint import checkpoint

def Masking_function(
    MRI_Model,
    MRI_MASK_SHAPE=(31, 31, 31),
    MRI_BLOCK_SHAPE=(64, 64, 64),
    device=None,
    min_border=4
):
    device = device if device is not None else MRI_Model.device

    # ---------------------------------------
    # Ensure shape = [B,D,H,W]
    # ---------------------------------------
    if MRI_Model.dim() == 5:
        MRI_Model = MRI_Model.squeeze(1)

    B, D, H, W = MRI_Model.shape

    bd, bh, bw = MRI_BLOCK_SHAPE
    MD, MH, MW = MRI_MASK_SHAPE

    for patch_dim, mask_dim in zip(
        MRI_BLOCK_SHAPE,
        MRI_MASK_SHAPE
    ):
        if mask_dim + 2 * min_border > patch_dim:
            raise ValueError(
                f"Mask {MRI_MASK_SHAPE} with border {min_border} "
                f"cannot fit inside patch {MRI_BLOCK_SHAPE}"
            )


    if any(s > v for s, v in zip((bd, bh, bw), (D, H, W))):
        raise ValueError(f"MRI block {MRI_BLOCK_SHAPE} exceeds volume {(D, H, W)}")
    if any(m > b for m, b in zip((MD, MH, MW), (bd, bh, bw))):
        raise ValueError(f"Mask {MRI_MASK_SHAPE} exceeds block {MRI_BLOCK_SHAPE}")

    blocks = []
    masks = []
    masked_blocks = []

    block_locations = []
    mask_locations = []

    for b in range(B):

        volume = MRI_Model[b]

        # -----------------------------------
        # Brain region
        # -----------------------------------
        brain_mask = volume > -0.7

        # Compute gradients
        dz = torch.abs(volume[1:] - volume[:-1])
        dy = torch.abs(volume[:,1:] - volume[:,:-1])
        dx = torch.abs(volume[:,:,1:] - volume[:,:,:-1])

        # Pad back
        dz = F.pad(dz, (0,0,0,0,0,1))
        dy = F.pad(dy, (0,0,0,1,0,0))
        dx = F.pad(dx, (0,1,0,0,0,0))

        gradient_map = dz + dy + dx

        # Keep high-information regions
        importance_mask = gradient_map > gradient_map.mean()

        # Combine with brain mask
        sampling_mask = brain_mask & importance_mask

        valid_indices = torch.nonzero(sampling_mask)

        # fallback
        if len(valid_indices) == 0:
            valid_indices = torch.nonzero(brain_mask)

        if len(valid_indices) == 0:
            raise RuntimeError("No brain voxels")

        idx = valid_indices[
            random.randint(0, len(valid_indices)-1)
        ]

        cz, cy, cx = idx.tolist()

        # clamp
        cz = max(bd//2, min(cz, D - (bd - bd//2)))
        cy = max(bh//2, min(cy, H - (bh - bh//2)))
        cx = max(bw//2, min(cx, W - (bw - bw//2)))

        block = volume[
            cz-bd//2:cz+bd//2,
            cy-bh//2:cy+bh//2,
            cx-bw//2:cx+bw//2
        ]

        # -----------------------------------
        # mask location
        # -----------------------------------
        block_mask = block > -0.7

        # Edge-aware masking
        bdz = torch.abs(block[1:] - block[:-1])
        bdy = torch.abs(block[:,1:] - block[:,:-1])
        bdx = torch.abs(block[:,:,1:] - block[:,:,:-1])

        bdz = F.pad(bdz, (0,0,0,0,0,1))
        bdy = F.pad(bdy, (0,0,0,1,0,0))
        bdx = F.pad(bdx, (0,1,0,0,0,0))

        block_grad = bdz + bdy + bdx

        importance = block_grad > block_grad.mean()

        valid_m_indices = torch.nonzero(
            block_mask & importance
        )


        if len(valid_m_indices) == 0:
            valid_m_indices = torch.nonzero(
                torch.ones_like(block)
            )

        idxm = valid_m_indices[
            random.randint(0, len(valid_m_indices)-1)
        ]

        cmz, cmy, cmx = idxm.tolist()

        z1 = max(
            min_border,
            min(cmz - MD // 2, bd - MD - min_border)
        )

        y1 = max(
            min_border,
            min(cmy - MH // 2, bh - MH - min_border)
        )

        x1 = max(
            min_border,
            min(cmx - MW // 2, bw - MW - min_border)
        )

        cmz = z1 + MD // 2
        cmy = y1 + MH // 2
        cmx = x1 + MW // 2

        mask = torch.ones_like(block)

        mask[
            z1:z1 + MD,
            y1:y1 + MH,
            x1:x1 + MW
        ] = 0.0

        masked_block = block * mask

        blocks.append(block)
        masks.append(mask)
        masked_blocks.append(masked_block)

        block_locations.append((cz, cy, cx))
        mask_locations.append((cmz, cmy, cmx))

    # ---------------------------------------
    # Stack batch
    # ---------------------------------------
    blocks = torch.stack(blocks).unsqueeze(1)
    masks = torch.stack(masks).unsqueeze(1)
    masked_blocks = torch.stack(masked_blocks).unsqueeze(1)
    return (
        blocks,
        block_locations,
        masked_blocks,
        mask_locations,
        masks
    )


def make_interpolation_prior(block_cpu, mask_cpu, sigma=2.0):
    from scipy.ndimage import gaussian_filter, distance_transform_edt

    block_np = block_cpu.numpy()
    mask_np = mask_cpu.numpy()

    out = np.empty_like(
        block_np,
        dtype=np.float32
    )

    for i in range(block_np.shape[0]):

        observed = (
            mask_np[i, 0] > 0.5
        ).astype(np.float32)

        observed_value = (
            block_np[i, 0] * observed
        )

        numerator = gaussian_filter(
            observed_value,
            sigma=sigma
        )

        denominator = gaussian_filter(
            observed,
            sigma=sigma
        )

        nearest_idx = distance_transform_edt(
            observed < 0.5,
            return_distances=False,
            return_indices=True
        )

        nearest_value = block_np[i, 0][
            tuple(nearest_idx)
        ]

        interpolated = np.where(
            denominator > 1e-4,
            numerator / np.maximum(denominator, 1e-4),
            nearest_value
        ).clip(-1.0, 1.0)

        out[i, 0] = (
            observed_value
            + (1.0 - observed) * interpolated
        )

    return torch.from_numpy(out)


def cosine_beta_schedule(timesteps, s=0.008):


    steps = timesteps + 1

    x = torch.linspace(
        0,
        timesteps,
        steps,
        dtype=torch.float32
    )

    alphas_cumprod = torch.cos(
        ((x / timesteps + s) / (1 + s))
        * math.pi
        * 0.5
    ) ** 2

    # Normalize so alpha_bar starts at exactly 1
    alphas_cumprod = (
        alphas_cumprod
        / alphas_cumprod[0]
    )

    betas = (
        1
        - alphas_cumprod[1:]
        / alphas_cumprod[:-1]
    )

    return torch.clamp(
        betas,
        1e-5,
        0.999
    )


def build_spatial_conditioning(
    block_location,
    mask_location,
    current_mask_shape,
    MRI_BLOCK_SHAPE,
    full_shape,
    device
):
    D, H, W = full_shape

    coords = []
    mask_infos = []

    for b in range(len(block_location)):

        gz = (
            block_location[b][0]
            - MRI_BLOCK_SHAPE[0] // 2
            + mask_location[b][0]
        )

        gy = (
            block_location[b][1]
            - MRI_BLOCK_SHAPE[1] // 2
            + mask_location[b][1]
        )

        gx = (
            block_location[b][2]
            - MRI_BLOCK_SHAPE[2] // 2
            + mask_location[b][2]
        )

        # Global anatomical position [-1, 1]
        z_norm = 2.0 * gz / (D - 1) - 1.0
        y_norm = 2.0 * gy / (H - 1) - 1.0
        x_norm = 2.0 * gx / (W - 1) - 1.0

        coords.append([
            z_norm,
            y_norm,
            x_norm
        ])

        mask_infos.append([
            z_norm,
            y_norm,
            x_norm,

            current_mask_shape[0] / MRI_BLOCK_SHAPE[0],
            current_mask_shape[1] / MRI_BLOCK_SHAPE[1],
            current_mask_shape[2] / MRI_BLOCK_SHAPE[2]
        ])

    coords = torch.tensor(
        coords,
        device=device,
        dtype=torch.float32
    )

    mask_info = torch.tensor(
        mask_infos,
        device=device,
        dtype=torch.float32
    )

    return coords, mask_info


def build_model(cfg):
    base_channel_number = cfg['base']
    USE_INTERP_PRIOR = cfg['prior'] != 'none'
    USE_MASK_GUIDED_SKIP = cfg['gates']
    USE_RECURRENT_INPUT_INJECTION = cfg['inject']
    SKIP_GATE_STRENGTH = 0.5
    SKIP_GATE_MODE = 'spatial'
    ATTENTION_MODE = cfg['attention']
    ATTENTION_WINDOW_SIZE = cfg['window']
    ATTENTION_HEADS = 4
    RECURRENCE = cfg['recurrence']
    SKIP_DEPTH = cfg['skip_depth']
    GRAD_CHECKPOINT = cfg['checkpointing']
    def get_safe_groups(channels, max_groups=8):
        groups = min(max_groups, channels)

        while channels % groups != 0 and groups > 1:
            groups -= 1

        return groups


    def crop_to_match(x, target):
        _, _, D, H, W = target.shape
        return x[:, :, :D, :H, :W]


    class UpSample3D(nn.Module):
        def __init__(self, in_ch, out_ch):
            super().__init__()

            groups = get_safe_groups(out_ch)

            self.up = nn.Sequential(
                nn.ConvTranspose3d(
                    in_ch,
                    out_ch,
                    kernel_size=4,
                    stride=2,
                    padding=1
                ),
                nn.GroupNorm(groups, out_ch),
                nn.SiLU()
            )

        def forward(self, x):
            return self.up(x)


    class RecurrentConv3d(nn.Module):
        def __init__(self, in_ch, out_ch, stride=1, t=None):
            super().__init__()

            self.t = RECURRENCE if t is None else t

            groups = get_safe_groups(out_ch)

            self.conv = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, 3, stride=stride, padding=1),
                nn.GroupNorm(groups, out_ch),
                nn.SiLU()
            )

            self.recurrent = nn.Sequential(
                nn.Conv3d(out_ch, out_ch, 3, padding=1),
                nn.GroupNorm(groups, out_ch),
                nn.SiLU()
            )

        def forward(self, x):

            initial = self.conv(x)
            h = initial

            for _ in range(self.t):
                if USE_RECURRENT_INPUT_INJECTION:
                    h = initial + self.recurrent(h)
                else:
                    h = h + self.recurrent(h)

            return h


    class RecurrentResidualBlock(nn.Module):
        def __init__(self, in_ch, out_ch, time_dim, downsample=False):
            super().__init__()

            stride = 2 if downsample else 1

            in_groups = get_safe_groups(in_ch)
            out_groups = get_safe_groups(out_ch)

            self.norm1 = nn.GroupNorm(in_groups, in_ch)
            self.act1 = nn.SiLU()

            self.recurrent_conv1 = RecurrentConv3d(
                in_ch,
                out_ch,
                stride=stride
            )

            self.time_mlp = nn.Linear(time_dim, out_ch)

            self.norm2 = nn.GroupNorm(out_groups, out_ch)
            self.act2 = nn.SiLU()

            self.recurrent_conv2 = RecurrentConv3d(
                out_ch,
                out_ch
            )

            self.dropout = nn.Dropout3d(0.1)

            if in_ch != out_ch or downsample:
                self.res_conv = nn.Conv3d(
                    in_ch,
                    out_ch,
                    1,
                    stride=stride
                )
            else:
                self.res_conv = nn.Identity()

        def forward(self, x, t_emb):

            h = self.recurrent_conv1(
                self.act1(self.norm1(x))
            )

            time_emb = self.time_mlp(t_emb)
            time_emb = time_emb[..., None, None, None]

            h = h + time_emb

            h = self.recurrent_conv2(
                self.act2(self.norm2(h))
            )

            h = self.dropout(h)

            return self.res_conv(x) + 0.3 * h


    class DenseSkipConnection(nn.Module):
        def __init__(self, in_ch, num_layers=None):
            super().__init__()

            groups = get_safe_groups(in_ch)

            self.convs = nn.ModuleList([
                nn.Sequential(
                    nn.Conv3d(in_ch, in_ch, 3, padding=1),
                    nn.GroupNorm(groups, in_ch),
                    nn.SiLU()
                )
                for _ in range(SKIP_DEPTH if num_layers is None else num_layers)
            ])

        def forward(self, x):

            residual = x

            for conv in self.convs:
                x = conv(x) + residual
                residual = x

            return x


    class MaskGuidedSkipGate3D(nn.Module):
        def __init__(self, skip_channels, decoder_channels, reduction=4,
                     strength=0.5, mode="spatial"):
            super().__init__()
            if mode not in {"spatial", "spatial_channel"}:
                raise ValueError(f"Invalid skip gate mode: {mode}")
            self.mode = mode
            self.strength = float(strength)
            hidden = max(8, min(skip_channels, decoder_channels) // reduction)
            self.skip_projection = nn.Conv3d(skip_channels, hidden, 1, bias=False)
            self.decoder_projection = nn.Conv3d(decoder_channels, hidden, 1, bias=False)
            self.mask_projection = nn.Conv3d(1, hidden, 1, bias=False)
            self.psi = nn.Conv3d(hidden, 1, 1)
            nn.init.zeros_(self.psi.weight)
            nn.init.zeros_(self.psi.bias)
            if self.mode == "spatial_channel":
                ch_hidden = max(8, skip_channels // 8)
                self.channel_mlp = nn.Sequential(
                    nn.Conv3d(skip_channels, ch_hidden, 1), nn.SiLU(),
                    nn.Conv3d(ch_hidden, skip_channels, 1)
                )
                nn.init.zeros_(self.channel_mlp[-1].weight)
                nn.init.zeros_(self.channel_mlp[-1].bias)

        def forward(self, skip, decoder, known_mask):
            if skip.shape[-3:] != decoder.shape[-3:]:
                raise ValueError("Skip and decoder spatial sizes must match")
            if known_mask is None:
                raise ValueError("Mask-guided gate requires known_mask")
            if known_mask.ndim == 4:
                known_mask = known_mask.unsqueeze(1)
            missing = F.interpolate(
                (1.0 - known_mask).to(device=skip.device, dtype=skip.dtype),
                size=skip.shape[-3:], mode="trilinear", align_corners=False)
            logits = self.psi(F.silu(
                self.skip_projection(skip) +
                self.decoder_projection(decoder) +
                self.mask_projection(missing)
            ))
            attention = 1.0 + self.strength * torch.tanh(logits)
            if self.mode == "spatial_channel":
                channel_logits = self.channel_mlp(F.adaptive_avg_pool3d(skip, 1))
                channel_gate = 1.0 + self.strength * torch.tanh(channel_logits)
                attention = attention * channel_gate
            return skip * attention


    class AttentionBlock(nn.Module):
        def __init__(self, channels, num_heads=4, mode="window", window_size=4,
                     bottleneck=False):
            super().__init__()
            self.mode = mode
            if mode == "none":
                return
            self.window_size = int(window_size)
            self.channels = int(channels)
            self.num_heads = int(num_heads)
            self.global_attention = mode == "hybrid" and bool(bottleneck)
            if channels % num_heads:
                raise ValueError("Attention channels must be divisible by heads")
            self.head_dim = channels // num_heads
            self.norm = nn.GroupNorm(get_safe_groups(channels), channels)
            if mode == "cbam":
                hidden = max(8, channels // 8)
                self.channel_mlp = nn.Sequential(
                    nn.Conv3d(channels, hidden, 1), nn.SiLU(),
                    nn.Conv3d(hidden, channels, 1),
                )
                self.spatial_conv = nn.Conv3d(2, 1, 5, padding=2)
            else:
                self.qkv = nn.Conv3d(channels, channels * 3, 1)
                self.proj = nn.Conv3d(channels, channels, 1)

        def forward(self, x):
            if self.mode == "none":
                return x
            B, C, D, H, W = x.shape
            normed = self.norm(x)
            if self.mode == "cbam":
                avg = self.channel_mlp(F.adaptive_avg_pool3d(normed, 1))
                mx = self.channel_mlp(F.adaptive_max_pool3d(normed, 1))
                channel = torch.sigmoid(avg + mx)
                activated = normed * channel
                spatial_input = torch.cat((activated.mean(1, keepdim=True),
                                           activated.amax(1, keepdim=True)), dim=1)
                spatial = torch.sigmoid(self.spatial_conv(spatial_input))
                return x + 0.1 * (activated * spatial)

            if self.global_attention:
                source = normed
                q, k, v = self.qkv(source).chunk(3, dim=1)
                n = D * H * W
                def reshape_global(y):
                    return y.reshape(B, self.num_heads, self.head_dim, n).transpose(-2, -1)
                q, k, v = map(reshape_global, (q, k, v))
                y = F.scaled_dot_product_attention(q, k, v,
                                                   dropout_p=0.0, is_causal=False)
                y = y.transpose(-2, -1).reshape(B, C, D, H, W)
                return x + 0.1 * self.proj(y)

            w = self.window_size
            pd, ph, pw = (-D) % w, (-H) % w, (-W) % w
            source = F.pad(normed, (0, pw, 0, ph, 0, pd))
            d, h, ww = source.shape[-3:]
            nD, nH, nW = d // w, h // w, ww // w
            qkv = self.qkv(source)
            qkv = qkv.view(B, 3, self.num_heads, self.head_dim,
                           nD, w, nH, w, nW, w)
            qkv = qkv.permute(0, 4, 6, 8, 1, 2, 5, 7, 9, 3).contiguous()
            # [B,nD,nH,nW,3,heads,w,w,w,head_dim]
            qkv = qkv.reshape(B * nD * nH * nW, 3,
                              self.num_heads, w**3, self.head_dim)
            q, k, v = qkv.unbind(dim=1)            
            key_mask = None
            if pd or ph or pw:
                valid = torch.ones((1, 1, D, H, W),
                                   dtype=torch.bool, device=x.device)
                valid = F.pad(valid, (0, pw, 0, ph, 0, pd), value=False)
                valid = valid.expand(B, -1, -1, -1, -1)
                valid = valid.view(B, 1, nD, w, nH, w, nW, w)
                valid = valid.permute(0, 2, 4, 6, 1, 3, 5, 7).contiguous()
                key_mask = valid.reshape(B * nD * nH * nW, 1, 1, w ** 3)
            y = F.scaled_dot_product_attention(q, k, v,
                                               attn_mask=key_mask,
                                               dropout_p=0.0, is_causal=False)
            y = y.reshape(B, nD, nH, nW, self.num_heads,
                          w, w, w, self.head_dim)
            y = y.permute(0, 4, 8, 1, 5, 2, 6, 3, 7).contiguous()
            y = y.reshape(B, C, d, h, ww)[:, :, :D, :H, :W]
            return x + 0.1 * self.proj(y)


    class SinusoidalPositionEmbeddings(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.dim = dim

        def forward(self, t):
            device = t.device
            half_dim = self.dim // 2
            emb = math.log(10000) / (half_dim - 1)
            emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
            emb = t[:, None] * emb[None, :]
            emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
            return emb


    class SpatialEmbedding(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.mlp = nn.Sequential(
                nn.Linear(3, dim),
                nn.SiLU(),
                nn.Linear(dim, dim)
            )

        def forward(self, coords):
            # coords: (B, 3) -> (z, y, x)
            return self.mlp(coords)


    class MaskEmbedding(nn.Module):
        def __init__(self, dim):
            super().__init__()

            self.mlp = nn.Sequential(
                nn.Linear(6, dim),
                nn.SiLU(),
                nn.Linear(dim, dim)
            )

        def forward(self, mask_info):
            return self.mlp(mask_info)


    class DiffusionR2UPlusPlus(nn.Module):
        def __init__(self, image_channels=1, mask_channels=1, base=base_channel_number,
                     use_interp_prior=USE_INTERP_PRIOR,
                     use_mask_guided_skip=USE_MASK_GUIDED_SKIP,
                     skip_gate_strength=SKIP_GATE_STRENGTH):
            super().__init__()

            self.use_interp_prior = use_interp_prior
            self.use_mask_guided_skip = use_mask_guided_skip

            in_ch = (
                image_channels * (2 + int(use_interp_prior))
                + mask_channels
            )
            time_dim = base * 4

            # Time embedding (unchanged)
            self.time_mlp = nn.Sequential(
                SinusoidalPositionEmbeddings(base),
                nn.Linear(base, time_dim),
                nn.SiLU(),
                nn.Linear(time_dim, time_dim),
            )

            self.spatial_mlp = SpatialEmbedding(time_dim)
            self.mask_mlp = MaskEmbedding(time_dim)

            # Initial convolution
            self.init = nn.Conv3d(in_ch, base, 3, padding=1)

            # Encoder (Down)
            self.down1 = RecurrentResidualBlock(base, base*2, time_dim, downsample=True)
            self.down2 = RecurrentResidualBlock(base*2, base*4, time_dim, downsample=True)
            self.down2_attn = AttentionBlock(
                base*4, ATTENTION_HEADS, ATTENTION_MODE, ATTENTION_WINDOW_SIZE)
            self.down3 = RecurrentResidualBlock(base*4, base*8, time_dim, downsample=True)

            # Bottleneck
            self.mid1 = RecurrentResidualBlock(base*8, base*8, time_dim)
            self.attn = AttentionBlock(
                base*8, ATTENTION_HEADS, ATTENTION_MODE, ATTENTION_WINDOW_SIZE,
                bottleneck=True)
            self.attn2 = AttentionBlock(
                base*8, ATTENTION_HEADS, ATTENTION_MODE, ATTENTION_WINDOW_SIZE,
                bottleneck=True)

            self.mid2 = RecurrentResidualBlock(base*8, base*8, time_dim)

            # Dense Skip Connections
            self.skip1 = DenseSkipConnection(base*2)
            self.skip2 = DenseSkipConnection(base*4)

            # Upsampling layers
            self.up_sample1 = UpSample3D(base*8, base*8)
            self.up_sample2 = UpSample3D(base*4, base*4)
            self.up_sample3 = UpSample3D(base*2, base*2)

            # Decoder (Up) with RRCB
            self.up1 = RecurrentResidualBlock(base*8 + base*4, base*4, time_dim)
            self.up1_attn = AttentionBlock(
                base*4, ATTENTION_HEADS, ATTENTION_MODE, ATTENTION_WINDOW_SIZE)
            self.up2 = RecurrentResidualBlock(base*4 + base*2, base*2, time_dim)
            self.up3 = RecurrentResidualBlock(base*2 + base, base, time_dim)

            # Final convolution
            self.final = nn.Conv3d(base, image_channels, 1)
            if self.use_mask_guided_skip:
                self.gate_skip2 = MaskGuidedSkipGate3D(
                    skip_channels=base*4, decoder_channels=base*8,
                    strength=skip_gate_strength, mode=SKIP_GATE_MODE,
                )
                self.gate_skip1 = MaskGuidedSkipGate3D(
                    skip_channels=base*2, decoder_channels=base*4,
                    strength=skip_gate_strength, mode=SKIP_GATE_MODE,
                )

        def _block(self, layer, x, emb):
            if GRAD_CHECKPOINT and self.training and torch.is_grad_enabled():
                return checkpoint(layer, x, emb, use_reentrant=False)
            return layer(x, emb)

        def forward(self, x, t, *, coords=None, mask=None, mask_info=None,context=None,interpolation_prior=None):
            known_mask = mask
            channels = [
                x,
                context,
                mask
            ]

            if self.use_interp_prior:

                if interpolation_prior is None:
                    raise ValueError(
                        "Interpolation prior is required"
                    )

                channels.append(
                    interpolation_prior.to(
                        device=x.device,
                        dtype=x.dtype
                    )
                )

            x = torch.cat(channels, dim=1)

            t_emb = self.time_mlp(t)

            if coords is not None:
                coords = self.spatial_mlp(coords)
                t_emb = t_emb + coords

            if mask_info is not None:
                mask_emb = self.mask_mlp(mask_info)
                t_emb = t_emb + mask_emb
            # Encoder
            x1 = self.init(x)
            x2 = self._block(self.down1, x1, t_emb)
            x3 = self._block(self.down2, x2, t_emb)
            x3 = self.down2_attn(x3)
            x4 = self._block(self.down3, x3, t_emb)

            # Bottleneck
            x_mid = self._block(self.mid1, x4, t_emb)
            x_mid = self.attn(x_mid)
            x_mid = self.attn2(x_mid)
            x_mid = self._block(self.mid2, x_mid, t_emb)

            # Apply dense skip connections to encoder features
            skip1 = self.skip1(x2)
            skip2 = self.skip2(x3)


            # Decoder



            x = self.up_sample1(x_mid)
            x = crop_to_match(x, skip2)  # Crop to match skip2 (x3)
            if self.use_mask_guided_skip:
                skip2 = self.gate_skip2(skip2, x, known_mask)
            x = torch.cat([x, skip2], dim=1)
            x = self._block(self.up1, x, t_emb)
            x = self.up1_attn(x)


            x = self.up_sample2(x)
            x = crop_to_match(x, skip1)  # Crop to match skip1 (x2)
            if self.use_mask_guided_skip:
                skip1 = self.gate_skip1(skip1, x, known_mask)
            x = torch.cat([x, skip1], dim=1)
            x = self._block(self.up2, x, t_emb)


            x = self.up_sample3(x)
            x = crop_to_match(x, x1)     # Crop to match x1
            x = torch.cat([x, x1], dim=1)
            x = self._block(self.up3, x, t_emb)

            return self.final(x)


    return DiffusionR2UPlusPlus()

# --------------------- V2 configuration and data ----------------------
def env(name, default, cast):
    return cast(os.environ.get('MRI_'+name, str(default)))


def flag(x):
    if str(x) not in ('0','1'): raise ValueError('Boolean options must be 0 or 1')
    return str(x)=='1'


def config():
    c = dict(size=env('BLOCK_SIZE',32,int), base=env('BASE_CHANNELS',24,int),
        batch=env('BATCH_SIZE',4,int), epochs=env('EPOCHS',25,int),
        lr=env('LR',8e-5,float), amp=env('AMP','bf16',str),
        workers=env('NUM_WORKERS',2,int), residual=env('USE_RESIDUAL_DIFFUSION',1,flag),
        prior=env('PRIOR_MODE','multiscale',str), scale=env('RESIDUAL_SCALE',0.25,float),
        high_fraction=env('HIGH_NOISE_FRACTION',0.25,float), high_start=env('HIGH_NOISE_START',75,int),
        mask_min=env('MASK_MIN_SIZE',7,int), mask_max=env('MASK_MAX_SIZE',11,int),
        border=env('MIN_MASK_BORDER',4,int), seed=env('SEED',42,int),
        eval_mask_min=env('EVAL_MASK_MIN_SIZE',7,int), eval_mask_max=env('EVAL_MASK_MAX_SIZE',11,int),
        benchmark_seed=env('BENCHMARK_SEED',2027,int),
        attention=env('ATTENTION_MODE','window',str), window=env('ATTENTION_WINDOW_SIZE',4,int),
        recurrence=env('RECURRENT_STEPS',2,int), skip_depth=env('SKIP_DEPTH',3,int),
        inject=env('RECURRENT_INPUT_INJECTION',0,flag), gates=env('USE_MASK_GUIDED_SKIP',0,flag),
        checkpointing=env('GRAD_CHECKPOINT',0,flag), accum=env('GRAD_ACCUM_STEPS',1,int),
        channels_last=env('CHANNELS_LAST',1,flag), cache_mb=env('CACHE_MB_PER_WORKER',0,int),
        val_samples=env('VAL_SAMPLES',8,int), val_every=env('DDIM_VAL_EVERY',5,int),
        patience=env('EARLY_STOP_PATIENCE',0,int), max_updates=env('MAX_UPDATES',0,int),
        ema=env('EMA_DECAY',0.999,float), snr_gamma=env('SNR_GAMMA',5,float),
        x0_weight=env('X0_LOSS_WEIGHT',0.25,float), l1_weight=env('L1_LOSS_WEIGHT',0.1,float),
        grad_weight=env('GRAD_LOSS_WEIGHT',0,float),
        steps=[int(x) for x in env('DDIM_TIMESTEPS','99,10,0',str).split(',')],
        clip_x0=env('CLIP_X0',0,flag))
    if c['size'] not in (24,32,36,40,48): raise ValueError('Supported block sizes: 24,32,36,40,48')
    if c['base']<8 or c['base']%4: raise ValueError('Base channels must be a multiple of 4, >=8')
    if c['prior'] not in ('none','fixed','multiscale') or (c['residual'] and c['prior']=='none'):
        raise ValueError('Residual diffusion requires fixed or multiscale prior')
    if c['attention'] not in ('none','window','hybrid','cbam'): raise ValueError('Unknown attention mode')
    if not (5<=c['mask_min']<=c['mask_max']<=c['size']-2*c['border'] and c['mask_min']%2==c['mask_max']%2==1 and c['border']>=1): raise ValueError('Mask dimensions must be odd, >=5 and fit the patch/border')
    if not (5<=c['eval_mask_min']<=c['eval_mask_max']<=c['size']-2*c['border'] and c['eval_mask_min']%2==c['eval_mask_max']%2==1): raise ValueError('Evaluation mask dimensions must be odd, >=5 and fit the patch/border')
    if min(c[k] for k in ('batch','epochs','accum','val_samples','val_every','window','skip_depth'))<1 or min(c[k] for k in ('workers','cache_mb','max_updates','patience','recurrence'))<0: raise ValueError('Invalid count')
    if not (0<=c['high_fraction']<=1 and 0<=c['high_start']<100 and 0<c['ema']<1 and c['scale']>0 and c['lr']>0 and c['snr_gamma']>0 and min(c['x0_weight'],c['l1_weight'],c['grad_weight'])>=0): raise ValueError('Invalid training weights')
    if c['amp'] not in ('bf16','off'): raise ValueError('Use MRI_AMP=bf16 or off')
    validate_schedule(c['steps'])
    return c


def validate_schedule(s):
    if len(s)<2 or s[0]!=99 or s[-1]!=0 or any(a<=b for a,b in zip(s,s[1:])): raise ValueError('DDIM schedule must strictly descend from 99 to 0')


def seed_for(seed, subject, size, purpose):
    return int.from_bytes(hashlib.sha256(f'{seed}|{subject}|{size}|{purpose}'.encode()).digest()[:8],'little')%(2**63-1)


def split_dataset(root):
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.utils import shuffle
    paths=sorted(root.rglob('aligned_norm.nii.gz'))
    rel=[p.relative_to(root).as_posix() for p in paths]
    groups=[str(Path(p).parent) for p in rel]
    if len(rel)!=414 or len(set(groups))!=414:
        raise ValueError(f'Expected 414 OASIS subjects, found {len(rel)} files / {len(set(groups))} folders under {root}')
    X,g=shuffle(np.asarray(rel),np.asarray(groups),random_state=42)
    tr,rest=next(GroupShuffleSplit(n_splits=1,train_size=.7,random_state=42).split(X,groups=g))
    va,te=next(GroupShuffleSplit(n_splits=1,train_size=.20/(.20+.10),random_state=42).split(X[rest],groups=g[rest]))
    return {'train':sorted(X[tr].tolist()),'val':sorted(X[rest][va].tolist()),'test':sorted(X[rest][te].tolist())}


def write_json(path, data):
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n'); tmp.replace(path)


def write_csv(path, rows):
    if not rows: return
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    tmp.replace(path)


def save_torch(path, value):
    tmp=path.with_suffix(path.suffix+'.tmp'); torch.save(value,tmp); tmp.replace(path)


class PatchDataset(Dataset):
    def __init__(self, root, subjects, cfg, training, epoch=0):
        self.root,self.subjects,self.c,self.training,self.epoch=root,subjects,cfg,training,epoch
        self.cache=OrderedDict(); self.cache_bytes=0

    def __len__(self): return len(self.subjects)

    def __getitem__(self,i):
        import nibabel as nib
        sub=self.subjects[i]; c=self.c
        if sub in self.cache:
            vol=self.cache.pop(sub); self.cache[sub]=vol
        else:
            data=nib.load(str(self.root/sub)).get_fdata(dtype=np.float32)
            if not np.isfinite(data).all() or data.max()<=data.min(): raise ValueError(f'Invalid MRI: {sub}')
            data=(data-data.min())/(data.max()-data.min()+1e-8)
            vol=(torch.from_numpy(data).permute(2,1,0).contiguous()-.5)/.5
            limit=c['cache_mb']*1024**2; nbytes=vol.numel()*vol.element_size()
            if nbytes<=limit:
                while self.cache and self.cache_bytes+nbytes>limit:
                    _,old=self.cache.popitem(last=False); self.cache_bytes-=old.numel()*old.element_size()
                self.cache[sub]=vol; self.cache_bytes+=nbytes
        seed=seed_for(c['seed'] if self.training else c['benchmark_seed'],sub,c['size'],f'train:{self.epoch}' if self.training else 'patch')
        state=random.getstate(); random.seed(seed)
        try:
            lo,hi=(c['mask_min'],c['mask_max']) if self.training else (c['eval_mask_min'],c['eval_mask_max'])
            shape=tuple(random.randrange(lo,hi+1,2) for _ in range(3))
            block,loc,_,mloc,mask=Masking_function(vol.unsqueeze(0),shape,(c['size'],)*3,device=torch.device('cpu'),min_border=c['border'])
        finally: random.setstate(state)
        coords,info=build_spatial_conditioning(loc,mloc,shape,(c['size'],)*3,tuple(vol.shape),torch.device('cpu'))
        return {'block':block[0].contiguous(),'mask':mask[0].contiguous(),'coords':coords[0],'info':info[0],
                'subject':sub,'patch_center':torch.tensor(loc[0]),'mask_center':torch.tensor(mloc[0]),'mask_shape':torch.tensor(shape),
                'noise_seed':seed_for(c['benchmark_seed'],sub,c['size'],'noise')}


def loader(ds,c,training,device):
    g=torch.Generator().manual_seed(c['seed']+ds.epoch)
    kw=dict(batch_size=c['batch'] if training else 1,shuffle=training,drop_last=False,
            num_workers=c['workers'],pin_memory=device.type=='cuda',generator=g)
    if c['workers']: kw.update(prefetch_factor=1,persistent_workers=False,multiprocessing_context='spawn')
    return DataLoader(ds,**kw)


# ------------------- Mask-only coarse reconstruction -------------------
@torch.no_grad()
def multiscale_prior(block,mask):
    with torch.autocast(device_type=block.device.type,enabled=False):
        mask=mask.float(); observed=torch.where(mask.bool(),block.float(),0.)
        fields=torch.cat([observed,mask],dim=1)
        remainder=torch.ones_like(mask); prior=torch.zeros_like(mask)
        for sigma in (1.,2.,4.,8.):
            radius=min(int(math.ceil(3*sigma)),min(block.shape[-3:])-1)
            axis=torch.arange(-radius,radius+1,device=block.device,dtype=torch.float32)
            kernel=torch.exp(-.5*(axis/sigma).square()); kernel/=kernel.sum()
            sm=fields
            for dim in range(3):
                shape=[1,1,1]; shape[dim]=kernel.numel()
                weight=kernel.reshape(1,1,*shape).repeat(2,1,1,1,1)
                pad=[0,0,0]; pad[dim]=radius
                sm=F.conv3d(sm,weight,padding=tuple(pad),groups=2)
            num,den=sm.chunk(2,dim=1)
            estimate=num/den.clamp_min(1e-6)
            confidence=(den/.10).clamp(0,1) # strong local support -> prefer finer scale
            weight=remainder*confidence
            prior=prior+weight*estimate; remainder=remainder*(1-confidence)
        mean=observed.sum((2,3,4),keepdim=True)/mask.sum((2,3,4),keepdim=True).clamp_min(1)
        prior=prior+remainder*mean
        return torch.where(mask.bool(),observed,prior.clamp(-1,1))


def prior_for(block,mask,c):
    if c['prior']=='none': return torch.where(mask.bool(),block,0.)
    if c['prior']=='fixed': return make_interpolation_prior(block.detach().float().cpu(),mask.detach().float().cpu()).to(block.device)
    return multiscale_prior(block,mask)


def prepare(batch,c,device):
    block=batch['block'].to(device,non_blocking=True).float(); mask=batch['mask'].to(device,non_blocking=True).float()
    p=prior_for(block,mask,c)
    if c['channels_last']:
        block=block.contiguous(memory_format=torch.channels_last_3d); mask=mask.contiguous(memory_format=torch.channels_last_3d); p=p.contiguous(memory_format=torch.channels_last_3d)
    return block,mask,p,batch['coords'].to(device),batch['info'].to(device)


def masked_mean(x,mask):
    miss=1-mask
    return (x*miss).flatten(1).sum(1)/miss.flatten(1).sum(1).clamp_min(1)


def clean_target(block,mask,p,c):
    # Known residual is exactly zero; intensity mode retains original context.
    return (block-p)*(1-mask)/c['scale'] if c['residual'] else block


def project_state(x,block,mask,c):
    return torch.where(mask.bool(),torch.zeros_like(block) if c['residual'] else block,x)


def image_from_state(x,block,mask,p,c):
    return torch.where(mask.bool(),block,p+c['scale']*x if c['residual'] else x)


def alpha_at(alpha,t): return alpha[t].reshape(-1,1,1,1,1)


def predict(model,x,t,block,mask,p,coords,info,c):
    enabled=x.device.type=='cuda' and c['amp']=='bf16'
    with torch.autocast(device_type=x.device.type,dtype=torch.bfloat16,enabled=enabled):
        v=model(x,t,coords=coords,mask=mask,mask_info=info,context=block*mask,interpolation_prior=p if c['prior']!='none' else None)
    return v.float() # diffusion arithmetic always FP32


def sample_t(b,device,c):
    t=torch.randint(100,(b,),device=device)
    return torch.where(torch.rand(b,device=device)<c['high_fraction'],torch.randint(c['high_start'],100,(b,),device=device),t)


def gradient_error(pred,gt,mask):
    vals=[]
    for d in (2,3,4):
        # Include edges crossing the mask boundary.
        a=mask.narrow(d,0,mask.shape[d]-1); b=mask.narrow(d,1,mask.shape[d]-1)
        vals.append(masked_mean((pred.diff(dim=d)-gt.diff(dim=d)).abs(),a*b))
    return sum(vals)/3


def loss_fn(model,prepared,alpha,c,t=None,noise=None):
    block,mask,p,coords,info=prepared; b=block.shape[0]
    t=sample_t(b,block.device,c) if t is None else t
    noise=torch.randn_like(block) if noise is None else noise
    y=clean_target(block,mask,p,c); a=alpha_at(alpha,t); sa=a.sqrt(); so=(1-a).sqrt()
    xt=project_state(sa*y+so*noise,block,mask,c)
    target=sa*noise-so*y
    v=predict(model,xt,t,block,mask,p,coords,info,c)
    yhat=sa*xt-so*v
    pred=image_from_state(yhat,block,mask,p,c)
    snr=(a/(1-a).clamp_min(1e-8)).flatten()
    weight=snr.clamp(max=c['snr_gamma'])/(snr+1)
    loss=weight*masked_mean((v-target).square(),mask)+c['x0_weight']*masked_mean((pred-block).square(),mask)+c['l1_weight']*masked_mean((pred-block).abs(),mask)
    if c['grad_weight']: loss=loss+c['grad_weight']*gradient_error(pred,block,mask)
    return loss.mean(),pred,masked_mean(y.square(),mask).mean().sqrt().detach()


@torch.no_grad()
def ddim(model,prepared,alpha,c,noise,steps=None,trace=False):
    block,mask,p,coords,info=prepared; steps=c['steps'] if steps is None else steps
    x=project_state(noise,block,mask,c); records=[]
    for i,t0 in enumerate(steps):
        t=torch.full((block.shape[0],),t0,dtype=torch.long,device=block.device)
        a=alpha_at(alpha,t); sa=a.sqrt(); so=(1-a).sqrt()
        v=predict(model,x,t,block,mask,p,coords,info,c)
        yhat=sa*x-so*v; eps=so*x+sa*v
        if c['clip_x0']:
            image=image_from_state(yhat,block,mask,p,c).clamp(-1,1)
            yhat=clean_target(image,mask,p,c)
            eps=(x-sa*yhat)/so.clamp_min(1e-8) # consistent epsilon after clipping
        if trace:
            records.append((t0,image_from_state(yhat,block,mask,p,c)))
        ap=alpha[steps[i+1]] if i+1<len(steps) else torch.ones((),device=block.device)
        x=project_state(ap.sqrt()*yhat+(1-ap).clamp_min(0).sqrt()*eps,block,mask,c)
    return image_from_state(x,block,mask,p,c),records


def psnr_vec(block,pred,mask):
    return 10*torch.log10(1/masked_mean(((block-pred)/2).square(),mask).clamp_min(1e-10))


def ssim_metric(block,pred,mask):
    # Same MONAI loss/window as the original evaluator when installed.
    from monai.losses import SSIMLoss
    ssim=SSIMLoss(spatial_dims=3,data_range=1.0,win_size=5).to(block.device)
    vals=[]
    for i in range(block.shape[0]):
        xyz=(mask[i,0]<.5).nonzero(); lo=xyz.min(0).values.tolist(); hi=(xyz.max(0).values+1).tolist()
        sl=(slice(i,i+1),slice(None),*(slice(a,b) for a,b in zip(lo,hi)))
        vals.append(float(1-ssim((pred[sl].float()+1)/2,(block[sl].float()+1)/2)))
    return sum(vals)/len(vals)


def quality(block,pred,mask):
    if not torch.isfinite(pred).all(): raise RuntimeError('Nonfinite reconstruction')
    return dict(psnr_db=float(psnr_vec(block,pred,mask).mean()),ssim=ssim_metric(block,pred,mask),
        mae_01=float(masked_mean(((block-pred)/2).abs(),mask).mean()),
        rmse_01=float(masked_mean(((block-pred)/2).square(),mask).sqrt().mean()),
        known_max_abs_error=float((block-pred)[mask.bool()].abs().max()),
        out_of_range_fraction=float(masked_mean(((pred<-1)|(pred>1)).float(),mask).mean()))


def sync(device):
    if device.type=='cuda': torch.cuda.synchronize(device)


def preview(path,block,mask,p,pred,center):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    z=int(center); gt=block[0,0,z].cpu().numpy(); m=mask[0,0,z].cpu().numpy(); pr=p[0,0,z].cpu().numpy(); x=pred[0,0,z].cpu().numpy()
    fig,axs=plt.subplots(1,5,figsize=(13,3),constrained_layout=True)
    for ax,im,title in zip(axs,[gt,gt*m,pr,x,np.abs(gt-x)*(1-m)/2],['Ground truth','Masked input','Coarse prior','DDIM reconstruction','Absolute error']):
        ax.imshow(im,cmap='magma' if title=='Absolute error' else 'gray',vmin=0 if title=='Absolute error' else -1,vmax=1); ax.set_title(title); ax.axis('off')
    fig.savefig(path,dpi=120); plt.close(fig)


@torch.no_grad()
def validate(model,cases,alpha,c,device,full=False,out=None,trace=False):
    model.eval(); losses=[]; one_psnr=[]; one_ssim=[]; rows=[]; traces=[]
    for batch in cases:
        prepared=prepare(batch,c,device); block,mask,p,_,_=prepared
        g=torch.Generator().manual_seed(int(batch['noise_seed'][0])); noise=torch.randn(block.shape,generator=g).to(device)
        t=torch.randint(100,(1,),generator=g).to(device)
        loss,pred,_=loss_fn(model,prepared,alpha,c,t,noise); losses.append(float(loss)); one_psnr.append(float(psnr_vec(block,pred,mask).mean())); one_ssim.append(ssim_metric(block,pred,mask))
        if full:
            sync(device); start=time.perf_counter(); rec,states=ddim(model,prepared,alpha,c,noise,trace=trace); sync(device)
            row=dict(subject=batch['subject'][0],patch_center=batch['patch_center'][0].tolist(),mask_center=batch['mask_center'][0].tolist(),mask_shape=batch['mask_shape'][0].tolist(),noise_seed=int(batch['noise_seed'][0]),seconds=time.perf_counter()-start)
            row.update(quality(block,rec,mask)); row['prior_psnr_db']=float(psnr_vec(block,p,mask).mean()); row['prior_ssim']=ssim_metric(block,p,mask); rows.append(row)
            for tt,im in states:
                # Teacher forced with the same fixed noise and same timestep.
                tv=torch.full((1,),tt,device=device,dtype=torch.long); aa=alpha_at(alpha,tv); y=clean_target(block,mask,p,c)
                xt=project_state(aa.sqrt()*y+(1-aa).sqrt()*noise,block,mask,c)
                vv=predict(model,xt,tv,block,mask,p,prepared[3],prepared[4],c)
                teacher=image_from_state(aa.sqrt()*xt-(1-aa).sqrt()*vv,block,mask,p,c)
                traces.append(dict(subject=row['subject'],timestep=tt,free_psnr_db=float(psnr_vec(block,im,mask).mean()),teacher_psnr_db=float(psnr_vec(block,teacher,mask).mean())))
            if len(rows)==1 and out: preview(out/'sample_000_comparison.png',block,mask,p,rec,row['mask_center'][0])
    result=dict(val_loss=float(np.mean(losses)),val_psnr_db=float(np.mean(one_psnr)),val_ssim=float(np.mean(one_ssim)))
    if full:
        result.update(ddim_psnr_db=float(np.mean([r['psnr_db'] for r in rows])),ddim_ssim=float(np.mean([r['ssim'] for r in rows])),prior_psnr_db=float(np.mean([r['prior_psnr_db'] for r in rows])),prior_ssim=float(np.mean([r['prior_ssim'] for r in rows])))
        if out:
            write_csv(out/'eval_metrics.csv',rows); write_json(out/'eval_summary.json',dict(result,samples=len(rows),timesteps=c['steps'],split='val'))
            if traces: write_csv(out/'diffusion_trace.csv',traces)
    return result

# ----------------------- Training and diagnostics ----------------------
@torch.no_grad()
def ema_update(ema,model,decay):
    for dst,src in zip(ema.parameters(),model.parameters()): dst.lerp_(src.detach(),1-decay)
    for dst,src in zip(ema.buffers(),model.buffers()): dst.copy_(src)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed%(2**32)); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def plot_history(out,history):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for filename,keys,label in [('loss_curve.png',('train_loss','val_loss'),'Loss'),('PSNR_curve.png',('train_psnr_db','val_psnr_db','ddim_psnr_db','prior_psnr_db'),'PSNR (dB)'),('SSIM_curve.png',('val_ssim','ddim_ssim','prior_ssim'),'SSIM')]:
        fig,ax=plt.subplots(figsize=(8,4),constrained_layout=True)
        for k in keys:
            points=[(r['epoch'],r[k]) for r in history if r.get(k) is not None]
            if points: ax.plot(*zip(*points),marker='.' if k.startswith(('ddim','prior')) else None,label=k)
        ax.set(xlabel='Epoch',ylabel=label); ax.legend(); ax.grid(alpha=.2); fig.savefig(out/filename,dpi=120); plt.close(fig)


def make_model(c,device):
    model=build_model(c).to(device)
    if c['channels_last']: model=model.to(memory_format=torch.channels_last_3d)
    return model


def memory_report(device):
    if device.type!='cuda': return 'CPU'
    g=1024**3
    return f'allocated={torch.cuda.memory_allocated(device)/g:.2f} GiB reserved={torch.cuda.memory_reserved(device)/g:.2f} GiB peak_allocated={torch.cuda.max_memory_allocated(device)/g:.2f} GiB peak_reserved={torch.cuda.max_memory_reserved(device)/g:.2f} GiB'


def benchmark(model,ds,alpha,c,device,n):
    opt=torch.optim.AdamW(model.parameters(),lr=c['lr']); model.train(); times=[]; counts=[]
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
    it=iter(loader(ds,c,True,device))
    for k in range(n):
        sync(device); start=time.perf_counter()
        try: batch=next(it)
        except StopIteration: it=iter(loader(ds,c,True,device)); batch=next(it)
        prepared=prepare(batch,c,device); opt.zero_grad(set_to_none=True)
        loss,_,rms=loss_fn(model,prepared,alpha,c)
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite benchmark loss')
        loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True); opt.step(); sync(device)
        sec=time.perf_counter()-start; count=len(batch['subject']); times.append(sec); counts.append(count)
        print(f'Benchmark {k+1}/{n}: loss={float(loss):.5f}, target_rms={float(rms):.4f}, {sec:.2f}s, {count/sec:.2f} patches/s | {memory_report(device)}',flush=True)
    start=1 if n>1 else 0; rate=sum(counts[start:])/sum(times[start:]); print(f'Steady estimate (excluding first iteration if possible): {rate:.2f} patches/s; ~{len(ds)/rate:.1f}s/epoch before validation/checkpoint overhead. Benchmark uses one update per batch; no checkpoints written.')


def self_test():
    """CPU tests with synthetic tensors; no NIfTI or MONAI required."""
    torch.set_num_threads(2); seed_all(42)
    base=config(); base.update(base=8,amp='off',channels_last=False,recurrence=1,skip_depth=1,checkpointing=False)
    alpha=torch.cumprod(1-cosine_beta_schedule(100),0)
    for size in (24,32,36,40,48):
        c=dict(base,size=size); x=torch.rand(1,1,size,size,size)*2-1; m=torch.ones_like(x); m[:,:,8:15,8:15,8:15]=0
        p=multiscale_prior(x,m); changed=torch.where(m.bool(),x,torch.rand_like(x)*100)
        assert torch.equal(p,multiscale_prior(changed,m)), 'Ground truth leaked into prior'
        assert torch.equal(p[m.bool()],x[m.bool()]); assert torch.isfinite(p).all()
        coords=torch.zeros(1,3); info=torch.zeros(1,6); data=(x,m,p,coords,info)
        model=make_model(c,torch.device('cpu')); model.eval()
        with torch.no_grad():
            noise=torch.randn_like(x); pred,trace=ddim(model,data,alpha,c,noise,trace=True)
            assert pred.shape==x.shape and len(trace)==len(c['steps']) and torch.isfinite(pred).all()
            assert torch.equal(pred[m.bool()],x[m.bool()])
        if size==32:
            model.train(); loss,_,_=loss_fn(model,data,alpha,c); loss.backward()
            assert torch.isfinite(loss) and all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None)
            opt=torch.optim.AdamW(model.parameters(),lr=1e-4); opt.step(); ema=copy.deepcopy(model); ema_update(ema,model,.999)
            restored=make_model(c,torch.device('cpu')); restored.load_state_dict(model.state_dict(),strict=True)
            y=clean_target(x,m,p,c); assert torch.allclose(image_from_state(y,x,m,p,c),x,atol=2e-7)
            assert torch.count_nonzero(project_state(noise,x,m,c)[m.bool()])==0
            other=dict(c,residual=False,checkpointing=True,channels_last=True,inject=True,gates=True)
            mod=make_model(other,torch.device('cpu')); mod.train(); ll,_,_=loss_fn(mod,data,alpha,other); ll.backward(); assert torch.isfinite(ll)
            assert torch.equal(project_state(noise,x,m,other)[m.bool()],x[m.bool()])
        print(f'Synthetic CPU test passed: {size}³; shape, finite output, prior leakage test and known-region preservation',flush=True)
    assert torch.equal(make_interpolation_prior(x,m),make_interpolation_prior(torch.where(m.bool(),x,torch.rand_like(x)*100),m))
    print('PASS: training/backward, optimizer, EMA, strict state loading, checkpointed intensity control, fixed prior, 24–48³ residual inference. No real MRI or ROCm tested.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark',type=int,default=0,metavar='BATCHES',help='Real-data training throughput test only; no checkpoint writes')
    parser.add_argument('--self-test',action='store_true',help='Run synthetic CPU tests')
    parser.add_argument('--resume',action='store_true',help='Resume last completed epoch with identical configuration')
    parser.add_argument('--evaluate-only',action='store_true',help='Evaluate a trained V2 EMA checkpoint with optional alternative timesteps')
    parser.add_argument('--weights',choices=['best','final'],default='best')
    parser.add_argument('--trace',action='store_true',help='Record free-running vs teacher-forced predictions during final evaluation')
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    args=parser.parse_args()
    if args.self_test: self_test(); return
    if sum([args.benchmark>0,args.resume,args.evaluate_only])>1 or args.benchmark<0: parser.error('Choose only one of --benchmark, --resume, --evaluate-only')
    c=config(); device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('ROCm GPU unavailable; use --device cpu only for debugging')
    root=Path(os.environ.get('MRI_DATA_DIR',str(Path.home()/'Desktop/MRI/Neurite-OASIS'))).expanduser().resolve()
    out_root=Path(os.environ.get('MRI_RUNS_DIR',str(Path.cwd()/'runs_v2'))).expanduser()
    name=os.environ.get('MRI_EXP_NAME','v2_local_32')
    if not name or Path(name).name!=name or name in ('.','..'): raise ValueError('MRI_EXP_NAME must be a simple directory name')
    out=out_root/name
    if args.evaluate_only:
        saved=json.loads((out/'experiment_config.json').read_text()); c=saved['config'].copy()
        # Only inference settings can be overridden; preserve trained architecture.
        if 'MRI_DDIM_TIMESTEPS' in os.environ: c['steps']=[int(t) for t in os.environ['MRI_DDIM_TIMESTEPS'].split(',')]; validate_schedule(c['steps'])
        if 'MRI_AMP' in os.environ: c['amp']=os.environ['MRI_AMP']
        if 'MRI_VAL_SAMPLES' in os.environ: c['val_samples']=int(os.environ['MRI_VAL_SAMPLES'])
        if 'MRI_CLIP_X0' in os.environ: c['clip_x0']=flag(os.environ['MRI_CLIP_X0'])
    if device.type=='cpu': c['amp']='off'; torch.set_num_threads(min(4,os.cpu_count() or 1))
    if c['amp'] not in ('bf16','off'): raise ValueError('Use MRI_AMP=bf16 or off')
    if device.type=='cuda' and c['amp']=='bf16' and not torch.cuda.is_bf16_supported(): raise RuntimeError('BF16 not supported by this PyTorch/device; set MRI_AMP=off')
    seed_all(c['seed']); torch.set_float32_matmul_precision('highest')
    split=split_dataset(root)
    if {k:len(v) for k,v in split.items()}!={'train':289,'val':83,'test':42}: raise RuntimeError('Unexpected subject split')
    if not 1<=c['val_samples']<=len(split['val']): raise ValueError('MRI_VAL_SAMPLES must be 1..83')
    if args.evaluate_only or args.resume:
        if json.loads((out/'split_manifest.json').read_text())!=split: raise RuntimeError('Dataset split differs from recorded manifest')
    elif not args.benchmark and out.exists(): raise FileExistsError(f'{out} exists. Choose a new MRI_EXP_NAME or use --resume.')
    model=make_model(c,device); alpha=torch.cumprod(1-cosine_beta_schedule(100).to(device),dim=0)
    param_count=sum(p.numel() for p in model.parameters()); print(f'R2U++ V2 | device={device} | {torch.cuda.get_device_name(0) if device.type=="cuda" else "CPU"} | parameters={param_count:,}\n{json.dumps(c,indent=2)}\nSplit: 289 train / 83 val / 42 reserved test',flush=True)
    train_ds=PatchDataset(root,split['train'],c,True)
    if args.benchmark:
        benchmark(model,train_ds,alpha,c,device,args.benchmark); return
    from monai.losses import SSIMLoss  # required for matching historical SSIM definition
    val_subjects=split['val'].copy(); random.Random(c['benchmark_seed']).shuffle(val_subjects); val_subjects=val_subjects[:c['val_samples']]
    val_ds=PatchDataset(root,val_subjects,c,False)
    print(f'Preparing {len(val_ds)} fixed validation patches (CPU, no held-out test data)',flush=True)
    val_cases=list(loader(val_ds,c,False,device)); manifest=[]
    for b in val_cases:
        h=hashlib.sha256(b['block'].contiguous().numpy().tobytes()+b['mask'].bool().contiguous().numpy().tobytes()).hexdigest()
        manifest.append(dict(subject=b['subject'][0],patch_center=b['patch_center'][0].tolist(),mask_center=b['mask_center'][0].tolist(),mask_shape=b['mask_shape'][0].tolist(),noise_seed=int(b['noise_seed'][0]),patch_mask_sha256=h))
    if args.evaluate_only:
        original=json.loads((out/'validation_manifest.json').read_text())
        common=min(len(original),len(manifest))
        if original[:common]!=manifest[:common]: raise RuntimeError('Original validation inputs changed since training')
        model.load_state_dict(torch.load(out/f'ema_{args.weights}.pt',map_location='cpu',weights_only=True),strict=True)
        dest=out/('eval_'+args.weights+'_'+hashlib.sha256(json.dumps([c['steps'],c['amp'],c['val_samples'],c['clip_x0'],args.trace]).encode()).hexdigest()[:12]); dest.mkdir(exist_ok=False)
        write_json(dest/'evaluation_settings.json',c); write_json(dest/'validation_manifest.json',manifest)
        res=validate(model,val_cases,alpha,c,device,full=True,out=dest,trace=args.trace); print(json.dumps(res,indent=2)); return
    meta=dict(version='R2U++ Residual Diffusion V2',config=c,parameters=param_count,data_dir=str(root),diffusion_timesteps=100)
    if not args.resume:
        out.mkdir(parents=True,exist_ok=False); (out/'source_model.py').write_bytes(Path(__file__).read_bytes()); write_json(out/'experiment_config.json',meta); write_json(out/'split_manifest.json',split); write_json(out/'validation_manifest.json',manifest)
    else:
        if json.loads((out/'experiment_config.json').read_text())!=meta or json.loads((out/'validation_manifest.json').read_text())!=manifest: raise RuntimeError('Resume requires the same configuration, dataset and validation patches')
    ema=copy.deepcopy(model).eval().requires_grad_(False); opt=torch.optim.AdamW(model.parameters(),lr=c['lr'])
    updates_per_epoch=math.ceil(math.ceil(len(train_ds)/c['batch'])/c['accum'])
    total_updates=min(c['epochs']*updates_per_epoch,c['max_updates']) if c['max_updates'] else c['epochs']*updates_per_epoch
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=total_updates,eta_min=min(1e-6,c['lr']))
    start_epoch=1; update=0; history=[]; best=-float('inf'); best_epoch=0; bad=0
    if args.resume:
        ck=torch.load(out/'mri_last.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(ck['model'],strict=True); ema.load_state_dict(ck['ema'],strict=True); opt.load_state_dict(ck['optimizer']); sched.load_state_dict(ck['scheduler']); start_epoch=ck['epoch']+1; update=ck['updates']; history=ck['history']; best=ck['best_psnr']; best_epoch=ck['best_epoch']; bad=ck['bad']; best_state=ck['best_ema']; del ck
        save_torch(out/'ema_best.pt',best_state)
    else: best_state={k:v.detach().cpu().clone() for k,v in ema.state_dict().items()}
    print(f'Planned optimizer updates: {total_updates}; {updates_per_epoch}/epoch; effective nominal batch={c["batch"]*c["accum"]}',flush=True)
    (out/'run_status.txt').write_text('RUNNING\n')
    try:
        for epoch in range(start_epoch,c['epochs']+1):
            if update>=total_updates or (c['patience'] and bad>=c['patience']): break
            seed_all(c['seed']+epoch); train_ds.epoch=epoch; model.train(); opt.zero_grad(set_to_none=True)
            if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
            t0=time.perf_counter(); sums=dict(loss=0.,psnr=0.,rms=0.); seen=0; pending=0
            dl=loader(train_ds,c,True,device)
            for j,batch in enumerate(dl,1):
                prepared=prepare(batch,c,device); block,mask,*_=prepared; b=block.shape[0]
                loss,pred,rms=loss_fn(model,prepared,alpha,c)
                if not torch.isfinite(loss): raise RuntimeError(f'Nonfinite loss epoch={epoch} batch={j}')
                (loss*b).backward(); pending+=b
                sums['loss']+=float(loss.detach())*b; sums['psnr']+=float(psnr_vec(block,pred.detach(),mask).sum()); sums['rms']+=float(rms)*b; seen+=b
                if j%c['accum']==0 or j==len(dl):
                    for param in model.parameters():
                        if param.grad is not None: param.grad.div_(pending)
                    nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True); opt.step(); sched.step(); update+=1
                    ema_update(ema,model,c['ema']); opt.zero_grad(set_to_none=True); pending=0
                if j==1 or j%10==0 or j==len(dl): print(f'Epoch {epoch}/{c["epochs"]} batch {j}/{len(dl)} updates={update} loss={sums["loss"]/seen:.5f} target_rms={sums["rms"]/seen:.3f} | {memory_report(device)}',flush=True)
                if update>=total_updates: break
            sync(device); train_seconds=time.perf_counter()-t0
            full=epoch==1 or epoch%c['val_every']==0 or epoch==c['epochs'] or update>=total_updates
            eval_dir=None
            if full: eval_dir=out/f'validation_epoch_{epoch:04d}'; eval_dir.mkdir(exist_ok=True)
            val=validate(ema,val_cases,alpha,c,device,full=full,out=eval_dir)
            row=dict(epoch=epoch,optimizer_updates=update,patches=seen,train_seconds=train_seconds,patches_per_second=seen/train_seconds,lr=opt.param_groups[0]['lr'],train_loss=sums['loss']/seen,train_psnr_db=sums['psnr']/seen,target_rms=sums['rms']/seen,val_loss=val['val_loss'],val_psnr_db=val['val_psnr_db'],val_ssim=val['val_ssim'],ddim_psnr_db=val.get('ddim_psnr_db'),ddim_ssim=val.get('ddim_ssim'),prior_psnr_db=val.get('prior_psnr_db'),prior_ssim=val.get('prior_ssim'))
            history.append(row)
            if full:
                if val['ddim_psnr_db']>best:
                    best=val['ddim_psnr_db']; best_epoch=epoch; bad=0; best_state={k:v.detach().cpu().clone() for k,v in ema.state_dict().items()}
                else: bad+=1
            save_torch(out/'mri_last.pt',dict(model=model.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),epoch=epoch,updates=update,history=history,best_psnr=best,best_epoch=best_epoch,best_ema=best_state,bad=bad))
            save_torch(out/'ema_best.pt',best_state); write_csv(out/'epoch_history.csv',history)
            print(f'Epoch {epoch} complete in {train_seconds:.1f}s | {json.dumps(row)} | best DDIM PSNR={best:.3f} epoch={best_epoch}',flush=True)
            if c['patience'] and bad>=c['patience']: print('Early stop: no DDIM PSNR improvement'); break
        save_torch(out/'ema_final.pt',ema.state_dict()); ema.load_state_dict(best_state,strict=True)
        result=validate(ema,val_cases,alpha,c,device,full=True,out=out,trace=args.trace)
        write_json(out/'eval_summary.json',dict(result,samples=len(val_cases),split='val',timesteps=c['steps'],weights='ema_best',best_epoch=best_epoch,optimizer_updates=update)); write_csv(out/'epoch_history.csv',history); plot_history(out,history)
        (out/'run_status.txt').write_text('SUCCESS\n'); print(f'Finished: {out}\n{json.dumps(result,indent=2)}',flush=True)
    except KeyboardInterrupt:
        (out/'run_status.txt').write_text('INTERRUPTED — resume last complete epoch\n'); print('Interrupted. Last fully completed epoch is in mri_last.pt (if one completed).',flush=True); raise
    except Exception:
        (out/'run_status.txt').write_text('FAILED — see terminal log\n'); raise


if __name__=='__main__': main()
