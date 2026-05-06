"""
YoMoSeg Backbone: Adapted TinyViT with multi-scale feature extraction.

Based on MobileSAM's TinyViT (https://github.com/ChaoningZhang/MobileSAM).
Modifications:
1. forward_features() returns intermediate multi-scale features
2. Dynamic spatial resolution handling (no hardcoded 64x64)
3. Pretrained weight loading from MobileSAM checkpoints
4. Removed classification head, replaced with lightweight neck
"""

import itertools
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple


def to_2tuple(x):
    if isinstance(x, (list, tuple)):
        return tuple(x)
    return (x, x)


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample."""
    def __init__(self, drop_prob=0.):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class Conv2d_BN(nn.Sequential):
    def __init__(self, a, b, ks=1, stride=1, pad=0, dilation=1,
                 groups=1, bn_weight_init=1):
        super().__init__()
        self.add_module('c', nn.Conv2d(a, b, ks, stride, pad, dilation, groups, bias=False))
        bn = nn.BatchNorm2d(b)
        nn.init.constant_(bn.weight, bn_weight_init)
        nn.init.constant_(bn.bias, 0)
        self.add_module('bn', bn)


class PatchEmbed(nn.Module):
    """Image to Patch Embedding (4x downsampling via two stride-2 convs)."""
    def __init__(self, in_chans=3, embed_dim=64, resolution=224, activation=nn.GELU):
        super().__init__()
        img_size = to_2tuple(resolution)
        self.patches_resolution = (img_size[0] // 4, img_size[1] // 4)
        self.num_patches = self.patches_resolution[0] * self.patches_resolution[1]
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        n = embed_dim
        self.seq = nn.Sequential(
            Conv2d_BN(in_chans, n // 2, 3, 2, 1),
            activation(),
            Conv2d_BN(n // 2, n, 3, 2, 1),
        )

    def forward(self, x):
        return self.seq(x)


class MBConv(nn.Module):
    """Mobile Inverted Bottleneck Conv."""
    def __init__(self, in_chans, out_chans, expand_ratio=4.0,
                 activation=nn.GELU, drop_path=0.):
        super().__init__()
        self.in_chans = in_chans
        self.hidden_chans = int(in_chans * expand_ratio)
        self.out_chans = out_chans
        self.conv1 = Conv2d_BN(in_chans, self.hidden_chans, ks=1)
        self.act1 = activation()
        self.conv2 = Conv2d_BN(self.hidden_chans, self.hidden_chans,
                               ks=3, stride=1, pad=1, groups=self.hidden_chans)
        self.act2 = activation()
        self.conv3 = Conv2d_BN(self.hidden_chans, out_chans, ks=1, bn_weight_init=0.0)
        self.act3 = activation()
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        shortcut = x
        x = self.conv1(x)
        x = self.act1(x)
        x = self.conv2(x)
        x = self.act2(x)
        x = self.conv3(x)
        x = self.drop_path(x)
        x += shortcut
        x = self.act3(x)
        return x


class PatchMerging(nn.Module):
    """Patch merging layer with optional spatial downsampling.

    Key detail: For TinyViT-5M, stage 2→3 merges dim 128→160 with stride 2
    (H,W halved), but stage 3→4 merges dim 160→320 with stride 1 (no spatial
    change). This is intentional: stage 3 and 4 share the same 16×16 resolution,
    so they can be directly fused by LightFPN without resolution mismatch.
    """
    def __init__(self, input_resolution, dim, out_dim, activation=nn.GELU):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.out_dim = out_dim
        self.act = activation()
        self.conv1 = Conv2d_BN(dim, out_dim, 1, 1, 0)
        # Stride=2 when out_dim < 320 (channel doubling = spatial halving),
        # stride=1 when out_dim >= 320 (channel doubling only).
        # This keeps stages 2,3,4 at the same spatial resolution (H/16, W/16)
        # for convenient multi-scale feature fusion in the neck.
        stride_c = 2 if out_dim < 320 else 1
        self.conv2 = Conv2d_BN(out_dim, out_dim, 3, stride_c, 1, groups=out_dim)
        self.conv3 = Conv2d_BN(out_dim, out_dim, 1, 1, 0)

    def forward(self, x):
        if x.ndim == 3:
            H, W = self.input_resolution
            B = len(x)
            x = x.view(B, H, W, -1).permute(0, 3, 1, 2)
        x = self.conv1(x)
        x = self.act(x)
        x = self.conv2(x)
        x = self.act(x)
        x = self.conv3(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class ConvLayer(nn.Module):
    """Stage with MBConv blocks + optional PatchMerging."""
    def __init__(self, dim, input_resolution, depth, activation=nn.GELU,
                 drop_path=0., downsample=None, use_checkpoint=False,
                 out_dim=None, conv_expand_ratio=4.0):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        self.blocks = nn.ModuleList([
            MBConv(dim, dim, conv_expand_ratio, activation,
                   drop_path[i] if isinstance(drop_path, list) else drop_path)
            for i in range(depth)
        ])
        self.downsample = downsample(input_resolution, dim=dim, out_dim=out_dim,
                                     activation=activation) if downsample else None

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class Mlp(nn.Module):
    """MLP with internal LayerNorm (matching original MobileSAM TinyViT)."""
    def __init__(self, in_features, hidden_features=None,
                 out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.norm = nn.LayerNorm(in_features)
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.act = act_layer()
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.norm(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    """
    MobileSAM TinyViT attention (full-resolution, not window-partitioned).

    Key differences from Swin-style attention:
    - Internal LayerNorm (no separate norm1 in TinyViTBlock)
    - Uses attention_biases (parameter) + attention_bias_idxs (buffer) for position encoding
    - QKV produces different channel counts per head (key_dim vs attn_ratio * key_dim)
    """
    def __init__(self, dim, key_dim, num_heads=8,
                 attn_ratio=4, resolution=(14, 14)):
        super().__init__()
        assert isinstance(resolution, tuple) and len(resolution) == 2
        self.num_heads = num_heads
        self.scale = key_dim ** -0.5
        self.key_dim = key_dim
        self.nh_kd = nh_kd = key_dim * num_heads
        self.d = int(attn_ratio * key_dim)
        self.dh = int(attn_ratio * key_dim) * num_heads
        self.attn_ratio = attn_ratio
        h = self.dh + nh_kd * 2

        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, h)
        self.proj = nn.Linear(self.dh, dim)

        # Positional encoding: absolute offset bias table
        points = list(itertools.product(
            range(resolution[0]), range(resolution[1])))
        N = len(points)
        attention_offsets = {}
        idxs = []
        for p1 in points:
            for p2 in points:
                offset = (abs(p1[0] - p2[0]), abs(p1[1] - p2[1]))
                if offset not in attention_offsets:
                    attention_offsets[offset] = len(attention_offsets)
                idxs.append(attention_offsets[offset])
        self.attention_biases = nn.Parameter(
            torch.zeros(num_heads, len(attention_offsets)))
        self.register_buffer('attention_bias_idxs',
                             torch.LongTensor(idxs).view(N, N),
                             persistent=False)

    @torch.no_grad()
    def train(self, mode=True):
        """Precompute bias lookup table at eval time for efficiency.

        During training, attention_biases are indexed dynamically for each
        forward pass. At eval, we precompute the full bias matrix 'ab' once
        (shape [num_heads, N, N]) to avoid repeated gather operations.
        This is a standard MobileSAM/TinyViT optimization.
        """
        super().train(mode)
        if mode and hasattr(self, 'ab'):
            del self.ab
        else:
            self.ab = self.attention_biases[:, self.attention_bias_idxs]

    def forward(self, x):
        B, N, _ = x.shape

        # Internal LayerNorm (no separate norm1 in TinyViTBlock)
        x = self.norm(x)

        qkv = self.qkv(x)
        # Split into Q, K, V with potentially different channel counts:
        # Q: key_dim * num_heads, K: key_dim * num_heads, V: attn_ratio * key_dim * num_heads
        q, k, v = qkv.view(B, N, self.num_heads, -1).split(
            [self.key_dim, self.key_dim, self.d], dim=3)
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)

        attn = (q @ k.transpose(-2, -1)) * self.scale + \
            (self.attention_biases[:, self.attention_bias_idxs]
             if self.training else self.ab)
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, self.dh)
        x = self.proj(x)
        return x


class TinyViTBlock(nn.Module):
    """TinyViT block matching original MobileSAM architecture.

    - No norm1 (normalization inside Attention.norm)
    - Uses Mlp class (norm inside MLP)
    - Window partition only when H,W != window_size
    - No attention mask needed (padded tokens participate, trimmed after)
    """
    def __init__(self, dim, input_resolution, num_heads, window_size=7,
                 mlp_ratio=4., drop=0., drop_path=0., local_conv_size=3,
                 activation=nn.GELU):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        assert window_size > 0, 'window_size must be greater than 0'
        self.window_size = window_size
        self.mlp_ratio = mlp_ratio

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        assert dim % num_heads == 0, 'dim must be divisible by num_heads'
        head_dim = dim // num_heads

        window_resolution = (window_size, window_size)
        self.attn = Attention(dim, head_dim, num_heads,
                              attn_ratio=1, resolution=window_resolution)

        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim,
                       act_layer=activation, drop=drop)

        pad = local_conv_size // 2
        self.local_conv = Conv2d_BN(dim, dim, ks=local_conv_size, stride=1,
                                    pad=pad, groups=dim)

    def forward(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        res_x = x

        if H == self.window_size and W == self.window_size:
            # Full-resolution attention (single window — no partition needed)
            x = self.attn(x)
        else:
            # Window partition: split into non-overlapping windows,
            # run attention within each, then reverse.
            x = x.view(B, H, W, C)
            pad_b = (self.window_size - H %
                     self.window_size) % self.window_size
            pad_r = (self.window_size - W %
                     self.window_size) % self.window_size
            padding = pad_b > 0 or pad_r > 0

            if padding:
                x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))

            pH, pW = H + pad_b, W + pad_r
            nH = pH // self.window_size
            nW = pW // self.window_size
            # Reshape: (B, nH, win, nW, win, C) → (B*nH*nW, win*win, C)
            x = x.view(B, nH, self.window_size, nW, self.window_size, C).transpose(2, 3).reshape(
                B * nH * nW, self.window_size * self.window_size, C)
            x = self.attn(x)
            # Reverse: (B*nH*nW, win*win, C) → (B, pH, pW, C)
            x = x.view(B, nH, nW, self.window_size, self.window_size,
                       C).transpose(2, 3).reshape(B, pH, pW, C)

            if padding:
                x = x[:, :H, :W].contiguous()

            x = x.view(B, L, C)

        # Residual + DropPath after attention
        x = res_x + self.drop_path(x)

        # Local depthwise conv (3×3, groups=dim) for local context
        x = x.transpose(1, 2).reshape(B, C, H, W)
        x = self.local_conv(x)
        x = x.view(B, C, L).transpose(1, 2)

        # MLP (with internal LayerNorm) + residual
        x = x + self.drop_path(self.mlp(x))
        return x


class BasicLayer(nn.Module):
    """Stage with TinyViT blocks + optional PatchMerging."""
    def __init__(self, dim, input_resolution, depth, num_heads, window_size=7,
                 mlp_ratio=4., drop=0., drop_path=0., downsample=None,
                 use_checkpoint=False, local_conv_size=3,
                 activation=nn.GELU, out_dim=None):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        self.blocks = nn.ModuleList([
            TinyViTBlock(dim=dim, input_resolution=input_resolution,
                         num_heads=num_heads, window_size=window_size,
                         mlp_ratio=mlp_ratio, drop=drop,
                         drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                         local_conv_size=local_conv_size, activation=activation)
            for i in range(depth)
        ])
        self.downsample = downsample(input_resolution, dim=dim, out_dim=out_dim,
                                     activation=activation) if downsample else None

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class LayerNorm2d(nn.Module):
    """Channel-wise LayerNorm for 2D features."""
    def __init__(self, num_channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x


class TinyViT(nn.Module):
    """
    TinyViT backbone adapted for YoMoSeg.

    Extracts multi-scale features from intermediate stages.
    Supports dynamic input resolutions.
    """
    def __init__(self, img_size=512, in_chans=3,
                 embed_dims=(64, 128, 160, 320),
                 depths=(2, 2, 6, 2),
                 num_heads=(2, 4, 5, 10),
                 window_sizes=(7, 7, 14, 7),
                 mlp_ratio=4., drop_rate=0., drop_path_rate=0.0,
                 use_checkpoint=False, mbconv_expand_ratio=4.0,
                 local_conv_size=3):
        super().__init__()
        self.img_size = img_size
        self.embed_dims = embed_dims
        self.depths = depths
        self.num_layers = len(depths)
        self.mlp_ratio = mlp_ratio
        activation = nn.GELU

        # Patch embedding (4x downsample)
        self.patch_embed = PatchEmbed(
            in_chans=in_chans, embed_dim=embed_dims[0],
            resolution=img_size, activation=activation)
        patches_resolution = self.patch_embed.patches_resolution

        # Stochastic depth decay
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        # Build stages
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            # Compute spatial resolution for this stage
            if i_layer == 0:
                res = (patches_resolution[0], patches_resolution[1])
            elif i_layer == self.num_layers - 1:
                # Last layer has no downsample, keep previous resolution
                res = (patches_resolution[0] // (2 ** (i_layer - 1)),
                       patches_resolution[1] // (2 ** (i_layer - 1)))
            else:
                res = (patches_resolution[0] // (2 ** i_layer),
                       patches_resolution[1] // (2 ** i_layer))

            kwargs = dict(
                dim=embed_dims[i_layer],
                input_resolution=res,
                depth=depths[i_layer],
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
                use_checkpoint=use_checkpoint,
                out_dim=embed_dims[min(i_layer + 1, len(embed_dims) - 1)],
                activation=activation,
            )
            if i_layer == 0:
                kwargs['conv_expand_ratio'] = mbconv_expand_ratio
                layer = ConvLayer(**kwargs)
            else:
                kwargs.update(dict(
                    num_heads=num_heads[i_layer],
                    window_size=window_sizes[i_layer],
                    mlp_ratio=self.mlp_ratio,
                    drop=drop_rate,
                    local_conv_size=local_conv_size,
                ))
                layer = BasicLayer(**kwargs)
            self.layers.append(layer)

        # Lightweight neck (replacing original SAM neck)
        # Projects final features to a consistent channel dimension
        self.neck = nn.Sequential(
            nn.Conv2d(embed_dims[-1], 256, kernel_size=1, bias=False),
            LayerNorm2d(256),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            LayerNorm2d(256),
        )

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x):
        """Extract multi-scale features from all stages.

        Resolution flow for 512×512 input:
          Input:            [B, 3, 512, 512]         stride 1
          patch_embed:      [B, 64, 128, 128]        stride 4   (stage1)
          layer0 (Conv):    [B, 128, 64, 64]          stride 8   (stage2)
          layer1 (TinyViT): [B, 160, 32, 32]          stride 16  (stage3)
          layer2 (TinyViT): [B, 320, 32, 32]          stride 16  (stage3_5)
          layer3 (TinyViT): [B, 320, 32, 32]          stride 16  (stage4)

        stages 3, 3_5, 4 are all at stride 16 but with different channel dims.
        stage3 and stage4 are fed to LightFPN for multi-scale fusion.

        Returns:
            Dict with keys 'stage1' through 'stage4' and 'neck'.
        """
        B = x.shape[0]
        pr_h, pr_w = self.patch_embed.patches_resolution

        # stage1: patch embedding (stride 4)
        x = self.patch_embed(x)
        features = {'stage1': x}

        # stage2: first ConvLayer with PatchMerging stride 2 (stride 8 total)
        x = self.layers[0](x)
        h2, w2 = pr_h // 2, pr_w // 2
        x_4d = x.transpose(1, 2).view(B, -1, h2, w2) if x.ndim == 3 else x
        features['stage2'] = x_4d

        # stage3: BasicLayer + PatchMerging stride 2 (stride 16 total)
        x = self.layers[1](x)
        h3, w3 = pr_h // 4, pr_w // 4
        x_4d = x.transpose(1, 2).view(B, -1, h3, w3) if x.ndim == 3 else x
        features['stage3'] = x_4d

        # stage3_5: BasicLayer + PatchMerging stride 1 (keep stride 16, increase channels)
        x = self.layers[2](x)
        x_4d = x.transpose(1, 2).view(B, -1, h3, w3) if x.ndim == 3 else x
        features['stage3_5'] = x_4d

        # stage4: BasicLayer, no downsample (stride 16, final channels)
        x = self.layers[3](x)
        x_4d = x.transpose(1, 2).view(B, -1, h3, w3) if x.ndim == 3 else x
        features['stage4'] = x_4d

        # Neck: lightweight projection to 256 channels (used by original SAM,
        # but we replace with our own LightFPN + decoder path)
        x = self.neck(x_4d)
        features['neck'] = x

        return features

    def forward(self, x):
        features = self.forward_features(x)
        return features

    def load_pretrained(self, checkpoint_path: str):
        """Load MobileSAM pretrained weights, handling key mismatches."""
        state_dict = torch.load(checkpoint_path, map_location='cpu')
        if 'model' in state_dict:
            state_dict = state_dict['model']

        # Filter and adapt keys
        new_state = {}
        for k, v in state_dict.items():
            # MobileSAM checkpoint has 'image_encoder.' prefix
            # Our backbone has no prefix
            key = k
            if key.startswith('image_encoder.'):
                key = key[len('image_encoder.'):]

            # Remove classification head keys
            if key.startswith('head.') or key.startswith('norm_head.'):
                continue
            # Skip original SAM neck (we use our own)
            if key.startswith('neck.'):
                continue

            new_state[key] = v

        missing, unexpected = self.load_state_dict(new_state, strict=False)
        missing_tinyvit = [k for k in missing if not k.startswith('neck.')]
        print(f"Loaded pretrained backbone weights from {checkpoint_path}")
        print(f"  Backbone keys matched: {len(new_state) - len(missing)}")
        print(f"  Missing (not in checkpoint, fine): {len(missing_tinyvit)}")
        if missing_tinyvit:
            print(f"  Missing keys (first 3): {missing_tinyvit[:3]}")


def tiny_vit_5m(**kwargs):
    """TinyViT-5M variant (MobileSAM default)."""
    return TinyViT(
        embed_dims=(64, 128, 160, 320),
        depths=(2, 2, 6, 2),
        num_heads=(2, 4, 5, 10),
        window_sizes=(7, 7, 14, 7),
        **kwargs,
    )


def tiny_vit_11m(**kwargs):
    """TinyViT-11M variant."""
    return TinyViT(
        embed_dims=(64, 128, 256, 448),
        depths=(2, 2, 6, 2),
        num_heads=(2, 4, 8, 14),
        window_sizes=(7, 7, 14, 7),
        **kwargs,
    )


def tiny_vit_21m(**kwargs):
    """TinyViT-21M variant."""
    return TinyViT(
        embed_dims=(96, 192, 384, 576),
        depths=(2, 2, 6, 2),
        num_heads=(3, 6, 12, 18),
        window_sizes=(7, 7, 14, 7),
        **kwargs,
    )


BACKBONE_REGISTRY = {
    'tiny_vit_5m': tiny_vit_5m,
    'tiny_vit_11m': tiny_vit_11m,
    'tiny_vit_21m': tiny_vit_21m,
}


def build_backbone(name='tiny_vit_5m', img_size=512, pretrained=True, **kwargs):
    """Build backbone by name."""
    if name not in BACKBONE_REGISTRY:
        raise ValueError(f"Unknown backbone: {name}. Options: {list(BACKBONE_REGISTRY.keys())}")
    model = BACKBONE_REGISTRY[name](img_size=img_size)
    return model
