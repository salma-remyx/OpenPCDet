"""Parameter-free attention modules for 2D BEV feature maps.

These modules refine a convolutional feature map in place, re-weighting
activations along the channel and/or spatial axes *without introducing any
learnable parameters*. They are zero-cost in model size and add only a few
elementwise reductions per forward pass, which makes them a safe drop-in for
the BEV backbone conv stack used across OpenPCDet detectors.

Adapted from "Optimising CSRNet with parameter-free attention mechanisms for
crowd counting in public transport" (arXiv:2605.18349), which studies
channel-wise (PFCA), spatial-wise (SA), 3-D energy-based (SimAM) and a combined
PFCA+SA ("PFCASA") attention applied to a CNN feature map. The crowd-counting
density map there is a direct analog of the dense BEV feature map produced by
``BaseBEVBackbone``; here we reuse the same parameter-free formulations to
sharpen object responses in crowded / occluded scenes without growing the
model.

Contributed via Remyx Recommendation (https://engine.remyx.ai).
"""

import torch
import torch.nn as nn

__all__ = ['ParameterFreeAttention', 'build_attention_blocks', 'ATTENTION_MODES']

ATTENTION_MODES = ('simam', 'pfca', 'sa', 'pfcasa')


def _simam(x, eps):
    """3-D energy-based attention (SimAM).

    Each activation is weighted by how much it stands out from the per-channel
    spatial mean (its "energy"); salient neurons are amplified. No parameters.
    """
    n = x.shape[2] * x.shape[3] - 1
    mu = x.mean(dim=[2, 3], keepdim=True)
    d = (x - mu).pow(2)
    v = d.sum(dim=[2, 3], keepdim=True) / max(n, 1)
    e_inv = d / (4.0 * (v + eps)) + 0.5
    return x * torch.sigmoid(e_inv)


def _pfca(x, eps):
    """Parameter-free channel attention.

    Channels whose activations are more spread out (higher spatial std) carry
    more structure; we score channels by their standardized std and gate them
    with a sigmoid. No parameters.
    """
    std = x.std(dim=[2, 3], keepdim=True)                       # (B, C, 1, 1)
    mu = std.mean(dim=1, keepdim=True)
    sigma = std.std(dim=1, keepdim=True)
    score = (std - mu) / (sigma + eps)
    return x * torch.sigmoid(score)


def _sa(x, eps):
    """Parameter-free spatial attention.

    Aggregates channel responses (mean + max) into a single spatial map and
    gates each location by its standardized saliency. No parameters.
    """
    avg = x.mean(dim=1, keepdim=True)                           # (B, 1, H, W)
    mx = x.max(dim=1, keepdim=True)[0]
    desc = avg + mx
    flat = desc.flatten(2)
    mu = flat.mean(dim=2, keepdim=True).unsqueeze(-1)
    sigma = flat.std(dim=2, keepdim=True).unsqueeze(-1)
    score = (desc - mu) / (sigma + eps)
    return x * torch.sigmoid(score)


_FUNCS = {'simam': _simam, 'pfca': _pfca, 'sa': _sa}


class ParameterFreeAttention(nn.Module):
    """Apply a parameter-free attention re-weighting to a 4-D feature map.

    Args:
        mode: one of ``ATTENTION_MODES``. ``'pfcasa'`` chains PFCA then SA,
            the combination shown to help small / sparse-scene targets in the
            source paper.
        eps: numerical-stability term for the standardization / energy terms.
    """

    def __init__(self, mode='simam', eps=1e-4):
        super().__init__()
        mode = mode.lower()
        assert mode in ATTENTION_MODES, \
            'attention mode must be one of %s, got %s' % (ATTENTION_MODES, mode)
        self.mode = mode
        self.eps = eps

    def forward(self, x):
        if self.mode == 'pfcasa':
            return _sa(_pfca(x, self.eps), self.eps)
        return _FUNCS[self.mode](x, self.eps)

    def extra_repr(self):
        return 'mode=%s' % self.mode


def build_attention_blocks(attention_cfg, num_levels):
    """Build a per-block attention ``ModuleList`` from a backbone config.

    Returns ``None`` when no attention is configured so callers can cheaply
    skip the feature in the default (unchanged) code path.

    ``attention_cfg`` may be:
        * ``None`` / falsy  -> disabled (returns ``None``)
        * a string mode     -> same mode applied after every block
        * a list of modes   -> one entry per block (length must match)
    """
    if not attention_cfg:
        return None

    if isinstance(attention_cfg, str):
        modes = [attention_cfg] * num_levels
    else:
        modes = list(attention_cfg)
        assert len(modes) == num_levels, \
            'ATTENTION list length (%d) must match number of blocks (%d)' \
            % (len(modes), num_levels)

    return nn.ModuleList([ParameterFreeAttention(mode=m) for m in modes])
