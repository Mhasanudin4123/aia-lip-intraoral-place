"""Onset-Aware Cross-Modal Attention (OACMA) for the 50-fold place encoder.

The matched concatenation encoder in Section 3.4 stays the primary test.
This module is the trained cross-modal reading named in Section 2.2
(Tsai et al. 2019) and scored in Table 9. It keeps the same acoustic and
visual stems, the same 50 Hz archive, and the same three input arms.

Forward contract, matching the corrected joint encoder:
  acoustic  (B, T, 384)  Whisper-Tiny fourth encoder block
  formants  (B, T, 7)    F1, F2, F3, F2 slope, burst, nasal energy, voicing
  roi       (B, T, 64, 64)
  intra     (B, T, 4)    aperture, dark, teeth, tongue
  time_mask (B, T)       stored clip length; True = a stored frame
  vis_mask  (B, T)       True = a non-empty crop that may enter the stem

Empty 64x64 crops never enter Conv2d or BatchNorm2d. Their visual code is
exact zero. On the joint and audio arms the acoustic state stays on every
stored frame, so the temporal mask is the clip length.

Audio-only arm (0, 0, A):
  vis_mask = zeros_like(time_mask)
  roi = 0, intra = 0
  Cross-attention then has no valid visual key. Softmax over an all-masked
  key axis is NaN, so the attention output is set to exact zero and the
  residual acoustic path continues through the depthwise convolution and
  the Transformer. Parameter count and temporal path match the joint arm.

Onset window is the confirmatory window of Section 3.2: stored frames 0-3,
0-80 ms at 50 Hz. A 0-120 ms window is not used.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

WHISPER_DIM = 384
FORMANT_DIM = 7
INTRA_DIM = 4
CROP_SIZE = 64
D_MODEL = 64
N_HEADS = 4
N_CLASSES = 3
ONSET_FRAMES = 4
FRAME_HZ = 50
APERTURE_EPS = 1e-6


def count_parameters(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


def empty_crop_mask(roi: torch.Tensor, time_mask: torch.Tensor) -> torch.Tensor:
    """True where a stored 64x64 crop is all zero."""
    if time_mask.dtype != torch.bool:
        raise RuntimeError("time mask must be boolean")
    flat = roi.reshape(roi.shape[0], roi.shape[1], -1)
    empty = flat.abs().amax(dim=-1) == 0
    return empty & time_mask


def visual_mask_from_roi(roi: torch.Tensor, time_mask: torch.Tensor) -> torch.Tensor:
    """Valid visual frames: stored length and a non-empty crop."""
    return time_mask & ~empty_crop_mask(roi, time_mask)


def normalize_aperture(
    ratios: torch.Tensor,
    valid_mask: torch.Tensor,
    eps: float = APERTURE_EPS,
) -> torch.Tensor:
    """Scale aperture by the median of valid frames on each clip.

    ratios[:, :, 0] is lip height divided by lip width. Camera distance is
    not stored (Table 4). Dividing by the clip median of valid frames
    reduces that scale without using padded or empty frames.
    """
    if ratios.ndim != 3 or ratios.shape[-1] != INTRA_DIM:
        raise RuntimeError("ratios must have shape (B, T, 4)")
    if valid_mask.dtype != torch.bool:
        raise RuntimeError("valid mask must be boolean")
    aperture = ratios[..., 0]
    filled = aperture.masked_fill(~valid_mask, float("nan"))
    median = torch.nanmedian(filled, dim=1).values
    median = torch.nan_to_num(median, nan=0.0)
    scale = (median + eps).unsqueeze(1)
    out = ratios.clone()
    out[..., 0] = aperture / scale
    return out


def audio_only_masks(time_mask: torch.Tensor) -> torch.Tensor:
    """Visual mask for the audio-only arm (0, 0, A)."""
    if time_mask.dtype != torch.bool:
        raise RuntimeError("time mask must be boolean")
    return torch.zeros_like(time_mask, dtype=torch.bool)


class MaskedVisualStem(nn.Module):
    """Frame-wise 64x64 stem. Empty crops never enter Conv2d or BatchNorm2d."""

    def __init__(self, d_model: int = D_MODEL):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 4, 5, stride=4, padding=1, bias=False),
            nn.BatchNorm2d(4),
            nn.GELU(),
            nn.Conv2d(4, 8, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.intra = nn.Linear(INTRA_DIM, 8, bias=False)
        self.proj = nn.Linear(16, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)
        self.d_model = d_model

    def encode_frames(self, roi: torch.Tensor, intra: torch.Tensor) -> torch.Tensor:
        # roi: N,H,W ; intra: N,4
        visual = self.cnn(roi.unsqueeze(1)).flatten(1)
        ratio = self.intra(intra)
        return self.norm(self.proj(torch.cat([visual, ratio], dim=-1)))

    def forward(
        self,
        roi: torch.Tensor,
        intra: torch.Tensor,
        vis_mask: torch.Tensor,
    ) -> torch.Tensor:
        if vis_mask.dtype != torch.bool:
            raise RuntimeError("visual mask must be boolean")
        b, t, h, w = roi.shape
        if (h, w) != (CROP_SIZE, CROP_SIZE):
            raise RuntimeError(f"crop must be {CROP_SIZE}x{CROP_SIZE}, found {h}x{w}")
        out = roi.new_zeros(b, t, self.d_model)
        flat = vis_mask.reshape(-1)
        if not bool(flat.any()):
            return out
        roi_v = roi.reshape(b * t, h, w)[flat]
        intra_v = intra.reshape(b * t, intra.shape[-1])[flat]
        coded = self.encode_frames(roi_v, intra_v).to(dtype=out.dtype)
        index = flat.nonzero(as_tuple=False).squeeze(1)
        return out.reshape(b * t, self.d_model).index_copy(0, index, coded).view(b, t, self.d_model)


class OnsetAwareCrossModalAttention(nn.Module):
    """Audio queries visual keys. Onset frames 0-3 receive a learnable bias.

    If a clip has no valid visual key, the attention output is exact zero.
    Softmax is never evaluated on an all-masked key axis.
    """

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        onset_frames: int = ONSET_FRAMES,
        dropout: float = 0.1,
    ):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.dh = d_model // n_heads
        self.onset_frames = int(onset_frames)
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.o = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.onset_bias = nn.Parameter(torch.zeros(1))
        self.norm = nn.LayerNorm(d_model)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.n_heads, self.dh).transpose(1, 2)

    def attend(
        self,
        query: torch.Tensor,
        context: torch.Tensor,
        vis_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if vis_mask.dtype != torch.bool:
            raise RuntimeError("visual mask must be boolean")
        b, t, _ = query.shape
        q = self._split(self.q(query))
        k = self._split(self.k(context))
        v = self._split(self.v(context))
        logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.dh)
        steps = torch.arange(t, device=query.device)
        onset = (steps < self.onset_frames).to(dtype=logits.dtype)
        logits = logits + self.onset_bias.float() * onset.view(1, 1, 1, t)

        has_key = vis_mask.any(dim=-1)
        # Softmax of an all -inf row is NaN. Clips with no visual key keep a
        # defined uniform distribution, then the attention output is zeroed.
        safe_keys = vis_mask | (~has_key).unsqueeze(-1)
        logits = logits.masked_fill(~safe_keys[:, None, None, :], torch.finfo(logits.dtype).min)
        weights = torch.softmax(logits, dim=-1)
        weights = self.dropout(weights)
        attended = torch.matmul(weights, v.float())
        attended = attended * has_key[:, None, None, None].to(dtype=attended.dtype)
        attended = attended.transpose(1, 2).contiguous().view(b, t, self.d_model)
        weights = weights * has_key[:, None, None, None].to(dtype=weights.dtype)
        return attended.to(dtype=query.dtype), weights.to(dtype=query.dtype)

    def forward(
        self,
        audio: torch.Tensor,
        visual: torch.Tensor,
        vis_mask: torch.Tensor,
        time_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attended, weights = self.attend(audio, visual, vis_mask)
        fused = self.norm(audio + self.o(attended))
        gate = time_mask.to(dtype=fused.dtype).unsqueeze(-1)
        return fused * gate, weights


class OACMAPlace50(nn.Module):
    """Place encoder: matched stems, onset-aware audio-to-visual attention."""

    def __init__(self, d_model: int = D_MODEL, n_heads: int = N_HEADS):
        super().__init__()
        self.whisper_proj = nn.Linear(WHISPER_DIM, 32, bias=False)
        self.formant_proj = nn.Linear(FORMANT_DIM, 16, bias=False)
        self.audio_fuse = nn.Linear(48, d_model, bias=False)
        self.audio_norm = nn.LayerNorm(d_model)
        self.visual = MaskedVisualStem(d_model)
        self.cross = OnsetAwareCrossModalAttention(d_model, n_heads, ONSET_FRAMES)
        self.dw = nn.Conv1d(d_model, d_model, kernel_size=7, padding=3, groups=d_model, bias=False)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, N_CLASSES)
        self.d_model = d_model

    def encode_audio(self, acoustic: torch.Tensor, formants: torch.Tensor) -> torch.Tensor:
        whisper = self.whisper_proj(acoustic)
        formant = self.formant_proj(formants)
        return self.audio_norm(self.audio_fuse(torch.cat([whisper, formant], dim=-1)))

    def encode(
        self,
        acoustic: torch.Tensor,
        formants: torch.Tensor,
        roi: torch.Tensor,
        intra: torch.Tensor,
        time_mask: torch.Tensor,
        vis_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if time_mask.dtype != torch.bool or vis_mask.dtype != torch.bool:
            raise RuntimeError("masks must be boolean")
        if bool((vis_mask & ~time_mask).any()):
            raise RuntimeError("a visual frame sits outside the clip length")
        audio = self.encode_audio(acoustic, formants)
        visual = self.visual(roi, intra, vis_mask)
        fused, attn = self.cross(audio, visual, vis_mask, time_mask)
        gate = time_mask.to(dtype=fused.dtype).unsqueeze(-1)
        hidden = fused + self.dw(fused.transpose(1, 2)).transpose(1, 2)
        hidden = hidden * gate
        hidden = self.encoder(hidden, src_key_padding_mask=~time_mask)
        hidden = self.norm(hidden) * gate
        pooled = (hidden * gate).sum(1) / gate.sum(1).clamp_min(1.0)
        return {
            "audio": audio,
            "visual": visual,
            "fused": fused,
            "hidden": hidden,
            "pooled": pooled,
            "attn": attn,
            "logits": self.head(pooled),
        }

    def forward(
        self,
        acoustic: torch.Tensor,
        formants: torch.Tensor,
        roi: torch.Tensor,
        intra: torch.Tensor,
        time_mask: torch.Tensor,
        vis_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.encode(acoustic, formants, roi, intra, time_mask, vis_mask)["logits"]


def prepare_arm_batch(
    acoustic: torch.Tensor,
    formants: torch.Tensor,
    roi: torch.Tensor,
    intra: torch.Tensor,
    time_mask: torch.Tensor,
    mode: str,
    normalize_aperture_clip: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the three matched inputs used by the 50-fold ablation.

    mode is 'audio' for (0, 0, A), 'mouth' for (V, C, 0), or 'joint' for (V, C, A).
    """
    if mode not in ("audio", "mouth", "joint"):
        raise ValueError(mode)
    vis_mask = visual_mask_from_roi(roi, time_mask)
    if normalize_aperture_clip:
        intra = normalize_aperture(intra, vis_mask)
    if mode == "audio":
        roi = torch.zeros_like(roi)
        intra = torch.zeros_like(intra)
        vis_mask = audio_only_masks(time_mask)
        arm_time = time_mask
    elif mode == "mouth":
        acoustic = torch.zeros_like(acoustic)
        formants = torch.zeros_like(formants)
        arm_time = vis_mask
    else:
        arm_time = time_mask
    return acoustic, formants, roi, intra, arm_time, vis_mask
