"""Entity-Centric Self-Attention (Set Transformer) + Residual Feature Extractor for TFT Set 18.

Designed to plug directly into `sb3_contrib.MaskablePPO(..., policy_kwargs=build_policy_kwargs("attention"))`.
Exploits permutation invariance across:
  - 28 board hex entities  (6 features each) -> Multi-Head Self-Attention + Masked Mean/Max Pooling
  -  9 bench slot entities (6 features each) -> Multi-Head Self-Attention + Masked Mean/Max Pooling
  -  5 shop slot entities  (6 features each) -> Multi-Head Self-Attention + Masked Mean/Max Pooling
  - Remaining 183 global/trait/scouting/wisp/item/augment/carousel/opponent features -> Residual LayerNorm MLP
"""

from __future__ import annotations

from typing import Any

try:
    import torch
    import torch.nn as nn
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

    _HAS_TORCH_SB3 = True
except ImportError:
    _HAS_TORCH_SB3 = False


# Exact slice boundaries matching ObservationEncoder (435 dims)
_SLICE_GLOBALS_TRAITS = (0, 90)     # 20 globals + 35 own_traits + 35 lobby_traits
_SLICE_BOARD = (90, 258)            # 28 * 6
_SLICE_BENCH = (258, 312)           #  9 * 6
_SLICE_SHOP = (312, 342)            #  5 * 6
_SLICE_TAIL = (342, 435)            # 7 wisp + 6 items + 18 aug + 27 carousel + 35 opponents = 93


if _HAS_TORCH_SB3:

    class _EntityAttentionBlock(nn.Module):
        """Permutation-equivariant entity encoder + Multi-Head Self-Attention + Masked Mean/Max Pooling."""

        def __init__(self, in_dim: int, d_model: int, num_slots: int, num_heads: int = 2) -> None:
            super().__init__()
            self.pos_embed = nn.Parameter(torch.randn(1, num_slots, d_model) * 0.02)
            self.embed = nn.Sequential(
                nn.Linear(in_dim, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
            )
            self.attn = nn.MultiheadAttention(
                embed_dim=d_model, num_heads=num_heads, batch_first=True
            )
            self.norm1 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_model * 2),
                nn.SiLU(),
                nn.Linear(d_model * 2, d_model),
            )
            self.norm2 = nn.LayerNorm(d_model)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (B, N, in_dim); channel 0 is occupied/available indicator in {0, 1}
            present = x[..., 0] > 0.5  # (B, N)
            h = self.embed(x) + self.pos_embed

            # Avoid all-masked NaN in MultiheadAttention when a set (e.g., empty bench) has 0 present items
            any_present = present.any(dim=1, keepdim=True)  # (B, 1)
            safe_key_padding_mask = ~present
            safe_key_padding_mask = torch.where(
                any_present, safe_key_padding_mask, torch.zeros_like(safe_key_padding_mask)
            )

            attn_out, _ = self.attn(
                h, h, h, key_padding_mask=safe_key_padding_mask, need_weights=False
            )
            h = self.norm1(h + attn_out)
            h = self.norm2(h + self.ffn(h))

            # Masked mean + masked max pooling
            mask_f = present.unsqueeze(-1).float()  # (B, N, 1)
            denom = mask_f.sum(dim=1).clamp(min=1.0)
            pooled_mean = (h * mask_f).sum(dim=1) / denom

            neg_inf = torch.full_like(h, -1e4)
            pooled_max = torch.where(present.unsqueeze(-1), h, neg_inf).max(dim=1).values
            pooled_max = torch.where(any_present, pooled_max, torch.zeros_like(pooled_max))
            return torch.cat([pooled_mean, pooled_max], dim=-1)  # (B, 2 * d_model)


    class _ResBlock(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.block = nn.Sequential(
                nn.LayerNorm(dim),
                nn.SiLU(),
                nn.Linear(dim, dim),
                nn.LayerNorm(dim),
                nn.SiLU(),
                nn.Linear(dim, dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.block(x)


    class TFTEntityAttentionExtractor(BaseFeaturesExtractor):
        """Entity-Centric Set Transformer + Residual Global Context extractor for 435-dim TFT S18 obs."""

        def __init__(self, observation_space: Any, features_dim: int = 256) -> None:
            super().__init__(observation_space, features_dim)
            obs_dim = int(observation_space.shape[0])
            self._use_structured = obs_dim == 435

            if self._use_structured:
                self.board_enc = _EntityAttentionBlock(in_dim=6, d_model=48, num_slots=28, num_heads=2)  # -> 96
                self.bench_enc = _EntityAttentionBlock(in_dim=6, d_model=32, num_slots=9, num_heads=2)   # -> 64
                self.shop_enc = _EntityAttentionBlock(in_dim=6, d_model=32, num_slots=5, num_heads=2)    # -> 64

                global_in = 90 + 93  # 183
                self.global_enc = nn.Sequential(
                    nn.Linear(global_in, 128),
                    _ResBlock(128),
                    nn.LayerNorm(128),
                    nn.SiLU(),
                )
                self.fusion = nn.Sequential(
                    nn.Linear(96 + 64 + 64 + 128, features_dim),
                    nn.LayerNorm(features_dim),
                    nn.SiLU(),
                    _ResBlock(features_dim),
                    nn.LayerNorm(features_dim),
                    nn.SiLU(),
                )
            else:
                # Graceful fallback for non-435 observation dimensions
                self.fallback = nn.Sequential(
                    nn.Linear(obs_dim, features_dim),
                    nn.LayerNorm(features_dim),
                    nn.SiLU(),
                    _ResBlock(features_dim),
                )

        def forward(self, observations: torch.Tensor) -> torch.Tensor:
            if not self._use_structured:
                return self.fallback(observations)

            bsz = observations.shape[0]
            g_head = observations[:, _SLICE_GLOBALS_TRAITS[0] : _SLICE_GLOBALS_TRAITS[1]]
            board = observations[:, _SLICE_BOARD[0] : _SLICE_BOARD[1]].view(bsz, 28, 6)
            bench = observations[:, _SLICE_BENCH[0] : _SLICE_BENCH[1]].view(bsz, 9, 6)
            shop = observations[:, _SLICE_SHOP[0] : _SLICE_SHOP[1]].view(bsz, 5, 6)
            g_tail = observations[:, _SLICE_TAIL[0] : _SLICE_TAIL[1]]

            b_feat = self.board_enc(board)
            bn_feat = self.bench_enc(bench)
            sh_feat = self.shop_enc(shop)
            gl_feat = self.global_enc(torch.cat([g_head, g_tail], dim=-1))

            return self.fusion(torch.cat([b_feat, bn_feat, sh_feat, gl_feat], dim=-1))


def build_policy_kwargs(arch: str = "attention", hidden: list[int] | None = None) -> dict[str, Any]:
    """Build SB3 MaskablePPO `policy_kwargs` for either 'attention' (Set Transformer) or 'mlp'."""
    if not _HAS_TORCH_SB3:
        raise ImportError("PyTorch and stable-baselines3 are required to build policy_kwargs.")
    h = list(hidden) if hidden else ([128, 128] if arch == "attention" else [256, 256])
    if arch == "attention":
        return {
            "features_extractor_class": TFTEntityAttentionExtractor,
            "features_extractor_kwargs": {"features_dim": 256},
            "net_arch": {"pi": h, "vf": h},
            "activation_fn": nn.SiLU,
        }
    return {
        "net_arch": {"pi": h, "vf": h},
        "activation_fn": nn.SiLU,
    }
