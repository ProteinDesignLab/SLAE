from __future__ import annotations

import functools
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from esm.utils.structure.affine3d import Affine3D

import einops
import torch
import torch.nn.functional as F
from loguru import logger
from torch import nn


def softclamp(t, value):
    return (t / value).tanh() * value


def _build_attn_mask(seq_id: torch.Tensor | None, mask: torch.Tensor | None) -> torch.Tensor | None:
    """Boolean SDPA mask (True = allowed) combining sequence isolation and key padding."""
    attn_mask = None
    if seq_id is not None:
        seq_id = seq_id.squeeze(-1) if seq_id.ndim == 3 else seq_id
        attn_mask = (seq_id.unsqueeze(-1) == seq_id.unsqueeze(-2)).unsqueeze(1)
    if mask is not None:
        mask = mask.squeeze(-1) if mask.ndim == 3 else mask
        valid_keys = mask.bool()[:, None, None, :]
        attn_mask = valid_keys if attn_mask is None else attn_mask & valid_keys
    return attn_mask


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        bias: bool = False,
        qk_layernorm: bool = True,
        pos_enc: bool = True,
        pos_enc_type: str = "rotary",
        dim_pairwise: int = 0,
        enable_attn_softclamp = True,
        attn_softclamp_value = 50.,
    ):
        super().__init__()

        self.d_model = d_model
        self.n_heads = n_heads

        self.d_head = self.d_model // self.n_heads

        # QKV
        self.layernorm_qkv = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 3, bias=bias)
        )
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)

        # Q, K layernorm
        if qk_layernorm:
            self.q_ln = nn.LayerNorm(d_model, bias=bias)
            self.k_ln = nn.LayerNorm(d_model, bias=bias)
        else:
            self.q_ln = nn.Identity()
            self.k_ln = nn.Identity()

        self.pos_enc = pos_enc
        self.pos_enc_type = pos_enc_type
        if self.pos_enc_type == "rotary":
            from esm.layers.rotary import RotaryEmbedding

            self.rotary = RotaryEmbedding(d_model // n_heads)
        elif self.pos_enc_type == "rotary_idx":
            from SLAE.nn.pos_enc import PositionalEmbedding

            self.rotary = PositionalEmbedding(dim=d_model // n_heads, type="rotary", n_heads = n_heads, true_idx = True)
        elif self.pos_enc_type == "rel":
            from SLAE.nn.pos_enc import PositionalEmbedding

            self.rel_pos = PositionalEmbedding(dim=dim_pairwise, type="rel", rmax = 32)
        elif self.pos_enc_type == "rel_bert":
            from SLAE.nn.pos_enc import PositionalEmbedding

            self.rel_pos = PositionalEmbedding(dim=dim_pairwise, type="rel_bert", rmax = 32, n_heads = n_heads)
            self.rel_gain = nn.Parameter(torch.ones(n_heads))
        elif self.pos_enc_type == "rel_lookup":
            from SLAE.nn.pos_enc import PositionalEmbedding

            self.rel_pos = PositionalEmbedding(dim=dim_pairwise, type="rel_lookup", rmax = 32, n_heads = n_heads)

            self.rel_gain = nn.Parameter(torch.ones(n_heads))

        self.dim_pairwise = dim_pairwise
        if dim_pairwise != 0:
            self.to_attn_bias_norm = nn.LayerNorm(dim_pairwise)
            # linear from dim_pairwise -> n_heads, no bias
            self.to_attn_bias = nn.Linear(dim_pairwise, n_heads, bias=bias)

            # We'll define the rearrange in forward
        else:
            self.to_attn_bias_norm = None
            self.to_attn_bias = None


        self.attn_softclamp = enable_attn_softclamp
        self.attn_softclamp_value = attn_softclamp_value
    def _apply_rotary(self,
                      q: torch.Tensor,
                      k: torch.Tensor,
                      res_idx: torch.Tensor = None):
        q = q.unflatten(-1, (self.n_heads, self.d_head))
        k = k.unflatten(-1, (self.n_heads, self.d_head))
        if self.pos_enc_type == "rotary_idx":
            q, k = self.rotary(q, k, res_idx=res_idx)
        else:
            q, k = self.rotary(q, k)
        q = q.flatten(-2, -1)
        k = k.flatten(-2, -1)
        return q, k

    def forward(self,
                x: torch.Tensor,
                seq_id: torch.Tensor = None,
                mask: torch.Tensor = None,
                pairwise_mask: torch.Tensor = None, #[B, L, L]
                pairwise_repr: torch.Tensor = None, # [B, L, L, dim_pairwise]
                res_idx: torch.Tensor = None, # [B, L]
                rotary_cos: torch.Tensor = None,
                rotary_sin: torch.Tensor = None,
                precomputed_attn_mask: torch.Tensor = None,
                ):
        """
        Args:
            x: [batch_size, seq_len, d_model]
            seq_id: [batch_size, seq_len], if provided, ensures attention only within same sequence_id positions.
            mask: [batch_size, seq_len], True for valid tokens, False for padded tokens. If provided,
                  will be combined with seq_id-based mask to form the final attention mask.
        """
        B, L, _ = x.shape
        qkv_BLD3 = self.layernorm_qkv(x)
        query_BLD, key_BLD, value_BLD = torch.chunk(qkv_BLD3, 3, dim=-1)
        query_BLD = self.q_ln(query_BLD).to(query_BLD.dtype)
        key_BLD = self.k_ln(key_BLD).to(key_BLD.dtype)

        n_heads = self.n_heads
        d_head = self.d_head
        rel_pos_emb = None
        rotated_blhd = False
        if self.pos_enc and self.pos_enc_type == "rotary_idx" and rotary_cos is not None and rotary_sin is not None:
            from SLAE.nn.pos_enc import apply_rotary_emb_batch

            q_BLHD = apply_rotary_emb_batch(query_BLD.view(B, L, n_heads, d_head), rotary_cos, rotary_sin)
            k_BLHD = apply_rotary_emb_batch(key_BLD.view(B, L, n_heads, d_head), rotary_cos, rotary_sin)
            query_BHLD = q_BLHD.transpose(1, 2)
            key_BHLD = k_BLHD.transpose(1, 2)
            rotated_blhd = True
        elif self.pos_enc and self.pos_enc_type == "rotary":
            query_BLD, key_BLD = self._apply_rotary(query_BLD, key_BLD)
        elif self.pos_enc and self.pos_enc_type == "rotary_idx":
            query_BLD, key_BLD = self._apply_rotary(query_BLD, key_BLD, res_idx=res_idx)
        elif self.pos_enc and self.pos_enc_type == "rel":
            rel_pos_emb = self.rel_pos(query_BLD, key_BLD, chain_mask=pairwise_mask)
        elif self.pos_enc and self.pos_enc_type == "rel_bert":
            rel_pos_emb = self.rel_pos(query_BLD, key_BLD)
        elif self.pos_enc and self.pos_enc_type == "rel_lookup":
            rel_pos_emb = self.rel_pos(query_BLD, key_BLD)
        if pairwise_repr is None:
            pairwise_repr = rel_pos_emb
        elif rel_pos_emb is not None:
            pairwise_repr = pairwise_repr + rel_pos_emb

        if not rotated_blhd:
            query_BHLD = query_BLD.view(B, L, n_heads, d_head).transpose(1, 2)
            key_BHLD = key_BLD.view(B, L, n_heads, d_head).transpose(1, 2)
        value_BHLD = value_BLD.view(B, L, n_heads, d_head).transpose(1, 2)

        # Use True=allowed throughout, matching scaled_dot_product_attention.
        # Padding masks restrict keys; sequence IDs additionally isolate queries
        # from keys belonging to another packed sequence.
        attn_mask = (
            precomputed_attn_mask
            if precomputed_attn_mask is not None
            else _build_attn_mask(seq_id, mask)
        )

        # TODO add pairwise_repr
        pair_bias = None
        if pairwise_repr is not None and self.to_attn_bias is not None:
            if self.pos_enc_type == "rel":
                out = self.to_attn_bias(pairwise_repr)
                out = out.permute(0, 3, 1, 2)
                pair_bias = out
                assert not torch.isnan(pairwise_repr).any(), f"NaN detected in pairwise_repr: {pairwise_repr}"
                assert not torch.isnan(pair_bias).any(), f"NaN detected in pair_bias: {pair_bias}"

            elif self.pos_enc_type == "rel_bert" or self.pos_enc_type == "rel_lookup":
                pair_bias = pairwise_repr*self.rel_gain[:, None, None]
            scores = torch.einsum("bhld,bhmd->bhlm", query_BHLD, key_BHLD) / math.sqrt(self.d_head)
            if pair_bias is not None:
                scores = scores + pair_bias
            if self.attn_softclamp:
                scores = softclamp(scores, self.attn_softclamp_value)
            if attn_mask is not None:
                # Apply masking after softclamp so forbidden logits stay -inf.
                scores = scores.masked_fill(~attn_mask, float("-inf"))
                # Empty rows have zero attention, as in SDPA. Avoid softmax of
                # all -inf, including its undefined backward derivatives.
                scores = torch.where(attn_mask.any(dim=-1, keepdim=True), scores, 0.0)
            attn_weights = F.softmax(scores, dim=-1)
            if attn_mask is not None:
                attn_weights = attn_weights.masked_fill(~attn_mask, 0.0)
            assert not torch.isnan(attn_weights).any(), "attention weights contains NaN"
            context_BHLD = torch.einsum("bhlm,bhmd->bhld", attn_weights, value_BHLD)
            context_BLD = context_BHLD.transpose(1, 2).reshape(B, L, self.d_model)
            assert not torch.isnan(context_BLD).any(), f"Transformer context_BLD NaN after pairwise_repr {pairwise_repr} and resulting bias {pair_bias}"

        else:
            # Perform attention
            if attn_mask is not None:
                # SDPA boolean masks use True for allowed attention pairs.
                context_BHLD = F.scaled_dot_product_attention(
                    query_BHLD, key_BHLD, value_BHLD, attn_mask=attn_mask
                )
            else:
                # No mask provided at all
                context_BHLD = F.scaled_dot_product_attention(query_BHLD, key_BHLD, value_BHLD)

            context_BLD = context_BHLD.transpose(1, 2).reshape(B, L, self.d_model)
        return self.out_proj(context_BLD)

def swiglu_correction_fn(expansion_ratio: float, d_model: int) -> int:
    # set hidden dimension to nearest multiple of 256 after expansion ratio
    return int(((expansion_ratio * d_model) + 255) // 256 * 256)


class SwiGLU(nn.Module):
    def __init__(self):
        super(SwiGLU, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return F.silu(x1) * x2


def swiglu_ln_ffn(d_model: int, expansion_ratio: float, bias: bool):
    return nn.Sequential(
        nn.LayerNorm(d_model),
        nn.Linear(
            d_model, swiglu_correction_fn(expansion_ratio, d_model) * 2, bias=bias
        ),
        SwiGLU(),
        nn.Linear(swiglu_correction_fn(expansion_ratio, d_model), d_model, bias=bias),
    )


def gelu_ln_ffn(d_model: int, expansion_ratio: float, bias: bool):
    hidden_dim = int(expansion_ratio * d_model)
    return nn.Sequential(
        nn.LayerNorm(d_model),
        nn.Linear(d_model, hidden_dim, bias=bias),
        nn.GELU(),
        nn.Linear(hidden_dim, d_model, bias=bias),
    )


class UnifiedTransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        use_geom_attn: bool = False,
        use_plain_attn: bool = True,
        v_heads: int | None = None,
        bias: bool = False,
        expansion_ratio: float = 4.0,
        residue_scaling_factor: float = 1,
        mask_and_zero_frameless: bool = False,
        qk_layernorm: bool = True,
        ffn_type: str = "swiglu",  # swiglu | gelu
        pos_enc: bool = True,
        pos_enc_type: str = "rotary",
        dim_pairwise: int | None = None,

    ):
        super().__init__()
        self.use_plain_attn = use_plain_attn
        if self.use_plain_attn:
            self.attn = MultiHeadAttention(
                d_model,
                n_heads,
                bias,
                qk_layernorm=qk_layernorm,
                pos_enc=pos_enc,
                pos_enc_type = pos_enc_type,
                dim_pairwise = dim_pairwise
            )
        self.use_geom_attn = use_geom_attn
        if self.use_geom_attn:
            from esm.layers.geom_attention import GeometricReasoningOriginalImpl

            if v_heads is None:
                raise ValueError("v_heads must be specified when use_geom_attn is True")
            self.geom_attn = GeometricReasoningOriginalImpl(
                c_s=d_model,
                v_heads=v_heads,
                bias=bias,
                mask_and_zero_frameless=mask_and_zero_frameless,
            )

        if ffn_type == "swiglu":
            self.ffn = swiglu_ln_ffn(d_model, expansion_ratio, bias)
        elif ffn_type == "gelu":
            self.ffn = gelu_ln_ffn(d_model, expansion_ratio, bias)
        else:
            raise ValueError(f"Unknown ffn_type: {ffn_type}")

        self.scaling_factor = residue_scaling_factor

    def forward(
        self,
        x: torch.Tensor,
        sequence_id: torch.Tensor,
        frames: Affine3D,
        frames_mask: torch.Tensor,
        chain_id: torch.Tensor,
        mask: torch.Tensor = None,
        pairwise_repr: torch.Tensor = None,
        pairwise_mask: torch.Tensor = None, #[B, L, L]
        res_idx: torch.Tensor = None, # [B, L]
        rotary_cos: torch.Tensor = None,
        rotary_sin: torch.Tensor = None,
        precomputed_attn_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Forward pass for the UnifiedTransformerBlock.

        Parameters
        ----------
        x : torch.Tensor[float]
            [batch_size, seq_len, d_model] Input embeddings.
        sequence_id : torch.Tensor[int]
            [batch_size, seq_len] Sequence IDs.
        frames : Affine3D
            Geometric frame information for geometric attention.
        frames_mask : torch.Tensor[bool]
            [batch_size, seq_len] Mask for valid frames.
        chain_id : torch.Tensor[int]
            [batch_size, seq_len] Chain IDs.
        mask : torch.Tensor[bool], optional
            [batch_size, seq_len] Padding mask where True = valid, False = padded.

        Returns
        -------
        torch.Tensor[float]
            [batch_size, seq_len, d_model] Output of the transformer block.
        """
        # Plain attention
        if self.use_plain_attn:
            r1 = self.attn(
                x,
                sequence_id,
                mask=mask,
                pairwise_repr=pairwise_repr,
                pairwise_mask=pairwise_mask,
                res_idx=res_idx,
                rotary_cos=rotary_cos,
                rotary_sin=rotary_sin,
                precomputed_attn_mask=precomputed_attn_mask,
            )
            x = x + r1 / self.scaling_factor

        # Geometric attention (frames_mask is already passed)
        if self.use_geom_attn:
            r2 = self.geom_attn(x, frames, frames_mask, sequence_id, chain_id)
            x = x + r2 / self.scaling_factor

        # Feed-forward network
        r3 = self.ffn(x) / self.scaling_factor
        x = x + r3

        return x



class TransformerStack(nn.Module):
    """
    A stack of transformer blocks used in the ESM-3 model. Each block is a UnifiedTransformerBlock,
    which can either be geometric attention or standard multi-head attention.

    Args:
        d_model (int): The dimensionality of the input and output feature vectors.
        n_heads (int): The number of attention heads.
        v_heads (int): The number of voting heads.
        n_layers (int): The number of transformer blocks in the stack.
        n_layers_geom (int, optional): The number of transformer blocks that use geometric attention.
        scale_residue (bool, optional): Whether to scale the residue connections in each transformer block.
        mask_and_zero_frameless (bool, optional): Whether to mask and zero frameless positions in the input.
            Only applies in the geometric attention blocks, which is conditioned on the structure
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        v_heads: int | None,
        n_layers: int,
        n_layers_geom: int = 1,
        scale_residue: bool = True,
        mask_and_zero_frameless: bool = False,
        bias: bool = False,
        qk_layernorm: bool = True,
        ffn_type: str = "swiglu",  # swiglu | gelu
        expansion_ratio: float = 8 / 3,
        pos_enc: bool = True,
        pos_enc_type: str = "rotary", # "rel"
        dim_pairwise: int | None = None,

    ):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                UnifiedTransformerBlock(
                    d_model,
                    n_heads,
                    v_heads=v_heads,
                    use_geom_attn=i < n_layers_geom,
                    residue_scaling_factor=(
                        math.sqrt(n_layers / 36) if scale_residue else 1.0
                    ),
                    expansion_ratio=expansion_ratio,
                    mask_and_zero_frameless=mask_and_zero_frameless,
                    bias=bias,
                    qk_layernorm=qk_layernorm,
                    ffn_type=ffn_type,
                    pos_enc=pos_enc,
                    pos_enc_type = pos_enc_type,
                    dim_pairwise = dim_pairwise,
                )
                for i in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        sequence_id: torch.Tensor | None = None,
        affine: Affine3D | None = None,
        affine_mask: torch.Tensor | None = None,
        chain_id: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        pairwise_mask: torch.Tensor = None, #[B, L, L]
        pairwise_repr: torch.Tensor = None, # [B, L, L, dim_pairwise]
        res_idx: torch.Tensor = None, # [B, L]
        return_hiddens: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """
        Forward pass of the TransformerStack.

        Args:
            x (torch.Tensor): The input tensor of shape (batch_size, sequence_length, d_model).
            sequence_id (torch.Tensor): The sequence ID tensor of shape (batch_size, sequence_length).
            affine (Affine3D | None): The affine transformation tensor or None.
            affine_mask (torch.Tensor | None): The affine mask tensor or None.
            chain_id (torch.Tensor): The protein chain tensor of shape (batch_size, sequence_length).
                Only used in geometric attention.

        Returns:
            post_norm: The output tensor of shape (batch_size, sequence_length, d_model).
            pre_norm: The embedding of shape (batch_size, sequence_length, d_model).
            hiddens: Stacked layer outputs when ``return_hiddens`` is True, else ``None``.
        """
        *batch_dims, _ = x.shape
        if chain_id is None:
            chain_id = torch.ones(size=batch_dims, dtype=torch.int64, device=x.device)

        # Precompute shared attention mask and rotary cos/sin tables once per stack call.
        precomputed_attn_mask = _build_attn_mask(sequence_id, mask)
        rotary_cos = rotary_sin = None
        if (
            res_idx is not None
            and len(self.blocks) > 0
            and self.blocks[0].use_plain_attn
            and self.blocks[0].attn.pos_enc
            and self.blocks[0].attn.pos_enc_type == "rotary_idx"
        ):
            rotary = self.blocks[0].attn.rotary
            res_idx_f = res_idx.to(device=x.device, dtype=torch.float32) / rotary.scaling_factor
            cos, sin = rotary.rot_compute_cos_sin_idx(res_idx_f, dtype=x.dtype)
            rotary_cos = torch.cat((cos, cos), dim=-1).unsqueeze(2)
            rotary_sin = torch.cat((sin, sin), dim=-1).unsqueeze(2)

        hiddens = [] if return_hiddens else None
        for block in self.blocks:
            x = block(
                x, sequence_id, affine, affine_mask, chain_id, mask,
                pairwise_repr=pairwise_repr, pairwise_mask=pairwise_mask,
                res_idx=res_idx, rotary_cos=rotary_cos, rotary_sin=rotary_sin,
                precomputed_attn_mask=precomputed_attn_mask,
            )
            if return_hiddens:
                hiddens.append(x)
        stacked = torch.stack(hiddens, dim=0) if return_hiddens else None
        return self.norm(x), x, stacked
