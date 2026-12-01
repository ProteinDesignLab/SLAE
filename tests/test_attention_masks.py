"""Attention isolation must hold in SDPA and relative-bias implementations."""
import pytest
import torch

from SLAE.nn.transformer_stack import MultiHeadAttention, TransformerStack


@pytest.fixture(params=["cpu", "cuda"], autouse=True)
def inference_device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    with torch.device(request.param):
        yield


POSITION_TYPES = ("rotary_idx", "rel", "rel_bert", "rel_lookup")


def stack(kind, layers=1):
    torch.manual_seed(19)
    return TransformerStack(
        d_model=8, n_heads=2, v_heads=None, n_layers=layers,
        n_layers_geom=0, scale_residue=False, ffn_type="gelu",
        expansion_ratio=2, pos_enc_type=kind, dim_pairwise=4,
    )


def run(model, x, **kwargs):
    res_idx = torch.arange(x.shape[1]).expand(x.shape[0], -1)
    return model(x, res_idx=res_idx, **kwargs)[0]


@pytest.mark.parametrize("kind", POSITION_TYPES)
@pytest.mark.parametrize("sequence_ids", [False, True])
def test_unequal_length_batch_matches_individual_sequences(kind, sequence_ids):
    model = stack(kind)
    x = torch.randn(2, 5, 8)
    mask = torch.tensor([[True, True, False, False, False], [True] * 5])
    # Legacy decoders supply [B,L,1] IDs and padding masks.
    ids = torch.zeros(2, 5, 1, dtype=torch.long) if sequence_ids else None
    actual = run(model, x, mask=mask[..., None], sequence_id=ids)
    for row, length in enumerate([2, 5]):
        expected = run(model, x[row:row + 1, :length])
        torch.testing.assert_close(actual[row, :length], expected[0], atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("kind", POSITION_TYPES)
@pytest.mark.parametrize("use_padding", [False, True])
def test_packed_sequences_and_padding_are_isolated(kind, use_padding):
    model = stack(kind, layers=2)
    # A small clamp makes any accidental clamping of masked logits observable.
    for block in model.blocks:
        block.attn.attn_softclamp_value = 0.5
    x = torch.randn(2, 5, 8)
    ids = torch.tensor([[0, 0, 1, 1, 0], [2, 2, 3, 3, 2]])
    mask = torch.tensor([[True] * 4 + [False]] * 2) if use_padding else None
    changed = x.clone()
    changed[:, 2:4] = torch.randn(2, 2, 8) * 20
    if use_padding:
        changed[:, 4] = torch.randn(2, 8) * 20
    baseline = run(model, x, sequence_id=ids, mask=mask)
    actual = run(model, changed, sequence_id=ids, mask=mask)
    torch.testing.assert_close(actual[:, :2], baseline[:, :2], atol=0, rtol=0)


@pytest.mark.parametrize("kind", POSITION_TYPES)
@pytest.mark.parametrize("softclamp", [False, True])
def test_fully_masked_rows_have_zero_attention_and_finite_gradients(kind, softclamp):
    torch.manual_seed(21)
    attn = MultiHeadAttention(8, 2, pos_enc_type=kind, dim_pairwise=4,
                              enable_attn_softclamp=softclamp)
    x = torch.randn(2, 4, 8, requires_grad=True)
    mask = torch.tensor([[False] * 4, [True, True, False, False]])
    ids = torch.tensor([[0, 0, 1, 1], [0, 0, 1, 1]])
    result = attn(x, seq_id=ids, mask=mask, res_idx=torch.arange(4).expand(2, -1))
    assert torch.isfinite(result).all()
    torch.testing.assert_close(result[0], torch.zeros_like(result[0]), atol=0, rtol=0)
    torch.testing.assert_close(result[1, 2:], torch.zeros_like(result[1, 2:]), atol=0, rtol=0)
    result.square().sum().backward()
    assert torch.isfinite(x.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in attn.parameters() if p.grad is not None)



def test_rotary_legacy_zero_ids_match_unpacked_padding_behavior():
    model = stack("rotary_idx")
    x = torch.randn(2, 5, 8)
    for mask in (None, torch.tensor([[True, True, False, False, False], [True] * 5])):
        expected = run(model, x, mask=mask)
        actual = run(model, x, mask=mask, sequence_id=torch.zeros(2, 5, 1, dtype=torch.long))
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_relative_chain_mask_and_single_token_dimensions():
    model = stack("rel")
    attn = model.blocks[0].attn
    x = torch.randn(1, 1, 8)
    # Singleton batch and length must remain present in relative embeddings.
    same_chain = torch.ones(1, 1, 1, dtype=torch.bool)
    different_chain = ~same_chain
    query = torch.zeros_like(x)
    embedding = attn.rel_pos(query, query, chain_mask=same_chain)
    assert embedding.shape == (1, 1, 1, 4)
    seen = []
    handle = attn.rel_pos.register_forward_hook(lambda module, args, output: seen.append(output))
    try:
        result = run(model, x, pairwise_mask=different_chain)
    finally:
        handle.remove()
    torch.testing.assert_close(seen[0], attn.rel_pos(query, query, chain_mask=different_chain))
    assert not torch.equal(seen[0], embedding)
    assert torch.isfinite(result).all()
