"""Inference optimizations preserve coordinates and avoid unused quadratic heads."""
from unittest.mock import patch

import pytest
import torch
from torch_geometric.data import Data

from SLAE.inference import encode_decode
from SLAE.model.decoder import AllAtomDecoder
from SLAE.nn.transformer_stack import TransformerStack
from SLAE.util.constants import FILL


@pytest.fixture(params=["cpu", "cuda"], autouse=True)
def inference_device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    with torch.device(request.param):
        yield


def decoder(**overrides):
    config = dict(
        d_in=8, d_model=16, n_heads=2, n_layers=2, decoder_proj=True,
        struct_out="linear_aa", res_idx_chainbreak=False, dim_pairwise=4,
        pos_enc_type="rotary_idx", seq_mlp_hidden_dim=[8, 8], seq_mlp_out_dim=23,
        sc_message_hidden_dim=8, sc_distance_hidden_dim=8,
    )
    config.update(overrides)
    return AllAtomDecoder(**config).eval()


@pytest.mark.parametrize("eng_after_tfm", [False, True])
@pytest.mark.parametrize("empty_row", [False, True])
@torch.no_grad()
def test_coordinate_only_decode_matches_full_outputs(eng_after_tfm, empty_row):
    torch.manual_seed(42)
    model = decoder(eng_after_tfm=eng_after_tfm)
    lengths = [3, 0, 5] if empty_row else [3, 5]
    mask = torch.arange(5)[None, :] < torch.tensor(lengths)[:, None]
    x = torch.randn(len(lengths), 5, 8)
    batch = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))
    res_idx = torch.arange(5).expand(len(lengths), -1)
    expected = model(x, mask, batch=batch, res_idx=res_idx)
    with patch.object(model.pairwise_energy_feat, "forward", side_effect=AssertionError("unused energy")), \
         patch.object(model.pairwise_classification_head, "forward", side_effect=AssertionError("unused pairs")):
        actual = model(x, mask, batch=batch, res_idx=res_idx, return_pairwise=False)
    for key in ("backbone_coords", "sidechain_coords", "seq_pred", "atom_mask"):
        torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
    for key in ("pred_eng", "dist_pair_logits", "contact_logits"):
        assert actual[key] is None
        assert expected[key] is not None
    if empty_row:
        assert not actual["atom_mask"][1].any()
        assert not actual["backbone_coords"][1].any()


@torch.no_grad()
def test_decode_with_optional_residue_indices():
    model = decoder(pos_enc=False, res_idx_chainbreak=True)
    output = model(torch.randn(1, 3, 8), torch.ones(1, 3, dtype=torch.bool),
                   batch=torch.zeros(3, dtype=torch.long), return_pairwise=False)
    assert output["backbone_coords"].shape == (1, 3, 3, 3)
    assert torch.isfinite(output["backbone_coords"]).all()


@torch.no_grad()
def test_stack_shared_rotary_and_optional_hiddens_match_per_layer_reference():
    torch.manual_seed(43)
    model = TransformerStack(16, 2, None, 3, n_layers_geom=0,
                             pos_enc_type="rotary_idx", dim_pairwise=4).eval()
    x = torch.randn(2, 7, 16)
    ids = torch.tensor([[1, 2, 5, 6, 9, 12, 13], [4, 5, 6, 7, 8, 9, 10]])
    mask = torch.tensor([[True] * 5 + [False] * 2, [True] * 7])
    expected, _, hiddens = model(x, res_idx=ids, mask=mask)
    assert hiddens.shape == (3, 2, 7, 16)
    actual, _, omitted = model(x, res_idx=ids, mask=mask, return_hiddens=False)
    assert omitted is None
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    reference = x
    for block in model.blocks:
        reference = block(reference, None, None, None, None, mask=mask, res_idx=ids)
    torch.testing.assert_close(actual, model.norm(reference), atol=0, rtol=0)


@torch.no_grad()
def test_encode_decode_masks_atoms_and_skips_pairwise_heads():
    model = decoder()
    embeddings = torch.randn(8, 8)
    batch = Data(residue_batch=torch.tensor([0] * 3 + [1] * 5),
                 residue_id=torch.arange(5).expand(2, -1))

    def encoder(data):
        return {"residue_embedding": embeddings}

    with patch.object(model.pairwise_energy_feat, "forward", side_effect=AssertionError("unused energy")), \
         patch.object(model.pairwise_classification_head, "forward", side_effect=AssertionError("unused pairs")):
        output = encode_decode(encoder, model, batch)
    assert output["backbone_coords"].shape == (2, 5, 3, 3)
    assert output["sidechain_coords"].shape == (2, 5, 34, 3)
    assert output["allatom_coords"].shape == (2, 5, 37, 3)
    invalid = ~output["atom_mask"]
    assert invalid.any()
    assert (output["allatom_coords"][invalid] == FILL).all()
    for row, length in enumerate([3, 5]):
        assert output["coords_per_sample"][row].shape == (length, 37, 3)
        torch.testing.assert_close(output["coords_per_sample"][row],
                                   output["allatom_coords"][row, :length].cpu())
