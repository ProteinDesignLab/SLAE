"""Active-edge optimization preserves values, gradients."""
import copy
import math

import pytest
import torch
from torch_geometric.data import Data

from SLAE.nn._allegro_module import Allegro_Module
from SLAE.nn._edgewise import EdgewiseEnergySum


def model(**kwargs):
    config = dict(num_layers=2, num_types=3, r_max=4., env_embed_multiplicity=4,
                  two_body_latent_kwargs={"mlp_latent_dimensions": [8, 8]},
                  latent_kwargs={"mlp_latent_dimensions": [8]},
                  env_embed_kwargs={"mlp_latent_dimensions": []},
                  irreps_in={"edge_attr": "0e + 1o", "edge_embedding": "3x0e",
                             "node_features": "3x0e"})
    config.update(kwargs)
    return Allegro_Module(**config)


def batch(device):
    return Data(edge_index=torch.tensor([[0,0,1,1,2,2,3,3], [1,2,0,3,0,3,1,2]], device=device),
                edge_attr=torch.randn(8,4,device=device,requires_grad=True),
                edge_embedding=torch.randn(8,3,device=device,requires_grad=True),
                node_features=torch.randn(4,3,device=device,requires_grad=True),
                edge_distance=torch.tensor([.5,1.,2.,3.9,4.,5.,1.3,.8],device=device,requires_grad=True),
                avg_num_neighbors=torch.tensor(2.,device=device))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("cutoff", ["polynomial", "cosine"])
@pytest.mark.parametrize("resnet", [True, False])
@pytest.mark.parametrize("layers", [1, 2])
def test_active_edges_match_legacy_forward_backward(device, cutoff, resnet, layers):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(51)
    fast = model(cutoff_type=cutoff, latent_resnet=resnet, num_layers=layers).to(device)
    slow = model(cutoff_type=cutoff, latent_resnet=resnet, num_layers=layers).to(device)
    slow.load_state_dict(fast.state_dict(), strict=True)
    slow._uniform_cutoff = False
    x = batch(device)
    y = Data(**{k: v.detach().clone().requires_grad_(v.requires_grad) for k, v in x})
    a = fast(x)
    b = slow(y)
    torch.testing.assert_close(a.edge_energy, b.edge_energy, atol=2e-6, rtol=2e-5)
    assert not a.edge_energy[4:6].count_nonzero()
    a.edge_energy.square().sum().backward()
    b.edge_energy.square().sum().backward()
    for key in ("edge_attr", "edge_embedding", "node_features", "edge_distance"):
        torch.testing.assert_close(x[key].grad, y[key].grad, atol=3e-6, rtol=3e-5)
    for (name, p), (_, q) in zip(fast.named_parameters(), slow.named_parameters()):
        assert (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, atol=3e-6, rtol=3e-5, msg=name)


def test_checkpoint_cutoffs_refresh_fast_path_without_new_state_keys():
    uniform = model()
    tapered = model(per_layer_cutoffs=[4.,3.,2.])
    assert uniform._uniform_cutoff and not tapered._uniform_cutoff
    assert uniform.state_dict().keys() == tapered.state_dict().keys()
    uniform_state = copy.deepcopy(uniform.state_dict())
    uniform.load_state_dict(tapered.state_dict(), strict=True)
    assert not uniform._uniform_cutoff
    uniform.load_state_dict(uniform_state, strict=True)
    assert uniform._uniform_cutoff


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_edgewise_normalization_matches_scalar_reference(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    module = EdgewiseEnergySum("edge_embed", out_field="result", reduce="sum", embed_dim=3,
                               irreps_in={"edge_embed": "3x0e"}).to(device)
    values = torch.randn(5,3,device=device,requires_grad=True)
    centers = torch.tensor([0,0,1,2,2],device=device)
    data = Data(edge_index=torch.stack([centers,centers]), atom_type=torch.arange(3,device=device),
                edge_embed=values, avg_num_neighbors=torch.tensor(1.7,device=device))
    result = module(data).result
    reference = values.new_zeros(3,3).index_add(0,centers,values) / math.sqrt(float(data.avg_num_neighbors))
    torch.testing.assert_close(result, reference)
    torch.testing.assert_close(torch.autograd.grad(result.sum(), values)[0],
                               torch.autograd.grad(reference.sum(), values)[0])


@pytest.mark.parametrize("distances", [[0., 1., 3.9, 3.9999, 4., 5.], [3.99999] * 8])
def test_polynomial_cutoff_is_identical_across_repeated_calls(distances):
    from SLAE.nn.cutoffs import polynomial_cutoff_broadcasted

    x = torch.tensor(distances)
    radii = torch.tensor([4., 4., 4.])
    expected = polynomial_cutoff_broadcasted(x, radii)
    for _ in range(8):
        torch.testing.assert_close(polynomial_cutoff_broadcasted(x, radii), expected, atol=0, rtol=0)


def test_shared_edge_vectors_preserve_released_distance_convention():
    from SLAE.nn.embedding._edge import RadialBasisEdgeEncoding, SphericalHarmonicEdgeAttrs

    radial = RadialBasisEdgeEncoding(basis_kwargs={"r_max": 4., "num_basis": 4},
                                    cutoff_kwargs={"r_max": 4.})
    harmonic = SphericalHarmonicEdgeAttrs(1)
    data = Data(pos=torch.tensor([[0., 0., 0.], [1., 2., 3.], [1., 2., 3.]]),
                edge_index=torch.tensor([[0, 1, 2], [1, 0, 1]]))
    for offset in (0., 2.):
        data.pos[0, 0] = offset
        vectors = data.pos[data.edge_index[0]] - data.pos[data.edge_index[1]]
        actual = harmonic(radial(data.clone(), edge_vectors=vectors), edge_vectors=vectors)
        separate = harmonic(radial(data.clone()))
        reference = torch.pairwise_distance(data.pos[data.edge_index[0]],
                                            data.pos[data.edge_index[1]]).clamp_min(1e-6)
        torch.testing.assert_close(actual.edge_distance, reference, atol=0, rtol=0)
        torch.testing.assert_close(actual.edge_embedding, separate.edge_embedding, atol=0, rtol=0)
        torch.testing.assert_close(actual.edge_attr, separate.edge_attr, atol=0, rtol=0)
