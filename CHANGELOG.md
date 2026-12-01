# Changelog

## v0.1

Inference fixes and optimizations for the existing SLAE protein autoencoder,
adapted from the shared model code in SLAE_multistate and SLAE_ncAA.
The package version remains `0.1.0`.

### Fixes

- Use consistent attention-mask semantics for padding and sequence isolation in
  both standard attention and the existing relative-position attention modes;
  fully masked rows produce finite outputs.
- Preserve singleton dimensions in relative-position embeddings and pass chain
  masks to the correct argument.
- Evaluate polynomial cutoffs consistently across repeated calls instead of
  allowing TorchScript profiling to change which near-boundary edges are active.
- Handle optional residue indices without unconditional indexing or an undefined
  chain mask, and index residue IDs on their own device.
- Apply the returned atom mask to `encode_decode`'s `allatom_coords`, matching the
  documented `FILL` convention and `coords_per_sample`.
- Correct the documented coordinate split to 3 backbone slots (N, CA, C) and 34
  remaining atom37 slots (including O).

### Optimizations

- Reuse edge displacement vectors within each encoder call while retaining the
  distance epsilon convention used by the pretrained checkpoints.
- Keep neighbor normalization on the tensor's device and compact active edges
  once for uniform Allegro cutoffs; retain the general path for tapered cutoffs
  and refresh the choice when loading a checkpoint.
- Compute shared attention masks and rotary tables once per transformer stack
  and avoid stacking unused hidden states during decoding.
- Skip energy, contact, and distogram heads in `encode_decode`, which only returns
  coordinates; direct decoder calls retain those outputs by default and can
  explicitly opt out with `return_pairwise=False`.
- Transfer residue lengths to the CPU once per inference batch.

### Compatibility and scope

The pretrained architecture, parameter shapes, default configuration, checkpoint
files, and public API entry points are unchanged. Existing encoder/decoder and
Lightning checkpoint layouts remain supported. This release adds no training
pipeline, non-canonical amino-acid support, or multistate capabilities.
Correctness fixes can change outputs in the affected masking and cutoff cases;
this is not a new model checkpoint or a claim of improved reconstruction quality.

Source snapshots: SLAE_multistate/SLAEflow `d91a911` (shared Allegro and decoder
optimizations) and SLAE_ncAA `db040d5` (shared attention, rotary, and cutoff fixes).

### Validation

- 93 regression tests passed, including CPU and CUDA attention, decoder, and
  encoder checks; lint and whitespace checks passed.
- Compared against public SLAE commit `078b94e` using both released checkpoints
  (verified against their Git LFS SHA-256 hashes), on an NVIDIA A30 MIG 1g.6gb
  with PyTorch 2.6.0 / CUDA 12.4, FP32, and TF32 disabled.
- Tested nine proteins (1PGA, 1UBQ, 2LZM, 5PTI, 1TEN, 1SHG, 2CI2, 1RX2, 3LZT)
  and three unequal-length batches (1PGA + 1UBQ, 5PTI + 1SHG, 1PGA + 1TEN):
  24 checkpoint/batch comparisons in total. Each checkpoint ran in a fresh
  process, with three warm-up and three timed passes per case.

| Reconstruction measure | Maximum absolute change |
| --- | ---: |
| Aligned C-alpha RMSD | 0.00001192 angstrom |
| Aligned backbone RMSD (N, CA, C) | 0.00001177 angstrom |
| Aligned all-atom RMSD | 0.00001077 angstrom |
| All-atom lDDT (0-1 scale) | 0.00000436 |

Atom masks matched exactly; the maximum raw coordinate difference was
0.00006724 angstrom. Encoder state shapes matched, with maximum atom/residue
embedding differences of 0.00007821 / 0.00001431. These are FP32 numerical
differences, rather than bitwise equality; reconstruction quality was preserved
on the tested structures. RMSD uses rigid alignment, and metrics exclude absent
reference atoms and atoms masked by the decoder.

On this GPU and test set, the mean of per-case median inference times decreased
from 782 to 735 ms, and peak allocated GPU memory decreased from 5,177 to 4,782 MiB.
These timings are specific to this validation setup.
