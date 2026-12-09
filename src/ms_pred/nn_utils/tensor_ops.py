"""Tensor and bit-packing helpers shared by the models; no dgl dependency."""
import math

import numpy as np
import torch

from ms_pred import common


def dec2bin(x, bits):
    """
    Convert unsigned integers to a binary representation of length `bits`.
    """
    # Torch branch
    if torch.is_tensor(x):
        mask = 2 ** torch.arange(bits, device=x.device, dtype=x.dtype)
        return x.unsqueeze(-1).bitwise_and(mask).ne(0).bool()

    # NumPy branch
    elif isinstance(x, np.ndarray):
        mask = 2 ** np.arange(bits, dtype=x.dtype)
        # x[..., None] has shape (..., 1); mask has shape (bits,)
        return (x[..., None] & mask) != 0

    else:
        raise TypeError(f"Unsupported type {type(x)}; expected torch.Tensor or numpy.ndarray")


def bin2dec(x, bits=None, dtype=torch.long):
    """
    Convert binary vectors back to unsigned integers.
    `x` is (..., bits) of booleans or 0/1 ints.
    """
    # Torch branch
    if torch.is_tensor(x):
        if bits is None:
            bits = x.shape[-1]
        powers = 2 ** torch.arange(bits, device=x.device, dtype=dtype)
        return torch.sum(x * powers, dim=-1)

    # NumPy branch
    elif isinstance(x, np.ndarray):
        if bits is None:
            bits = x.shape[-1]
        powers = 2 ** np.arange(bits, dtype=dtype)
        return np.sum(x * powers, axis=-1)

    else:
        raise TypeError(f"Unsupported type {type(x)}; expected torch.Tensor or numpy.ndarray")


def encode_bin_to_uint8(x, bits=None):
    """
    Pack a binary array (..., bits) into bytes (..., n_bytes).
    """
    # Torch branch
    if torch.is_tensor(x):
        if bits is None:
            bits = x.shape[-1]
        n_bytes = math.ceil(bits / 8)
        parts = [
            bin2dec(x[..., i*8:(i+1)*8], dtype=torch.uint8)
            for i in range(n_bytes)
        ]
        return torch.stack(parts, dim=-1)

    # NumPy branch
    elif isinstance(x, np.ndarray):
        if bits is None:
            bits = x.shape[-1]
        n_bytes = math.ceil(bits / 8)
        parts = [
            bin2dec(x[..., i*8:(i+1)*8], dtype=np.uint8)
            for i in range(n_bytes)
        ]
        return np.stack(parts, axis=-1)

    else:
        raise TypeError(f"Unsupported type {type(x)}; expected torch.Tensor or numpy.ndarray")


def decode_bin_from_uint8(x, bits):
    """
    Unpack bytes (..., n_bytes) back into a binary array (..., bits).
    """
    # Torch branch
    if torch.is_tensor(x):
        bins = dec2bin(x, 8)  # gives (..., n_bytes, 8)
        bins = bins.reshape(x.shape[:-1] + (-1,))  # collapse the last two dims
        return bins[..., :bits]

    # NumPy branch
    elif isinstance(x, np.ndarray):
        bins = dec2bin(x, 8)  # (..., n_bytes, 8), dtype=bool
        bins = bins.reshape(x.shape[:-1] + (-1,))
        return bins[..., :bits]

    else:
        raise TypeError(f"Unsupported type {type(x)}; expected torch.Tensor or numpy.ndarray")


def form_vec_to_mass(node_feat):
    device, dtype = node_feat.device, node_feat.dtype
    mass_vec = torch.tensor(common.CHEM_MASSES, device=device, dtype=dtype)
    # if embed_elem_group:
    #     mass_vec = torch.cat((mass_vec, torch.zeros((common.ELEMENT_GROUP_DIM, 1), device=device, dtype=dtype)), 0)
    # mass_vec = torch.cat((mass_vec, torch.arange(common.MAX_H, device=device) * common.ELEMENT_TO_MASS["H"]))
    masses = node_feat[:, :mass_vec.shape[0]] @ mass_vec
    return masses.squeeze(-1)


def np_like_unique(x, dim=-1):
    """
    torch.unique returns all occurrences in inverse_index, while np.unique returns the first occurrence
    https://github.com/pytorch/pytorch/issues/36748#issuecomment-1072093200
    """
    unique, inverse = torch.unique(x, return_inverse=True, dim=dim)
    perm = torch.arange(inverse.size(dim), dtype=inverse.dtype, device=inverse.device)
    inverse, perm = inverse.flip([dim]), perm.flip([dim])
    rev_idx = inverse.new_full((unique.size(dim),), perm.max()+1).scatter_reduce_(dim, inverse, perm, reduce='min') # always return the first occurrence
    return unique, rev_idx
