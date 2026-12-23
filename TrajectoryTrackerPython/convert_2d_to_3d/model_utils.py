from convert_2d_to_3d.projector import dehomogenize
from enum import StrEnum
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from typing import Protocol


class ModelType(StrEnum): # Values are subfolder names
    FullModel = "full"
    BounceModel = "bounce"
    OriginalModel = "original" # The model as implemented in the paper by Ponglertnapakorn & Suwajanakorn (2025)


class ClassificationModelType(StrEnum):
    BounceNetwork = "bounce"
    EOTNetwork = "eot"


class TypedModel(Protocol): # All models used in other scripts must conform to this
    model_type: ModelType

    def forward(self, inputs: dict) -> dict: ...



def safe_divide(numerator, denominator, eps=1e-8):
    sign = torch.where(denominator >= 0, 1.0, -1.0)
    safe_denom = torch.where(denominator.abs() < eps, sign * eps, denominator)
    return numerator / safe_denom


def mask(x, lengths, max_len, remove_last_step=False):
    """
    - x is (N, L, D)
    - lengths is (N,)
    Replaces all values at padded positions with zeros
    """
    positions = torch.arange(max_len, device=lengths.device).unsqueeze(0)  # (1, L)
    lengths = lengths.unsqueeze(-1) # (N, 1)
    mask = (positions < (lengths if not remove_last_step else lengths - 1)).unsqueeze(-1) # (N, L, 1) from broadcasting; < due to zero indexing

    return torch.where(mask, x, torch.zeros_like(x))


def reverse_valid_prefix(x, lengths):
    """
    Inputs
    -  x is (N, L, D)
    - lengths is (N,)

    Returns
    - A reversed sequence, ignoring padding (which remains at end)
    """
    N, L, D = x.shape[0], x.shape[1], x.shape[2]

    positions = torch.arange(L, device=x.device).unsqueeze(0).expand(N, L)  # (N, L)
    lengths = lengths.to(x.device).unsqueeze(1)  # (N, 1)

    reversed_positions = lengths - 1 - positions # These are indices of which element should be moved to the corresponding position; (N, L)

    is_valid = positions < lengths # (N, L)
    indices = torch.where(is_valid, reversed_positions, positions).unsqueeze(-1)  # (N, L, 1); padding stays at end
    indices = indices.expand(-1, -1, D) # (N, L, D)

    return torch.gather(x, dim=1, index=indices) # (N, L, D); looks up the corresponding reversed/padding indicies for the L dimension


def run_lstm_with_packing(lstm, x, lengths):
    """
    Returns a padded (N, L, D*2) tensor (for bidirectional lstms); Pytorch natural pack padding functionality
    """
    packed_in = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
    packed_out, _ = lstm(packed_in)
    out, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=x.shape[1])
    return out


def obtain_ray_representation(x: torch.Tensor, intrinsics: torch.Tensor, extrinsics: torch.Tensor):
    """
    x is (N, L, 2); sequence of image coords
    intrinsics is (N, 3, 3)
    extrinsics is (N, 4, 4)
    Returns c, d; both of shapes (N, L, 3)
    """

    if x.shape[2] != 2:
        raise ValueError("x must have shape (N, L, 2)")
    if intrinsics.shape[1] != 3 or intrinsics.shape[2] != 3:
        raise ValueError("intrinsics must have shape (N, 3, 3)")
    if extrinsics.shape[1] != 4 or extrinsics.shape[2] != 4:
        raise ValueError("extrinsics must have shape (N, 4, 4)")

    N, L = x.shape[0], x.shape[1]
    E_inv = torch.linalg.inv(extrinsics) # Maps cam coords to world coords in homogenous form; (4, 4)

    origin_homogeneous = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=E_inv.dtype, device=E_inv.device)
    c_batch = dehomogenize(torch.matmul(E_inv, origin_homogeneous)) # (N, 3)
    c = c_batch.unsqueeze(1).expand(N, L, 3)  # (N, L, 3)

    fx = intrinsics[:, 0, 0].unsqueeze(-1)  # (N, 1)
    fy = intrinsics[:, 1, 1].unsqueeze(-1)
    cx = intrinsics[:, 0, 2].unsqueeze(-1)
    cy = intrinsics[:, 1, 2].unsqueeze(-1)

    d_X_cam = (x[:, :, 0] - cx) / fx  # (N, L)
    d_Y_cam = (x[:, :, 1] - cy) / fy  # (N, L)
    d_Z_cam = torch.ones((N, L), dtype=x.dtype, device=x.device)
    d_extra_cam = torch.zeros((N, L), dtype=x.dtype, device=x.device) # Homogeneous direction coord
    d_cam = torch.stack((d_X_cam, d_Y_cam, d_Z_cam, d_extra_cam), dim=-1) # (N, L, 4)
    d_cam = d_cam.unsqueeze(-1) # (N, L, 4, 1)

    # Squeeze because matmul final shape is (N, L, 4, 1); E_inv changes from (N, 1, 4, 4) to (N, L, 4, 4) by broadcasting
    d = dehomogenize(torch.matmul(E_inv.unsqueeze(1), d_cam).squeeze(-1)) # (N, L, 3)

    return c, d


def obtain_intersection_representation(c: torch.Tensor, d: torch.Tensor):
    """
    c & d both (N, L, 3)
    """

    if c.shape[2] != 3 or d.shape[2] != 3:
        raise ValueError("c & d must both have shapes (N, L, 3)")

    c_x, c_y, c_z = c[:, :, 0], c[:, :, 1], c[:, :, 2] # (N, L)
    d_x, d_y, d_z = d[:, :, 0], d[:, :, 1], d[:, :, 2] # (N, L)

    pg_x = c_x - c_y * safe_divide(d_x, d_y) # (N, L)
    pg_z = c_z - c_y * safe_divide(d_z, d_y) # (N, L)
    pv_y = c_y - c_x * safe_divide(d_y, d_x) # (N, L)
    pv_z = c_z - c_x * safe_divide(d_z, d_x) # (N, L)

    return torch.stack((pg_x, pg_z, pv_y, pv_z), dim=-1) # (N, L, 4)


def obtain_coords_from_height(c: torch.Tensor, d: torch.Tensor, h: torch.Tensor):
    """
    c & d are (N, L, 3)
    h is (N, L, 1)
    """
    c_x, c_y, c_z = c[:, :, 0], c[:, :, 1], c[:, :, 2] # (N, L)
    d_x, d_y, d_z = d[:, :, 0], d[:, :, 1], d[:, :, 2] # (N, L)

    h = h.squeeze(-1) # (N, L)

    x = c_x + (h - c_y) * safe_divide(d_x, d_y) # (N, L)
    z = c_z + (h - c_y) * safe_divide(d_z, d_y) # (N, L)

    return torch.stack((x, h, z), dim=-1) # (N, L, 3)


def obtain_token_positions(tokens: torch.Tensor, lengths, min_threshold, nms_radius):
    """
    Essentially non-maximum suppression for tokens (EOT or bounce)
    - tokens is (N, L, 1)
    - Returns positions, which is (N, L, 1); true tokens are marked with 1, others with 0
    """
    L = tokens.shape[1]
    masked_tokens = mask(tokens, lengths, L).squeeze(-1) # Prevent padded probs from ruining nms; (N, L)
    local_maxes  = F.max_pool1d(masked_tokens.unsqueeze(1), kernel_size=2*nms_radius+1, stride=1, padding=nms_radius).squeeze(1) # max_pool1d requires channel dim; (N, L)
    positions = ((masked_tokens >= local_maxes) & (masked_tokens >= min_threshold)) # (N, L)
    positions = positions.unsqueeze(-1).float() # (N, L, 1)

    return positions # (N, L, 1)