from typing import Tuple
import numpy as np
import torch
import torch.nn as nn
import xatlas
from torch import Tensor


class Unwrapper(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(
        self,
        vertex_positions: Tensor,
        vertex_normals: Tensor,
        triangle_idxs: Tensor,
        island_padding: float,
    ) -> Tuple[Tensor, Tensor]:
        device = vertex_positions.device
        pos_np = vertex_positions.detach().cpu().numpy().astype(np.float32)
        faces_np = triangle_idxs.detach().cpu().numpy().astype(np.uint32)

        # Single-pass xatlas parameterization (preserves exact triangle order)
        _, indices, uvs = xatlas.parametrize(pos_np, faces_np)
        unique_uv = torch.from_numpy(uvs.astype(np.float32)).to(device)
        vtex_idx = torch.from_numpy(indices.astype(np.int64)).to(device)
        return unique_uv, vtex_idx
