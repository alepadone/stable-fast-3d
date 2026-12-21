import torch
import torch.nn as nn
from torch import Tensor


class TextureBaker(nn.Module):
    def __init__(self):
        super().__init__()

    def rasterize(
        self,
        uv: Tensor,
        face_indices: Tensor,
        bake_resolution: int,
    ) -> Tensor:
        device = uv.device
        H = W = bake_resolution
        rast = torch.zeros((H, W, 4), dtype=torch.float32, device=device)
        rast[..., 3] = -1.0

        faces = face_indices.long()
        # Convert OpenGL/glTF bottom-left UV origin (v=0 at bottom) to image top-left pixel rows (y=0 at top)
        uv_img = torch.stack([uv[:, 0], 1.0 - uv[:, 1]], dim=-1)
        v0 = uv_img[faces[:, 0]] * bake_resolution
        v1 = uv_img[faces[:, 1]] * bake_resolution
        v2 = uv_img[faces[:, 2]] * bake_resolution

        # Process in chunks to keep VRAM flat on GTX 1060
        chunk_size = 4096
        for start in range(0, faces.shape[0], chunk_size):
            end = min(start + chunk_size, faces.shape[0])
            a, b, c = v0[start:end], v1[start:end], v2[start:end]

            min_xy = torch.floor(torch.minimum(torch.minimum(a, b), c)).long().clamp(0, bake_resolution - 1)
            max_xy = torch.ceil(torch.maximum(torch.maximum(a, b), c)).long().clamp(0, bake_resolution - 1)

            denom = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
            valid_tri = denom.abs() > 1e-8
            denom = torch.where(valid_tri, denom, torch.ones_like(denom))

            for i in range(a.shape[0]):
                if not valid_tri[i]:
                    continue
                x0, y0 = min_xy[i, 0].item(), min_xy[i, 1].item()
                x1, y1 = max_xy[i, 0].item(), max_xy[i, 1].item()
                if x1 < x0 or y1 < y0:
                    continue

                px = torch.arange(x0, x1 + 1, device=device, dtype=torch.float32) + 0.5
                py = torch.arange(y0, y1 + 1, device=device, dtype=torch.float32) + 0.5
                gy, gx = torch.meshgrid(py, px, indexing="ij")

                w0 = ((b[i, 1] - c[i, 1]) * (gx - c[i, 0]) + (c[i, 0] - b[i, 0]) * (gy - c[i, 1])) / denom[i]
                w1 = ((c[i, 1] - a[i, 1]) * (gx - c[i, 0]) + (a[i, 0] - c[i, 0]) * (gy - c[i, 1])) / denom[i]
                w2 = 1.0 - w0 - w1

                inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
                if inside.any():
                    sub = rast[y0:y1 + 1, x0:x1 + 1]
                    sub[inside, 0] = w0[inside]
                    sub[inside, 1] = w1[inside]
                    sub[inside, 2] = w2[inside]
                    sub[inside, 3] = float(start + i)

        return rast

    def get_mask(self, rast: Tensor) -> Tensor:
        return rast[..., -1] >= 0

    def interpolate(
        self,
        attr: Tensor,
        rast: Tensor,
        face_indices: Tensor,
        uv: Tensor = None,
    ) -> Tensor:
        H, W, _ = rast.shape
        out = torch.zeros((H, W, attr.shape[-1]), dtype=attr.dtype, device=attr.device)
        mask = self.get_mask(rast)
        if not mask.any():
            return out

        tri_idx = rast[mask, 3].long()
        bary = rast[mask, :3]
        faces = face_indices.long()[tri_idx]

        a0 = attr[faces[:, 0]]
        a1 = attr[faces[:, 1]]
        a2 = attr[faces[:, 2]]
        out[mask] = bary[:, 0:1] * a0 + bary[:, 1:2] * a1 + bary[:, 2:3] * a2
        return out

    def forward(
        self,
        attr: Tensor,
        uv: Tensor,
        face_indices: Tensor,
        bake_resolution: int,
    ) -> Tensor:
        rast = self.rasterize(uv, face_indices, bake_resolution)
        return self.interpolate(attr, rast, face_indices, uv)
