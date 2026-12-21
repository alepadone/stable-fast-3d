from comfy_api.latest import Types

import base64
import logging
import os
import sys
from contextlib import nullcontext

_root = os.path.dirname(__file__)
for _path in (_root, os.path.join(_root, "uv_unwrapper"), os.path.join(_root, "texture_baker")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import comfy.model_management
import folder_paths
import numpy as np
import torch
import trimesh
from PIL import Image
from trimesh.exchange import gltf

from sf3d.system import SF3D
from sf3d.utils import resize_foreground

SF3D_CATEGORY = "StableFast3D"
SF3D_MODEL_NAME = "stabilityai/stable-fast-3d"


# Register ComfyUI/models/sf3d directory for the model dropdown
_sf3d_models_dir = os.path.join(folder_paths.models_dir, "sf3d")
os.makedirs(_sf3d_models_dir, exist_ok=True)
folder_paths.add_model_folder_path("sf3d", _sf3d_models_dir)


class StableFast3DLoader:
    CATEGORY = SF3D_CATEGORY
    FUNCTION = "load"
    RETURN_NAMES = ("sf3d_model",)
    RETURN_TYPES = ("SF3D_MODEL",)

    @classmethod
    def INPUT_TYPES(cls):
        files = folder_paths.get_filename_list("sf3d")
        if not files:
            files = ["model.safetensors"]
        return {
            "required": {
                "model_name": (files,),
            }
        }


    def load(self, model_name):
        device = comfy.model_management.get_torch_device()
        model_path = folder_paths.get_full_path("sf3d", model_name)

        if model_path and os.path.exists(model_path):
            model_dir = os.path.dirname(model_path)
            weight_file = os.path.basename(model_path)
            model = SF3D.from_pretrained(
                model_dir,
                config_name="config.yaml",
                weight_name=weight_file,
                device=device,
                dtype=torch.float16,
            )
        else:
            model = SF3D.from_pretrained(
                SF3D_MODEL_NAME,
                config_name="config.yaml",
                weight_name=model_name,
                device=device,
                dtype=torch.float16,
            )

        model.eval()
        return (model,)


class StableFast3DPreview:
    CATEGORY = SF3D_CATEGORY
    FUNCTION = "preview"
    OUTPUT_NODE = True
    RETURN_TYPES = ()

    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"mesh": ("MESH",)}}

    def preview(self, mesh):
        glbs = []
        for m in mesh:
            scene = trimesh.Scene(m)
            glb_data = gltf.export_glb(scene, include_normals=True)
            glb_base64 = base64.b64encode(glb_data).decode("utf-8")
            glbs.append(glb_base64)
        return {"ui": {"glbs": glbs}}


class StableFast3DSampler:
    CATEGORY = SF3D_CATEGORY
    FUNCTION = "predict"
    RETURN_NAMES = ("model_3d",)
    RETURN_TYPES = ("FILE_3D_GLB",)

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("SF3D_MODEL",),
                "image": ("IMAGE",),
                "foreground_ratio": (
                    "FLOAT",
                    {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
                "texture_resolution": (
                    "INT",
                    {"default": 1024, "min": 512, "max": 2048, "step": 256},
                ),
            },
            "optional": {
                "mask": ("MASK",),
                "remesh": (["none", "triangle"],),
                "vertex_count": (
                    "INT",
                    {"default": -1, "min": -1, "max": 20000, "step": 1},
                ),
            },
        }

    def predict(
        s,
        model,
        image,
        foreground_ratio,
        texture_resolution,
        mask=None,
        remesh="none",
        vertex_count=-1,
    ):
        if image.shape[0] != 1:
            raise ValueError("Only one image can be processed at a time")

        pil_image = Image.fromarray(
            torch.clamp(torch.round(255.0 * image[0]), 0, 255)
            .type(torch.uint8)
            .cpu()
            .numpy()
        )

        if mask is not None:
            mask_np = np.clip(255.0 * mask[0].detach().cpu().numpy(), 0, 255).astype(
                np.uint8
            )
            mask_pil = Image.fromarray(mask_np, mode="L")
            pil_image.putalpha(mask_pil)
        else:
            if image.shape[3] != 4:
                pil_image = pil_image.convert("RGBA")

        pil_image = resize_foreground(pil_image, foreground_ratio)


        # Move model to GPU in float16 (~2.4 GB VRAM) so it fits alongside BiRefNet in 6GB VRAM
        device = comfy.model_management.get_torch_device()
        model.to(device=device, dtype=torch.float16)

        with torch.no_grad():
            # Use float16 autocast (supported on Pascal GTX 1060, unlike bfloat16)
            with (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if "cuda" in device.type
                else nullcontext()
            ):
                mesh, glob_dict = model.run_image(
                    pil_image,
                    bake_resolution=texture_resolution,
                    remesh=remesh,
                    vertex_count=vertex_count,
                )


        if mesh.vertices.shape[0] == 0:
            raise ValueError("No subject detected in the image")

        # Export GLB to temp folder for native ComfyUI 0.37.1 Preview 3D / Save 3D nodes
        temp_dir = folder_paths.get_temp_directory()
        os.makedirs(temp_dir, exist_ok=True)
        glb_filename = f"sf3d_{os.urandom(4).hex()}.glb"
        glb_path = os.path.join(temp_dir, glb_filename)
        scene = trimesh.Scene(mesh)
        glb_data = gltf.export_glb(scene, include_normals=True)
        with open(glb_path, "wb") as f:
            f.write(glb_data)

        # Wrap the exported GLB path in ComfyUI's native Types.File3D object so both
        # Preview 3D and Save 3D nodes work without type errors.
        return (Types.File3D(glb_path),)


class StableFast3DSave:
    CATEGORY = SF3D_CATEGORY
    FUNCTION = "save"
    OUTPUT_NODE = True
    RETURN_TYPES = ()

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "mesh": ("MESH",),
                "filename_prefix": ("STRING", {"default": "SF3D"}),
            }
        }

    def __init__(self):
        self.type = "output"

    def save(self, mesh, filename_prefix):
        output_dir = folder_paths.get_output_directory()
        glbs = []
        for idx, m in enumerate(mesh):
            scene = trimesh.Scene(m)
            glb_data = gltf.export_glb(scene, include_normals=True)
            logging.info(f"Generated GLB model with {len(glb_data)} bytes")

            full_output_folder, filename, counter, subfolder, filename_prefix = (
                folder_paths.get_save_image_path(filename_prefix, output_dir)
            )
            filename = filename.replace("%batch_num%", str(idx))
            out_path = os.path.join(full_output_folder, f"{filename}_{counter:05}_.glb")
            with open(out_path, "wb") as f:
                f.write(glb_data)
            glbs.append(base64.b64encode(glb_data).decode("utf-8"))
        return {"ui": {"glbs": glbs}}


# Legacy preview/save nodes (StableFast3DPreview, StableFast3DSave) and WEB_DIRECTORY
# were removed in favor of ComfyUI 0.37.1+ native Preview 3D and Save 3D Model nodes.
NODE_DISPLAY_NAME_MAPPINGS = {
    "StableFast3DLoader": "Stable Fast 3D Loader",
    "StableFast3DSampler": "Stable Fast 3D Sampler",
}

NODE_CLASS_MAPPINGS = {
    "StableFast3DLoader": StableFast3DLoader,
    "StableFast3DSampler": StableFast3DSampler,
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
