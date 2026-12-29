#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_shopify_demo_assets.py
Headless procedural hard-surface 3D asset generator for Blender 4.5 LTS.

Usage:
    blender --background --python build_shopify_demo_assets.py -- --asset all --out D:\\div2-3d-lab\\out

Constraints satisfied:
    - Uses ONLY Blender 4.5 LTS built-in modules (bpy, bmesh, mathutils, numpy, Python stdlib).
    - Zero external dependencies (no PIL/Pillow, no external texture downloads).
    - All materials use standard Principled BSDF with numpy-generated textures written to
      bpy.data.images.new(...) and packed into the .blend file via img.pack().
    - Metric real-world scale, bottom grounded to Z = 0.0, centered at X = 0.0, Y = 0.0,
      and triangle counts strictly within 8,000 - 30,000 per asset.
"""

import argparse
import math
import os
import sys
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple

import bpy
import bmesh
from mathutils import Matrix, Vector
import numpy as np


# ==============================================================================
# 1. VECTOR-STROKE SDF TYPOGRAPHY & 2D NUMPY GRAPHICS ENGINE
# ==============================================================================

# Normalized glyph definitions in [0..w] x [0..1] (y=0 cap top, y=1 baseline).
# Primitives:
#   ("L", x0, y0, x1, y1)
#   ("A", cx, cy, rx, ry, deg_start, deg_end)  (+y points downward, so 90 deg = bottom)
GLYPH_LIBRARY: Dict[str, Tuple[float, List[Tuple]]] = {
    " ": (0.36, []),
    ".": (0.20, [("A", 0.10, 0.93, 0.045, 0.045, 0, 360)]),
    ":": (0.20, [("A", 0.10, 0.30, 0.045, 0.045, 0, 360), ("A", 0.10, 0.80, 0.045, 0.045, 0, 360)]),
    "•": (0.28, [("A", 0.14, 0.50, 0.055, 0.055, 0, 360)]),
    "-": (0.42, [("L", 0.05, 0.50, 0.37, 0.50)]),
    "/": (0.46, [("L", 0.04, 1.00, 0.42, 0.00)]),
    "0": (0.66, [("A", 0.33, 0.50, 0.33, 0.50, 0, 360)]),
    "1": (0.38, [("L", 0.06, 0.18, 0.23, 0.00), ("L", 0.23, 0.00, 0.23, 1.00), ("L", 0.05, 1.00, 0.38, 1.00)]),
    "2": (0.62, [("A", 0.31, 0.27, 0.29, 0.27, 195, 395), ("L", 0.55, 0.43, 0.00, 1.00), ("L", 0.00, 1.00, 0.62, 1.00)]),
    "3": (
        0.62,
        [
            ("A", 0.30, 0.245, 0.28, 0.245, 205, 450),
            ("L", 0.20, 0.49, 0.30, 0.49),
            ("A", 0.30, 0.745, 0.30, 0.255, -90, 155),
        ],
    ),
    "4": (0.66, [("L", 0.46, 0.00, 0.00, 0.68), ("L", 0.00, 0.68, 0.66, 0.68), ("L", 0.46, 0.00, 0.46, 1.00)]),
    "5": (
        0.62,
        [
            ("L", 0.58, 0.00, 0.06, 0.00),
            ("L", 0.06, 0.00, 0.04, 0.46),
            ("L", 0.04, 0.46, 0.30, 0.44),
            ("A", 0.30, 0.72, 0.30, 0.28, -90, 155),
        ],
    ),
    "6": (0.64, [("A", 0.34, 0.50, 0.34, 0.50, 130, 330), ("A", 0.32, 0.70, 0.31, 0.30, 0, 360)]),
    "7": (0.60, [("L", 0.00, 0.00, 0.60, 0.00), ("L", 0.60, 0.00, 0.18, 1.00)]),
    "8": (0.64, [("A", 0.32, 0.24, 0.27, 0.24, 0, 360), ("A", 0.32, 0.74, 0.31, 0.26, 0, 360)]),
    "9": (0.64, [("A", 0.32, 0.30, 0.31, 0.30, 0, 360), ("A", 0.30, 0.50, 0.33, 0.50, -50, 145)]),
    "A": (0.72, [("L", 0.00, 1.00, 0.36, 0.00), ("L", 0.36, 0.00, 0.72, 1.00), ("L", 0.13, 0.66, 0.59, 0.66)]),
    "B": (
        0.66,
        [
            ("L", 0.00, 0.00, 0.00, 1.00),
            ("L", 0.00, 0.00, 0.38, 0.00),
            ("L", 0.00, 0.48, 0.40, 0.48),
            ("L", 0.00, 1.00, 0.40, 1.00),
            ("A", 0.38, 0.24, 0.24, 0.24, -90, 90),
            ("A", 0.40, 0.74, 0.26, 0.26, -90, 90),
        ],
    ),
    "C": (0.70, [("A", 0.38, 0.50, 0.38, 0.50, 38, 322)]),
    "D": (
        0.70,
        [
            ("L", 0.00, 0.00, 0.00, 1.00),
            ("L", 0.00, 0.00, 0.26, 0.00),
            ("L", 0.00, 1.00, 0.26, 1.00),
            ("A", 0.26, 0.50, 0.44, 0.50, -90, 90),
        ],
    ),
    "E": (
        0.60,
        [
            ("L", 0.00, 0.00, 0.00, 1.00),
            ("L", 0.00, 0.00, 0.60, 0.00),
            ("L", 0.00, 0.49, 0.50, 0.49),
            ("L", 0.00, 1.00, 0.60, 1.00),
        ],
    ),
    "F": (0.58, [("L", 0.00, 0.00, 0.00, 1.00), ("L", 0.00, 0.00, 0.58, 0.00), ("L", 0.00, 0.49, 0.48, 0.49)]),
    "G": (
        0.72,
        [
            ("A", 0.38, 0.50, 0.38, 0.50, 20, 322),
            ("L", 0.38, 0.54, 0.72, 0.54),
            ("L", 0.72, 0.54, 0.72, 0.68),
        ],
    ),
    "H": (0.68, [("L", 0.00, 0.00, 0.00, 1.00), ("L", 0.68, 0.00, 0.68, 1.00), ("L", 0.00, 0.50, 0.68, 0.50)]),
    "I": (0.16, [("L", 0.08, 0.00, 0.08, 1.00)]),
    "J": (0.54, [("L", 0.54, 0.00, 0.54, 0.70), ("A", 0.27, 0.70, 0.27, 0.30, 0, 175)]),
    "K": (0.66, [("L", 0.00, 0.00, 0.00, 1.00), ("L", 0.64, 0.00, 0.00, 0.56), ("L", 0.18, 0.40, 0.66, 1.00)]),
    "L": (0.56, [("L", 0.00, 0.00, 0.00, 1.00), ("L", 0.00, 1.00, 0.56, 1.00)]),
    "M": (
        0.84,
        [
            ("L", 0.00, 1.00, 0.00, 0.00),
            ("L", 0.00, 0.00, 0.42, 0.72),
            ("L", 0.42, 0.72, 0.84, 0.00),
            ("L", 0.84, 0.00, 0.84, 1.00),
        ],
    ),
    "N": (0.70, [("L", 0.00, 1.00, 0.00, 0.00), ("L", 0.00, 0.00, 0.70, 1.00), ("L", 0.70, 1.00, 0.70, 0.00)]),
    "O": (0.76, [("A", 0.38, 0.50, 0.38, 0.50, 0, 360)]),
    "P": (
        0.64,
        [
            ("L", 0.00, 0.00, 0.00, 1.00),
            ("L", 0.00, 0.00, 0.36, 0.00),
            ("L", 0.00, 0.52, 0.36, 0.52),
            ("A", 0.36, 0.26, 0.28, 0.26, -90, 90),
        ],
    ),
    "Q": (0.76, [("A", 0.38, 0.50, 0.38, 0.50, 0, 360), ("L", 0.48, 0.66, 0.78, 1.04)]),
    "R": (
        0.66,
        [
            ("L", 0.00, 0.00, 0.00, 1.00),
            ("L", 0.00, 0.00, 0.36, 0.00),
            ("L", 0.00, 0.50, 0.36, 0.50),
            ("A", 0.36, 0.25, 0.27, 0.25, -90, 90),
            ("L", 0.34, 0.50, 0.66, 1.00),
        ],
    ),
    "S": (
        0.64,
        [
            ("A", 0.32, 0.245, 0.28, 0.245, 90, 335),
            ("A", 0.32, 0.745, 0.30, 0.255, -90, 155),
        ],
    ),
    "T": (0.66, [("L", 0.00, 0.00, 0.66, 0.00), ("L", 0.33, 0.00, 0.33, 1.00)]),
    "U": (
        0.68,
        [
            ("L", 0.00, 0.00, 0.00, 0.66),
            ("L", 0.68, 0.00, 0.68, 0.66),
            ("A", 0.34, 0.66, 0.34, 0.34, 0, 180),
        ],
    ),
    "V": (0.70, [("L", 0.00, 0.00, 0.35, 1.00), ("L", 0.35, 1.00, 0.70, 0.00)]),
    "W": (
        0.94,
        [
            ("L", 0.00, 0.00, 0.22, 1.00),
            ("L", 0.22, 1.00, 0.47, 0.28),
            ("L", 0.47, 0.28, 0.72, 1.00),
            ("L", 0.72, 1.00, 0.94, 0.00),
        ],
    ),
    "X": (0.68, [("L", 0.00, 0.00, 0.68, 1.00), ("L", 0.68, 0.00, 0.00, 1.00)]),
    "Y": (0.68, [("L", 0.00, 0.00, 0.34, 0.52), ("L", 0.68, 0.00, 0.34, 0.52), ("L", 0.34, 0.52, 0.34, 1.00)]),
    "Z": (0.64, [("L", 0.00, 0.00, 0.64, 0.00), ("L", 0.64, 0.00, 0.00, 1.00), ("L", 0.00, 1.00, 0.64, 1.00)]),
}

_GLYPH_SEG_CACHE: Dict[str, Tuple[float, np.ndarray]] = {}


def _get_glyph_segments(ch: str) -> Tuple[float, np.ndarray]:
    """Expand glyph primitives into an (N, 4) float32 array of line segments [x0, y0, x1, y1]."""
    ch = ch.upper()
    if ch in _GLYPH_SEG_CACHE:
        return _GLYPH_SEG_CACHE[ch]

    adv, prims = GLYPH_LIBRARY.get(ch, GLYPH_LIBRARY[" "])
    segs: List[List[float]] = []
    for prim in prims:
        kind = prim[0]
        if kind == "L":
            _, x0, y0, x1, y1 = prim
            segs.append([float(x0), float(y0), float(x1), float(y1)])
        elif kind == "A":
            _, cx, cy, rx, ry, deg0, deg1 = prim
            steps = max(14, int(abs(deg1 - deg0) / 10.0))
            thetas = np.linspace(math.radians(deg0), math.radians(deg1), steps + 1)
            xs = cx + rx * np.cos(thetas)
            ys = cy + ry * np.sin(thetas)
            for i in range(steps):
                segs.append([float(xs[i]), float(ys[i]), float(xs[i + 1]), float(ys[i + 1])])

    arr = np.array(segs, dtype=np.float32) if segs else np.zeros((0, 4), dtype=np.float32)
    _GLYPH_SEG_CACHE[ch] = (adv, arr)
    return adv, arr


def rasterize_segments_mask(
    mask: np.ndarray,
    segments_px: np.ndarray,
    stroke_width: float,
    aa_px: float = 1.15,
) -> None:
    """Anti-aliased SDF stroke rasterizer onto a 2D float32 mask [0..1] in-place."""
    if segments_px.shape[0] == 0:
        return
    h, w = mask.shape
    half_r = 0.5 * stroke_width
    pad = half_r + aa_px + 2.0

    x0 = max(0, int(math.floor(float(np.min(segments_px[:, [0, 2]])) - pad)))
    x1 = min(w, int(math.ceil(float(np.max(segments_px[:, [0, 2]])) + pad)))
    y0 = max(0, int(math.floor(float(np.min(segments_px[:, [1, 3]])) - pad)))
    y1 = min(h, int(math.ceil(float(np.max(segments_px[:, [1, 3]])) + pad)))
    if x1 <= x0 or y1 <= y0:
        return

    yy, xx = np.meshgrid(
        np.arange(y0, y1, dtype=np.float32) + 0.5,
        np.arange(x0, x1, dtype=np.float32) + 0.5,
        indexing="ij",
    )  # (bh, bw)

    ax = segments_px[:, 0][:, None, None]
    ay = segments_px[:, 1][:, None, None]
    bx = segments_px[:, 2][:, None, None]
    by = segments_px[:, 3][:, None, None]

    vx = bx - ax
    vy = by - ay
    len_sq = np.maximum(vx * vx + vy * vy, 1e-6)

    px = xx[None, :, :] - ax
    py = yy[None, :, :] - ay
    t = np.clip((px * vx + py * vy) / len_sq, 0.0, 1.0)

    dx = px - t * vx
    dy = py - t * vy
    min_dist = np.sqrt(np.min(dx * dx + dy * dy, axis=0))

    cov = np.clip(0.5 + (half_r - min_dist) / aa_px, 0.0, 1.0).astype(np.float32)
    mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], cov)


def draw_text_sdf(
    mask: np.ndarray,
    text: str,
    center_x: float,
    top_y: float,
    cap_height: float,
    stroke_width: float,
    tracking: float = 0.22,
    aspect: float = 1.0,
) -> None:
    """Render centered, anti-aliased geometric sans-serif text onto a 2D float32 mask."""
    text = text.upper()
    glyphs = [_get_glyph_segments(ch) for ch in text]
    if not glyphs:
        return

    char_widths = [adv * cap_height * aspect for adv, _ in glyphs]
    gap = tracking * cap_height
    total_w = sum(char_widths) + gap * max(0, len(glyphs) - 1)
    cursor_x = center_x - 0.5 * total_w

    for (adv, segs), cw in zip(glyphs, char_widths):
        if segs.shape[0] > 0:
            scaled = np.empty_like(segs)
            scaled[:, 0] = cursor_x + segs[:, 0] * cap_height * aspect
            scaled[:, 1] = top_y + segs[:, 1] * cap_height
            scaled[:, 2] = cursor_x + segs[:, 2] * cap_height * aspect
            scaled[:, 3] = top_y + segs[:, 3] * cap_height
            rasterize_segments_mask(mask, scaled, stroke_width=stroke_width)
        cursor_x += cw + gap


def draw_rect_border_mask(
    mask: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    stroke_width: float,
) -> None:
    """Draw a sharp anti-aliased rectangular frame onto a 2D mask."""
    segs = np.array(
        [
            [x0, y0, x1, y0],
            [x1, y0, x1, y1],
            [x1, y1, x0, y1],
            [x0, y1, x0, y0],
        ],
        dtype=np.float32,
    )
    rasterize_segments_mask(mask, segs, stroke_width=stroke_width)


def blend_layer(canvas_rgb: np.ndarray, mask: np.ndarray, color_rgb: Sequence[float]) -> None:
    """Alpha-composite an RGB color onto an (H, W, 3) float32 canvas in-place."""
    m = mask[:, :, None]
    col = np.array(color_rgb, dtype=np.float32)[None, None, :]
    canvas_rgb[:] = canvas_rgb * (1.0 - m) + col * m


def srgb_to_linear(arr: np.ndarray) -> np.ndarray:
    """Convert perceptual sRGB [0..1] floats to scene-linear floats for Blender Image.pixels."""
    c = np.clip(arr, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4)).astype(np.float32)


def height_to_normal_rgba(height_map: np.ndarray, strength: float = 1.5) -> np.ndarray:
    """Convert a 2D float32 height map [0..1] (top-down) into an OpenGL tangent-space normal map."""
    gy, gx = np.gradient(height_map.astype(np.float32))
    # Note: top-down canvas has +Y downward, while UV +V points upward, so ny = +gy * strength
    nx = -gx * strength
    ny = gy * strength
    nz = np.ones_like(height_map, dtype=np.float32)
    inv_len = 1.0 / np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-6)
    rgba = np.ones((height_map.shape[0], height_map.shape[1], 4), dtype=np.float32)
    rgba[:, :, 0] = 0.5 + 0.5 * (nx * inv_len)
    rgba[:, :, 1] = 0.5 + 0.5 * (ny * inv_len)
    rgba[:, :, 2] = 0.5 + 0.5 * (nz * inv_len)
    return np.clip(rgba, 0.0, 1.0)


def gray_to_rgba(gray: np.ndarray) -> np.ndarray:
    """Expand a 2D float32 grayscale map [0..1] into an (H, W, 4) RGBA float32 array."""
    g = np.clip(gray, 0.0, 1.0).astype(np.float32)
    rgba = np.ones((g.shape[0], g.shape[1], 4), dtype=np.float32)
    rgba[:, :, 0] = g
    rgba[:, :, 1] = g
    rgba[:, :, 2] = g
    return rgba


def create_packed_image(name: str, rgba_top_down: np.ndarray, is_data: bool = False) -> bpy.types.Image:
    """
    Create a Blender Image via bpy.data.images.new(...), populate pixels from numpy,
    and pack it into the .blend file via img.pack() so GLB/USDZ exports retain all textures.
    """
    if name in bpy.data.images:
        bpy.data.images.remove(bpy.data.images[name])

    h, w, c = rgba_top_down.shape
    assert c == 4, "Expected RGBA array with 4 channels."

    # Flip vertically because Blender's img.pixels row 0 corresponds to UV V = 0.0 (bottom)
    bottom_up = np.flipud(np.clip(rgba_top_down, 0.0, 1.0)).copy()

    img = bpy.data.images.new(name=name, width=w, height=h, alpha=True, float_buffer=False)
    img.file_format = "PNG"

    if is_data:
        img.colorspace_settings.name = "Non-Color"
    else:
        img.colorspace_settings.name = "sRGB"
        bottom_up[:, :, :3] = srgb_to_linear(bottom_up[:, :, :3])

    flat = np.ascontiguousarray(bottom_up, dtype=np.float32).ravel()
    img.pixels.foreach_set(flat)
    # Touch slice via sequence assignment so Blender's C ImBuf sets IB_BITMAPDIRTY before pack()
    img.pixels[0:4] = flat[0:4].tolist()
    img.update()

    try:
        img.pack()
    except RuntimeError:
        pass

    if img.packed_file is None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_png = os.path.join(tmpdir, f"{name}.png")
            img.filepath_raw = tmp_png
            img.file_format = "PNG"
            img.save()
            img.pack()
            img.filepath_raw = ""
            img.filepath = ""

    img.use_fake_user = True
    if img.packed_file is None:
        raise RuntimeError(f"Failed to pack image '{name}' into .blend file.")
    return img


# ==============================================================================
# 2. BLENDER 4.5 LTS SHADER & SCENE UTILITIES
# ==============================================================================

def set_bsdf_socket(bsdf: bpy.types.Node, value, *candidate_names: str) -> None:
    """Safely set a Principled BSDF input across Blender 4.x socket naming conventions."""
    for name in candidate_names:
        if name in bsdf.inputs:
            bsdf.inputs[name].default_value = value
            return


def get_bsdf_socket(bsdf: bpy.types.Node, *candidate_names: str) -> Optional[bpy.types.NodeSocket]:
    """Return the first matching input socket on a Principled BSDF node."""
    for name in candidate_names:
        if name in bsdf.inputs:
            return bsdf.inputs[name]
    return None


def create_principled_material(
    name: str,
    base_color_srgb: Tuple[float, float, float] = (0.8, 0.8, 0.8),
    metallic: float = 0.0,
    roughness: float = 0.4,
    ior: float = 1.45,
    alpha: float = 1.0,
    transmission: float = 0.0,
    anisotropic: float = 0.0,
    specular_level: float = 0.5,
    emission_srgb: Optional[Tuple[float, float, float]] = None,
    emission_strength: float = 0.0,
    color_img: Optional[bpy.types.Image] = None,
    roughness_img: Optional[bpy.types.Image] = None,
    metallic_img: Optional[bpy.types.Image] = None,
    normal_img: Optional[bpy.types.Image] = None,
    normal_strength: float = 1.0,
    blended: bool = False,
) -> bpy.types.Material:
    """Construct a clean, glTF/USDZ-compliant Principled BSDF material."""
    if name in bpy.data.materials:
        bpy.data.materials.remove(bpy.data.materials[name])

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    if blended:
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
        elif hasattr(mat, "blend_method"):
            mat.blend_method = "BLEND"

    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (420, 0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (80, 0)
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    lin_rgb = srgb_to_linear(np.array(base_color_srgb, dtype=np.float32))
    set_bsdf_socket(bsdf, (float(lin_rgb[0]), float(lin_rgb[1]), float(lin_rgb[2]), 1.0), "Base Color")
    set_bsdf_socket(bsdf, float(metallic), "Metallic")
    set_bsdf_socket(bsdf, float(roughness), "Roughness")
    set_bsdf_socket(bsdf, float(ior), "IOR")
    set_bsdf_socket(bsdf, float(alpha), "Alpha")
    set_bsdf_socket(bsdf, float(specular_level), "Specular IOR Level", "Specular")
    if transmission > 0.0:
        set_bsdf_socket(bsdf, float(transmission), "Transmission Weight", "Transmission")
    if anisotropic > 0.0:
        set_bsdf_socket(bsdf, float(anisotropic), "Anisotropic")
    if emission_srgb is not None and emission_strength > 0.0:
        em_lin = srgb_to_linear(np.array(emission_srgb, dtype=np.float32))
        set_bsdf_socket(bsdf, (float(em_lin[0]), float(em_lin[1]), float(em_lin[2]), 1.0), "Emission Color", "Emission")
        set_bsdf_socket(bsdf, float(emission_strength), "Emission Strength")

    uv_node = None
    if any(x is not None for x in (color_img, roughness_img, metallic_img, normal_img)):
        uv_node = nt.nodes.new("ShaderNodeUVMap")
        uv_node.uv_map = "UVMap"
        uv_node.location = (-720, -40)

    if color_img is not None:
        tex_c = nt.nodes.new("ShaderNodeTexImage")
        tex_c.image = color_img
        tex_c.location = (-420, 260)
        nt.links.new(uv_node.outputs["UV"], tex_c.inputs["Vector"])
        nt.links.new(tex_c.outputs["Color"], bsdf.inputs["Base Color"])

    if metallic_img is not None:
        tex_m = nt.nodes.new("ShaderNodeTexImage")
        tex_m.image = metallic_img
        tex_m.location = (-420, 0)
        nt.links.new(uv_node.outputs["UV"], tex_m.inputs["Vector"])
        nt.links.new(tex_m.outputs["Color"], bsdf.inputs["Metallic"])

    if roughness_img is not None:
        tex_r = nt.nodes.new("ShaderNodeTexImage")
        tex_r.image = roughness_img
        tex_r.location = (-420, -260)
        nt.links.new(uv_node.outputs["UV"], tex_r.inputs["Vector"])
        nt.links.new(tex_r.outputs["Color"], bsdf.inputs["Roughness"])

    if normal_img is not None:
        tex_n = nt.nodes.new("ShaderNodeTexImage")
        tex_n.image = normal_img
        tex_n.location = (-460, -520)
        norm_node = nt.nodes.new("ShaderNodeNormalMap")
        norm_node.location = (-180, -460)
        norm_node.inputs["Strength"].default_value = float(normal_strength)
        nt.links.new(uv_node.outputs["UV"], tex_n.inputs["Vector"])
        nt.links.new(tex_n.outputs["Color"], norm_node.inputs["Color"])
        nt.links.new(norm_node.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def reset_clean_scene(asset_slug: str) -> bpy.types.Collection:
    """Purge all objects and orphan datablocks, configure metric units, and create root collection."""
    scene = bpy.context.scene

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for col in list(bpy.data.collections):
        bpy.data.collections.remove(col)
    for block_collection in (
        bpy.data.meshes,
        bpy.data.materials,
        bpy.data.images,
        bpy.data.curves,
        bpy.data.cameras,
        bpy.data.lights,
    ):
        for block in list(block_collection):
            block_collection.remove(block)

    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.unit_settings.length_unit = "METERS"

    # Neutral clean world so studio previews look balanced
    if scene.world is None:
        scene.world = bpy.data.worlds.new("StudioWorld")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (0.85, 0.85, 0.86, 1.0)
        bg.inputs[1].default_value = 0.8

    asset_col = bpy.data.collections.new(asset_slug)
    scene.collection.children.link(asset_col)
    return asset_col


# ==============================================================================
# 3. PROCEDURAL HARD-SURFACE GEOMETRY BUILDERS (BMESH)
# ==============================================================================

def fillet_profile(
    points_with_radii: Sequence[Tuple[float, float, float, int]],
) -> List[Tuple[float, float]]:
    """
    Expand a 2D (r, z, fillet_radius, arc_steps) polyline into a smooth filleted profile.
    Endpoints or corners with fillet_radius <= 0 remain exact points.
    """
    n = len(points_with_radii)
    out: List[Tuple[float, float]] = []

    for i in range(n):
        r, z, rad, steps = points_with_radii[i]
        if i == 0 or i == n - 1 or rad <= 1e-6 or steps < 2:
            out.append((float(r), float(z)))
            continue

        p_prev = Vector((points_with_radii[i - 1][0], points_with_radii[i - 1][1]))
        p_curr = Vector((r, z))
        p_next = Vector((points_with_radii[i + 1][0], points_with_radii[i + 1][1]))

        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        len1 = v1.length
        len2 = v2.length
        if len1 < 1e-6 or len2 < 1e-6:
            out.append((float(r), float(z)))
            continue

        u1 = v1 / len1
        u2 = v2 / len2
        dot = max(-0.9999, min(0.9999, u1.dot(u2)))
        angle = math.acos(dot)
        if angle < 1e-3 or abs(math.pi - angle) < 1e-3:
            out.append((float(r), float(z)))
            continue

        half_ang = 0.5 * angle
        tan_dist = rad / math.tan(half_ang)
        max_tan = 0.45 * min(len1, len2)
        if tan_dist > max_tan:
            tan_dist = max_tan
            rad = tan_dist * math.tan(half_ang)

        t1 = p_curr + u1 * tan_dist
        t2 = p_curr + u2 * tan_dist
        bisector = (u1 + u2).normalized()
        center_dist = rad / math.sin(half_ang)
        center = p_curr + bisector * center_dist

        a1 = math.atan2(t1.y - center.y, t1.x - center.x)
        a2 = math.atan2(t2.y - center.y, t2.x - center.x)
        da = a2 - a1
        while da > math.pi:
            da -= 2.0 * math.pi
        while da < -math.pi:
            da += 2.0 * math.pi

        for s in range(steps + 1):
            ang = a1 + da * (s / steps)
            out.append((float(center.x + rad * math.cos(ang)), float(center.y + rad * math.sin(ang))))

    # Deduplicate near-coincident consecutive profile points
    cleaned: List[Tuple[float, float]] = [out[0]]
    for pt in out[1:]:
        if math.hypot(pt[0] - cleaned[-1][0], pt[1] - cleaned[-1][1]) > 1e-6:
            cleaned.append(pt)
    return cleaned


def create_lathe_object(
    name: str,
    collection: bpy.types.Collection,
    profile: Sequence[Tuple[float, float]],
    radial_segments: int = 96,
    materials: Optional[Sequence[bpy.types.Material]] = None,
    ring_material_fn=None,
    uv_v_bounds: Optional[Tuple[float, float]] = None,
    radial_mod_fn=None,
    vertex_deform_fn=None,
    close_loop: bool = False,
) -> bpy.types.Object:
    """
    Build a manifold revolved surface around Z with clean cylindrical UVs where
    U = 0.5 faces dead-front (-Y in Blender -> +Z in glTF/WebAR).
    """
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # Precompute cumulative arc length for general UV V fallback
    arc_d = [0.0]
    for i in range(1, len(profile)):
        dr = profile[i][0] - profile[i - 1][0]
        dz = profile[i][1] - profile[i - 1][1]
        arc_d.append(arc_d[-1] + math.hypot(dr, dz))
    total_arc = max(arc_d[-1], 1e-6)

    # Start angle at +pi/2 (+Y back) moving CCW so U=0.5 lands at 3*pi/2 (-Y front),
    # with U increasing from left (-X) to right (+X) when viewed from front (-Y).
    thetas = [0.5 * math.pi + (2.0 * math.pi * s / radial_segments) for s in range(radial_segments)]

    rings: List[List[bmesh.types.BMVert]] = []
    ring_is_pole: List[bool] = []

    for p_idx, (r_base, z_base) in enumerate(profile):
        if r_base <= 1e-6:
            x, y, z = 0.0, 0.0, float(z_base)
            if vertex_deform_fn is not None:
                x, y, z = vertex_deform_fn(x, y, z, 0.0, p_idx)
            v = bm.verts.new((x, y, z))
            rings.append([v])
            ring_is_pole.append(True)
        else:
            ring_verts: List[bmesh.types.BMVert] = []
            for s, th in enumerate(thetas):
                r_eff = float(r_base)
                if radial_mod_fn is not None:
                    r_eff += float(radial_mod_fn(th, r_base, z_base, p_idx))
                x = r_eff * math.cos(th)
                y = r_eff * math.sin(th)
                z = float(z_base)
                if vertex_deform_fn is not None:
                    x, y, z = vertex_deform_fn(x, y, z, r_base, p_idx)
                ring_verts.append(bm.verts.new((x, y, z)))
            rings.append(ring_verts)
            ring_is_pole.append(False)

    bm.verts.ensure_lookup_table()

    def _compute_v(p_idx: int) -> float:
        if uv_v_bounds is not None:
            z0, z1 = uv_v_bounds
            return max(0.0, min(1.0, (profile[p_idx][1] - z0) / max(z1 - z0, 1e-6)))
        return arc_d[p_idx] / total_arc

    pair_count = len(profile) if close_loop else len(profile) - 1
    for i in range(pair_count):
        j = (i + 1) % len(profile)
        r_a, pole_a = rings[i], ring_is_pole[i]
        r_b, pole_b = rings[j], ring_is_pole[j]
        va = _compute_v(i)
        vb = _compute_v(j)
        mat_idx = ring_material_fn(i, profile[i], profile[j]) if ring_material_fn is not None else 0

        if pole_a and pole_b:
            continue
        elif pole_a and not pole_b:
            pole_v = r_a[0]
            for s in range(radial_segments):
                s_next = (s + 1) % radial_segments
                u0 = s / radial_segments
                u1 = (s + 1) / radial_segments
                f = bm.faces.new((pole_v, r_b[s_next], r_b[s]))
                f.smooth = True
                f.material_index = mat_idx
                f.loops[0][uv_layer].uv = (0.5 * (u0 + u1), va)
                f.loops[1][uv_layer].uv = (u1, vb)
                f.loops[2][uv_layer].uv = (u0, vb)
        elif not pole_a and pole_b:
            pole_v = r_b[0]
            for s in range(radial_segments):
                s_next = (s + 1) % radial_segments
                u0 = s / radial_segments
                u1 = (s + 1) / radial_segments
                f = bm.faces.new((r_a[s], r_a[s_next], pole_v))
                f.smooth = True
                f.material_index = mat_idx
                f.loops[0][uv_layer].uv = (u0, va)
                f.loops[1][uv_layer].uv = (u1, va)
                f.loops[2][uv_layer].uv = (0.5 * (u0 + u1), vb)
        else:
            for s in range(radial_segments):
                s_next = (s + 1) % radial_segments
                u0 = s / radial_segments
                u1 = (s + 1) / radial_segments
                f = bm.faces.new((r_a[s], r_a[s_next], r_b[s_next], r_b[s]))
                f.smooth = True
                f.material_index = mat_idx
                f.loops[0][uv_layer].uv = (u0, va)
                f.loops[1][uv_layer].uv = (u1, va)
                f.loops[2][uv_layer].uv = (u1, vb)
                f.loops[3][uv_layer].uv = (u0, vb)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    if materials:
        for m in materials:
            obj.data.materials.append(m)
    return obj


def create_curved_paper_label(
    name: str,
    collection: bpy.types.Collection,
    radius_inner: float,
    thickness: float,
    z_bottom: float,
    z_top: float,
    arc_degrees: float,
    u_segments: int,
    v_segments: int,
    material: bpy.types.Material,
) -> bpy.types.Object:
    """
    Build a thin manifold curved paper label centered on -Y (front) with clean [0..1] UVs
    on the outer printed face and solid paper-cream UVs on the inner backing & edges.
    """
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    half_arc = math.radians(0.5 * arc_degrees)
    # Centered on -pi/2 (-Y front), sweeping CCW from left (-X) to right (+X)
    th_start = -0.5 * math.pi - half_arc
    th_end = -0.5 * math.pi + half_arc
    r_out = radius_inner + thickness

    front_grid: List[List[bmesh.types.BMVert]] = []
    back_grid: List[List[bmesh.types.BMVert]] = []

    for iv in range(v_segments + 1):
        zf = z_bottom + (z_top - z_bottom) * (iv / v_segments)
        row_f: List[bmesh.types.BMVert] = []
        row_b: List[bmesh.types.BMVert] = []
        for iu in range(u_segments + 1):
            th = th_start + (th_end - th_start) * (iu / u_segments)
            ct, st = math.cos(th), math.sin(th)
            row_f.append(bm.verts.new((r_out * ct, r_out * st, zf)))
            row_b.append(bm.verts.new((radius_inner * ct, radius_inner * st, zf)))
        front_grid.append(row_f)
        back_grid.append(row_b)

    paper_uv = (0.015, 0.015)

    # Outer printed face (normals outward)
    for iv in range(v_segments):
        v0 = iv / v_segments
        v1 = (iv + 1) / v_segments
        for iu in range(u_segments):
            u0 = iu / u_segments
            u1 = (iu + 1) / u_segments
            f = bm.faces.new(
                (
                    front_grid[iv][iu],
                    front_grid[iv][iu + 1],
                    front_grid[iv + 1][iu + 1],
                    front_grid[iv + 1][iu],
                )
            )
            f.smooth = True
            f.loops[0][uv_layer].uv = (u0, v0)
            f.loops[1][uv_layer].uv = (u1, v0)
            f.loops[2][uv_layer].uv = (u1, v1)
            f.loops[3][uv_layer].uv = (u0, v1)

    # Inner backing face
    for iv in range(v_segments):
        for iu in range(u_segments):
            f = bm.faces.new(
                (
                    back_grid[iv][iu + 1],
                    back_grid[iv][iu],
                    back_grid[iv + 1][iu],
                    back_grid[iv + 1][iu + 1],
                )
            )
            f.smooth = True
            for lp in f.loops:
                lp[uv_layer].uv = paper_uv

    # Bottom & top thickness rims
    for iu in range(u_segments):
        fb = bm.faces.new((back_grid[0][iu], back_grid[0][iu + 1], front_grid[0][iu + 1], front_grid[0][iu]))
        ft = bm.faces.new(
            (front_grid[v_segments][iu], front_grid[v_segments][iu + 1], back_grid[v_segments][iu + 1], back_grid[v_segments][iu])
        )
        for f in (fb, ft):
            f.smooth = False
            for lp in f.loops:
                lp[uv_layer].uv = paper_uv

    # Left & right thickness rims
    for iv in range(v_segments):
        fl = bm.faces.new((back_grid[iv][0], front_grid[iv][0], front_grid[iv + 1][0], back_grid[iv + 1][0]))
        fr = bm.faces.new(
            (front_grid[iv][u_segments], back_grid[iv][u_segments], back_grid[iv + 1][u_segments], front_grid[iv + 1][u_segments])
        )
        for f in (fl, fr):
            f.smooth = False
            for lp in f.loops:
                lp[uv_layer].uv = paper_uv

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    obj.data.materials.append(material)
    return obj


# ==============================================================================
# 4. ASSET 1: AURELIA_SERUM_50ML (Height 0.118m, Outer Diameter 0.036m)
# ==============================================================================

def generate_aurelia_textures() -> Dict[str, bpy.types.Image]:
    """Generate 1024x512 luxury botanical serum label textures + metal/silicone roughness maps."""
    w, h = 1024, 512
    rng = np.random.default_rng(202601)

    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, h, dtype=np.float32),
        np.linspace(0.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )

    # Cotton-cream textured fine paper substrate
    fiber_h = 0.5 * np.sin(yy * 410.0 + 0.7 * np.sin(xx * 38.0)) + 0.5 * np.sin(xx * 530.0 + 0.5 * np.cos(yy * 42.0))
    grain = rng.normal(0.0, 1.0, (h, w)).astype(np.float32)
    grain_smooth = 0.25 * (grain + np.roll(grain, 1, 0) + np.roll(grain, 1, 1) + np.roll(grain, -1, 0))
    paper_tone = np.clip(0.5 + 0.16 * fiber_h + 0.18 * grain_smooth, 0.0, 1.0)

    rgb = np.empty((h, w, 3), dtype=np.float32)
    rgb[:, :, 0] = 0.958 - 0.022 * (1.0 - paper_tone)
    rgb[:, :, 1] = 0.936 - 0.025 * (1.0 - paper_tone)
    rgb[:, :, 2] = 0.892 - 0.030 * (1.0 - paper_tone)

    espresso = (0.145, 0.102, 0.082)
    warm_umber = (0.275, 0.205, 0.165)
    foil_gold = (0.815, 0.668, 0.415)

    mask_brown_border = np.zeros((h, w), dtype=np.float32)
    mask_gold_foil = np.zeros((h, w), dtype=np.float32)
    mask_dark_ink = np.zeros((h, w), dtype=np.float32)
    mask_sub_ink = np.zeros((h, w), dtype=np.float32)

    # Full-wrap architectural borders + centered front editorial panel (centered around x = 512)
    draw_rect_border_mask(mask_brown_border, 24.0, 22.0, w - 24.0, h - 22.0, stroke_width=2.2)
    draw_rect_border_mask(mask_gold_foil, 34.0, 32.0, w - 34.0, h - 32.0, stroke_width=2.0)

    # Front central focal frame (covers front ~135 degrees of bottle)
    fx0, fx1 = 272.0, 752.0
    draw_rect_border_mask(mask_gold_foil, fx0, 52.0, fx1, h - 52.0, stroke_width=1.8)

    # Minimalist gold botanical diamond/sunburst crest at top center (512, 104)
    cx, cy = 512.0, 102.0
    crest_segs = np.array(
        [
            [cx, cy - 24.0, cx + 18.0, cy],
            [cx + 18.0, cy, cx, cy + 24.0],
            [cx, cy + 24.0, cx - 18.0, cy],
            [cx - 18.0, cy, cx, cy - 24.0],
            [cx - 56.0, cy, cx - 28.0, cy],
            [cx + 28.0, cy, cx + 56.0, cy],
            [cx, cy - 12.0, cx, cy + 12.0],
        ],
        dtype=np.float32,
    )
    rasterize_segments_mask(mask_gold_foil, crest_segs, stroke_width=2.0)

    # Primary luxury brand wordmark: AURELIA
    draw_text_sdf(
        mask_dark_ink,
        "AURELIA",
        center_x=512.0,
        top_y=158.0,
        cap_height=56.0,
        stroke_width=5.4,
        tracking=0.34,
        aspect=0.96,
    )

    # Hot-stamped gold horizontal rule under brand name
    rule_segs = np.array([[352.0, 244.0, 672.0, 244.0]], dtype=np.float32)
    rasterize_segments_mask(mask_gold_foil, rule_segs, stroke_width=2.2)

    # Product title: BOTANICAL SERUM
    draw_text_sdf(
        mask_sub_ink,
        "BOTANICAL SERUM",
        center_x=512.0,
        top_y=272.0,
        cap_height=25.0,
        stroke_width=2.7,
        tracking=0.28,
        aspect=0.94,
    )

    # Fine apothecary descriptor line
    draw_text_sdf(
        mask_sub_ink,
        "PHYTO COMPLEX • COLD PRESSED",
        center_x=512.0,
        top_y=322.0,
        cap_height=13.5,
        stroke_width=1.6,
        tracking=0.22,
        aspect=0.92,
    )

    # Bottom volume badge frame + "50 ML"
    draw_rect_border_mask(mask_gold_foil, 438.0, 376.0, 586.0, 428.0, stroke_width=1.8)
    badge_flanks = np.array(
        [
            [348.0, 402.0, 424.0, 402.0],
            [600.0, 402.0, 676.0, 402.0],
        ],
        dtype=np.float32,
    )
    rasterize_segments_mask(mask_brown_border, badge_flanks, stroke_width=1.6)
    draw_text_sdf(
        mask_dark_ink,
        "50 ML",
        center_x=512.0,
        top_y=391.0,
        cap_height=22.0,
        stroke_width=2.6,
        tracking=0.26,
        aspect=0.95,
    )

    # Side minimalist apothecary vertical registration accents (visible when rotating 360)
    for sx in (148.0, 876.0):
        side_segs = np.array([[sx, 86.0, sx, h - 86.0]], dtype=np.float32)
        rasterize_segments_mask(mask_gold_foil, side_segs, stroke_width=1.6)
        draw_text_sdf(mask_sub_ink, "50 ML", center_x=sx, top_y=246.0, cap_height=15.0, stroke_width=1.8, tracking=0.22)

    # Composite layers
    blend_layer(rgb, mask_brown_border, espresso)
    blend_layer(rgb, mask_sub_ink, warm_umber)
    blend_layer(rgb, mask_dark_ink, espresso)
    blend_layer(rgb, mask_gold_foil, foil_gold)

    color_rgba = np.ones((h, w, 4), dtype=np.float32)
    color_rgba[:, :, :3] = np.clip(rgb, 0.0, 1.0)

    # Companion Roughness & Metallic maps (uncoated matte cotton paper vs gleaming hot-stamped gold foil)
    ink_union = np.maximum(mask_brown_border, np.maximum(mask_dark_ink, mask_sub_ink))
    rough = 0.79 + 0.06 * (1.0 - paper_tone)
    rough = rough * (1.0 - ink_union) + 0.46 * ink_union
    rough = rough * (1.0 - mask_gold_foil) + 0.17 * mask_gold_foil

    metal = 0.94 * mask_gold_foil

    # Subtle brushed champagne-gold roughness map (512x512)
    bw = 512
    by = np.linspace(0.0, 1.0, bw, dtype=np.float32)[:, None]
    bx = np.linspace(0.0, 1.0, bw, dtype=np.float32)[None, :]
    brush_streaks = 0.5 + 0.5 * np.sin(bx * 620.0 + 2.0 * np.sin(by * 18.0))
    gold_rough = 0.19 + 0.06 * brush_streaks + 0.015 * rng.normal(0.0, 1.0, (bw, bw)).astype(np.float32)

    # Soft-touch matte silicone micro-grain roughness map (512x512)
    sil_noise = rng.normal(0.0, 1.0, (bw, bw)).astype(np.float32)
    sil_rough = 0.62 + 0.035 * sil_noise

    return {
        "label_color": create_packed_image("TEX_Aurelia_Label_Color", color_rgba, is_data=False),
        "label_rough": create_packed_image("TEX_Aurelia_Label_Roughness", gray_to_rgba(rough), is_data=True),
        "label_metal": create_packed_image("TEX_Aurelia_Label_Metallic", gray_to_rgba(metal), is_data=True),
        "label_normal": create_packed_image("TEX_Aurelia_Label_Normal", height_to_normal_rgba(paper_tone, 0.45), is_data=True),
        "gold_rough": create_packed_image("TEX_Aurelia_Gold_Roughness", gray_to_rgba(gold_rough), is_data=True),
        "silicone_rough": create_packed_image("TEX_Aurelia_Silicone_Roughness", gray_to_rgba(sil_rough), is_data=True),
    }


def build_aurelia_serum_50ml(out_dir: str) -> str:
    """Build Asset 1: aurelia_serum_50ml (Height 0.118m, Outer Diameter 0.036m)."""
    slug = "aurelia_serum_50ml"
    col = reset_clean_scene(slug)
    tex = generate_aurelia_textures()

    mat_amber_glass = create_principled_material(
        "MAT_Aurelia_AmberGlass",
        base_color_srgb=(0.44, 0.18, 0.035),
        metallic=0.0,
        roughness=0.055,
        ior=1.52,
        alpha=0.88,
        transmission=0.86,
        specular_level=0.55,
        blended=True,
    )
    mat_clear_pipette = create_principled_material(
        "MAT_Aurelia_ClearGlass",
        base_color_srgb=(0.94, 0.96, 0.97),
        metallic=0.0,
        roughness=0.04,
        ior=1.50,
        alpha=0.72,
        transmission=0.92,
        blended=True,
    )
    mat_serum_liquid = create_principled_material(
        "MAT_Aurelia_SerumLiquid",
        base_color_srgb=(0.76, 0.48, 0.12),
        metallic=0.0,
        roughness=0.08,
        ior=1.36,
        alpha=0.84,
        transmission=0.80,
        blended=True,
    )
    mat_collar_gold = create_principled_material(
        "MAT_Aurelia_ChampagneGold",
        base_color_srgb=(0.835, 0.715, 0.525),
        metallic=0.96,
        roughness=0.22,
        anisotropic=0.45,
        roughness_img=tex["gold_rough"],
    )
    mat_silicone = create_principled_material(
        "MAT_Aurelia_MatteSilicone",
        base_color_srgb=(0.125, 0.130, 0.138),
        metallic=0.0,
        roughness=0.62,
        specular_level=0.35,
        roughness_img=tex["silicone_rough"],
    )
    mat_label = create_principled_material(
        "MAT_Aurelia_PaperLabel",
        base_color_srgb=(0.95, 0.93, 0.89),
        metallic=0.0,
        roughness=0.75,
        color_img=tex["label_color"],
        roughness_img=tex["label_rough"],
        metallic_img=tex["label_metal"],
        normal_img=tex["label_normal"],
        normal_strength=0.35,
    )

    # 1. Thick-walled amber glass bottle (outer diameter 0.036m -> R = 0.018m)
    bottle_profile = fillet_profile(
        [
            (0.0000, 0.0026, 0.0, 0),       # Concave punt center
            (0.0095, 0.0018, 0.0040, 5),    # Smooth punt dome transition
            (0.0142, 0.0000, 0.0012, 4),    # Resting base ring inner edge (Z=0)
            (0.0156, 0.0000, 0.0024, 6),    # Resting base ring outer heel
            (0.0180, 0.0032, 0.0015, 3),    # Cylinder lower transition
            (0.0180, 0.0565, 0.0085, 10),   # Rounded apothecary shoulder start
            (0.0094, 0.0688, 0.0022, 4),    # Neck throat
            (0.0094, 0.0715, 0.0, 0),       # Lower neck under collar
            (0.0101, 0.0725, 0.0006, 3),    # Transfer bead ring
            (0.0092, 0.0738, 0.0, 0),       # Upper neck wall
            (0.0092, 0.0815, 0.0007, 3),    # Top glass lip outer
            (0.0068, 0.0815, 0.0006, 3),    # Top glass lip inner
            (0.0068, 0.0680, 0.0050, 6),    # Inner neck-to-shoulder flare
            (0.0154, 0.0545, 0.0030, 4),    # Inner cylinder wall (2.6mm thick glass)
            (0.0150, 0.0075, 0.0045, 6),    # Heavy glass base inner corner
            (0.0000, 0.0062, 0.0, 0),       # Inner bottom center
        ]
    )
    obj_bottle = create_lathe_object(
        "Aurelia_Bottle_Glass",
        col,
        bottle_profile,
        radial_segments=88,
        materials=[mat_amber_glass],
    )

    # 2. Internal golden botanical serum fill (subtle liquid meniscus visible inside amber glass)
    liquid_profile = fillet_profile(
        [
            (0.0000, 0.0065, 0.0, 0),
            (0.0147, 0.0077, 0.0040, 5),
            (0.0151, 0.0485, 0.0008, 3),
            (0.0138, 0.0478, 0.0010, 3),
            (0.0030, 0.0478, 0.0, 0),
            (0.0000, 0.0478, 0.0, 0),
        ]
    )
    obj_liquid = create_lathe_object(
        "Aurelia_Serum_Liquid",
        col,
        liquid_profile,
        radial_segments=48,
        materials=[mat_serum_liquid],
    )

    # 3. Brushed champagne-gold aluminum screw collar with 72 precision vertical knurled flutes
    collar_profile = fillet_profile(
        [
            (0.0095, 0.0702, 0.0, 0),
            (0.01135, 0.0702, 0.0006, 3),
            (0.01140, 0.0724, 0.0003, 2),   # Lower smooth rim band
            (0.01140, 0.0872, 0.0003, 2),   # Knurled main zone top
            (0.01135, 0.0894, 0.0011, 4),   # Upper chamfered shoulder
            (0.0077, 0.0906, 0.0004, 3),    # Seat for silicone bulb
            (0.0075, 0.0880, 0.0, 0),       # Inner collar bore
            (0.0095, 0.0875, 0.0, 0),
            (0.0095, 0.0702, 0.0, 0),
        ]
    )

    def _collar_knurl(theta: float, r_base: float, z_base: float, _idx: int) -> float:
        if r_base > 0.0112 and 0.0728 <= z_base <= 0.0868:
            # Smooth vertical reeded knurling (72 ribs, 0.16 mm relief)
            fade = min((z_base - 0.0728) / 0.0010, (0.0868 - z_base) / 0.0010, 1.0)
            return 0.00016 * fade * math.cos(72.0 * theta)
        return 0.0

    obj_collar = create_lathe_object(
        "Aurelia_Collar_Gold",
        col,
        collar_profile,
        radial_segments=144,
        materials=[mat_collar_gold],
        radial_mod_fn=_collar_knurl,
    )

    # 4. Matte charcoal soft-touch silicone pipette squeeze bulb (peaks at Z = 0.1180m)
    bulb_profile = fillet_profile(
        [
            (0.0000, 0.0885, 0.0, 0),
            (0.0074, 0.0885, 0.0, 0),
            (0.0079, 0.0906, 0.0006, 3),    # Recessed collar seating bead
            (0.0082, 0.0950, 0.0040, 4),    # Gentle ergonomic swell
            (0.0075, 0.1105, 0.0075, 10),   # Rounded capsule dome
            (0.0000, 0.1180, 0.0, 0),       # Exact top apex Z = 0.118m
        ]
    )
    obj_bulb = create_lathe_object(
        "Aurelia_Bulb_Silicone",
        col,
        bulb_profile,
        radial_segments=64,
        materials=[mat_silicone],
    )

    # 5. Internal slender glass pipette dropper tube with tapered tip
    pipette_profile = fillet_profile(
        [
            (0.0008, 0.0110, 0.0003, 3),    # Pipette orifice tip outer
            (0.0013, 0.0145, 0.0020, 3),    # Tapered nozzle flare
            (0.0024, 0.0220, 0.0030, 3),    # Main slender glass tube outer
            (0.0024, 0.0865, 0.0, 0),
            (0.0015, 0.0865, 0.0, 0),       # Inner bore top
            (0.0015, 0.0220, 0.0020, 3),
            (0.0005, 0.0110, 0.0, 0),       # Inner bore tip
            (0.0008, 0.0110, 0.0, 0),
        ]
    )
    obj_pipette = create_lathe_object(
        "Aurelia_Pipette_Tube",
        col,
        pipette_profile,
        radial_segments=40,
        materials=[mat_clear_pipette],
        close_loop=True,
    )

    # 6. Wrap-around cylindrical paper label mesh (clean cylindrical UV, 0.10mm thickness)
    obj_label = create_curved_paper_label(
        "Aurelia_Label",
        col,
        radius_inner=0.01803,
        thickness=0.00011,
        z_bottom=0.0085,
        z_top=0.0525,
        arc_degrees=292.0,
        u_segments=72,
        v_segments=14,
        material=mat_label,
    )

    assets = [obj_bottle, obj_liquid, obj_collar, obj_bulb, obj_pipette, obj_label]
    return finalize_and_save_asset(
        slug=slug,
        objects=assets,
        primary_obj=obj_bottle,
        target_height=0.118,
        target_diameter=0.036,
        diameter_ref_objs=[obj_bottle],
        out_dir=out_dir,
    )


# ==============================================================================
# 5. ASSET 2: NORDIC_COLDBREW_330ML (Height 0.115m, Diameter 0.066m)
# ==============================================================================

def generate_nordic_textures() -> Dict[str, bpy.types.Image]:
    """Generate 2048x1024 matte slate-charcoal + warm copper Nordic cold brew can textures."""
    w, h = 2048, 1024
    rng = np.random.default_rng(202602)

    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, h, dtype=np.float32),
        np.linspace(0.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )

    # Matte slate-charcoal powder-coat base (#16191D)
    micro = rng.normal(0.0, 1.0, (h, w)).astype(np.float32)
    micro_smooth = 0.25 * (micro + np.roll(micro, 1, 0) + np.roll(micro, 1, 1) + np.roll(micro, -1, 1))
    slate_mod = np.clip(0.5 + 0.14 * micro_smooth, 0.0, 1.0)

    rgb = np.empty((h, w, 3), dtype=np.float32)
    rgb[:, :, 0] = 0.084 + 0.012 * slate_mod
    rgb[:, :, 1] = 0.095 + 0.013 * slate_mod
    rgb[:, :, 2] = 0.112 + 0.015 * slate_mod

    copper_bright = (0.835, 0.565, 0.355)
    copper_deep = (0.685, 0.435, 0.255)
    crisp_white = (0.955, 0.945, 0.922)
    muted_silver = (0.650, 0.675, 0.705)

    mask_copper = np.zeros((h, w), dtype=np.float32)
    mask_copper_sub = np.zeros((h, w), dtype=np.float32)
    mask_white_ink = np.zeros((h, w), dtype=np.float32)
    mask_silver_ink = np.zeros((h, w), dtype=np.float32)

    # Top and bottom wrap-around warm copper architectural bands
    band_segs = np.array(
        [
            [0.0, 58.0, float(w), 58.0],
            [0.0, 72.0, float(w), 72.0],
            [0.0, float(h - 72.0), float(w), float(h - 72.0)],
            [0.0, float(h - 58.0), float(w), float(h - 58.0)],
        ],
        dtype=np.float32,
    )
    rasterize_segments_mask(mask_copper, band_segs, stroke_width=3.2)

    # Subtle diagonal copper architectural hash lines on left/right flanks
    diag_list = []
    for k in range(-3, 5):
        x_l = 210.0 + k * 44.0
        diag_list.append([x_l, 150.0, x_l + 150.0, 340.0])
        x_r = 1838.0 - k * 44.0
        diag_list.append([x_r, 150.0, x_r - 150.0, 340.0])
    rasterize_segments_mask(mask_copper_sub, np.array(diag_list, dtype=np.float32), stroke_width=2.4)

    # Geometric Nordic mountain ridge horizon spanning across center front (x = 560..1488)
    ridge_primary = [
        (540.0, 446.0),
        (690.0, 368.0),
        (785.0, 404.0),
        (915.0, 292.0),
        (1024.0, 356.0),
        (1138.0, 274.0),
        (1265.0, 386.0),
        (1348.0, 348.0),
        (1508.0, 446.0),
    ]
    ridge_secondary = [
        (600.0, 456.0),
        (742.0, 392.0),
        (856.0, 426.0),
        (968.0, 338.0),
        (1084.0, 388.0),
        (1188.0, 322.0),
        (1310.0, 412.0),
        (1448.0, 456.0),
    ]

    def _poly_to_segs(pts: Sequence[Tuple[float, float]]) -> np.ndarray:
        return np.array([[pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]] for i in range(len(pts) - 1)], dtype=np.float32)

    rasterize_segments_mask(mask_copper, _poly_to_segs(ridge_primary), stroke_width=4.4)
    rasterize_segments_mask(mask_copper_sub, _poly_to_segs(ridge_secondary), stroke_width=2.4)

    # Faceted ridge ascent lines from peaks to horizon baseline
    facet_segs = np.array(
        [
            [915.0, 292.0, 882.0, 446.0],
            [1138.0, 274.0, 1176.0, 446.0],
            [640.0, 466.0, 1408.0, 466.0],
        ],
        dtype=np.float32,
    )
    rasterize_segments_mask(mask_copper_sub, facet_segs, stroke_width=2.2)

    # Top brand header: NORDIC ROAST (centered at x = 1024)
    draw_rect_border_mask(mask_copper, 748.0, 132.0, 1300.0, 224.0, stroke_width=2.8)
    draw_text_sdf(
        mask_white_ink,
        "NORDIC ROAST",
        center_x=1024.0,
        top_y=154.0,
        cap_height=46.0,
        stroke_width=4.8,
        tracking=0.28,
        aspect=0.92,
    )

    # Hero product title: COLD BREW
    draw_text_sdf(
        mask_white_ink,
        "COLD BREW",
        center_x=1024.0,
        top_y=518.0,
        cap_height=104.0,
        stroke_width=10.8,
        tracking=0.22,
        aspect=0.94,
    )

    # Copper accent divider + roast descriptor
    mid_rules = np.array(
        [
            [690.0, 668.0, 1358.0, 668.0],
            [690.0, 742.0, 1358.0, 742.0],
        ],
        dtype=np.float32,
    )
    rasterize_segments_mask(mask_copper, mid_rules, stroke_width=2.8)
    draw_text_sdf(
        mask_copper,
        "SINGLE ORIGIN • NITRO BLACK",
        center_x=1024.0,
        top_y=691.0,
        cap_height=28.0,
        stroke_width=3.2,
        tracking=0.26,
        aspect=0.92,
    )

    # Crisp volume callout at bottom front: 330 ML
    draw_rect_border_mask(mask_copper, 882.0, 796.0, 1166.0, 888.0, stroke_width=3.0)
    draw_text_sdf(
        mask_white_ink,
        "330 ML",
        center_x=1024.0,
        top_y=818.0,
        cap_height=48.0,
        stroke_width=5.2,
        tracking=0.25,
        aspect=0.94,
    )

    # Rear panel minimalist Scandinavian spec table (around U=0.05 / 0.95 -> x=240 & x=1808)
    draw_rect_border_mask(mask_copper_sub, 110.0, 420.0, 390.0, 860.0, stroke_width=2.2)
    draw_text_sdf(mask_silver_ink, "NORDIC ROAST", center_x=250.0, top_y=456.0, cap_height=24.0, stroke_width=2.6, tracking=0.20)
    draw_text_sdf(mask_copper, "COLD BREW", center_x=250.0, top_y=504.0, cap_height=28.0, stroke_width=3.0, tracking=0.22)
    draw_text_sdf(mask_silver_ink, "ZERO SUGAR", center_x=250.0, top_y=576.0, cap_height=20.0, stroke_width=2.2, tracking=0.20)
    draw_text_sdf(mask_silver_ink, "18H STEEPED", center_x=250.0, top_y=624.0, cap_height=20.0, stroke_width=2.2, tracking=0.20)
    draw_text_sdf(mask_white_ink, "330 ML", center_x=250.0, top_y=792.0, cap_height=32.0, stroke_width=3.6, tracking=0.22)

    # Composite color layers
    blend_layer(rgb, mask_copper_sub, copper_deep)
    blend_layer(rgb, mask_silver_ink, muted_silver)
    blend_layer(rgb, mask_copper, copper_bright)
    blend_layer(rgb, mask_white_ink, crisp_white)

    color_rgba = np.ones((h, w, 4), dtype=np.float32)
    color_rgba[:, :, :3] = np.clip(rgb, 0.0, 1.0)

    # Dual-texture Roughness & Metallic maps: matte slate varnish (0.68) vs gleaming copper foil (0.19)
    copper_all = np.maximum(mask_copper, 0.85 * mask_copper_sub)
    ink_all = np.maximum(mask_white_ink, mask_silver_ink)

    rough = 0.68 + 0.05 * (1.0 - slate_mod)
    rough = rough * (1.0 - ink_all) + 0.36 * ink_all
    rough = rough * (1.0 - copper_all) + 0.19 * copper_all

    metal = 0.04 * np.ones((h, w), dtype=np.float32)
    metal = metal * (1.0 - ink_all)
    metal = np.maximum(metal, 0.92 * copper_all)

    # Brushed bare aluminum roughness map (512x512)
    aw = 512
    ay = np.linspace(0.0, 1.0, aw, dtype=np.float32)[:, None]
    ax = np.linspace(0.0, 1.0, aw, dtype=np.float32)[None, :]
    alu_brush = 0.5 + 0.5 * np.sin(ax * 760.0 + 1.5 * np.cos(ay * 24.0))
    alu_rough = 0.21 + 0.065 * alu_brush + 0.015 * rng.normal(0.0, 1.0, (aw, aw)).astype(np.float32)

    return {
        "can_color": create_packed_image("TEX_Nordic_Label_Color", color_rgba, is_data=False),
        "can_rough": create_packed_image("TEX_Nordic_Label_Roughness", gray_to_rgba(rough), is_data=True),
        "can_metal": create_packed_image("TEX_Nordic_Label_Metallic", gray_to_rgba(metal), is_data=True),
        "alu_rough": create_packed_image("TEX_Nordic_Aluminum_Roughness", gray_to_rgba(alu_rough), is_data=True),
    }


def create_stay_on_pull_tab(
    name: str,
    collection: bpy.types.Collection,
    z_base: float,
    material: bpy.types.Material,
) -> bpy.types.Object:
    """
    Model a realistic 3D beveled aluminum stay-on-tab (finger pull ring + front leverage nose
    over drinking opening + central rivet tongue) using clean quad rings.
    """
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    def _add_ring_plate(
        cy: float,
        in_rx: float,
        in_ry: float,
        out_rx: float,
        out_ry: float,
        z0: float,
        thick: float,
        segs: int = 56,
        nose_taper: float = 0.0,
    ) -> None:
        bev = 0.22 * thick
        # 6-level cross-section around the closed ring loop (bottom bevel -> outer wall -> top bevel -> inner hole)
        sec = [
            (0.08, 0.0),
            (0.00, bev),
            (0.00, thick - bev),
            (0.08, thick),
            (0.92, thick),
            (1.00, thick - bev),
            (1.00, bev),
            (0.92, 0.0),
        ]
        ang_rings: List[List[bmesh.types.BMVert]] = []
        for s in range(segs):
            th = 2.0 * math.pi * s / segs
            ct, st = math.cos(th), math.sin(th)
            # Slight ergonomic taper toward -Y front nose
            taper_scale = 1.0 + nose_taper * st
            ix = in_rx * ct
            iy = cy + in_ry * st
            ox = out_rx * taper_scale * ct
            oy = cy + out_ry * st

            loop_v: List[bmesh.types.BMVert] = []
            for t_interp, dz in sec:
                px = ox * (1.0 - t_interp) + ix * t_interp
                py = oy * (1.0 - t_interp) + iy * t_interp
                # Subtle 1.4-degree upward lift toward +Y finger grip
                pz = z0 + dz + 0.024 * (py + 0.004)
                loop_v.append(bm.verts.new((px, py, pz)))
            ang_rings.append(loop_v)

        n_sec = len(sec)
        for s in range(segs):
            s_next = (s + 1) % segs
            u0 = s / segs
            u1 = (s + 1) / segs
            for k in range(n_sec):
                k_next = (k + 1) % n_sec
                f = bm.faces.new(
                    (
                        ang_rings[s][k],
                        ang_rings[s_next][k],
                        ang_rings[s_next][k_next],
                        ang_rings[s][k_next],
                    )
                )
                f.smooth = True
                f.loops[0][uv_layer].uv = (u0, k / n_sec)
                f.loops[1][uv_layer].uv = (u1, k / n_sec)
                f.loops[2][uv_layer].uv = (u1, (k + 1) / n_sec)
                f.loops[3][uv_layer].uv = (u0, (k + 1) / n_sec)

    # Rear finger pull ring (+Y side)
    _add_ring_plate(
        cy=0.0060,
        in_rx=0.0043,
        in_ry=0.0039,
        out_rx=0.0074,
        out_ry=0.0070,
        z0=z_base,
        thick=0.00072,
        segs=56,
        nose_taper=0.05,
    )

    # Front leverage nose loop extending over the pre-scored drinking mouth (-Y side)
    _add_ring_plate(
        cy=-0.0042,
        in_rx=0.0034,
        in_ry=0.0034,
        out_rx=0.0066,
        out_ry=0.0074,
        z0=z_base - 0.00008,
        thick=0.00070,
        segs=56,
        nose_taper=0.08,
    )

    # Central stamped rivet tongue disc seated directly beneath the rivet button at (0, 0)
    tongue_segs = 36
    top_center = bm.verts.new((0.0, -0.0004, z_base + 0.00048))
    bot_center = bm.verts.new((0.0, -0.0004, z_base - 0.00005))
    t_ring_top = []
    t_ring_bot = []
    for s in range(tongue_segs):
        th = 2.0 * math.pi * s / tongue_segs
        tx = 0.0037 * math.cos(th)
        ty = -0.0004 + 0.0041 * math.sin(th)
        t_ring_top.append(bm.verts.new((tx, ty, z_base + 0.00048)))
        t_ring_bot.append(bm.verts.new((tx, ty, z_base - 0.00005)))

    for s in range(tongue_segs):
        sn = (s + 1) % tongue_segs
        ft = bm.faces.new((t_ring_top[s], t_ring_top[sn], top_center))
        fb = bm.faces.new((t_ring_bot[sn], t_ring_bot[s], bot_center))
        fs = bm.faces.new((t_ring_bot[s], t_ring_bot[sn], t_ring_top[sn], t_ring_top[s]))
        for f in (ft, fb, fs):
            f.smooth = True
            for lp in f.loops:
                lp[uv_layer].uv = (0.5, 0.5)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    obj.data.materials.append(material)
    return obj


def build_nordic_coldbrew_330ml(out_dir: str) -> str:
    """Build Asset 2: nordic_coldbrew_330ml (Height 0.115m, Diameter 0.066m)."""
    slug = "nordic_coldbrew_330ml"
    col = reset_clean_scene(slug)
    tex = generate_nordic_textures()

    mat_aluminum = create_principled_material(
        "MAT_Nordic_BrushedAluminum",
        base_color_srgb=(0.865, 0.875, 0.892),
        metallic=0.97,
        roughness=0.24,
        anisotropic=0.35,
        roughness_img=tex["alu_rough"],
    )
    mat_can_label = create_principled_material(
        "MAT_Nordic_CanLabel",
        base_color_srgb=(0.10, 0.11, 0.13),
        metallic=0.05,
        roughness=0.65,
        color_img=tex["can_color"],
        roughness_img=tex["can_rough"],
        metallic_img=tex["can_metal"],
    )

    # 1. Authentic 330ml aluminum can body:
    #    - Concave bottom dome + standing chime ring at Z = 0.0000
    #    - Straight cylindrical body R = 0.0330 (diameter 0.066m) from Z = 0.0085 to Z = 0.0965
    #    - Classic dual-stage necking (Z = 0.0965 -> 0.1115)
    #    - Top double-seamed rolled chime lip peaking at Z = 0.1150m
    label_z0, label_z1 = 0.0085, 0.0965
    can_profile = fillet_profile(
        [
            (0.0000, 0.0092, 0.0, 0),       # Bottom pressure dome apex
            (0.0155, 0.0074, 0.0080, 6),    # Dome curvature
            (0.0228, 0.0012, 0.0014, 4),    # Inner standing chime wall
            (0.0242, 0.0000, 0.0011, 5),    # Standing base ring (Z = 0.0)
            (0.0256, 0.0004, 0.0018, 4),    # Outer base bevel start
            (0.0330, label_z0, 0.0022, 4),  # Full diameter cylinder bottom (R = 0.033m)
            (0.0330, 0.0300, 0.0, 0),       # Mid-lower sidewall subdivision ring
            (0.0330, 0.0525, 0.0, 0),       # Mid sidewall subdivision ring
            (0.0330, 0.0750, 0.0, 0),       # Mid-upper sidewall subdivision ring
            (0.0330, label_z1, 0.0024, 5),  # Cylindrical label top / Stage 1 neck start
            (0.0298, 0.1032, 0.0018, 4),    # Stage 1 neck step
            (0.0298, 0.1054, 0.0016, 4),    # Stage 2 neck start
            (0.0268, 0.1112, 0.0010, 3),    # Neck throat beneath seam chime
            (0.0281, 0.1126, 0.0007, 3),    # Rolled top seam outer skirt
            (0.0281, 0.1144, 0.0006, 4),    # Rolled top seam outer crown
            (0.0271, 0.1150, 0.0006, 4),    # Exact top lip peak Z = 0.115m
            (0.0261, 0.1142, 0.0005, 3),    # Inner seam roll
            (0.0256, 0.1096, 0.0006, 3),    # Countersink groove bottom
            (0.0246, 0.1118, 0.0, 0),       # Meet recessed lid edge
        ]
    )

    def _can_ring_mat(_idx: int, pa: Tuple[float, float], pb: Tuple[float, float]) -> int:
        # Slot 1 (printed label) strictly on the straight cylindrical sidewall
        if pa[0] >= 0.03285 and pb[0] >= 0.03285 and pa[1] >= label_z0 - 1e-4 and pb[1] <= label_z1 + 1e-4:
            return 1
        return 0

    obj_can = create_lathe_object(
        "Nordic_Can_Body",
        col,
        can_profile,
        radial_segments=112,
        materials=[mat_aluminum, mat_can_label],
        ring_material_fn=_can_ring_mat,
        uv_v_bounds=(label_z0, label_z1),
    )

    # 2. Recessed brushed aluminum top lid end with pre-scored drinking aperture groove
    lid_radii = np.linspace(0.0, 0.0248, 26)
    lid_raw: List[Tuple[float, float]] = []
    for r_val in lid_radii:
        rf = float(r_val)
        z_val = 0.1118
        # Subtle concentric stiffening bead near outer perimeter
        if 0.0205 <= rf <= 0.0235:
            t_b = (rf - 0.0220) / 0.0015
            z_val += 0.00022 * max(0.0, 1.0 - t_b * t_b)
        lid_raw.append((rf, z_val))

    def _lid_drinking_score(x: float, y: float, z: float, _r: float, _idx: int) -> Tuple[float, float, float]:
        # Pre-scored oval drinking aperture groove on the front (-Y) side of the lid
        dx = x / 0.0076
        dy = (y + 0.0122) / 0.0062
        dist = math.sqrt(dx * dx + dy * dy)
        # Sharp V-score groove along dist == 1.0 + slight panel depression inside
        groove = -0.00034 * math.exp(-((dist - 1.0) / 0.075) ** 2)
        panel_dip = -0.00010 * max(0.0, 1.0 - dist * dist) if dist < 1.0 else 0.0
        return x, y, z + groove + panel_dip

    obj_lid = create_lathe_object(
        "Nordic_Can_Lid",
        col,
        lid_raw,
        radial_segments=96,
        materials=[mat_aluminum],
        vertex_deform_fn=_lid_drinking_score,
    )

    # 3. Separately modeled stay-on pull tab + central machined rivet
    obj_tab = create_stay_on_pull_tab(
        "Nordic_Pull_Tab",
        col,
        z_base=0.1120,
        material=mat_aluminum,
    )

    rivet_profile = fillet_profile(
        [
            (0.0000, 0.1117, 0.0, 0),
            (0.0018, 0.1117, 0.0, 0),
            (0.0018, 0.1125, 0.0, 0),
            (0.0024, 0.1126, 0.0003, 3),
            (0.0023, 0.1132, 0.0005, 4),
            (0.0007, 0.1133, 0.0002, 2),
            (0.0000, 0.11315, 0.0, 0),
        ]
    )
    obj_rivet = create_lathe_object(
        "Nordic_Tab_Rivet",
        col,
        rivet_profile,
        radial_segments=48,
        materials=[mat_aluminum],
    )

    assets = [obj_can, obj_lid, obj_tab, obj_rivet]
    return finalize_and_save_asset(
        slug=slug,
        objects=assets,
        primary_obj=obj_can,
        target_height=0.115,
        target_diameter=0.066,
        diameter_ref_objs=[obj_can],
        out_dir=out_dir,
    )


# ==============================================================================
# 6. ASSET 3: SOLIS_DIFFUSER (Height 0.175m, Diameter 0.098m)
# ==============================================================================

def generate_solis_textures() -> Dict[str, bpy.types.Image]:
    """Generate procedural dark American walnut wood grain & artisanal matte warm ceramic textures."""
    w, h = 1024, 1024
    rng = np.random.default_rng(202603)

    # Tileable horizontal angle U (2*pi periodic around cylinder) & vertical coordinate V
    v_lin = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    u_ang = np.linspace(0.0, 2.0 * math.pi, w, endpoint=False, dtype=np.float32)[None, :]

    # Seamless 3D wood trunk sampling along circular cylinder cross-section
    cx = np.cos(u_ang)
    cy = np.sin(u_ang)
    warp = (
        0.16 * np.sin(2.0 * u_ang + 5.2 * v_lin)
        + 0.09 * np.cos(3.0 * u_ang - 8.5 * v_lin)
        + 0.05 * np.sin(5.0 * u_ang + 14.0 * v_lin)
    )
    radial_r = np.sqrt((cx - 0.35) ** 2 + (cy + 0.28) ** 2 + (0.42 * v_lin + warp) ** 2)
    rings = 0.5 + 0.5 * np.sin(radial_r * 46.0 + 1.8 * np.sin(radial_r * 13.0 + warp * 4.0))
    rings = np.power(rings, 0.72)

    # Fine elongated vertical wood vessels / open walnut pores (seamless in U)
    fine_u = np.sin(u_ang * 140.0 + 3.0 * warp) * np.cos(u_ang * 83.0 - 2.0 * v_lin)
    pore_noise = rng.normal(0.0, 1.0, (h, w)).astype(np.float32)
    # Elongate pores vertically along wood grain
    pores_v = (
        pore_noise
        + np.roll(pore_noise, 1, axis=0)
        + np.roll(pore_noise, -1, axis=0)
        + np.roll(pore_noise, 2, axis=0)
        + np.roll(pore_noise, -2, axis=0)
    ) / 5.0
    pore_mask = np.clip((pores_v - 0.42) * 2.6, 0.0, 1.0) * (0.55 + 0.45 * np.abs(fine_u))

    wood_tone = np.clip(0.68 * rings + 0.22 * (0.5 + 0.5 * fine_u) - 0.38 * pore_mask, 0.0, 1.0)

    dark_heart = np.array([0.145, 0.088, 0.054], dtype=np.float32)
    warm_walnut = np.array([0.315, 0.198, 0.124], dtype=np.float32)
    walnut_rgb = dark_heart[None, None, :] * (1.0 - wood_tone[:, :, None]) + warm_walnut[None, None, :] * wood_tone[:, :, None]

    walnut_rgba = np.ones((h, w, 4), dtype=np.float32)
    walnut_rgba[:, :, :3] = np.clip(walnut_rgb, 0.0, 1.0)

    # Open-pore satin oiled walnut roughness (0.39 on smooth grain, 0.68 inside dark open pores)
    walnut_rough = np.clip(0.40 + 0.10 * (1.0 - rings) + 0.26 * pore_mask, 0.0, 1.0)
    walnut_height = np.clip(0.65 + 0.20 * rings - 0.45 * pore_mask, 0.0, 1.0)

    # Warm alabaster matte ceramic texture (1024x1024) with subtle stoneware mineral micro-speckle
    cer_n = rng.normal(0.0, 1.0, (h, w)).astype(np.float32)
    cer_smooth = 0.25 * (cer_n + np.roll(cer_n, 1, 0) + np.roll(cer_n, 1, 1) + np.roll(cer_n, -1, 0))
    speckle = (rng.random((h, w)) > 0.994).astype(np.float32)
    speckle_soft = 0.4 * speckle + 0.15 * (
        np.roll(speckle, 1, 0) + np.roll(speckle, -1, 0) + np.roll(speckle, 1, 1) + np.roll(speckle, -1, 1)
    )

    cer_rgb = np.empty((h, w, 3), dtype=np.float32)
    cer_rgb[:, :, 0] = 0.938 + 0.010 * cer_smooth - 0.095 * speckle_soft
    cer_rgb[:, :, 1] = 0.924 + 0.010 * cer_smooth - 0.098 * speckle_soft
    cer_rgb[:, :, 2] = 0.896 + 0.010 * cer_smooth - 0.095 * speckle_soft

    cer_rgba = np.ones((h, w, 4), dtype=np.float32)
    cer_rgba[:, :, :3] = np.clip(cer_rgb, 0.0, 1.0)
    cer_rough = np.clip(0.58 + 0.045 * cer_smooth + 0.08 * speckle_soft, 0.0, 1.0)

    # Brushed champagne-gold waist ring roughness (512x512)
    gw = 512
    gx = np.linspace(0.0, 1.0, gw, dtype=np.float32)[None, :]
    gy = np.linspace(0.0, 1.0, gw, dtype=np.float32)[:, None]
    gold_rough = 0.20 + 0.05 * (0.5 + 0.5 * np.sin(gx * 580.0 + np.sin(gy * 20.0)))

    return {
        "walnut_color": create_packed_image("TEX_Solis_Walnut_Color", walnut_rgba, is_data=False),
        "walnut_rough": create_packed_image("TEX_Solis_Walnut_Roughness", gray_to_rgba(walnut_rough), is_data=True),
        "walnut_normal": create_packed_image("TEX_Solis_Walnut_Normal", height_to_normal_rgba(walnut_height, 1.15), is_data=True),
        "ceramic_color": create_packed_image("TEX_Solis_Ceramic_Color", cer_rgba, is_data=False),
        "ceramic_rough": create_packed_image("TEX_Solis_Ceramic_Roughness", gray_to_rgba(cer_rough), is_data=True),
        "gold_rough": create_packed_image("TEX_Solis_Gold_Roughness", gray_to_rgba(gold_rough), is_data=True),
    }


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(edge1 - edge0, 1e-6)))
    return t * t * (3.0 - 2.0 * t)


def build_solis_diffuser(out_dir: str) -> str:
    """Build Asset 3: solis_diffuser (Height 0.175m, Diameter 0.098m)."""
    slug = "solis_diffuser"
    col = reset_clean_scene(slug)
    tex = generate_solis_textures()

    mat_walnut = create_principled_material(
        "MAT_Solis_DarkWalnut",
        base_color_srgb=(0.24, 0.15, 0.09),
        metallic=0.0,
        roughness=0.48,
        color_img=tex["walnut_color"],
        roughness_img=tex["walnut_rough"],
        normal_img=tex["walnut_normal"],
        normal_strength=0.65,
    )
    mat_ceramic = create_principled_material(
        "MAT_Solis_WarmCeramic",
        base_color_srgb=(0.935, 0.920, 0.892),
        metallic=0.0,
        roughness=0.58,
        specular_level=0.42,
        color_img=tex["ceramic_color"],
        roughness_img=tex["ceramic_rough"],
    )
    mat_champagne_gold = create_principled_material(
        "MAT_Solis_ChampagneGold",
        base_color_srgb=(0.825, 0.705, 0.515),
        metallic=0.95,
        roughness=0.22,
        anisotropic=0.40,
        roughness_img=tex["gold_rough"],
    )
    mat_dark_nozzle = create_principled_material(
        "MAT_Solis_GraphiteNozzle",
        base_color_srgb=(0.155, 0.162, 0.175),
        metallic=0.28,
        roughness=0.38,
        roughness_img=tex["gold_rough"],
    )
    mat_warm_led = create_principled_material(
        "MAT_Solis_WarmLED",
        base_color_srgb=(0.98, 0.82, 0.58),
        metallic=0.0,
        roughness=0.32,
        emission_srgb=(1.0, 0.76, 0.46),
        emission_strength=1.45,
    )

    # 1. Turned dark American walnut wood base with recessed chamfered foot pad (R = 0.049m -> D = 0.098m)
    walnut_profile = fillet_profile(
        [
            (0.0000, 0.0018, 0.0, 0),       # Recessed underside center
            (0.0365, 0.0018, 0.0006, 3),    # Inner foot pad recess
            (0.0380, 0.0000, 0.0006, 3),    # Resting foot ring inner (Z = 0.0)
            (0.0418, 0.0000, 0.0008, 4),    # Resting foot ring outer chamfer
            (0.0432, 0.0022, 0.0035, 5),    # Shadow reveal step under wood curve
            (0.0490, 0.0115, 0.0055, 7),    # Smooth architectural lower wood radius to R = 0.049m
            (0.0490, 0.0285, 0.0, 0),       # Mid wood sidewall
            (0.0490, 0.0462, 0.0007, 4),    # Crisp top chamfer before gold waist ring
            (0.0462, 0.0468, 0.0, 0),       # Recessed structural seat
            (0.0000, 0.0468, 0.0, 0),
        ]
    )
    obj_walnut = create_lathe_object(
        "Solis_Walnut_Base",
        col,
        walnut_profile,
        radial_segments=96,
        materials=[mat_walnut],
        uv_v_bounds=(0.0, 0.0468),
    )

    # 2. Slender brushed champagne-gold metallic waist collar + understated warm LED micro-seam
    ring_profile = fillet_profile(
        [
            (0.0455, 0.0464, 0.0, 0),
            (0.04885, 0.0466, 0.0004, 3),
            (0.04885, 0.0504, 0.0004, 3),
            (0.0455, 0.0506, 0.0, 0),
            (0.0455, 0.0464, 0.0, 0),
        ]
    )
    obj_ring = create_lathe_object(
        "Solis_Waist_Ring_Gold",
        col,
        ring_profile,
        radial_segments=96,
        materials=[mat_champagne_gold],
        close_loop=True,
    )

    led_profile = [
        (0.0460, 0.0504),
        (0.0481, 0.0505),
        (0.0481, 0.0514),
        (0.0460, 0.0515),
    ]
    obj_led = create_lathe_object(
        "Solis_LED_Seam",
        col,
        led_profile,
        radial_segments=96,
        materials=[mat_warm_led],
        close_loop=True,
    )

    # 3. Matte warm-white ceramic main body with soft rounded top & obliquely canted concave mist basin
    #    Nominal crown height 0.1716m + canted tilt slope 0.084 along +Y lifts back rim peak to exact 0.1750m
    #    while tilting the recessed mist crater slightly toward -Y front.
    tilt_slope = 0.084
    ceramic_profile = fillet_profile(
        [
            (0.0000, 0.0514, 0.0, 0),
            (0.0462, 0.0514, 0.0, 0),
            (0.0490, 0.0520, 0.0007, 4),    # Crisp lower ceramic reveal above LED hairline
            (0.0488, 0.0850, 0.0, 0),       # Subtle architectural taper
            (0.0484, 0.1180, 0.0, 0),
            (0.0480, 0.1480, 0.0, 0),
            (0.0477, 0.1635, 0.0078, 12),   # Soft rounded upper ceramic crown
            (0.0405, 0.1716, 0.0055, 8),    # Top rim apex transitioning into concave mist basin
            (0.0285, 0.1640, 0.0080, 6),    # Smooth concave mist basin wall
            (0.0155, 0.1582, 0.0020, 4),    # Nozzle bezel surround ledge
            (0.0132, 0.1542, 0.0008, 3),    # Recessed nozzle well
            (0.0000, 0.1542, 0.0, 0),
        ]
    )

    def _canted_top_deform(x: float, y: float, z: float, _r: float, _idx: int) -> Tuple[float, float, float]:
        w_tilt = _smoothstep(0.128, 0.156, z)
        return x, y, z + w_tilt * tilt_slope * y

    obj_ceramic = create_lathe_object(
        "Solis_Ceramic_Body",
        col,
        ceramic_profile,
        radial_segments=112,
        materials=[mat_ceramic],
        uv_v_bounds=(0.0514, 0.1750),
        vertex_deform_fn=_canted_top_deform,
    )

    # 4. Dark graphite precision mist nozzle seated flush inside the canted concave top basin
    nozzle_profile = fillet_profile(
        [
            (0.0000, 0.1538, 0.0, 0),
            (0.0134, 0.1538, 0.0, 0),
            (0.0134, 0.1602, 0.0010, 4),    # Outer anodized nozzle collar
            (0.0096, 0.1622, 0.0008, 4),    # Tapered mist cone crown
            (0.0052, 0.1618, 0.0006, 3),    # Precision orifice lip
            (0.0034, 0.1568, 0.0005, 3),    # Deep ultrasonic mist vent throat
            (0.0000, 0.1565, 0.0, 0),
        ]
    )

    def _nozzle_deform(x: float, y: float, z: float, r_base: float, _idx: int) -> Tuple[float, float, float]:
        # Elongate inner orifice slightly into a directional oblong mist slot & match basin tilt
        sx = 1.28 if r_base < 0.0065 else 1.0
        sy = 0.78 if r_base < 0.0065 else 1.0
        nx, ny = x * sx, y * sy
        return nx, ny, z + tilt_slope * ny

    obj_nozzle = create_lathe_object(
        "Solis_Mist_Nozzle",
        col,
        nozzle_profile,
        radial_segments=64,
        materials=[mat_dark_nozzle],
        vertex_deform_fn=_nozzle_deform,
    )

    assets = [obj_walnut, obj_ring, obj_led, obj_ceramic, obj_nozzle]
    return finalize_and_save_asset(
        slug=slug,
        objects=assets,
        primary_obj=obj_ceramic,
        target_height=0.175,
        target_diameter=0.098,
        diameter_ref_objs=[obj_walnut, obj_ceramic],
        out_dir=out_dir,
    )


# ==============================================================================
# 7. METRIC CALIBRATION, GROUNDING (Z=0), TRIANGLE VERIFICATION & SAVE
# ==============================================================================

def finalize_and_save_asset(
    slug: str,
    objects: Sequence[bpy.types.Object],
    primary_obj: bpy.types.Object,
    target_height: float,
    target_diameter: float,
    diameter_ref_objs: Sequence[bpy.types.Object],
    out_dir: str,
) -> str:
    """
    Bake world transforms, enforce exact metric height & outer diameter,
    center XY = (0, 0), ground min_z = 0.0, validate triangle count [8000..30000]
    and packed textures, and write <out_dir>/<slug>.blend.
    """
    bpy.context.view_layer.update()

    # Bake object matrices into mesh vertices and reset transforms to clean Identity
    for obj in objects:
        if obj.type != "MESH":
            continue
        if obj.matrix_world != Matrix.Identity(4):
            obj.data.transform(obj.matrix_world)
            obj.matrix_world = Matrix.Identity(4)

    def _collect_bounds(objs: Sequence[bpy.types.Object]) -> Tuple[np.ndarray, np.ndarray]:
        mins = []
        maxs = []
        for o in objs:
            me = o.data
            if len(me.vertices) == 0:
                continue
            coords = np.empty(len(me.vertices) * 3, dtype=np.float64)
            me.vertices.foreach_get("co", coords)
            pts = coords.reshape((-1, 3))
            mins.append(pts.min(axis=0))
            maxs.append(pts.max(axis=0))
        return np.min(mins, axis=0), np.max(maxs, axis=0)

    # First center XY and ground Z=0
    b_min, b_max = _collect_bounds(objects)
    cx = 0.5 * (b_min[0] + b_max[0])
    cy = 0.5 * (b_min[1] + b_max[1])
    min_z = b_min[2]

    shift_mat = Matrix.Translation(Vector((-cx, -cy, -min_z)))
    for obj in objects:
        obj.data.transform(shift_mat)

    # Exact metric calibration to target_height and target_diameter
    b_min, b_max = _collect_bounds(objects)
    d_min, d_max = _collect_bounds(diameter_ref_objs)
    cur_h = float(b_max[2] - b_min[2])
    cur_d = float(max(d_max[0] - d_min[0], d_max[1] - d_min[1]))

    scale_xy = target_diameter / max(cur_d, 1e-9)
    scale_z = target_height / max(cur_h, 1e-9)
    if abs(scale_xy - 1.0) > 1e-6 or abs(scale_z - 1.0) > 1e-6:
        s_mat = Matrix.Diagonal((scale_xy, scale_xy, scale_z, 1.0))
        for obj in objects:
            obj.data.transform(s_mat)

    # Final micro-pass centering XY = 0 and grounding min_z = 0.0
    b_min, b_max = _collect_bounds(objects)
    final_shift = Matrix.Translation(
        Vector((-0.5 * (b_min[0] + b_max[0]), -0.5 * (b_min[1] + b_max[1]), -b_min[2]))
    )
    for obj in objects:
        obj.data.transform(final_shift)
        obj.data.update()

    # Select all asset objects and assign active object for downstream headless WebAR scripts
    for obj in bpy.data.objects:
        obj.select_set(False)
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = primary_obj
    bpy.context.view_layer.update()

    # Verify triangle count, bounds, and packed images
    b_min, b_max = _collect_bounds(objects)
    total_tris = 0
    for obj in objects:
        me = obj.data
        me.calc_loop_triangles()
        total_tris += len(me.loop_triangles)

    if not (8000 <= total_tris <= 30000):
        raise AssertionError(f"[{slug}] Triangle count {total_tris} outside required range [8000, 30000].")
    if abs(float(b_min[2])) > 1e-5:
        raise AssertionError(f"[{slug}] Ground alignment failed: min_z={b_min[2]:.6f}")

    packed_count = 0
    for img in bpy.data.images:
        if img.name in ("Render Result", "Viewer Node"):
            continue
        if img.packed_file is None:
            raise AssertionError(f"[{slug}] Image '{img.name}' is NOT packed!")
        packed_count += 1

    os.makedirs(out_dir, exist_ok=True)
    blend_path = os.path.abspath(os.path.join(out_dir, f"{slug}.blend"))
    bpy.ops.wm.save_as_mainfile(filepath=blend_path, compress=True, check_existing=False)

    dims = b_max - b_min
    print(
        f"[OK] Saved {slug}.blend -> {blend_path} | "
        f"Dims: {dims[0]:.4f} x {dims[1]:.4f} x {dims[2]:.4f} m | "
        f"min_z: {b_min[2]:.6f} m | Tris: {total_tris:,} | Packed Images: {packed_count}"
    )
    return blend_path


# ==============================================================================
# 8. CLI ENTRYPOINT
# ==============================================================================

def parse_cli_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        script_args = argv[argv.index("--") + 1 :]
    else:
        script_args = []

    parser = argparse.ArgumentParser(
        description="Build procedural commercial hard-surface 3D demo assets for Blender 4.5 LTS."
    )
    parser.add_argument(
        "--asset",
        type=str,
        default="all",
        choices=[
            "aurelia",
            "nordic",
            "solis",
            "all",
            "aurelia_serum_50ml",
            "nordic_coldbrew_330ml",
            "solis_diffuser",
        ],
        help="Target asset to generate (aurelia | nordic | solis | all).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=os.path.join(os.getcwd(), "out"),
        help="Output directory for generated .blend files.",
    )
    return parser.parse_args(script_args)


def main() -> None:
    args = parse_cli_args()
    out_dir = os.path.abspath(args.out)
    choice = args.asset.lower()

    builders = []
    if choice in ("all", "aurelia", "aurelia_serum_50ml"):
        builders.append(build_aurelia_serum_50ml)
    if choice in ("all", "nordic", "nordic_coldbrew_330ml"):
        builders.append(build_nordic_coldbrew_330ml)
    if choice in ("all", "solis", "solis_diffuser"):
        builders.append(build_solis_diffuser)

    saved_files = [fn(out_dir) for fn in builders]
    print(f"[DONE] Successfully built {len(saved_files)} asset(s) in: {out_dir}")


if __name__ == "__main__":
    main()
