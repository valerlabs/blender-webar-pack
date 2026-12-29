# WebAR Pack for Shopify & Quick Look

![WebAR Pack 3D & Studio Showcase](docs/showcase_grid.jpg)

> Live Interactive 3D & WebAR Demo (generated with this extension): https://valerlabs.github.io/shopify-webar-showcase/


**Production-grade Blender 4.2–4.5+ extension for metric WebAR asset preparation, budget-enforced Draco/WebP `.glb` export, native Apple Quick Look `.usdz` packaging, and automated Cycles studio packshots.**

`WebAR Pack for Shopify & Quick Look` streamlines the tedious last mile between a finished hard-surface Blender model and a fast-loading, 1:1 room-scale e-commerce deliverable. Built solely on Blender's native Python API (`bpy`, `bmesh`, `mathutils`, `numpy`), it runs identically inside the interactive 3D Viewport sidebar and headless CI/CD batch pipelines with zero third-party Python dependencies.

---

## Why WebAR Pack? (4 Shopify 3D & AR Bottlenecks Solved)

1. **Scale Drift & Floating AR Models**  
   Unapplied object transforms, mismatched unit scales, or off-center pivots cause products to spawn oversized or hover above tabletops in iOS Quick Look and Android Scene Viewer. `prep_for_webar` normalizes real-world metric scale, centers the footprint at `X = 0, Y = 0`, and grounds the bounding-box base to `Z = 0` within sub-millimeter precision.

2. **Oversized `> 2 MB` GLB Files Stalling Mobile Storefronts**  
   Uncompressed meshes paired with raw 4K PNG maps routinely exceed 8–20 MB, degrading mobile page speed and shopper interaction rates on Shopify Product Detail Pages (PDPs). `export_budget_glb` pairs Draco geometry compression with WebP PBR texture encoding to enforce a strict sub-`1.8 MB` (`<= 1,887,436` bytes) payload budget without sacrificing silhouette curvature.

3. **Missing Apple Quick Look `.usdz` Packages**  
   iOS Safari requires `.usdz` for native room-scale AR Quick Look, while standard `model-viewer` storefronts also need `.glb` for WebGL and Android Scene Viewer. `export_apple_usdz` generates matching Quick Look `.usdz` archives with configurable texture downscaling (`1024px` default) from the exact same `Principled BSDF` material graph.

4. **Repetitive Studio Softbox & Camera Rig Setup**  
   Rebuilding three-point lighting, cyclorama backdrops, and consistent camera angles for every SKU slows catalog rollouts. `render_studio_shots` provisions a calibrated Cycles lighting rig (automatically leveraging OptiX, Metal, HIP, or CPU) and renders standardized commercial angles (`hero_45`, `front_clean`, `angle_left`, `detail_top`) plus a transparent alpha `cutout_png`.

---

## Compatibility & Requirements

- **Blender:** `4.2 LTS`, `4.3`, `4.4`, `4.5 LTS` (Windows, macOS, Linux)
- **External Dependencies:** None (uses built-in `export_scene.gltf`, `wm.usd_export`, and Cycles)
- **Material Standard:** Blender `Principled BSDF` with image-backed texture nodes (`img.pack()` recommended for portable `.blend` archives)

---

## Installation (Blender 4.2–4.5+)

1. Download the latest `webar_pack-<version>.zip` extension package from Releases.
2. Launch Blender and navigate to **Edit -> Preferences -> Get Extensions**.
3. Click the top-right menu arrow (`⌄`) and select **Install from Disk...**.
4. Select `webar_pack-<version>.zip` and verify **WebAR Pack for Shopify & Quick Look** is enabled.

---

## Interactive 1-Click Panel Workflow

Open the 3D Viewport sidebar (**press `N`**) and select the **WebAR Pack** tab:

1. **Inspect Scene Metrics** — Audit active triangle count, physical dimensions (`W × D × H` in meters and centimeters), `min_z` floor offset, and material warnings (such as unpacked textures or unsupported procedural-only shader nodes).
2. **Prep for WebAR** — One click centers the selection on `XY = (0, 0)`, grounds the lowest vertex to `Z = 0.000 m`, applies object transforms, and optionally rescales to an exact target height in meters.
3. **Export Budget GLB (`< 1.8 MB`)** — Exports a Shopify-ready `.glb` using Draco mesh compression (Level 6 default) and WebP textures, reporting final byte size and budget pass/fail status.
4. **Export Apple Quick Look USDZ** — Exports an iOS-ready `.usdz` package with automatic texture downscaling (`1024px` default) for crisp mobile AR memory performance.
5. **Render Studio Packshots** — Renders a multi-angle commercial packshot suite and transparent alpha cutout PNG into your chosen output folder.

---

## Headless CLI & Batch Automation

`webar_pack.core` exposes a clean Python API for automated catalog builds, regression testing, and headless GPU servers.

### Batch Verification & Showcase Export CLI

```bash
blender --background --python test_webar_pack.py -- \
  --addon-parent D:\div2-3d-lab\webar-pack-blender \
  --assets-dir D:\div2-3d-lab\out \
  --out-dir D:\div2-3d-lab\dist_showcase \
  --samples 48 \
  --res 1200
```

Running the headless pipeline across a folder of `.blend` SKUs executes:
- Metric grounding (`abs(min_z_m) < 0.002 m`) and bounding-box inspection
- `< 1.8 MB` Draco + WebP `.glb` compilation (`size_bytes <= 1,887,436`)
- Apple Quick Look `.usdz` compilation (`> 10 KB` non-empty archive check)
- Multi-angle Cycles GPU studio PNG rendering (`> 20 KB` integrity check per shot)
- Telemetry export to `<out-dir>/showcase_metrics.json` for direct consumption by web frontends and `model-viewer` storefronts

### Python API Quick Reference

```python
import bpy
from webar_pack import core

# 1. Center XY and ground bottom to Z = 0
core.prep_for_webar(bpy.context, selected_only=True, target_height_m=0.0, center_xy=True, ground_z=True)

# 2. Read triangles, dimensions_m, min_z_m, and shader warnings
metrics = core.inspect_scene_metrics(bpy.context, selected_only=True)

# 3. Export sub-1.8 MB Draco + WebP GLB for Shopify & Android Scene Viewer
glb_info = core.export_budget_glb(
    bpy.context,
    filepath="./dist/product.glb",
    max_mb=1.8,
    draco_level=6,
    use_webp=True,
    selected_only=True,
)

# 4. Export Apple Quick Look USDZ for iOS Safari
usdz_info = core.export_apple_usdz(
    bpy.context,
    filepath="./dist/product.usdz",
    selected_only=True,
    downscale_size="1024",
)

# 5. Render standardized commercial studio packshots
render_info = core.render_studio_shots(
    bpy.context,
    out_dir="./dist",
    prefix="product",
    selected_only=True,
    res_x=1600,
    res_y=1600,
    samples=64,
)
```

---

## Authoring Guidelines for Clean GLB & USDZ Exports

| Check | Recommended Target | Why It Matters |
| :--- | :--- | :--- |
| **Shader Graph** | Standard `Principled BSDF` | Preserves cross-platform PBR parity across Three.js, `model-viewer`, and Apple Quick Look |
| **Textures** | Baked Image Nodes (`img.pack()`) | Unbaked Cycles procedural noise nodes do not transfer into `.glb` or `.usdz` |
| **Geometry Budget** | `8,000 – 35,000` triangles | Retains smooth industrial bevel highlights while compressing comfortably below `1.8 MB` |
| **Real-World Scale** | `1 unit = 1.0 meter` (`Z_min = 0`) | Prevents AR scale distortion when `ar-scale="fixed"` is enabled on mobile storefronts |

---

## Turnkey Commercial 3D & WebAR Production Services

Need bespoke hard-surface 3D modeling, custom label/material engineering, 4K studio renders, and verified `< 1.8 MB` Shopify WebAR packages built directly from your CAD/STEP files or product reference photos?

**Valer Labs** provides fixed-scope turnkey production for D2C brands and Shopify agencies:

- **Single SKU Pack — $490:** Custom hard-surface 3D model, 7 × 4K studio renders (including alpha cutout), `< 1.8 MB` Shopify `.glb`, and 1:1 metric Apple Quick Look `.usdz` (typical 48-hour delivery).
- **3-SKU Launch Bundle — $1,290:** Cohesive studio lighting, framing, and `.glb` + `.usdz` WebAR packages across 3 products.
- **Monthly Catalog Retainer — $1,650/mo:** Ongoing multi-SKU modeling, seasonal packaging variants, and automated QA telemetry.

Request a complimentary 1-SKU technical feasibility audit or sample evaluation at **[work@valerlabs.com](mailto:work@valerlabs.com?subject=Shopify%203D%20%26%20WebAR%20Sample%20Request)**.

---

## License

Released under the GNU General Public License v3.0 or later (`GPL-3.0-or-later`), compliant with Blender Extensions packaging guidelines. Maintained by **Valer Labs** (`work@valerlabs.com`).
