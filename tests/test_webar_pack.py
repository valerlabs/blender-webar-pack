#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_webar_pack.py
Headless end-to-end integration & QA verification runner for Blender 4.2-4.5+
extension `webar_pack` (WebAR Pack for Shopify & Quick Look).

Usage:
    blender --background --python test_webar_pack.py -- ^
        --addon-parent D:\\div2-3d-lab\\webar-pack-blender ^
        --assets-dir D:\\div2-3d-lab\\out ^
        --out-dir D:\\div2-3d-lab\\dist_showcase ^
        --samples 48 --res 1200
"""

import argparse
from datetime import datetime, timezone
import importlib
import importlib.util
import json
import os
import sys
import time
import traceback
from typing import Any, Dict, List, Sequence, Tuple

import bpy


DEFAULT_ASSET_SLUGS: Tuple[str, ...] = (
    "aurelia_serum_50ml",
    "nordic_coldbrew_330ml",
    "solis_diffuser",
)

# Hard QA thresholds
MAX_GLB_BYTES_DEFAULT = 1887436  # 1.8 MiB (int(1.8 * 1024 * 1024))
MIN_USDZ_BYTES = 10 * 1024       # 10 KiB
MIN_PNG_BYTES = 20 * 1024        # 20 KiB
MAX_ABS_MIN_Z_M = 0.002          # 2.0 mm ground tolerance


def parse_cli_args() -> argparse.Namespace:
    argv = sys.argv
    script_args = argv[argv.index("--") + 1 :] if "--" in argv else []

    parser = argparse.ArgumentParser(
        description="Headless QA & export runner for webar_pack on Blender 4.5 LTS."
    )
    parser.add_argument(
        "--addon-parent",
        type=str,
        required=True,
        help="Parent directory containing the `webar_pack` package.",
    )
    parser.add_argument(
        "--assets-dir",
        type=str,
        required=True,
        help="Directory containing input <slug>.blend files.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Destination directory for .glb, .usdz, studio .png renders, and showcase_metrics.json.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=48,
        help="Cycles render sample count per studio shot (default: 48).",
    )
    parser.add_argument(
        "--res",
        type=int,
        default=1200,
        help="Square studio render resolution in pixels (default: 1200).",
    )
    parser.add_argument(
        "--max-mb",
        type=float,
        default=1.8,
        help="Maximum GLB size budget in MB (default: 1.8).",
    )
    parser.add_argument(
        "--draco-level",
        type=int,
        default=6,
        help="Draco mesh compression level (default: 6).",
    )
    parser.add_argument(
        "--usdz-downscale",
        type=str,
        default="1024",
        help="Texture downscale target for Apple Quick Look USDZ export (default: '1024').",
    )
    parser.add_argument(
        "--slugs",
        nargs="*",
        default=list(DEFAULT_ASSET_SLUGS),
        help="Optional subset of asset slugs to test.",
    )
    return parser.parse_args(script_args)


def load_webar_pack_core(addon_parent: str):
    """Add --addon-parent to sys.path and import webar_pack.core."""
    resolved_parent = os.path.abspath(addon_parent)
    if not os.path.isdir(resolved_parent):
        raise FileNotFoundError(f"--addon-parent directory not found: {resolved_parent}")

    if resolved_parent not in sys.path:
        sys.path.insert(0, resolved_parent)

    try:
        return importlib.import_module("webar_pack.core")
    except ModuleNotFoundError:
        # Fallback if --addon-parent points directly to the package folder containing core.py
        direct_init = os.path.join(resolved_parent, "__init__.py")
        direct_core = os.path.join(resolved_parent, "core.py")
        if os.path.isfile(direct_core):
            parent_of_pkg = os.path.dirname(resolved_parent)
            if os.path.basename(resolved_parent) == "webar_pack" and parent_of_pkg not in sys.path:
                sys.path.insert(0, parent_of_pkg)
                return importlib.import_module("webar_pack.core")

            if os.path.isfile(direct_init):
                pkg_spec = importlib.util.spec_from_file_location(
                    "webar_pack",
                    direct_init,
                    submodule_search_locations=[resolved_parent],
                )
                if pkg_spec and pkg_spec.loader:
                    pkg_mod = importlib.util.module_from_spec(pkg_spec)
                    sys.modules["webar_pack"] = pkg_mod
                    pkg_spec.loader.exec_module(pkg_mod)

            core_spec = importlib.util.spec_from_file_location("webar_pack.core", direct_core)
            if core_spec and core_spec.loader:
                core_mod = importlib.util.module_from_spec(core_spec)
                sys.modules["webar_pack.core"] = core_mod
                core_spec.loader.exec_module(core_mod)
                return core_mod
        raise


def select_mesh_objects(
    context: bpy.types.Context,
    allowed_names: Sequence[str] = (),
) -> List[bpy.types.Object]:
    """Ensure Object Mode, unhide and select target MESH objects, and assign an active mesh."""
    if context.active_object is not None and context.active_object.mode != "OBJECT":
        try:
            bpy.ops.object.mode_set(mode="OBJECT")
        except RuntimeError:
            pass

    allowed_set = set(allowed_names) if allowed_names else None
    selected_meshes: List[bpy.types.Object] = []

    for obj in context.view_layer.objects:
        is_target_mesh = obj.type == "MESH" and (allowed_set is None or obj.name in allowed_set)
        if is_target_mesh:
            obj.hide_viewport = False
            obj.hide_render = False
            try:
                obj.hide_set(False)
            except RuntimeError:
                pass
            obj.select_set(True)
            selected_meshes.append(obj)
        else:
            try:
                obj.select_set(False)
            except RuntimeError:
                pass

    if selected_meshes:
        context.view_layer.objects.active = selected_meshes[0]
    context.view_layer.update()
    return selected_meshes


def normalize_dimensions_m(raw_dims: Any) -> List[float]:
    """Normalize dimensions_m from list/tuple/Vector or dict into [width_m, depth_m, height_m]."""
    if isinstance(raw_dims, dict):
        x = float(raw_dims.get("x", raw_dims.get("width", 0.0)))
        y = float(raw_dims.get("y", raw_dims.get("depth", 0.0)))
        z = float(raw_dims.get("z", raw_dims.get("height", 0.0)))
        return [x, y, z]
    if hasattr(raw_dims, "__len__") and len(raw_dims) >= 3:
        return [float(raw_dims[0]), float(raw_dims[1]), float(raw_dims[2])]
    raise ValueError(f"Unsupported dimensions_m format from inspect_scene_metrics: {raw_dims!r}")


def extract_render_paths(render_result: Dict[str, Any], out_dir: str, slug: str) -> List[str]:
    """Extract rendered PNG file paths across list[str], list[dict], or dict[str, str|dict] layouts."""
    raw_renders = render_result.get("renders", [])
    paths: List[str] = []

    if isinstance(raw_renders, dict):
        iterable = list(raw_renders.values())
    elif isinstance(raw_renders, (list, tuple)):
        iterable = list(raw_renders)
    else:
        iterable = []

    for item in iterable:
        candidate = None
        if isinstance(item, str):
            candidate = item
        elif isinstance(item, dict):
            for key in ("filepath", "path", "file", "filename", "output"):
                if isinstance(item.get(key), str):
                    candidate = item[key]
                    break
        if candidate:
            full_path = candidate if os.path.isabs(candidate) else os.path.join(out_dir, candidate)
            paths.append(os.path.abspath(full_path))

    # Fallback discovery if core returned metadata without explicit paths
    if not paths and os.path.isdir(out_dir):
        prefix_tag = f"{slug}_"
        for fname in sorted(os.listdir(out_dir)):
            if fname.startswith(prefix_tag) and fname.lower().endswith(".png"):
                paths.append(os.path.abspath(os.path.join(out_dir, fname)))

    return paths


def record_assertion(condition: bool, label: str, detail: str, failures: List[str]) -> None:
    """Log pass/fail status for a single hard QA assertion."""
    if condition:
        print(f"  [PASS] {label}: {detail}")
    else:
        msg = f"{label} FAILED — {detail}"
        print(f"  [FAIL] {msg}", file=sys.stderr)
        failures.append(msg)


def process_single_asset(
    core_mod: Any,
    slug: str,
    assets_dir: str,
    out_dir: str,
    res: int,
    samples: int,
    max_mb: float,
    glb_max_bytes: int,
    draco_level: int,
    usdz_downscale: str,
) -> Tuple[Dict[str, Any], List[str]]:
    """Run full WebAR prep, inspection, GLB/USDZ exports, studio renders, and assertions for one SKU."""
    failures: List[str] = []
    t0 = time.perf_counter()

    blend_path = os.path.abspath(os.path.join(assets_dir, f"{slug}.blend"))
    print(f"\n{'=' * 76}")
    print(f"[ASSET] {slug}")
    print(f"[OPEN ] {blend_path}")

    if not os.path.isfile(blend_path):
        msg = f"[{slug}] Missing source .blend file: {blend_path}"
        print(f"  [FAIL] {msg}", file=sys.stderr)
        return {"slug": slug, "passed": False, "errors": [msg]}, [msg]

    bpy.ops.wm.open_mainfile(filepath=blend_path)
    initial_meshes = select_mesh_objects(bpy.context)
    asset_mesh_names = [obj.name for obj in initial_meshes]

    record_assertion(
        len(asset_mesh_names) > 0,
        f"[{slug}] mesh_selection",
        f"selected {len(asset_mesh_names)} mesh object(s)",
        failures,
    )
    if not asset_mesh_names:
        return {"slug": slug, "passed": False, "errors": failures}, failures

    # 1. Prep for WebAR (metric grounding Z=0, XY centering)
    core_mod.prep_for_webar(
        bpy.context,
        selected_only=True,
        target_height_m=0.0,
        center_xy=True,
        ground_z=True,
    )
    select_mesh_objects(bpy.context, asset_mesh_names)

    # 2. Inspect scene metrics & verify ground alignment abs(min_z_m) < 0.002
    metrics = core_mod.inspect_scene_metrics(bpy.context, selected_only=True)
    triangles = int(metrics.get("triangles", 0))
    dims_m = normalize_dimensions_m(metrics.get("dimensions_m", [0.0, 0.0, 0.0]))
    dims_cm = [round(v * 100.0, 2) for v in dims_m]
    min_z_m = float(metrics.get("min_z_m", 999.0))
    warnings_list = list(metrics.get("warnings", []))

    record_assertion(
        abs(min_z_m) < MAX_ABS_MIN_Z_M,
        f"[{slug}] ground_alignment",
        f"abs(min_z_m)={abs(min_z_m):.6f} m (threshold < {MAX_ABS_MIN_Z_M} m)",
        failures,
    )

    # 3. Export Draco + WebP Shopify GLB within 1.8 MB budget
    select_mesh_objects(bpy.context, asset_mesh_names)
    glb_path = os.path.abspath(os.path.join(out_dir, f"{slug}.glb"))
    glb_res = core_mod.export_budget_glb(
        bpy.context,
        filepath=glb_path,
        max_mb=max_mb,
        draco_level=draco_level,
        use_webp=True,
        selected_only=True,
    )

    glb_exists = os.path.isfile(glb_path)
    disk_glb_bytes = os.path.getsize(glb_path) if glb_exists else 0
    reported_glb_bytes = int(glb_res.get("size_bytes", disk_glb_bytes))
    effective_glb_bytes = max(disk_glb_bytes, reported_glb_bytes)
    within_budget = glb_res.get("within_budget")

    record_assertion(
        within_budget is True,
        f"[{slug}] glb_within_budget_flag",
        f"within_budget={within_budget!r}",
        failures,
    )
    record_assertion(
        glb_exists and 0 < disk_glb_bytes <= glb_max_bytes and reported_glb_bytes <= glb_max_bytes,
        f"[{slug}] glb_size_bytes",
        f"disk={disk_glb_bytes:,} B, reported={reported_glb_bytes:,} B (max <= {glb_max_bytes:,} B)",
        failures,
    )

    # 4. Export Apple Quick Look USDZ
    select_mesh_objects(bpy.context, asset_mesh_names)
    usdz_path = os.path.abspath(os.path.join(out_dir, f"{slug}.usdz"))
    usdz_res = core_mod.export_apple_usdz(
        bpy.context,
        filepath=usdz_path,
        selected_only=True,
        downscale_size=str(usdz_downscale),
    )

    usdz_exists = os.path.isfile(usdz_path)
    disk_usdz_bytes = os.path.getsize(usdz_path) if usdz_exists else 0
    reported_usdz_bytes = int(usdz_res.get("size_bytes", disk_usdz_bytes))

    record_assertion(
        usdz_exists and disk_usdz_bytes > MIN_USDZ_BYTES,
        f"[{slug}] usdz_non_empty",
        f"exists={usdz_exists}, size={disk_usdz_bytes:,} B (min > {MIN_USDZ_BYTES:,} B)",
        failures,
    )

    # 5. Render commercial studio packshots
    select_mesh_objects(bpy.context, asset_mesh_names)
    render_res = core_mod.render_studio_shots(
        bpy.context,
        out_dir=out_dir,
        prefix=slug,
        selected_only=True,
        res_x=int(res),
        res_y=int(res),
        samples=int(samples),
    )

    render_device = str(render_res.get("device", "UNKNOWN"))
    png_paths = extract_render_paths(render_res, out_dir, slug)

    record_assertion(
        len(png_paths) > 0,
        f"[{slug}] studio_renders_count",
        f"rendered {len(png_paths)} PNG shot(s) on device={render_device}",
        failures,
    )

    render_sizes_bytes: Dict[str, int] = {}
    for png_path in png_paths:
        fname = os.path.basename(png_path)
        p_exists = os.path.isfile(png_path)
        p_bytes = os.path.getsize(png_path) if p_exists else 0
        render_sizes_bytes[fname] = p_bytes
        record_assertion(
            p_exists and p_bytes > MIN_PNG_BYTES,
            f"[{slug}] render_png[{fname}]",
            f"exists={p_exists}, size={p_bytes:,} B (min > {MIN_PNG_BYTES:,} B)",
            failures,
        )

    elapsed_s = round(time.perf_counter() - t0, 2)
    glb_mb_measured = round(disk_glb_bytes / (1024.0 * 1024.0), 4)
    usdz_mb_measured = round(disk_usdz_bytes / (1024.0 * 1024.0), 4)

    asset_summary: Dict[str, Any] = {
        "slug": slug,
        "passed": len(failures) == 0,
        "triangles": triangles,
        "dimensions_m": [round(v, 4) for v in dims_m],
        "dimensions_cm": dims_cm,
        "width_cm": dims_cm[0],
        "depth_cm": dims_cm[1],
        "height_cm": dims_cm[2],
        "min_z_m": round(min_z_m, 6),
        "warnings": warnings_list,
        "glb_bytes": disk_glb_bytes,
        "glb_mb": glb_mb_measured,
        "within_budget": bool(within_budget is True and disk_glb_bytes <= glb_max_bytes),
        "usdz_bytes": disk_usdz_bytes,
        "usdz_mb": usdz_mb_measured,
        "render_device": render_device,
        "render_resolution": [int(res), int(res)],
        "render_samples": int(samples),
        "renders": [os.path.basename(p) for p in png_paths],
        "render_sizes_bytes": render_sizes_bytes,
        "files": {
            "glb": f"{slug}.glb",
            "usdz": f"{slug}.usdz",
            "poster": f"{slug}_hero_45.png",
        },
        "elapsed_seconds": elapsed_s,
    }
    if failures:
        asset_summary["errors"] = list(failures)
    else:
        print(
            f"  [OK  ] {slug} verified in {elapsed_s:.2f}s | "
            f"GLB: {glb_mb_measured:.2f} MB | USDZ: {usdz_mb_measured:.2f} MB | "
            f"Tris: {triangles:,} | Dims: {dims_cm[0]}x{dims_cm[1]}x{dims_cm[2]} cm"
        )

    return asset_summary, failures


def main() -> int:
    try:
        args = parse_cli_args()
    except SystemExit as exc:
        return int(exc.code) if exc.code is not None else 2

    assets_dir = os.path.abspath(args.assets_dir)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    glb_max_bytes = (
        MAX_GLB_BYTES_DEFAULT
        if abs(args.max_mb - 1.8) < 1e-9
        else int(args.max_mb * 1024 * 1024)
    )

    print("[INIT] Loading webar_pack.core ...")
    try:
        core_mod = load_webar_pack_core(args.addon_parent)
    except Exception as exc:
        print(f"[FATAL] Could not import webar_pack.core: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 2

    required_fns = (
        "prep_for_webar",
        "inspect_scene_metrics",
        "export_budget_glb",
        "export_apple_usdz",
        "render_studio_shots",
    )
    missing_fns = [fn for fn in required_fns if not hasattr(core_mod, fn)]
    if missing_fns:
        print(
            f"[FATAL] webar_pack.core is missing required function(s): {', '.join(missing_fns)}",
            file=sys.stderr,
        )
        return 2

    suite_t0 = time.perf_counter()
    all_failures: List[str] = []
    assets_payload: Dict[str, Dict[str, Any]] = {}

    for slug in args.slugs:
        try:
            summary, asset_failures = process_single_asset(
                core_mod=core_mod,
                slug=slug,
                assets_dir=assets_dir,
                out_dir=out_dir,
                res=args.res,
                samples=args.samples,
                max_mb=args.max_mb,
                glb_max_bytes=glb_max_bytes,
                draco_level=args.draco_level,
                usdz_downscale=args.usdz_downscale,
            )
            assets_payload[slug] = summary
            all_failures.extend(asset_failures)
        except Exception as exc:
            err_msg = f"[{slug}] Unhandled exception: {exc}"
            print(f"  [FAIL] {err_msg}", file=sys.stderr)
            traceback.print_exc()
            assets_payload[slug] = {"slug": slug, "passed": False, "errors": [err_msg]}
            all_failures.append(err_msg)

    total_elapsed_s = round(time.perf_counter() - suite_t0, 2)
    metrics_manifest = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "blender_version": bpy.app.version_string,
        "all_passed": len(all_failures) == 0,
        "budget_max_mb": args.max_mb,
        "budget_max_bytes": glb_max_bytes,
        "render_settings": {
            "res_x": int(args.res),
            "res_y": int(args.res),
            "samples": int(args.samples),
        },
        "total_elapsed_seconds": total_elapsed_s,
        "assets": assets_payload,
    }

    metrics_json_path = os.path.abspath(os.path.join(out_dir, "showcase_metrics.json"))
    with open(metrics_json_path, "w", encoding="utf-8") as fp:
        json.dump(metrics_manifest, fp, indent=2, ensure_ascii=False)

    print(f"\n{'=' * 76}")
    print(f"[JSON] Wrote telemetry manifest -> {metrics_json_path}")

    if all_failures:
        print(
            f"[RESULT] QA VERIFICATION FAILED ({len(all_failures)} failure(s) across {len(args.slugs)} asset(s)):",
            file=sys.stderr,
        )
        for idx, reason in enumerate(all_failures, start=1):
            print(f"  {idx}. {reason}", file=sys.stderr)
        return 1

    print(
        f"[RESULT] ALL {len(args.slugs)} ASSET(S) PASSED WEBAR QA IN {total_elapsed_s:.2f}s."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
