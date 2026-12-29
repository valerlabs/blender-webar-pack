# SPDX-License-Identifier: GPL-3.0-or-later
# WebAR Pack — Core Pipeline Engine (Shopify <1.8MB Draco GLB + Apple USDZ + Studio Rig)

import json
import math
import os
from mathutils import Vector
import bpy


def get_target_meshes(context, selected_only=True):
    pool = context.selected_objects if selected_only else context.scene.objects
    meshes = [o for o in pool if o.type == 'MESH' and not o.name.startswith("WebARStudio_")]
    if not meshes and selected_only:
        meshes = [o for o in context.scene.objects if o.type == 'MESH' and not o.name.startswith("WebARStudio_")]
    return meshes


def compute_world_bounds(objects):
    min_v = Vector((float('inf'), float('inf'), float('inf')))
    max_v = Vector((float('-inf'), float('-inf'), float('-inf')))
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for obj in objects:
        eval_obj = obj.evaluated_get(depsgraph)
        for corner in eval_obj.bound_box:
            wc = eval_obj.matrix_world @ Vector(corner)
            min_v.x = min(min_v.x, wc.x)
            min_v.y = min(min_v.y, wc.y)
            min_v.z = min(min_v.z, wc.z)
            max_v.x = max(max_v.x, wc.x)
            max_v.y = max(max_v.y, wc.y)
            max_v.z = max(max_v.z, wc.z)
    if min_v.x == float('inf'):
        return Vector((0, 0, 0)), Vector((0, 0, 0))
    return min_v, max_v


def inspect_scene_metrics(context, selected_only=True):
    meshes = get_target_meshes(context, selected_only=selected_only)
    if not meshes:
        return {"ok": False, "error": "No mesh objects found"}

    depsgraph = context.evaluated_depsgraph_get()
    total_tris = 0
    materials = set()
    images = set()
    unapplied_scale = []

    for obj in meshes:
        eval_obj = obj.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        try:
            mesh.calc_loop_triangles()
            total_tris += len(mesh.loop_triangles)
        finally:
            eval_obj.to_mesh_clear()

        if any(abs(s - 1.0) > 1e-3 for s in obj.scale):
            unapplied_scale.append(obj.name)

        for slot in obj.material_slots:
            if slot.material:
                materials.add(slot.material.name)
                if slot.material.use_nodes and slot.material.node_tree:
                    for node in slot.material.node_tree.nodes:
                        if node.type == 'TEX_IMAGE' and node.image:
                            images.add(node.image)

    min_v, max_v = compute_world_bounds(meshes)
    size = max_v - min_v
    center_xy = ((min_v.x + max_v.x) * 0.5, (min_v.y + max_v.y) * 0.5)
    max_tex = max((max(img.size[0], img.size[1]) for img in images if len(img.size) >= 2), default=0)

    warnings = []
    if total_tris > 100000:
        warnings.append(f"High triangle count ({total_tris:,} > 100,000 Shopify mobile guideline)")
    if abs(min_v.z) > 0.002:
        warnings.append(f"Base not grounded at Z=0 (min_z={min_v.z:.4f}m)")
    if math.hypot(center_xy[0], center_xy[1]) > 0.005:
        warnings.append(f"Model off XY origin (offset={math.hypot(*center_xy):.4f}m)")
    if size.z < 0.01 or max(size.x, size.y, size.z) > 5.0:
        warnings.append(f"Unusual real-world AR scale ({size.x:.3f}x{size.y:.3f}x{size.z:.3f}m)")
    if unapplied_scale:
        warnings.append(f"Unapplied scale on {len(unapplied_scale)} object(s)")
    if max_tex > 2048:
        warnings.append(f"Texture larger than 2048px ({max_tex}px)")

    return {
        "ok": True,
        "mesh_count": len(meshes),
        "triangles": total_tris,
        "materials": len(materials),
        "textures": len(images),
        "max_texture_px": max_tex,
        "dimensions_m": {
            "width_x": round(size.x, 4),
            "depth_y": round(size.y, 4),
            "height_z": round(size.z, 4),
        },
        "min_z_m": round(min_v.z, 4),
        "warnings": warnings,
    }


def prep_for_webar(context, selected_only=True, target_height_m=0.0, center_xy=True, ground_z=True):
    meshes = get_target_meshes(context, selected_only=selected_only)
    if not meshes:
        return {"ok": False, "error": "No mesh objects found"}

    # Work only on top-level roots within selection to preserve hierarchy
    mesh_set = set(meshes)
    roots = [o for o in meshes if o.parent not in mesh_set]

    min_v, max_v = compute_world_bounds(meshes)
    size = max_v - min_v

    scale_factor = 1.0
    if target_height_m > 0.0 and size.z > 1e-6:
        scale_factor = target_height_m / size.z
        for r in roots:
            r.scale *= scale_factor
        context.view_layer.update()
        min_v, max_v = compute_world_bounds(meshes)

    dx = -((min_v.x + max_v.x) * 0.5) if center_xy else 0.0
    dy = -((min_v.y + max_v.y) * 0.5) if center_xy else 0.0
    dz = -min_v.z if ground_z else 0.0

    for r in roots:
        r.location.x += dx
        r.location.y += dy
        r.location.z += dz

    context.view_layer.update()

    # Apply transforms safely on standalone meshes without children
    bpy.ops.object.select_all(action='DESELECT')
    for obj in meshes:
        if not obj.children and obj.parent is None:
            obj.select_set(True)
    if context.selected_objects:
        context.view_layer.objects.active = context.selected_objects[0]
        try:
            bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
        except Exception:
            pass

    # Restore selection
    bpy.ops.object.select_all(action='DESELECT')
    for obj in meshes:
        obj.select_set(True)
    context.view_layer.objects.active = meshes[0]

    return {
        "ok": True,
        "scale_factor": round(scale_factor, 5),
        "shift_m": [round(dx, 4), round(dy, 4), round(dz, 4)],
        "metrics": inspect_scene_metrics(context, selected_only=True),
    }


def _collect_scene_images(meshes):
    imgs = []
    seen = set()
    for obj in meshes:
        for slot in obj.material_slots:
            mat = slot.material
            if mat and mat.use_nodes and mat.node_tree:
                for node in mat.node_tree.nodes:
                    if node.type == 'TEX_IMAGE' and node.image and node.image.name not in seen:
                        seen.add(node.image.name)
                        imgs.append(node.image)
    return imgs


def export_budget_glb(context, filepath, max_mb=1.8, draco_level=6, use_webp=True, selected_only=True):
    meshes = get_target_meshes(context, selected_only=selected_only)
    if not meshes:
        return {"ok": False, "error": "No mesh objects found"}

    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    bpy.ops.object.select_all(action='DESELECT')
    for obj in meshes:
        obj.select_set(True)
    context.view_layer.objects.active = meshes[0]

    max_bytes = int(max_mb * 1024 * 1024)
    img_fmt = 'WEBP' if use_webp else 'JPEG'

    # Iterative compression ladder: quality first, then temporary texture downscale
    attempts = [
        {"quality": 85, "max_tex": None, "draco": draco_level},
        {"quality": 72, "max_tex": None, "draco": max(draco_level, 6)},
        {"quality": 60, "max_tex": 1024, "draco": max(draco_level, 8)},
        {"quality": 50, "max_tex": 512, "draco": 10},
    ]

    imgs = _collect_scene_images(meshes)
    original_pixels = {}
    history = []
    final_size = 0

    try:
        for step_idx, cfg in enumerate(attempts, 1):
            if cfg["max_tex"] is not None and imgs:
                for img in imgs:
                    w, h = img.size[0], img.size[1]
                    if w == 0 or h == 0:
                        continue
                    if img.name not in original_pixels:
                        original_pixels[img.name] = (w, h, list(img.pixels[:]))
                    if max(w, h) > cfg["max_tex"]:
                        ratio = cfg["max_tex"] / float(max(w, h))
                        nw = max(64, int(round(w * ratio)))
                        nh = max(64, int(round(h * ratio)))
                        img.scale(nw, nh)

            kwargs = dict(
                filepath=filepath,
                export_format='GLB',
                use_selection=True,
                export_apply=True,
                export_materials='EXPORT',
                export_draco_mesh_compression_enable=True,
                export_draco_mesh_compression_level=cfg["draco"],
                export_image_format=img_fmt,
                export_image_quality=cfg["quality"],
            )
            if use_webp:
                kwargs["export_image_webp_fallback"] = False

            bpy.ops.export_scene.gltf(**kwargs)
            final_size = os.path.getsize(filepath)
            history.append({
                "attempt": step_idx,
                "image_format": img_fmt,
                "quality": cfg["quality"],
                "max_tex_px": cfg["max_tex"],
                "draco_level": cfg["draco"],
                "size_bytes": final_size,
                "size_mb": round(final_size / (1024 * 1024), 3),
            })
            if final_size <= max_bytes:
                break
    finally:
        # Restore original high-res textures non-destructively
        for img in imgs:
            if img.name in original_pixels:
                ow, oh, pix = original_pixels[img.name]
                img.scale(ow, oh)
                img.pixels.foreach_set(pix)
                img.update()

    return {
        "ok": True,
        "filepath": os.path.abspath(filepath),
        "size_bytes": final_size,
        "size_mb": round(final_size / (1024 * 1024), 3),
        "budget_mb": max_mb,
        "within_budget": final_size <= max_bytes,
        "attempts": history,
    }


def export_apple_usdz(context, filepath, selected_only=True, downscale_size='1024'):
    meshes = get_target_meshes(context, selected_only=selected_only)
    if not meshes:
        return {"ok": False, "error": "No mesh objects found"}

    if not filepath.lower().endswith(".usdz"):
        filepath = os.path.splitext(filepath)[0] + ".usdz"
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)

    bpy.ops.object.select_all(action='DESELECT')
    for obj in meshes:
        obj.select_set(True)
    context.view_layer.objects.active = meshes[0]

    bpy.ops.wm.usd_export(
        filepath=filepath,
        selected_objects_only=True,
        export_materials=True,
        export_uvmaps=True,
        export_normals=True,
        export_textures_mode='NEW',
        usdz_downscale_size=downscale_size,
        export_lights=False,
        export_cameras=False,
    )
    size = os.path.getsize(filepath)
    return {
        "ok": True,
        "filepath": os.path.abspath(filepath),
        "size_bytes": size,
        "size_mb": round(size / (1024 * 1024), 3),
    }


def configure_cycles_gpu(scene, samples=64):
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.015
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 8
    scene.cycles.transparent_max_bounces = 8

    prefs = bpy.context.preferences.addons['cycles'].preferences
    device_selected = "CPU"
    for backend in ('OPTIX', 'CUDA', 'HIP', 'METAL'):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpu_devs = [d for d in prefs.devices if d.type == backend]
            if gpu_devs:
                for d in prefs.devices:
                    d.use = (d.type == backend)
                scene.cycles.device = 'GPU'
                if backend == 'OPTIX':
                    scene.cycles.denoiser = 'OPTIX'
                device_selected = f"{backend}:{gpu_devs[0].name}"
                break
        except Exception:
            continue
    return device_selected


def _look_at(obj, target):
    direction = target - obj.location
    rot_quat = direction.to_track_quat('-Z', 'Y')
    obj.rotation_euler = rot_quat.to_euler()


def _create_area_light(collection, name, location, target, energy, size_x, size_y, color=(1.0, 1.0, 1.0)):
    ldata = bpy.data.lights.new(name=name, type='AREA')
    ldata.shape = 'RECTANGLE'
    ldata.energy = energy
    ldata.size = size_x
    ldata.size_y = size_y
    ldata.color = color
    lobj = bpy.data.objects.new(name, ldata)
    lobj.location = location
    _look_at(lobj, target)
    collection.objects.link(lobj)
    return lobj


def render_studio_shots(
    context,
    out_dir,
    prefix="product",
    selected_only=True,
    res_x=1600,
    res_y=1600,
    samples=64,
    shots=None,
    bg_color=(0.94, 0.935, 0.92, 1.0),
    cleanup=True,
):
    meshes = get_target_meshes(context, selected_only=selected_only)
    if not meshes:
        return {"ok": False, "error": "No mesh objects found"}

    os.makedirs(out_dir, exist_ok=True)
    min_v, max_v = compute_world_bounds(meshes)
    center = (min_v + max_v) * 0.5
    size = max_v - min_v
    radius = max(size.length * 0.5, 0.05)

    scene = context.scene
    device_used = configure_cycles_gpu(scene, samples=samples)
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.view_settings.view_transform = 'AgX'
    try:
        scene.view_settings.look = 'AgX - Medium High Contrast'
    except Exception:
        scene.view_settings.look = 'None'
    scene.view_settings.exposure = -0.35

    # Build temporary studio collection
    col_name = "WebARStudio_Rig"
    if col_name in bpy.data.collections:
        old_col = bpy.data.collections[col_name]
        for o in list(old_col.objects):
            bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.collections.remove(old_col)

    studio_col = bpy.data.collections.new(col_name)
    scene.collection.children.link(studio_col)

    # Soft bright studio ambient world (eliminates harsh dark horizon)
    prev_world = scene.world
    world = bpy.data.worlds.new("WebARStudio_World")
    world.use_nodes = True
    bg_node = world.node_tree.nodes.get("Background")
    if bg_node:
        bg_node.inputs[0].default_value = (0.76, 0.75, 0.73, 1.0)
        bg_node.inputs[1].default_value = 0.35
    scene.world = world

    # Seamless 360-degree studio cyclorama bowl (zero horizon seam at any azimuth)
    import bmesh
    floor_mesh = bpy.data.meshes.new("WebARStudio_CycloramaMesh")
    bm = bmesh.new()
    segs = 64
    r_flat = radius * 7.5
    r_curve = radius * 7.5
    curve_steps = 12
    rings = []
    # Center vertex
    center_v = bm.verts.new((0.0, 0.0, min_v.z))
    # Flat floor inner ring
    ring0 = []
    for i in range(segs):
        ang = 2.0 * math.pi * i / segs
        ring0.append(bm.verts.new((r_flat * math.cos(ang), r_flat * math.sin(ang), min_v.z)))
    rings.append(ring0)
    # Curved upward wall
    for st in range(1, curve_steps + 1):
        theta = (math.pi * 0.5) * (st / float(curve_steps))
        rr = r_flat + r_curve * math.sin(theta)
        zz = min_v.z + r_curve * (1.0 - math.cos(theta))
        ring = []
        for i in range(segs):
            ang = 2.0 * math.pi * i / segs
            ring.append(bm.verts.new((rr * math.cos(ang), rr * math.sin(ang), zz)))
        rings.append(ring)
    # Tall vertical back rim
    top_ring = []
    for i in range(segs):
        ang = 2.0 * math.pi * i / segs
        top_ring.append(bm.verts.new(((r_flat + r_curve) * math.cos(ang), (r_flat + r_curve) * math.sin(ang), min_v.z + r_curve * 3.5)))
    rings.append(top_ring)

    for i in range(segs):
        ni = (i + 1) % segs
        bm.faces.new((center_v, rings[0][i], rings[0][ni]))
    for r_idx in range(len(rings) - 1):
        for i in range(segs):
            ni = (i + 1) % segs
            bm.faces.new((rings[r_idx][i], rings[r_idx + 1][i], rings[r_idx + 1][ni], rings[r_idx][ni]))
    for f in bm.faces:
        f.smooth = True
    bm.to_mesh(floor_mesh)
    bm.free()

    floor_obj = bpy.data.objects.new("WebARStudio_Floor", floor_mesh)
    floor_mat = bpy.data.materials.new("WebARStudio_FloorMat")
    floor_mat.use_nodes = True
    bsdf = floor_mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.85, 0.84, 0.82, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.82
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.2
    floor_obj.data.materials.append(floor_mat)
    studio_col.objects.link(floor_obj)

    # Three-point luxury softbox lighting scaled to product radius
    d = radius * 4.5
    power_scale = max(radius * radius * 340.0, 14.0)
    _create_area_light(
        studio_col, "WebARStudio_Key",
        center + Vector((d * 0.95, -d * 0.85, d * 0.72)), center,
        energy=power_scale * 2.1, size_x=radius * 2.8, size_y=radius * 4.0, color=(1.0, 0.97, 0.93)
    )
    _create_area_light(
        studio_col, "WebARStudio_Fill",
        center + Vector((-d * 1.15, -d * 0.50, d * 0.45)), center,
        energy=power_scale * 0.75, size_x=radius * 3.8, size_y=radius * 3.2, color=(0.92, 0.95, 1.0)
    )
    _create_area_light(
        studio_col, "WebARStudio_Rim",
        center + Vector((-d * 0.45, d * 1.15, d * 0.95)), center,
        energy=power_scale * 1.75, size_x=radius * 2.4, size_y=radius * 1.6, color=(1.0, 0.96, 0.90)
    )
    _create_area_light(
        studio_col, "WebARStudio_Top",
        center + Vector((0.0, 0.0, d * 1.45)), center,
        energy=power_scale * 0.42, size_x=radius * 2.8, size_y=radius * 2.8, color=(1.0, 1.0, 1.0)
    )

    cam_data = bpy.data.cameras.new("WebARStudio_Cam")
    cam_data.lens = 85.0
    cam_data.sensor_width = 36.0
    cam_obj = bpy.data.objects.new("WebARStudio_Cam", cam_data)
    studio_col.objects.link(cam_obj)
    prev_cam = scene.camera
    scene.camera = cam_obj

    # Compute ideal camera distance for 85mm lens so product fills ~70% of frame
    fov_rad = 2.0 * math.atan(cam_data.sensor_width / (2.0 * cam_data.lens))
    dist = (radius * 1.48) / math.tan(fov_rad * 0.5)

    if shots is None:
        shots = [
            ("hero_45", 32.0, 16.0, 1.0, False),
            ("front_clean", 0.0, 7.0, 1.0, False),
            ("angle_left", -38.0, 20.0, 1.0, False),
            ("detail_top", 22.0, 34.0, 0.78, False),
            ("cutout_png", 18.0, 10.0, 1.0, True),
        ]

    rendered_files = []
    try:
        for shot_name, az_deg, el_deg, dist_mult, transparent in shots:
            az = math.radians(az_deg)
            el = math.radians(el_deg)
            r = dist * dist_mult
            cam_x = center.x + r * math.sin(az) * math.cos(el)
            cam_y = center.y - r * math.cos(az) * math.cos(el)
            cam_z = center.z + r * math.sin(el)
            cam_obj.location = Vector((cam_x, cam_y, cam_z))
            _look_at(cam_obj, center)

            scene.render.film_transparent = bool(transparent)
            floor_obj.hide_render = bool(transparent)
            out_path = os.path.join(out_dir, f"{prefix}_{shot_name}.png")
            scene.render.filepath = out_path
            bpy.ops.render.render(write_still=True)
            rendered_files.append({
                "shot": shot_name,
                "path": os.path.abspath(out_path),
                "bytes": os.path.getsize(out_path),
            })
    finally:
        scene.camera = prev_cam
        scene.world = prev_world
        scene.render.film_transparent = False
        if cleanup:
            for o in list(studio_col.objects):
                bpy.data.objects.remove(o, do_unlink=True)
            bpy.data.collections.remove(studio_col)
            bpy.data.worlds.remove(world)

    return {
        "ok": True,
        "device": device_used,
        "resolution": f"{res_x}x{res_y}",
        "samples": samples,
        "renders": rendered_files,
    }


def export_full_package(context, out_dir, slug="product", max_mb=1.8, render_shots=False, res=1600, samples=64):
    os.makedirs(out_dir, exist_ok=True)
    metrics = inspect_scene_metrics(context, selected_only=True)
    glb_res = export_budget_glb(context, os.path.join(out_dir, f"{slug}.glb"), max_mb=max_mb)
    usdz_res = export_apple_usdz(context, os.path.join(out_dir, f"{slug}.usdz"))
    render_res = None
    if render_shots:
        render_res = render_studio_shots(context, out_dir, prefix=slug, res_x=res, res_y=res, samples=samples)
    report = {
        "slug": slug,
        "metrics": metrics,
        "glb": glb_res,
        "usdz": usdz_res,
        "studio_renders": render_res,
    }
    report_path = os.path.join(out_dir, f"{slug}_webar_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    report["report_path"] = os.path.abspath(report_path)
    return report
