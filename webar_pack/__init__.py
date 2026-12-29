# SPDX-License-Identifier: GPL-3.0-or-later
# WebAR Pack for Shopify & Apple Quick Look — Blender 4.2+ Extension

import os
import bpy
from bpy.props import BoolProperty, FloatProperty, IntProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup
from . import core


class WEBARPACK_Properties(PropertyGroup):
    export_dir: StringProperty(
        name="Output Folder",
        subtype='DIR_PATH',
        default="//webar_export/",
        description="Destination folder for GLB, USDZ, QA report, and studio renders",
    )
    asset_slug: StringProperty(
        name="Asset Slug",
        default="product_3d",
        description="File prefix for exported GLB, USDZ, and renders",
    )
    target_height_m: FloatProperty(
        name="Target Height (m)",
        default=0.0,
        min=0.0,
        max=5.0,
        precision=3,
        description="Set > 0 to scale object to exact real-world AR height in meters (0 = keep current)",
    )
    budget_mb: FloatProperty(
        name="GLB Budget (MB)",
        default=1.8,
        min=0.3,
        max=15.0,
        precision=2,
        description="Target max file size for Shopify / mobile WebAR GLB",
    )
    export_usdz: BoolProperty(
        name="Also Export Apple USDZ",
        default=True,
        description="Export native .usdz for iOS Safari AR Quick Look",
    )
    render_studio: BoolProperty(
        name="Render Studio Pack",
        default=False,
        description="Render multi-angle Cycles studio product pack after exporting 3D files",
    )
    render_res: IntProperty(
        name="Render Size (px)",
        default=1600,
        min=512,
        max=4096,
    )
    render_samples: IntProperty(
        name="Cycles Samples",
        default=64,
        min=16,
        max=512,
    )
    last_summary: StringProperty(
        name="Last QA Summary",
        default="Ready. Select product mesh(es) and click Prep or Export.",
    )


class WEBARPACK_OT_prep(Operator):
    bl_idname = "webarpack.prep_model"
    bl_label = "Prep for Shopify AR"
    bl_description = "Center XY, ground base to Z=0, apply rotation/scale, and validate AR scale"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props = context.scene.webar_pack
        res = core.prep_for_webar(context, selected_only=True, target_height_m=props.target_height_m)
        if not res.get("ok"):
            self.report({'ERROR'}, res.get("error", "Prep failed"))
            return {'CANCELLED'}
        m = res["metrics"]
        dims = m["dimensions_m"]
        props.last_summary = (
            f"Prepped: {m['triangles']:,} tris | "
            f"{dims['width_x']*100:.1f}x{dims['depth_y']*100:.1f}x{dims['height_z']*100:.1f} cm | "
            f"{len(m['warnings'])} warning(s)"
        )
        self.report({'INFO'}, props.last_summary)
        return {'FINISHED'}


class WEBARPACK_OT_export(Operator):
    bl_idname = "webarpack.export_bundle"
    bl_label = "Export WebAR Bundle"
    bl_description = "Auto-compress Draco WebP GLB under size budget, export Apple USDZ, and write QA report"
    bl_options = {'REGISTER'}

    def execute(self, context):
        props = context.scene.webar_pack
        out_dir = bpy.path.abspath(props.export_dir)
        slug = props.asset_slug.strip() or "product_3d"
        glb = core.export_budget_glb(context, os.path.join(out_dir, f"{slug}.glb"), max_mb=props.budget_mb)
        if not glb.get("ok"):
            self.report({'ERROR'}, glb.get("error", "GLB export failed"))
            return {'CANCELLED'}

        usdz_txt = ""
        if props.export_usdz:
            usdz = core.export_apple_usdz(context, os.path.join(out_dir, f"{slug}.usdz"))
            usdz_txt = f" | USDZ {usdz['size_mb']} MB"

        render_txt = ""
        if props.render_studio:
            r = core.render_studio_shots(
                context, out_dir, prefix=slug,
                res_x=props.render_res, res_y=props.render_res, samples=props.render_samples
            )
            render_txt = f" | {len(r.get('renders', []))} renders"

        status = "PASS" if glb["within_budget"] else "OVER BUDGET"
        props.last_summary = f"[{status}] GLB {glb['size_mb']} MB{usdz_txt}{render_txt}"
        self.report({'INFO'}, props.last_summary)
        return {'FINISHED'}


class WEBARPACK_PT_main(Panel):
    bl_label = "WebAR Pack"
    bl_idname = "WEBARPACK_PT_main"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "WebAR Pack"

    def draw(self, context):
        layout = self.layout
        props = context.scene.webar_pack

        box = layout.box()
        box.label(text="1. Real-World AR Prep", icon='ORIENTATION_GLOBAL')
        box.prop(props, "target_height_m")
        box.operator("webarpack.prep_model", icon='CHECKMARK')

        box2 = layout.box()
        box2.label(text="2. Auto-Budget Export", icon='EXPORT')
        box2.prop(props, "export_dir")
        box2.prop(props, "asset_slug")
        box2.prop(props, "budget_mb")
        box2.prop(props, "export_usdz")
        box2.prop(props, "render_studio")
        if props.render_studio:
            row = box2.row(align=True)
            row.prop(props, "render_res")
            row.prop(props, "render_samples")
        box2.operator("webarpack.export_bundle", icon='FILE_3D')

        box3 = layout.box()
        box3.label(text="Status", icon='INFO')
        box3.label(text=props.last_summary)


CLASSES = (
    WEBARPACK_Properties,
    WEBARPACK_OT_prep,
    WEBARPACK_OT_export,
    WEBARPACK_PT_main,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.webar_pack = bpy.props.PointerProperty(type=WEBARPACK_Properties)


def unregister():
    del bpy.types.Scene.webar_pack
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
