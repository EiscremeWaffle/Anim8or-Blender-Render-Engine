import bpy

from . import scene_data
from .engine import ENGINE_ID


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

class ANIM8OR_RENDER_OT_material_from_nodes(bpy.types.Operator):
    """Fill the Anim8or settings of the active material from its shader nodes"""
    bl_idname = "anim8or_render.material_from_nodes"
    bl_label = "Convert from Shader Nodes"
    bl_options = {'REGISTER', 'UNDO'}

    all_materials: bpy.props.BoolProperty(
        name="All Materials", description="Convert every material that is not using Anim8or settings yet",
        default=False)

    @classmethod
    def poll(cls, context):
        return getattr(context, "material", None) is not None or bpy.data.materials

    def execute(self, context):
        if self.all_materials:
            mats = [m for m in bpy.data.materials if not m.anim8or.use_settings and not m.is_grease_pencil]
        else:
            mat = getattr(context, "material", None)
            mats = [mat] if mat is not None else []
        for mat in mats:
            scene_data.write_material_settings(mat, scene_data.params_from_nodes(mat))
        self.report({'INFO'}, "Converted %d material(s)" % len(mats))
        return {'FINISHED'}


class ANIM8OR_RENDER_OT_use_standard_view(bpy.types.Operator):
    """Use the Standard view transform so colors appear exactly as in Anim8or"""
    bl_idname = "anim8or_render.use_standard_view"
    bl_label = "Use Standard View Transform"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        vs = context.scene.view_settings
        vs.view_transform = 'Standard'
        vs.look = 'None'
        vs.exposure = 0.0
        vs.gamma = 1.0
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------

class _Anim8orPanel:
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    COMPAT_ENGINES = {ENGINE_ID}

    @classmethod
    def poll(cls, context):
        return context.engine == ENGINE_ID


def _color_row(layout, data, color, factor, label):
    row = layout.row(align=True)
    row.prop(data, color, text=label)
    if factor:
        row.prop(data, factor, text="")


class RENDER_PT_anim8or_environment(_Anim8orPanel, bpy.types.Panel):
    bl_label = "Anim8or Environment"
    bl_context = "render"

    def draw(self, context):
        s = context.scene.anim8or
        layout = self.layout
        layout.use_property_split = True
        layout.prop(s, "background_color")
        layout.prop(s, "ambient_color")
        layout.prop(context.scene.render, "film_transparent", text="Transparent Background")


class RENDER_PT_anim8or_fog(_Anim8orPanel, bpy.types.Panel):
    bl_label = "Fog"
    bl_context = "render"
    bl_parent_id = "RENDER_PT_anim8or_environment"
    bl_options = {'DEFAULT_CLOSED'}

    def draw_header(self, context):
        self.layout.prop(context.scene.anim8or, "use_fog", text="")

    def draw(self, context):
        s = context.scene.anim8or
        layout = self.layout
        layout.use_property_split = True
        layout.active = s.use_fog
        layout.prop(s, "fog_color")
        col = layout.column(align=True)
        col.prop(s, "fog_start")
        col.prop(s, "fog_end")
        layout.prop(s, "fog_percent")


class RENDER_PT_anim8or_lighting(_Anim8orPanel, bpy.types.Panel):
    bl_label = "Anim8or Lighting"
    bl_context = "render"

    def draw(self, context):
        s = context.scene.anim8or
        layout = self.layout
        layout.use_property_split = True
        layout.prop(s, "lighting_model")
        layout.prop(s, "use_default_light")
        if s.lighting_model in {'SCANLINE', 'ART'}:
            col = layout.column()
            col.label(text="Viewport shows the Viewport Shader", icon='INFO')
            col.prop(s, "use_shadows")
            col.prop(s, "ray_bias")
            col.prop(s, "max_depth")
            if s.lighting_model == 'SCANLINE':
                col.prop(s, "local_viewer")
                col.prop(s, "scanline_antialias")
                sub = col.column()
                sub.active = s.scanline_antialias
                sub.prop(s, "aa_filter")
            else:
                col.prop(s, "art_antialias")
                sub = col.column()
                sub.active = s.art_antialias
                sub.prop(s, "art_samples")
                sub.prop(s, "art_sampler")
                col.prop(s, "ambient_occlusion")
                sub = col.column()
                sub.active = s.ambient_occlusion
                sub.prop(s, "ao_samples")
                sub.prop(s, "ao_min")
            return
        layout.prop(s, "use_shadows")
        if s.use_shadows and s.lighting_model == 'OPENGL':
            layout.label(text="Shadows use the Viewport Shader model", icon='INFO')
        sub = layout.column()
        sub.active = s.use_shadows
        sub.prop(s, "shadow_map_size")


class RENDER_PT_anim8or_output(_Anim8orPanel, bpy.types.Panel):
    bl_label = "Anim8or Output"
    bl_context = "render"

    def draw(self, context):
        scene = context.scene
        layout = self.layout
        layout.use_property_split = True
        if scene.anim8or.lighting_model in {'SCANLINE', 'ART'}:
            self._view_warning(layout, scene)
            return
        layout.prop(scene.anim8or, "samples")
        sub = layout.column()
        image = scene.render.image_settings
        sub.active = (scene.anim8or.samples == '1' and image.file_format == 'PNG'
                      and image.color_depth == '8')
        sub.prop(scene.anim8or, "byte_conversion")
        self._view_warning(layout, scene)

    def _view_warning(self, layout, scene):
        vs = scene.view_settings
        if vs.view_transform != 'Standard' or vs.look != 'None':
            box = layout.box()
            box.label(text="Colors will not match Anim8or with the '%s' view transform" % vs.view_transform,
                      icon='ERROR')
            box.operator(ANIM8OR_RENDER_OT_use_standard_view.bl_idname)


class MATERIAL_PT_anim8or_surface(_Anim8orPanel, bpy.types.Panel):
    bl_label = "Anim8or Surface"
    bl_context = "material"

    @classmethod
    def poll(cls, context):
        return context.engine == ENGINE_ID and context.material is not None

    def draw(self, context):
        mat = context.material
        s = mat.anim8or
        layout = self.layout
        layout.prop(s, "use_settings")
        if not s.use_settings:
            layout.label(text="Using values derived from the shader nodes", icon='INFO')
            row = layout.row(align=True)
            row.operator(ANIM8OR_RENDER_OT_material_from_nodes.bl_idname).all_materials = False
            row.operator(ANIM8OR_RENDER_OT_material_from_nodes.bl_idname,
                         text="All Materials").all_materials = True
            layout.prop(mat, "use_backface_culling")
            return

        col = layout.column()
        _color_row(col, s, "ambient_color", "ambient_factor", "Ambient")
        col.prop(s, "lock_ambient_diffuse")
        _color_row(col, s, "diffuse_color", "diffuse_factor", "Diffuse")
        col.template_ID(s, "diffuse_texture", new="image.new", open="image.open")
        sub = col.row()
        sub.active = s.diffuse_texture is not None
        sub.prop(s, "use_texture_alpha")
        col.separator()
        _color_row(col, s, "specular_color", "specular_factor", "Specular")
        row = col.row(align=True)
        row.prop(s, "phong_size", text="Rough")
        row.prop(s, "brilliance")
        _color_row(col, s, "emissive_color", "emissive_factor", "Emissive")
        col.separator()
        col.prop(s, "alpha")
        col.separator()
        col.label(text="Scanline / ART maps")
        for texture, flip, amount in (("environment_texture", "flip_environment",
                                       "environment_amount"),
                                      ("bump_texture", "flip_bump", "bump_strength"),
                                      ("normal_texture", "flip_normal", None)):
            col.template_ID(s, texture, new="image.new", open="image.open")
            sub = col.column()
            sub.active = getattr(s, texture) is not None
            if amount:
                sub.prop(s, amount)
            sub.prop(s, flip)
        col.separator()
        col.prop(s, "art_class")
        sub = col.column()
        sub.active = s.art_class != 'AUTO'
        if s.art_class == 'DIELECTRIC':
            sub.prop(s, "ior")
            sub.prop(s, "unit_distance")
        else:
            sub.prop(s, "reflectivity")
            sub.prop(s, "ior")
        col.prop(mat, "use_backface_culling")


class DATA_PT_anim8or_light(_Anim8orPanel, bpy.types.Panel):
    bl_label = "Anim8or Light"
    bl_context = "data"

    @classmethod
    def poll(cls, context):
        return context.engine == ENGINE_ID and context.light is not None

    def draw(self, context):
        light = context.light
        s = light.anim8or
        layout = self.layout
        layout.use_property_split = True
        col = layout.column()
        col.prop(light, "color")
        col.prop(s, "intensity")
        if light.type == 'AREA':
            col.label(text="Area lights render as local (point) lights", icon='INFO')
        if light.type == 'SPOT':
            col.prop(light, "spot_size", text="Cone Angle")
            col.prop(light, "spot_blend", text="Soft Edge")
        if light.type != 'SUN':
            col.prop(s, "use_falloff")
            sub = col.column(align=True)
            sub.active = s.use_falloff
            sub.prop(s, "inner_radius")
            sub.prop(s, "outer_radius")
            col.prop(s, "offline_falloff")
        col.separator()
        col.prop(light, "use_shadow", text="Cast Shadows")
        sub = col.column()
        sub.active = light.use_shadow
        sub.prop(s, "soft_shadows")
        sub.prop(s, "shadow_bias")
        sub.prop(s, "shadow_darkness")
        sub.prop(s, "soft_size")
        row = sub.row(align=True)
        row.prop(s, "min_samples")
        row.prop(s, "max_samples")


classes = (
    ANIM8OR_RENDER_OT_material_from_nodes,
    ANIM8OR_RENDER_OT_use_standard_view,
    RENDER_PT_anim8or_environment,
    RENDER_PT_anim8or_fog,
    RENDER_PT_anim8or_lighting,
    RENDER_PT_anim8or_output,
    MATERIAL_PT_anim8or_surface,
    DATA_PT_anim8or_light,
)

# Built-in panels that make sense for this engine.
EXTRA_PANELS = {
    "EEVEE_MATERIAL_PT_context_material",
    "DATA_PT_context_light",
}
EXCLUDE_PANELS = {
    "VIEWLAYER_PT_filter",
    "VIEWLAYER_PT_layer_passes",
}


def _compat_panels():
    for panel in bpy.types.Panel.__subclasses__():
        engines = getattr(panel, "COMPAT_ENGINES", None)
        if not isinstance(engines, set) or panel.__name__ in EXCLUDE_PANELS:
            continue
        if 'BLENDER_RENDER' in engines or panel.__name__ in EXTRA_PANELS:
            yield panel


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    for panel in _compat_panels():
        panel.COMPAT_ENGINES.add(ENGINE_ID)


def unregister():
    for panel in _compat_panels():
        panel.COMPAT_ENGINES.discard(ENGINE_ID)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
