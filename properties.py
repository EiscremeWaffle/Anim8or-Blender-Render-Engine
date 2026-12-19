import bpy
from bpy.app.handlers import persistent
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
)

DEFAULT_SURFACE_COLOR = (224 / 255,) * 3


def _color(name, default, description=""):
    # Anim8or colors are display (sRGB) values, so they are stored gamma-corrected.
    return FloatVectorProperty(
        name=name, description=description, subtype='COLOR_GAMMA', size=3,
        min=0.0, max=1.0, default=default,
    )


def _factor(name, default, description=""):
    return FloatProperty(name=name, description=description, min=0.0, soft_max=1.0, default=default)


class AN8R_MaterialSettings(bpy.types.PropertyGroup):
    use_settings: BoolProperty(
        name="Use Anim8or Material",
        description="Use these Anim8or surface settings. When off, they are derived from the "
                    "material's Principled BSDF",
        default=False,
    )
    ambient_color: _color("Ambient", DEFAULT_SURFACE_COLOR)
    ambient_factor: _factor("Ambient Factor", 0.3)
    lock_ambient_diffuse: BoolProperty(
        name="Lock Ambient to Diffuse",
        description="Use the diffuse color (or texture) as the ambient color",
        default=True,
    )
    diffuse_color: _color("Diffuse", DEFAULT_SURFACE_COLOR)
    diffuse_factor: _factor("Diffuse Factor", 0.7)
    specular_color: _color("Specular", (1.0, 1.0, 1.0))
    specular_factor: _factor("Specular Factor", 0.2)
    emissive_color: _color("Emissive", (1.0, 1.0, 1.0))
    emissive_factor: _factor("Emissive Factor", 0.0)
    phong_size: FloatProperty(
        name="Rough (Phong Size)", description="Specular exponent; higher gives smaller, sharper highlights",
        min=0.0, soft_max=256.0, default=32.0,
    )
    brilliance: FloatProperty(
        name="Brilliance", description="Diffuse exponent in the Viewport Shader lighting model; "
                    "values above 1 tighten the lit area, below 1 widen it",
        min=0.0001, max=10000.0, soft_max=10.0, default=1.0,
    )
    alpha: FloatProperty(name="Alpha", description="Opacity (Anim8or alpha / 255)",
                         min=0.0, max=1.0, default=1.0, subtype='FACTOR')
    diffuse_texture: PointerProperty(name="Diffuse Texture", type=bpy.types.Image,
                                     description="Texture that replaces the diffuse color")
    use_texture_alpha: BoolProperty(name="Use Texture Alpha",
                                    description="Multiply the opacity by the texture's alpha channel",
                                    default=False)


class AN8R_LightSettings(bpy.types.PropertyGroup):
    intensity: FloatProperty(name="Intensity", description="Multiplier for the light color "
                             "(Blender's Power/Strength is ignored by this engine)",
                             min=0.0, soft_max=4.0, default=1.0)
    use_falloff: BoolProperty(name="Falloff", description="Fade local/spot lights between the inner "
                              "and outer radius (an extra: Anim8or's viewport ignores it)", default=False)
    inner_radius: FloatProperty(name="Inner Radius", description="Full intensity up to this distance",
                                min=0.0, default=10.0, subtype='DISTANCE')
    outer_radius: FloatProperty(name="Outer Radius", description="No light beyond this distance",
                                min=0.0, default=100.0, subtype='DISTANCE')
    soft_shadows: BoolProperty(name="Soft Shadows", description="Filter shadow edges", default=True)
    shadow_bias: FloatProperty(name="Shadow Bias", description="Offset to prevent shadow acne, in shadow-map texels",
                               min=0.0, soft_max=10.0, default=1.5)


class AN8R_SceneSettings(bpy.types.PropertyGroup):
    lighting_model_version: IntProperty(default=0, options={'HIDDEN'})
    lighting_model: EnumProperty(
        name="Lighting Model",
        items=[
            ('OPENGL', "OpenGL Image", "Match lighting from Anim8or's Render > OpenGL "
             "using interpolated vertex lighting"),
            ('VIEWPORT', "Viewport Shader", "Evaluate Anim8or's shader lighting per pixel, "
             "including the Brilliance setting"),
        ],
        default='VIEWPORT',
    )
    background_color: _color("Background", (0.4, 0.4, 0.6))
    ambient_color: _color("Global Ambient", (0.2, 0.2, 0.2),
                          "OpenGL light-model ambient. Every light adds 0.3 x intensity on top "
                          "of this, like in Anim8or")
    use_fog: BoolProperty(name="Fog", default=False)
    fog_color: _color("Fog Color", (0.5, 0.5, 0.5))
    fog_start: FloatProperty(name="Start", min=0.0, default=10.0, subtype='DISTANCE')
    fog_end: FloatProperty(name="End", min=0.0, default=100.0, subtype='DISTANCE')
    fog_percent: FloatProperty(name="Fog Amount", min=0.0, max=1.0, default=1.0, subtype='FACTOR',
                               description="Maximum amount of fog at and beyond the end distance")
    use_default_light: BoolProperty(
        name="Default Light", default=True,
        description="Light the scene with Anim8or's default key and fill lights when it has no lights",
    )
    use_shadows: BoolProperty(name="Shadows", default=False,
                              description="Enable shadow maps for lights with Cast Shadow on "
                                          "(an extra: Anim8or's viewport has no shadows)")
    shadow_map_size: EnumProperty(
        name="Shadow Map Size",
        items=[('512', "512", ""), ('1024', "1024", ""), ('2048', "2048", ""), ('4096', "4096", "")],
        default='2048',
    )
    samples: EnumProperty(
        name="Anti-Aliasing",
        description="Supersampling for final renders",
        items=[('1', "Off", ""), ('2', "2x2", ""), ('3', "3x3", ""), ('4', "4x4", "")],
        default='1',
    )
    byte_conversion: EnumProperty(
        name="8-bit Conversion",
        description="How final 8-bit PNG renders without anti-aliasing convert colors to bytes",
        items=[
            ('ROUND', "Round", "Round to the nearest byte, like Anim8or's screen-sized renders"),
            ('TRUNCATE', "Truncate", "Round down, like Anim8or's large (e.g. 4096 px) image renders"),
        ],
        default='ROUND',
    )


_settings_types = (
    (bpy.types.Material, AN8R_MaterialSettings),
    (bpy.types.Light, AN8R_LightSettings),
    (bpy.types.Scene, AN8R_SceneSettings),
)


@persistent
def _migrate_scene_settings(_filepath=None):
    for scene in bpy.data.scenes:
        if scene.library is not None:
            continue
        settings = scene.anim8or
        if settings.lighting_model_version < 2:
            # The old ambient default identifies scenes using the v1 lighting setup.
            old_defaults = all(abs(c - 0.8) < 1e-6 for c in settings.ambient_color)
            if old_defaults:
                settings.ambient_color = (0.2, 0.2, 0.2)
                settings.use_shadows = False
            settings.lighting_model_version = 2


def register():
    for owner, cls in _settings_types:
        stale = bpy.types.PropertyGroup.bl_rna_get_subclass_py(cls.__name__)
        if stale is not None and stale is not cls and stale.__module__ == __name__:
            # Older releases could fail after installing these RNA bindings.
            prop = owner.bl_rna.properties.get("anim8or")
            if prop is not None and prop.type == 'POINTER' and prop.fixed_type.identifier == cls.__name__:
                del owner.anim8or
            bpy.utils.unregister_class(stale)
        bpy.utils.register_class(cls)
        owner.anim8or = PointerProperty(type=cls)
    bpy.app.handlers.load_post.append(_migrate_scene_settings)
    # Blender restricts bpy.data during add-on activation; defer the current file as well.
    bpy.app.timers.register(_migrate_scene_settings)


def unregister():
    if bpy.app.timers.is_registered(_migrate_scene_settings):
        bpy.app.timers.unregister(_migrate_scene_settings)
    bpy.app.handlers.load_post.remove(_migrate_scene_settings)
    for owner, cls in reversed(_settings_types):
        del owner.anim8or
        bpy.utils.unregister_class(cls)
