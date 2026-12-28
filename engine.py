import bpy
import gpu
import numpy as np

from . import offline, scene_data
from .renderer import Renderer, ViewInfo

ENGINE_ID = "ANIM8OR"
MAX_TEXTURE = 16384


class Target:
    """Color + depth framebuffer the scene is rendered into."""

    def __init__(self, width, height, color_format='RGBA8'):
        self.width = width
        self.height = height
        self.color = gpu.types.GPUTexture((width, height), format=color_format)
        self.depth = gpu.types.GPUTexture((width, height), format='DEPTH_COMPONENT32F')
        self.fb = gpu.types.GPUFrameBuffer(depth_slot=self.depth, color_slots=self.color)

    def read(self):
        buf = gpu.types.Buffer('FLOAT', self.width * self.height * 4)
        with self.fb.bind():
            self.fb.read_color(0, 0, self.width, self.height, 4, 0, 'FLOAT', data=buf)
        # Use a flat buffer: multi-dimensional gpu Buffers expose wrong strides to numpy.
        return np.asarray(buf, dtype=np.float32).reshape(self.height, self.width, 4)


def srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def display_to_linear(rgb):
    return srgb_to_linear(np.clip(rgb, 0.0, 1.0))


class Anim8orRenderEngine(bpy.types.RenderEngine):
    bl_idname = ENGINE_ID
    bl_label = "Anim8or"
    bl_use_preview = False
    bl_use_gpu_context = True
    bl_use_eevee_viewport = True
    bl_use_postprocess = True
    bl_use_shading_nodes_custom = False

    # -- final render ------------------------------------------------------

    def render(self, depsgraph):
        scene = depsgraph.scene
        r = scene.render
        settings = scene.anim8or
        scale = r.resolution_percentage / 100.0
        width = max(1, int(r.resolution_x * scale))
        height = max(1, int(r.resolution_y * scale))

        camera = self.camera_override or scene.camera
        if camera is None:
            self.report({'ERROR'}, "Anim8or: the scene has no camera")
            return
        camera = camera.evaluated_get(depsgraph)
        projection = camera.calc_matrix_camera(
            depsgraph, x=width, y=height, scale_x=r.pixel_aspect_x, scale_y=r.pixel_aspect_y)
        view_matrix = camera.matrix_world.normalized().inverted()
        is_ortho = camera.type == 'CAMERA' and camera.data.type == 'ORTHO'

        if settings.lighting_model in {'SCANLINE', 'ART'}:
            self.update_stats("", "Anim8or: preparing scene")

            def progress(fraction):
                self.update_progress(fraction)
                return not self.test_break()

            px = offline.render(depsgraph, view_matrix, projection, width, height, progress)
            if px is not None:
                self._write_result(px, width, height, r.film_transparent)
            return

        ss = int(settings.samples)
        while ss > 1 and max(width, height) * ss > MAX_TEXTURE:
            ss -= 1

        self.update_stats("", "Anim8or: preparing scene")
        renderer = Renderer()
        try:
            frame, _ = scene_data.collect(depsgraph, {}, settings.use_default_light)
            if self.test_break():
                return
            self.update_stats("", "Anim8or: rendering")
            # Quantize like the native GL framebuffer before Blender's color management.
            image = r.image_settings
            byte_output = ss == 1 and image.file_format == 'PNG' and image.color_depth == '8'
            truncate_rgb = byte_output and settings.byte_conversion == 'TRUNCATE'
            target = Target(width * ss, height * ss, 'RGBA8' if byte_output else 'RGBA32F')
            renderer.render(frame, settings, ViewInfo(view_matrix, projection, is_ortho),
                            target.fb, r.film_transparent, truncate_rgb=truncate_rgb)
            px = target.read()
        finally:
            renderer.free()

        if ss > 1:
            px = px.reshape(height, ss, width, ss, 4).mean(axis=(1, 3))
        self._write_result(px, width, height, r.film_transparent)

    def _write_result(self, px, width, height, transparent):
        """Store premultiplied display values as Blender's linear render result."""
        alpha = px[..., 3:4]
        if transparent:
            straight = np.divide(px[..., :3], alpha, out=np.zeros_like(px[..., :3]), where=alpha > 0.0)
            px[..., :3] = display_to_linear(straight) * alpha
        else:
            px[..., :3] = display_to_linear(px[..., :3])
            px[..., 3] = 1.0

        result = self.begin_result(0, 0, width, height)
        result.layers[0].passes["Combined"].rect = px.reshape(-1, 4).astype(np.float32)
        self.end_result(result)

    # -- viewport ----------------------------------------------------------

    def _viewport_state(self):
        state = getattr(self, "_an8_state", None)
        if state is None:
            state = self._an8_state = {"renderer": None, "target": None, "cache": {}}
        return state

    def view_update(self, context, depsgraph):
        cache = self._viewport_state()["cache"]
        for update in depsgraph.updates:
            idb = update.id
            if isinstance(idb, bpy.types.Object):
                if update.is_updated_geometry:
                    cache.pop(idb.name, None)
            elif isinstance(idb, bpy.types.ID) and not isinstance(
                    idb, (bpy.types.Scene, bpy.types.Material, bpy.types.Image, bpy.types.Light,
                          bpy.types.World, bpy.types.Collection, bpy.types.Camera)):
                # Mesh/curve data, node groups (geometry nodes), textures used by modifiers...
                cache.clear()
                break

    def view_draw(self, context, depsgraph):
        region = context.region
        rv3d = context.region_data
        scene = depsgraph.scene
        settings = scene.anim8or
        state = self._viewport_state()
        if state["renderer"] is None:
            state["renderer"] = Renderer()
        renderer = state["renderer"]
        width, height = region.width, region.height
        target = state["target"]
        if target is None or target.width != width or target.height != height:
            target = state["target"] = Target(width, height)

        cache = state["cache"]
        frame, seen = scene_data.collect(depsgraph, cache, settings.use_default_light)
        for key in [k for k in cache if k not in seen]:
            del cache[key]

        view = ViewInfo(rv3d.view_matrix, rv3d.window_matrix, not rv3d.is_perspective)
        renderer.render(frame, settings, view, target.fb, scene.render.film_transparent)

        gpu.state.blend_set('ALPHA_PREMULT')
        renderer.blit(target.color, True)
        gpu.state.blend_set('NONE')


_engine_owner = object()
_anim8or_scenes = set()


def use_standard_view(scene):
    """Anim8or's colors are display values, so show them without a filmic transform."""
    vs = scene.view_settings
    vs.view_transform = 'Standard'
    vs.look = 'None'


def _remember_anim8or_scenes():
    _anim8or_scenes.clear()
    _anim8or_scenes.update(s.session_uid for s in bpy.data.scenes if s.render.engine == ENGINE_ID)


def _engine_changed():
    # Only react to scenes switching to this engine, so saved or user-chosen views stay put.
    current = set()
    for scene in bpy.data.scenes:
        if scene.render.engine != ENGINE_ID:
            continue
        current.add(scene.session_uid)
        if scene.session_uid not in _anim8or_scenes and scene.library is None:
            use_standard_view(scene)
    _anim8or_scenes.clear()
    _anim8or_scenes.update(current)


def _subscribe():
    bpy.msgbus.clear_by_owner(_engine_owner)
    bpy.msgbus.subscribe_rna(key=(bpy.types.RenderSettings, "engine"), owner=_engine_owner,
                             args=(), notify=_engine_changed)


@bpy.app.handlers.persistent
def _on_load(_filepath=None):
    _remember_anim8or_scenes()
    _subscribe()


def _on_register():
    _remember_anim8or_scenes()
    return None


def register():
    bpy.utils.register_class(Anim8orRenderEngine)
    _subscribe()
    bpy.app.handlers.load_post.append(_on_load)
    # bpy.data is restricted during add-on activation.
    bpy.app.timers.register(_on_register)


def unregister():
    if bpy.app.timers.is_registered(_on_register):
        bpy.app.timers.unregister(_on_register)
    if _on_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load)
    bpy.msgbus.clear_by_owner(_engine_owner)
    bpy.utils.unregister_class(Anim8orRenderEngine)
