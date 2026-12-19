"""GPU renderer: shadow passes and the Anim8or-lit main pass."""

import math

import gpu
import numpy as np
from mathutils import Matrix, Vector

from .shaders import LIGHT_VEC4S, MAX_LIGHTS, MAX_SHADOW_LAYERS, SCENE_FLOATS, Shaders

CUBE_FACES = (
    Vector((1, 0, 0)), Vector((-1, 0, 0)),
    Vector((0, 1, 0)), Vector((0, -1, 0)),
    Vector((0, 0, 1)), Vector((0, 0, -1)),
)


def look_at(eye, forward):
    f = forward.normalized()
    up = Vector((0.0, 0.0, 1.0)) if abs(f.z) < 0.99 else Vector((0.0, 1.0, 0.0))
    s = f.cross(up).normalized()
    u = s.cross(f)
    return Matrix((
        (s.x, s.y, s.z, -s.dot(eye)),
        (u.x, u.y, u.z, -u.dot(eye)),
        (-f.x, -f.y, -f.z, f.dot(eye)),
        (0.0, 0.0, 0.0, 1.0),
    ))


def perspective(fov, near, far):
    f = 1.0 / math.tan(fov / 2.0)
    return Matrix((
        (f, 0.0, 0.0, 0.0),
        (0.0, f, 0.0, 0.0),
        (0.0, 0.0, (far + near) / (near - far), 2.0 * far * near / (near - far)),
        (0.0, 0.0, -1.0, 0.0),
    ))


def orthographic(half, near, far):
    return Matrix((
        (1.0 / half, 0.0, 0.0, 0.0),
        (0.0, 1.0 / half, 0.0, 0.0),
        (0.0, 0.0, -2.0 / (far - near), -(far + near) / (far - near)),
        (0.0, 0.0, 0.0, 1.0),
    ))


def _mat_floats(m):
    # GLSL matrices are column-major.
    return np.array(m, np.float32).T.reshape(-1)


class ViewInfo:
    """Camera description for one render of the scene."""

    def __init__(self, view_matrix, projection_matrix, is_ortho):
        self.view = view_matrix
        self.projection = projection_matrix
        self.is_ortho = is_ortho
        inv = view_matrix.inverted()
        self.position = inv.translation.copy()
        self.direction = -(inv.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()


class Renderer:
    def __init__(self):
        self.shaders = Shaders()
        self.shadow_size = 0
        self.shadow_tex = None
        self.shadow_depth = None
        self.shadow_fbs = []
        self.dummy_shadow = gpu.types.GPUTexture((1, 1), layers=1, format='R32F')
        self.dummy_shadow.clear(format='FLOAT', value=(1e30,))
        self.white = gpu.types.GPUTexture((1, 1), format='RGBA8')
        self.white.clear(format='FLOAT', value=(1.0, 1.0, 1.0, 1.0))
        self.blit_batch = gpu.types.GPUBatch(type='TRIS', buf=self._blit_vbo())

    def _blit_vbo(self):
        fmt = gpu.types.GPUVertFormat()
        fmt.attr_add(id="pos", comp_type='F32', len=2, fetch_mode='FLOAT')
        vbo = gpu.types.GPUVertBuf(fmt, 3)
        vbo.attr_fill("pos", ((-1.0, -1.0), (3.0, -1.0), (-1.0, 3.0)))
        return vbo

    def free(self):
        self.shaders = None
        self.shadow_tex = self.shadow_depth = None
        self.shadow_fbs = []
        self.dummy_shadow = self.white = self.blit_batch = None

    # -- shadows -----------------------------------------------------------

    def _ensure_shadow_maps(self, size):
        if self.shadow_size == size:
            return
        self.shadow_fbs = []
        self.shadow_tex = gpu.types.GPUTexture((size, size), layers=MAX_SHADOW_LAYERS, format='R32F')
        self.shadow_tex.filter_mode(False)
        self.shadow_depth = gpu.types.GPUTexture((size, size), format='DEPTH_COMPONENT32F')
        for layer in range(MAX_SHADOW_LAYERS):
            self.shadow_fbs.append(gpu.types.GPUFrameBuffer(
                depth_slot=self.shadow_depth,
                color_slots={"texture": self.shadow_tex, "layer": layer},
            ))
        self.shadow_size = size

    def _render_shadows(self, frame, settings):
        """Render shadow maps. Returns per-light (first_layer, texel_size) and layer matrices."""
        result = [(-1, 0.0)] * len(frame.lights)
        matrices = []
        if not settings.use_shadows or frame.bounds is None:
            return result, matrices
        lo, hi = frame.bounds
        center = (lo + hi) * 0.5
        radius = max((hi - lo).length * 0.5, 1e-4)
        size = int(settings.shadow_map_size)
        jobs = []
        for i, light in enumerate(frame.lights):
            if not light.shadow:
                continue
            need = 6 if light.type == 2 else 1
            if len(matrices) + need > MAX_SHADOW_LAYERS:
                continue
            first = len(matrices)
            if light.type == 1:
                eye = center - light.direction * (radius * 2.0)
                mat = orthographic(radius, radius * 0.5, radius * 3.5) @ look_at(eye, light.direction)
                matrices.append(mat)
                jobs.append((mat, light.direction, 1.0))
                texel = 2.0 * radius / size
            else:
                far = (light.position - center).length + radius
                near = max(far * 1e-4, 1e-4)
                if light.type == 3:
                    fov = min(max(light.spot_angle, 0.01), math.radians(179.0))
                    dirs = [light.direction]
                else:
                    fov = 2.0 * math.atan(1.02)  # slightly over 90 degrees so cube faces overlap
                    dirs = CUBE_FACES
                proj = perspective(fov, near, far)
                for d in dirs:
                    mat = proj @ look_at(light.position, d)
                    matrices.append(mat)
                    jobs.append((mat, light.position, 0.0))
                texel = 2.0 * math.tan(fov / 2.0) / size
            result[i] = (first, texel)
        if not jobs:
            return result, matrices

        self._ensure_shadow_maps(size)
        shader = self.shaders.shadow
        gpu.state.depth_test_set('LESS_EQUAL')
        gpu.state.depth_mask_set(True)
        gpu.state.blend_set('NONE')
        gpu.state.face_culling_set('NONE')
        for layer, (mat, vec, is_sun) in enumerate(jobs):
            fb = self.shadow_fbs[layer]
            with fb.bind():
                fb.clear(color=(1e30, 1e30, 1e30, 1e30), depth=1.0)
                shader.bind()
                shader.uniform_float("u_lightmat", mat)
                light_ubo = gpu.types.GPUUniformBuf(
                    np.array((vec.x, vec.y, vec.z, is_sun), np.float32).tobytes())
                shader.uniform_block("an8_light", light_ubo)
                for item in frame.items:
                    shader.uniform_float("u_model", item.matrix)
                    item.batch.draw(shader)
        return result, matrices

    # -- main pass ---------------------------------------------------------

    def _scene_ubo(self, frame, settings, view, shadow_info, shadow_mats, vertex_lighting, truncate_rgb):
        data = np.zeros(SCENE_FLOATS, np.float32)
        o = 0
        for i, m in enumerate(shadow_mats):
            data[o + 16 * i:o + 16 * (i + 1)] = _mat_floats(m)
        o += 16 * MAX_SHADOW_LAYERS
        data[o:o + 16] = _mat_floats(view.projection)
        o += 16
        arrays = []
        for _ in range(LIGHT_VEC4S):
            arrays.append(data[o:o + 4 * MAX_LIGHTS].reshape(-1, 4))
            o += 4 * MAX_LIGHTS
        position, spot, ambient, diffuse, specular, atten, rng, wpos, wdir, shd = arrays
        view3 = view.view.to_3x3()
        lights = frame.lights[:MAX_LIGHTS]
        for i, light in enumerate(lights):
            # Same eye-space light state OpenGL holds after glLightfv under the view matrix.
            if light.type == 1:
                direction = -light.direction
                if vertex_lighting and light.gl_direction is not None:
                    direction = light.gl_direction
                position[i] = (*(view3 @ direction), 0.0)
            else:
                position[i] = (*(view.view @ light.position), 1.0)
            spot[i] = (*(view3 @ light.direction), 1.0 if light.type == 3 else 0.0)
            ambient[i] = (*light.ambient, 0.0)
            diffuse[i] = (*light.diffuse, light.falloff_a)
            specular[i] = (*light.specular, light.falloff_b)
            atten[i] = (*light.attenuation, 0.0)
            rng[i] = (light.inner, light.outer, 1.0 if light.falloff else 0.0, 0.0)
            wpos[i] = (*light.position, light.type)
            wdir[i] = (*light.direction, 0.0)
            first, texel = shadow_info[i]
            shd[i] = (first, light.bias, 1.0 if light.soft else 0.0, texel)
        data[o:o + 4] = (*settings.ambient_color, len(lights)); o += 4
        fog = settings.fog_percent if settings.use_fog else 0.0
        data[o:o + 4] = (*settings.fog_color, fog); o += 4
        data[o:o + 4] = (settings.fog_start, settings.fog_end, float(truncate_rgb), 0.0); o += 4
        data[o:o + 4] = (*view.position, 1.0 if view.is_ortho else 0.0); o += 4
        data[o:o + 4] = (*view.direction, float(vertex_lighting)); o += 4
        return gpu.types.GPUUniformBuf(data.tobytes())

    @staticmethod
    def _image_texture(image):
        if image is None:
            return None
        try:
            return gpu.texture.from_image(image)
        except Exception:
            return None

    def render(self, frame, settings, view, framebuffer, transparent, *, truncate_rgb=False):
        """Draw the frame into ``framebuffer`` (sRGB display values, premultiplied if transparent)."""
        shadow_info, shadow_mats = self._render_shadows(frame, settings)
        vertex_lighting = settings.lighting_model == 'OPENGL' and not settings.use_shadows
        scene_ubo = self._scene_ubo(frame, settings, view, shadow_info, shadow_mats, vertex_lighting,
                                    truncate_rgb)
        shadow_tex = self.shadow_tex if shadow_mats else self.dummy_shadow

        opaque = [it for it in frame.items if not it.params.blended]
        blended = [it for it in frame.items if it.params.blended]
        if blended:
            def depth(it):
                return (view.view @ it.matrix.translation).z
            blended.sort(key=depth)  # far to near (view space looks down -Z)

        ubos = {}
        textures = {}
        with framebuffer.bind():
            bg = settings.background_color
            framebuffer.clear(color=(0.0, 0.0, 0.0, 0.0) if transparent else (bg[0], bg[1], bg[2], 1.0),
                              depth=1.0)
            shader = self.shaders.main
            shader.bind()
            shader.uniform_block("an8_scene", scene_ubo)
            shader.uniform_sampler("shadow_maps", shadow_tex)
            gpu.state.depth_test_set('LESS_EQUAL')
            gpu.state.depth_mask_set(True)
            gpu.state.blend_set('NONE')
            for items, blend in ((opaque, False), (blended, True)):
                if not items:
                    continue
                if blend:
                    gpu.state.blend_set('ALPHA')
                    gpu.state.depth_mask_set(False)
                for item in items:
                    p = item.params
                    tex = textures.get(item.material, False)
                    if tex is False:
                        tex = textures[item.material] = self._image_texture(p.image)
                    if tex is None and p.image is not None:
                        p.image = None
                    ubo = ubos.get(item.material)
                    if ubo is None:
                        ubo = ubos[item.material] = gpu.types.GPUUniformBuf(
                            p.pack(vertex_lighting=vertex_lighting).tobytes())
                    gpu.state.front_facing_set(item.flip)
                    shader.uniform_block("an8_mat", ubo)
                    shader.uniform_sampler("image", tex if tex is not None else self.white)
                    shader.uniform_float("u_model", item.matrix)
                    shader.uniform_float("u_modelview", view.view @ item.matrix)
                    if blend and not p.cull:
                        # Back faces first so a transparent object's far side shows through its front.
                        passes = ('FRONT', 'BACK')
                    else:
                        passes = ('BACK' if p.cull else 'NONE',)
                    for cull in passes:
                        gpu.state.face_culling_set(cull)
                        item.batch.draw(shader)
            gpu.state.blend_set('NONE')
            gpu.state.depth_mask_set(False)
            gpu.state.depth_test_set('NONE')
            gpu.state.face_culling_set('NONE')
            gpu.state.front_facing_set(False)

    def blit(self, texture, to_linear):
        """Draw ``texture`` over the currently bound framebuffer."""
        shader = self.shaders.blit
        shader.bind()
        shader.uniform_float("u_to_linear", 1.0 if to_linear else 0.0)
        shader.uniform_sampler("image", texture)
        self.blit_batch.draw(shader)
