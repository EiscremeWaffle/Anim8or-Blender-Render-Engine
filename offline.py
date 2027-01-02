"""Gathers a Blender scene for the CPU Scanline and ART renderers in an8_trace."""

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import an8_trace, scene_data


class BVHIntersector:
    def __init__(self, positions):
        count = len(positions)
        self.tree = None
        if count:
            self.tree = BVHTree.FromPolygons(
                positions.reshape(-1, 3).tolist(),
                np.arange(count * 3).reshape(-1, 3).tolist(), all_triangles=True)

    def cast(self, origins, directions, tmax):
        t = np.full(len(origins), np.inf)
        tri = np.full(len(origins), -1, np.int64)
        if self.tree is None:
            return t, tri
        cast = self.tree.ray_cast
        for i, (o, d, limit) in enumerate(zip(origins.tolist(), directions.tolist(),
                                              tmax.tolist())):
            _, _, index, distance = cast(o, d, limit)
            if index is not None:
                t[i] = distance
                tri[i] = index
        return t, tri


def _image_pixels(image):
    """(h, w, 4) display-space pixels with straight alpha, or None."""
    if image is None:
        return None
    w, h = image.size
    channels = image.channels
    if w == 0 or h == 0 or channels == 0:
        return None
    data = np.empty(w * h * channels, np.float32)
    image.pixels.foreach_get(data)
    data = data.reshape(h, w, channels)
    rgba = np.ones((h, w, 4), np.float32)
    if channels >= 3:
        rgba[..., :channels] = data[..., :4]
    else:
        rgba[..., :3] = data[..., :1]
    # Byte images already hold display values; float images are usually linear.
    # Normal maps should be marked Non-Color so they are never converted.
    if image.is_float and not image.colorspace_settings.is_data:
        rgb = np.maximum(rgba[..., :3], 0.0)
        rgba[..., :3] = np.where(rgb <= 0.0031308, rgb * 12.92,
                                 1.055 * rgb ** (1.0 / 2.4) - 0.055)
    return rgba


def _material(blender_material, textures):
    p = scene_data.material_params(blender_material)
    s = getattr(blender_material, "anim8or", None) if blender_material is not None else None
    texture = None
    if p.image is not None:
        if p.image.name_full not in textures:
            textures[p.image.name_full] = _image_pixels(p.image)
        texture = textures[p.image.name_full]
    art = {}
    if s is not None and s.use_settings and s.art_class != 'AUTO':
        art = {'art_class': s.art_class, 'kr': s.reflectivity, 'ior': s.ior,
               'unit_distance': s.unit_distance}
    if s is not None and s.use_settings:
        def pixels(image, flip, kind):
            if image is None:
                return None
            key = (image.name_full, flip, kind)
            if key not in textures:
                data = _image_pixels(image)
                if data is not None and flip:
                    data = data[::-1]
                if data is not None and kind == 'bump':
                    data = an8_trace.bump_to_normals(data)
                textures[key] = data
            return textures[key]

        art.update(
            environment=pixels(s.environment_texture, s.flip_environment, 'color'),
            environment_amount=s.environment_amount,
            bump=pixels(s.bump_texture, s.flip_bump, 'bump'), bump_strength=s.bump_strength,
            normal_map=pixels(s.normal_texture, s.flip_normal, 'data'))
    return an8_trace.Material(
        ambient=tuple(p.ambient), diffuse=tuple(p.diffuse), specular=tuple(p.specular),
        emissive=tuple(p.emissive), ka=p.ka, kd=p.kd, ks=p.ks, ke=p.ke, phong=p.phong,
        brilliance=p.brilliance, alpha=p.alpha, lock=p.lock,
        cull=p.cull and art.get('art_class') != 'DIELECTRIC', texture=texture,
        use_texture_alpha=p.use_texture_alpha, **art)


def _light(info):
    return an8_trace.Light(
        type=info.type, position=tuple(info.position), direction=tuple(info.direction),
        color=tuple(info.diffuse), ambient=tuple(info.ambient),
        falloff=info.falloff or info.offline_falloff, inner=info.inner, outer=info.outer,
        falloff_a=info.falloff_a, falloff_b=info.falloff_b, shadow=info.shadow,
        darkness=info.darkness, soft=info.soft, softsize=info.softsize,
        min_samples=info.min_samples, max_samples=info.max_samples)


def collect(depsgraph, use_default_light):
    positions, normals, uvs, ids, tangents = [], [], [], [], []
    materials, material_index, textures, meshes, lights = [], {}, {}, {}, []
    for inst in depsgraph.object_instances:
        obj = inst.instance_object if inst.is_instance else inst.object
        if obj is None:
            continue
        if obj.type == 'LIGHT':
            lights.append(scene_data.light_from_object(obj, inst.matrix_world))
            continue
        if obj.type not in scene_data.GEOMETRY_TYPES or not inst.show_self:
            continue
        if obj.name_full not in meshes:
            meshes[obj.name_full] = scene_data.mesh_arrays(obj, offline=True)
        arrays = meshes[obj.name_full]
        if arrays is None or not len(arrays[3]):
            continue
        pos, nor, uv, tri_mat = arrays
        # Taken before the object transform on purpose: see an8_trace.perturb_normals.
        own_normals = nor.reshape(-1, 3, 3).astype(np.float64)
        own = np.cross(own_normals, an8_trace._corner_tangents(
            pos.reshape(-1, 3, 3).astype(np.float64), own_normals,
            uv.reshape(-1, 3, 2).astype(np.float64))[0])
        matrix = np.array(inst.matrix_world, np.float64)
        linear = matrix[:3, :3]
        world = pos.astype(np.float64) @ linear.T + matrix[:3, 3]
        world_normals = an8_trace.normalize(nor.astype(np.float64) @ np.linalg.pinv(linear))
        world = world.reshape(-1, 3, 3)
        world_normals = world_normals.reshape(-1, 3, 3)
        uv = uv.reshape(-1, 3, 2)
        if np.linalg.det(linear) < 0.0:     # keep the front face on the same side
            world, world_normals, uv = world[:, ::-1], world_normals[:, ::-1], uv[:, ::-1]
            own = own[:, ::-1]
        slots = obj.material_slots
        local = np.zeros(len(tri_mat), np.int64)
        for mi in np.unique(tri_mat):
            mat = (slots[mi].material if 0 <= mi < len(slots)
                   else (slots[-1].material if slots else None))
            key = mat.name_full if mat is not None else None
            if key not in material_index:
                material_index[key] = len(materials)
                materials.append(_material(mat, textures))
            local[tri_mat == mi] = material_index[key]
        positions.append(world)
        normals.append(world_normals)
        uvs.append(uv)
        tangents.append(own)
        ids.append(local)
    if not lights and use_default_light:
        lights = scene_data.default_lights()

    def join(parts, shape):
        return np.concatenate(parts) if parts else np.zeros(shape)

    pos = join(positions, (0, 3, 3))
    return an8_trace.Scene(pos, join(normals, (0, 3, 3)), join(uvs, (0, 3, 2)),
                           join(ids, (0,)).astype(np.int64), materials,
                           [_light(info) for info in lights], BVHIntersector(pos),
                           join(tangents, (0, 3, 3)))


def render(depsgraph, view_matrix, projection_matrix, width, height, progress):
    blender_scene = depsgraph.scene
    s = blender_scene.anim8or
    scene = collect(depsgraph, s.use_default_light)
    art = s.lighting_model == 'ART'
    settings = an8_trace.Settings(
        mode=s.lighting_model, background=tuple(s.background_color),
        ambient=tuple(s.ambient_color), transparent=blender_scene.render.film_transparent,
        shadows=s.use_shadows, bias=s.ray_bias, local_viewer=s.local_viewer,
        antialias=s.art_antialias if art else s.scanline_antialias, aa_filter=s.aa_filter,
        samples=s.art_samples, sampler=s.art_sampler, max_depth=s.max_depth,
        ambient_occlusion=s.ambient_occlusion, ao_samples=s.ao_samples, ao_min=s.ao_min,
        fog=s.fog_percent if s.use_fog else 0.0, fog_color=tuple(s.fog_color),
        fog_start=s.fog_start, fog_end=s.fog_end)
    camera = an8_trace.Camera(view_matrix, projection_matrix)
    return an8_trace.render(scene, settings, camera, width, height, progress, band=8)
