"""Collects geometry, materials and lights from a depsgraph for the renderer."""

import math

import bpy
import gpu
import numpy as np
from mathutils import Vector

from .properties import DEFAULT_SURFACE_COLOR

GEOMETRY_TYPES = {'MESH', 'CURVE', 'SURFACE', 'FONT', 'META'}


def linear_to_srgb(c):
    c = max(0.0, c)
    return c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1.0 / 2.4) - 0.055


def rgb_to_srgb(rgb):
    return tuple(linear_to_srgb(c) for c in rgb[:3])


# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------

class MaterialParams:
    __slots__ = ("ambient", "ka", "diffuse", "kd", "specular", "ks", "emissive", "ke",
                 "phong", "brilliance", "alpha", "image", "use_texture_alpha", "lock",
                 "blended", "cull")

    def __init__(self):
        self.ambient = DEFAULT_SURFACE_COLOR
        self.ka = 0.3
        self.diffuse = DEFAULT_SURFACE_COLOR
        self.kd = 0.7
        self.specular = (1.0, 1.0, 1.0)
        self.ks = 0.2
        self.emissive = (1.0, 1.0, 1.0)
        self.ke = 0.0
        self.phong = 32.0
        self.brilliance = 1.0
        self.alpha = 1.0
        self.image = None
        self.use_texture_alpha = False
        self.lock = True
        self.blended = False
        self.cull = False

    def pack(self, *, vertex_lighting):
        img = self.image
        ambient = self.diffuse if self.lock else self.ambient
        premultiplied = img is not None and _image_premultiplied(img)
        texture_encoding = 0.0
        if img is not None and not img.colorspace_settings.is_data:
            texture_encoding = (2.0 if img.colorspace_settings.name == 'sRGB'
                                and not img.is_float and not premultiplied else 1.0)
        # The viewport shader serializes constants as decimals; fixed-function GL uses floats.
        def constant(value, digits):
            return value if vertex_lighting else round(float(value), digits)

        def coefficient(color, factor):
            return tuple(constant(channel, 4)
                         for channel in np.asarray(color, dtype=np.float32) * np.float32(factor))

        return np.array((
            *coefficient(ambient, self.ka), constant(self.ka, 4),
            *coefficient(self.diffuse, self.kd), constant(self.kd, 4),
            *coefficient(self.specular, self.ks), 0.0,
            *coefficient(self.emissive, self.ke), 0.0,
            constant(self.phong, 3), constant(min(10000.0, max(0.0001, self.brilliance)), 3),
            constant(self.alpha, 4), float(premultiplied),
            1.0 if img else 0.0,
            texture_encoding,
            1.0 if self.use_texture_alpha else 0.0,
            1.0 if self.lock else 0.0,
        ), np.float32)


def _image_premultiplied(img):
    # Mirrors Blender's rule for whether an image's GPU texture stores premultiplied alpha.
    if img.type in {'RENDER_RESULT', 'COMPOSITING'}:
        return True
    if img.is_float:
        return img.alpha_mode != 'STRAIGHT'
    return img.alpha_mode == 'PREMUL'


def _upstream(socket, depth=0):
    """Return the first image-texture node feeding ``socket`` (through simple nodes)."""
    if not socket.is_linked or depth > 4:
        return None
    node = socket.links[0].from_node
    if node.type == 'TEX_IMAGE':
        return node
    if node.type in {'MIX', 'MIX_RGB', 'GAMMA', 'HUE_SAT', 'BRIGHTCONTRAST', 'INVERT', 'REROUTE', 'CURVE_RGB'}:
        for inp in node.inputs:
            if inp.type == 'RGBA':
                found = _upstream(inp, depth + 1)
                if found is not None:
                    return found
    return None


def _surface_node(mat):
    nt = mat.node_tree
    if nt is None or (bpy.app.version < (5, 0, 0) and not mat.use_nodes):
        return None
    out = None
    for node in nt.nodes:
        if node.type == 'OUTPUT_MATERIAL' and node.is_active_output:
            out = node
            break
    if out is None:
        return None
    surf = out.inputs.get("Surface")
    if surf is None or not surf.is_linked:
        return None
    node = surf.links[0].from_node
    while node.type == 'REROUTE' and node.inputs[0].is_linked:
        node = node.inputs[0].links[0].from_node
    return node


def _value(node, name, default):
    sock = node.inputs.get(name)
    return sock.default_value if sock is not None else default


def params_from_nodes(mat):
    """Approximate Anim8or settings from a Principled BSDF (inverse of the .an8 importer)."""
    p = MaterialParams()
    p.cull = mat.use_backface_culling
    node = _surface_node(mat)
    if node is None:
        p.diffuse = p.ambient = rgb_to_srgb(mat.diffuse_color)
        p.alpha = mat.diffuse_color[3]
        r = max(0.05, mat.roughness)
        p.phong = max(0.0, 2.0 / (r * r) - 2.0)
        p.ks = mat.specular_intensity * 0.4
    elif node.type == 'BSDF_PRINCIPLED':
        base = node.inputs["Base Color"]
        p.diffuse = p.ambient = rgb_to_srgb(base.default_value)
        tex = _upstream(base)
        if tex is not None and tex.image is not None:
            p.image = tex.image
        alpha = node.inputs["Alpha"]
        p.alpha = alpha.default_value
        if alpha.is_linked and alpha.links[0].from_node.type == 'TEX_IMAGE':
            src = alpha.links[0].from_node
            if p.image is None:
                p.image = src.image
            p.use_texture_alpha = src.image is not None and src.image == p.image
            if p.use_texture_alpha:
                p.alpha = 1.0
        spec = node.inputs.get("Specular IOR Level") or node.inputs.get("Specular")
        p.ks = max(0.0, spec.default_value / 2.5) if spec is not None else 0.2
        r = max(0.05, _value(node, "Roughness", 0.5))
        p.phong = max(0.0, 2.0 / (r * r) - 2.0)
        ecol = node.inputs.get("Emission Color") or node.inputs.get("Emission")
        strength = _value(node, "Emission Strength", 1.0)
        if ecol is not None and strength > 0.0 and max(ecol.default_value[:3]) > 0.0:
            p.emissive = rgb_to_srgb(ecol.default_value)
            p.ke = strength
    elif node.type in {'BSDF_DIFFUSE', 'EMISSION'}:
        col = node.inputs["Color"]
        rgb = rgb_to_srgb(col.default_value)
        tex = _upstream(col)
        if node.type == 'EMISSION':
            p.emissive = rgb
            p.ke = _value(node, "Strength", 1.0)
            p.ka = p.kd = p.ks = 0.0
        else:
            p.diffuse = p.ambient = rgb
            p.ks = 0.0
        if tex is not None and tex.image is not None and node.type != 'EMISSION':
            p.image = tex.image
    else:
        p.diffuse = p.ambient = rgb_to_srgb(mat.diffuse_color)
    p.blended = p.alpha < 1.0 or p.use_texture_alpha or getattr(mat, "surface_render_method", "") == 'BLENDED'
    return p


def material_params(mat):
    if mat is None:
        return MaterialParams()
    s = getattr(mat, "anim8or", None)
    if s is None or not s.use_settings:
        return params_from_nodes(mat)
    p = MaterialParams()
    p.ambient = tuple(s.ambient_color)
    p.ka = s.ambient_factor
    p.diffuse = tuple(s.diffuse_color)
    p.kd = s.diffuse_factor
    p.specular = tuple(s.specular_color)
    p.ks = s.specular_factor
    p.emissive = tuple(s.emissive_color)
    p.ke = s.emissive_factor
    p.phong = s.phong_size
    p.brilliance = s.brilliance
    p.alpha = s.alpha
    p.image = s.diffuse_texture
    p.use_texture_alpha = s.use_texture_alpha and p.image is not None
    p.lock = s.lock_ambient_diffuse
    p.blended = p.alpha < 1.0 or p.use_texture_alpha
    p.cull = mat.use_backface_culling
    return p


def write_material_settings(mat, p):
    s = mat.anim8or
    s.ambient_color = p.ambient
    s.ambient_factor = p.ka
    s.diffuse_color = p.diffuse
    s.diffuse_factor = p.kd
    s.specular_color = p.specular
    s.specular_factor = p.ks
    s.emissive_color = p.emissive
    s.emissive_factor = min(p.ke, 1.0)
    s.phong_size = p.phong
    s.brilliance = p.brilliance
    s.alpha = p.alpha
    s.diffuse_texture = p.image
    s.use_texture_alpha = p.use_texture_alpha
    s.lock_ambient_diffuse = p.lock
    s.use_settings = True


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

_VERT_FORMAT = None


def _vert_format():
    global _VERT_FORMAT
    if _VERT_FORMAT is None:
        fmt = gpu.types.GPUVertFormat()
        fmt.attr_add(id="pos", comp_type='F32', len=3, fetch_mode='FLOAT')
        fmt.attr_add(id="nor", comp_type='F32', len=3, fetch_mode='FLOAT')
        fmt.attr_add(id="uv", comp_type='F32', len=2, fetch_mode='FLOAT')
        _VERT_FORMAT = fmt
    return _VERT_FORMAT


def _anim8or_face_normals(mesh, positions, loop_vert, loop_start, loop_total):
    """Anim8or's face normals, checked against the normals in its OBJ export.

    A quad is measured at its second or third corner in Anim8or's order, whichever has
    the edges nearer a right angle. The importer reverses the winding, so Anim8or's
    corners 0, 1, 2, 3 are Blender's 0, 3, 2, 1. Other polygons use the Newell normal.
    """
    loop_next = np.arange(1, len(loop_vert) + 1)
    loop_next[loop_start + loop_total - 1] = loop_start
    a = positions[loop_vert].astype(np.float64)
    b = a[loop_next]
    terms = np.stack(((a[:, 1] - b[:, 1]) * (a[:, 2] + b[:, 2]),
                      (a[:, 2] - b[:, 2]) * (a[:, 0] + b[:, 0]),
                      (a[:, 0] - b[:, 0]) * (a[:, 1] + b[:, 1])), axis=1)
    face_normals = np.zeros((len(loop_start), 3), np.float64)
    np.add.at(face_normals, np.repeat(np.arange(len(loop_start)), loop_total), terms)
    quads = np.flatnonzero(loop_total == 4)
    if len(quads):
        first = loop_start[quads]
        c0, c1, c2, c3 = a[first], a[first + 3], a[first + 2], a[first + 1]

        def sine(u, v):
            size = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
            return np.linalg.norm(np.cross(u, v), axis=1) / np.maximum(size, 1e-20)

        second = sine(c1 - c0, c2 - c1) < sine(c2 - c1, c3 - c2)
        corner = np.where(second[:, None], np.cross(c2 - c1, c3 - c1),
                          np.cross(c1 - c0, c2 - c0))
        # Face outwards like the polygon as a whole (concave quads).
        corner[np.einsum("ij,ij->i", corner, face_normals[quads]) < 0.0] *= -1.0
        face_normals[quads] = corner
    length = np.linalg.norm(face_normals, axis=1, keepdims=True)
    np.divide(face_normals, length, out=face_normals, where=length > 1e-12)
    return face_normals


def _anim8or_angle_normals(mesh, loop_vert, smooth_angle, positions=None):
    """Anim8or smoothing groups, evaluated on the current (deformed) shape.

    Around each point, faces that share an edge are smoothed together when their normals
    are within ``smooth_angle`` and the edge is not explicitly sharp; each corner gets the
    equal-weight average of the face normals in its group.
    """
    n_loops = len(loop_vert)
    if positions is None:
        positions = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", positions)
        positions = positions.reshape(-1, 3)
    loop_start = np.empty(len(mesh.polygons), np.int32)
    loop_total = np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get("loop_start", loop_start)
    mesh.polygons.foreach_get("loop_total", loop_total)
    face_normals = _anim8or_face_normals(mesh, positions, loop_vert, loop_start, loop_total)

    loop_face = np.repeat(np.arange(len(loop_start), dtype=np.int32), loop_total)
    loop_next = np.arange(1, n_loops + 1, dtype=np.int64)
    ends = loop_start + loop_total - 1
    loop_next[ends] = loop_start
    loop_edge = np.empty(n_loops, np.int32)
    mesh.loops.foreach_get("edge_index", loop_edge)

    face_smooth = np.ones(len(loop_start), bool)
    mesh.polygons.foreach_get("use_smooth", face_smooth)
    edge_ok = np.ones(len(mesh.edges), bool)
    sharp = mesh.attributes.get("an8_sharp_edge")
    if sharp is not None and sharp.domain == 'EDGE' and len(sharp.data) == len(mesh.edges):
        flags = np.zeros(len(mesh.edges), bool)
        sharp.data.foreach_get("value", flags)
        edge_ok &= ~flags

    # Pair up consecutive corners sharing an edge (a chain covers non-manifold edges too).
    order = np.argsort(loop_edge, kind="stable")
    a, b = order[:-1], order[1:]
    same = loop_edge[a] == loop_edge[b]
    a, b = a[same], b[same]
    fa, fb = loop_face[a], loop_face[b]
    cos_limit = np.cos(np.radians(min(max(smooth_angle, 0.0), 180.0))) - 1e-6
    usable = edge_ok[loop_edge[a]] & face_smooth[fa] & face_smooth[fb] & (fa != fb)
    keep = np.einsum("ij,ij->i", face_normals[fa], face_normals[fb]) >= cos_limit
    keep &= usable
    a, b = a[keep], b[keep]
    an, bn = loop_next[a], loop_next[b]
    reversed_ = loop_vert[a] == loop_vert[bn]
    pairs_a = np.concatenate((a, an))
    pairs_b = np.concatenate((np.where(reversed_, bn, b), np.where(reversed_, b, bn)))

    labels = np.arange(n_loops, dtype=np.int64)
    while len(pairs_a):
        la, lb = labels[pairs_a], labels[pairs_b]
        if np.array_equal(la, lb):
            break
        low = np.minimum(la, lb)
        np.minimum.at(labels, pairs_a, low)
        np.minimum.at(labels, pairs_b, low)
        labels = labels[labels]

    sums = np.zeros((n_loops, 3), np.float64)
    np.add.at(sums, labels, face_normals[loop_face])
    result = sums[labels]
    lengths = np.linalg.norm(result, axis=1, keepdims=True)
    fallback = face_normals[loop_face].astype(np.float64)
    np.divide(result, lengths, out=fallback, where=lengths > 1e-12)
    return fallback.astype(np.float32)


def _anim8or_smooth_normals(mesh, loop_vert, normals, smooth_angle=None):
    """Approximate Anim8or's equal-face normal averaging on smooth meshes.

    ``smooth_angle`` is the source file's smoothangle; when known, smoothing groups are
    rebuilt on the deformed shape the way Anim8or does instead of using Blender's normals.
    """
    if mesh.has_custom_normals or not mesh.polygons:
        return normals
    if smooth_angle is not None and smooth_angle > 0.0:
        return _anim8or_angle_normals(mesh, loop_vert, float(smooth_angle))
    if any(not poly.use_smooth for poly in mesh.polygons):
        return normals
    sharp = mesh.attributes.get("sharp_edge")
    if sharp is not None and any(edge.value for edge in sharp.data):
        return normals

    positions = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", positions)
    positions = positions.reshape(-1, 3)
    face_normals = np.empty(len(mesh.polygons) * 3, np.float32)
    mesh.polygons.foreach_get("normal", face_normals)
    face_normals = face_normals.reshape(-1, 3)
    loop_start = np.empty(len(mesh.polygons), np.int32)
    loop_total = np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get("loop_start", loop_start)
    mesh.polygons.foreach_get("loop_total", loop_total)
    for face, polygon in enumerate(mesh.polygons):
        if loop_total[face] != 4:
            continue
        vertices = polygon.vertices
        normal = np.cross(positions[vertices[2]] - positions[vertices[1]],
                          positions[vertices[3]] - positions[vertices[1]])
        length = np.linalg.norm(normal)
        if length > 1e-12:
            face_normals[face] = normal / length

    vertex_normals = np.zeros((len(mesh.vertices), 3), np.float32)
    for face, start, count in zip(face_normals, loop_start, loop_total):
        np.add.at(vertex_normals, loop_vert[start:start + count], face)

    lengths = np.linalg.norm(vertex_normals, axis=1, keepdims=True)
    np.divide(vertex_normals, lengths, out=vertex_normals, where=lengths > 1e-12)
    return vertex_normals[loop_vert]


class MeshBatches:
    """GPU batches of one evaluated object, split by material slot."""

    __slots__ = ("parts", "bbox_min", "bbox_max", "data_name", "signature")

    def __init__(self, parts, bbox_min, bbox_max, data_name):
        self.parts = parts  # list of (material_index, GPUBatch)
        self.bbox_min = bbox_min
        self.bbox_max = bbox_max
        self.data_name = data_name
        self.signature = None


def _source_smooth_angle(obj):
    """smoothangle stored by the .an8 importer, or None for meshes made in Blender."""
    for data in (getattr(obj, "data", None), getattr(getattr(obj, "original", None), "data", None)):
        if data is not None:
            value = data.get("an8_smoothangle")
            if value is not None:
                return float(value)
    return None


def _split_quads_anim8or(mesh, tri_loops):
    """Split every quad on its first-to-third corner diagonal, as Anim8or does."""
    tri_poly = np.empty(len(mesh.loop_triangles), np.int32)
    mesh.loop_triangles.foreach_get("polygon_index", tri_poly)
    loop_start = np.empty(len(mesh.polygons), np.int32)
    loop_total = np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get("loop_start", loop_start)
    mesh.polygons.foreach_get("loop_total", loop_total)
    rows = np.flatnonzero(loop_total[tri_poly] == 4)
    if len(rows):
        rows = rows[np.argsort(tri_poly[rows], kind="stable")].reshape(-1, 2)
        start = loop_start[tri_poly[rows[:, 0]]]
        tris = tri_loops.reshape(-1, 3)
        tris[rows[:, 0]] = start[:, None] + (0, 1, 2)
        tris[rows[:, 1]] = start[:, None] + (0, 2, 3)


def mesh_arrays(obj, offline=False):
    """Triangles of an evaluated object as (positions, normals, uvs, material indices) per corner.

    Returns None if the object has no mesh; the arrays are empty if it has no faces.
    """
    try:
        me = obj.to_mesh()
    except RuntimeError:
        return None
    if me is None:
        return None
    try:
        me.calc_loop_triangles()
        ntri = len(me.loop_triangles)
        if ntri == 0:
            return (np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32),
                    np.zeros((0, 2), np.float32), np.zeros(0, np.int32))
        tri_loops = np.empty(ntri * 3, np.int32)
        me.loop_triangles.foreach_get("loops", tri_loops)
        tri_mat = np.empty(ntri, np.int32)
        me.loop_triangles.foreach_get("material_index", tri_mat)
        loop_vert = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", loop_vert)
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        normals = np.empty(len(me.loops) * 3, np.float32)
        me.corner_normals.foreach_get("vector", normals)
        normals = normals.reshape(-1, 3)
        if offline:
            _split_quads_anim8or(me, tri_loops)
        normals = _anim8or_smooth_normals(me, loop_vert, normals, _source_smooth_angle(obj))
        uv_layer = me.uv_layers.active
        if uv_layer is not None:
            uvs = np.empty(len(me.loops) * 2, np.float32)
            if hasattr(uv_layer, "uv"):
                uv_layer.uv.foreach_get("vector", uvs)
            else:
                uv_layer.data.foreach_get("uv", uvs)
            uvs = uvs.reshape(-1, 2)
        else:
            uvs = np.zeros((len(me.loops), 2), np.float32)

        pos = co[loop_vert[tri_loops]]
        nor = normals[tri_loops]
        uv = uvs[tri_loops]
        return pos, nor, uv, tri_mat
    finally:
        obj.to_mesh_clear()


def build_mesh_batches(obj):
    arrays = mesh_arrays(obj)
    if arrays is None:
        return None
    pos, nor, uv, tri_mat = arrays
    data_name = obj.data.name if obj.data is not None else ""
    if not len(tri_mat):
        return MeshBatches([], None, None, data_name)
    corner_mat = np.repeat(tri_mat, 3)
    parts = []
    for mi in np.unique(tri_mat):
        sel = corner_mat == mi
        n = int(sel.sum())
        vbo = gpu.types.GPUVertBuf(_vert_format(), n)
        vbo.attr_fill("pos", np.ascontiguousarray(pos[sel]))
        vbo.attr_fill("nor", np.ascontiguousarray(nor[sel]))
        vbo.attr_fill("uv", np.ascontiguousarray(uv[sel]))
        parts.append((int(mi), gpu.types.GPUBatch(type='TRIS', buf=vbo)))
    return MeshBatches(parts, Vector(pos.min(axis=0)), Vector(pos.max(axis=0)), data_name)


# ---------------------------------------------------------------------------
# Frame description
# ---------------------------------------------------------------------------

class DrawItem:
    __slots__ = ("batch", "matrix", "material", "params", "flip")

    def __init__(self, batch, matrix, material, params, flip):
        self.batch = batch
        self.matrix = matrix
        self.material = material
        self.params = params
        self.flip = flip


class LightInfo:
    """One light, set up the way Anim8or configures its OpenGL lights (world space here)."""

    __slots__ = ("type", "position", "direction", "gl_direction", "ambient", "diffuse", "specular",
                 "attenuation", "falloff_a", "falloff_b",
                 "falloff", "inner", "outer", "shadow", "soft", "bias", "spot_angle",
                 "offline_falloff", "darkness", "softsize", "min_samples", "max_samples")

    def __init__(self):
        self.type = 1  # 1 infinite, 2 local, 3 spot
        self.position = Vector((0, 0, 0))
        self.direction = Vector((0, 0, -1))  # direction the light shines in
        self.gl_direction = None  # original unnormalized GL direction towards the light
        self.ambient = (0.0, 0.0, 0.0)
        self.diffuse = (1.0, 1.0, 1.0)
        self.specular = (1.0, 1.0, 1.0)
        self.attenuation = (1.0, 0.0, 0.0)  # GL constant, linear, quadratic
        self.falloff_a = 0.0  # spot: smoothstep(0, 1, a * cos(angle) + b)
        self.falloff_b = 1.0
        self.falloff = False
        self.inner = 0.0
        self.outer = 0.0
        self.shadow = False
        self.soft = True
        self.bias = 1.5
        self.spot_angle = math.pi / 2
        self.offline_falloff = False
        self.darkness = 0.7
        self.softsize = 0.0
        self.min_samples = 3
        self.max_samples = 12


class Frame:
    def __init__(self):
        self.items = []
        self.lights = []
        self.bounds = None  # (min, max) world-space


# Anim8or gives every user light a gray ambient of 0.3 * intensity and a constant attenuation
# of 0.75 for local lights (Anim8or.exe, light setup at 0x4c97e0).
LIGHT_AMBIENT = 0.3
LOCAL_CONSTANT_ATTENUATION = 0.75


def light_from_object(obj, matrix):
    light = obj.data
    s = getattr(light, "anim8or", None)
    info = LightInfo()
    info.position = matrix.translation.copy()
    info.direction = (matrix.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
    intensity = s.intensity if s is not None else 1.0
    color = tuple(c * intensity for c in rgb_to_srgb(light.color))
    info.ambient = (LIGHT_AMBIENT * intensity,) * 3
    info.diffuse = info.specular = color
    if light.type == 'SUN':
        info.type = 1
    elif light.type == 'SPOT':
        info.type = 3
        half = light.spot_size / 2.0
        info.spot_angle = light.spot_size
        cos_outer = math.cos(half)
        cos_inner = math.cos(half * (1.0 - light.spot_blend))
        if cos_inner - cos_outer > 1e-6:
            info.falloff_a = 1.0 / (cos_inner - cos_outer)
            info.falloff_b = -cos_outer * info.falloff_a
        else:
            info.falloff_a = 1e6
            info.falloff_b = -cos_outer * 1e6 + 0.5
    else:
        info.type = 2
        info.attenuation = (LOCAL_CONSTANT_ATTENUATION, 0.0, 0.0)
    if s is not None:
        info.falloff = s.use_falloff and info.type != 1
        info.inner = s.inner_radius
        info.outer = s.outer_radius
        info.soft = s.soft_shadows
        info.bias = s.shadow_bias
        info.offline_falloff = s.offline_falloff and info.type != 1
        info.darkness = s.shadow_darkness
        info.softsize = s.soft_size
        info.min_samples = s.min_samples
        info.max_samples = s.max_samples
    info.shadow = light.use_shadow
    return info


def default_lights():
    """Anim8or's two default OpenGL lights (Anim8or.exe 0x4c5cf0).

    They are directional, positioned after the camera matrix is loaded, so they are fixed in
    the world: key towards Anim8or (1, 1.5, 2), fill towards (-1, -1.5, -2). Anim8or is Y-up, so
    (x, y, z) becomes (x, -z, y) in Blender.
    """
    to_key = Vector((1.0, -2.0, 1.5))
    lights = []
    for direction, color in ((to_key, (1.0, 1.0, 1.0)), (-to_key, (1.0, 1.0, 0.7))):
        info = LightInfo()
        info.direction = -direction.normalized()
        info.gl_direction = direction
        info.ambient = (LIGHT_AMBIENT,) * 3
        info.diffuse = color
        info.specular = (1.0, 1.0, 1.0)
        lights.append(info)
    return lights


def _geometry_signature(obj):
    """Changes whenever the evaluated geometry may differ (modifiers toggled, levels changed...)."""
    mods = []
    for m in getattr(obj, "modifiers", ()):
        mods.append((m.name, m.type, m.show_viewport, m.show_render,
                     getattr(m, "levels", None), getattr(m, "render_levels", None)))
    data = obj.data
    return (data.name if data is not None else "", tuple(mods))


def collect(depsgraph, mesh_cache, use_default_light):
    """Build a Frame. ``mesh_cache`` maps object names to MeshBatches and is filled lazily."""
    frame = Frame()
    seen = set()
    bmin = Vector((math.inf,) * 3)
    bmax = Vector((-math.inf,) * 3)
    params_cache = {}
    for inst in depsgraph.object_instances:
        obj = inst.instance_object if inst.is_instance else inst.object
        if obj is None:
            continue
        if obj.type == 'LIGHT':
            frame.lights.append(light_from_object(obj, inst.matrix_world))
            continue
        if obj.type not in GEOMETRY_TYPES:
            continue
        if not inst.show_self:
            continue
        key = obj.name
        seen.add(key)
        signature = _geometry_signature(obj)
        mb = mesh_cache.get(key)
        if mb is None or mb.signature != signature:
            mb = build_mesh_batches(obj)
            if mb is None:
                mesh_cache.pop(key, None)
                continue
            mb.signature = signature
            mesh_cache[key] = mb
        if not mb.parts:
            continue
        matrix = inst.matrix_world.copy()
        flip = matrix.determinant() < 0.0
        slots = obj.material_slots
        for mi, batch in mb.parts:
            mat = slots[mi].material if 0 <= mi < len(slots) else (slots[-1].material if slots else None)
            mkey = mat.name if mat is not None else None
            params = params_cache.get(mkey)
            if params is None:
                params = params_cache[mkey] = material_params(mat)
            frame.items.append(DrawItem(batch, matrix, mkey, params, flip))
        for corner in _box_corners(mb.bbox_min, mb.bbox_max):
            w = matrix @ corner
            bmin = Vector(map(min, bmin, w))
            bmax = Vector(map(max, bmax, w))
    if frame.items:
        frame.bounds = (bmin, bmax)
    if not frame.lights and use_default_light:
        frame.lights.extend(default_lights())
    return frame, seen


def _box_corners(lo, hi):
    for x in (lo.x, hi.x):
        for y in (lo.y, hi.y):
            for z in (lo.z, hi.z):
                yield Vector((x, y, z))
