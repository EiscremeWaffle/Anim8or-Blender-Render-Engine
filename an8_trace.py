"""CPU implementation of Anim8or's Scanline and ART renderers (no Blender imports).

Formulas follow the decompiled Anim8or.exe; addresses are given where one applies.
Visibility is found by ray casting instead of Anim8or's span rasterizer.
All colours are display values in 0..1, as in Anim8or.
"""

import math

import numpy as np

SPEC_CUTOFF = 6.2383            # exp(-6.2383 / n) ** n == 1/512 (0x5666f0)
LIGHT_INFINITE, LIGHT_LOCAL, LIGHT_SPOT = 1, 2, 3
SUBSAMPLES = 4                  # Scanline anti-aliasing grid per pixel axis

# Top-left quadrant of the 12x12 bicubic filter (0x56fc80); divisor 11.23477.
_BICUBIC_Q = np.array((
    (0.0, -0.001, -0.017, -0.0417, -0.053, -0.0601),
    (-0.001, -0.0234, -0.053, -0.0726, -0.0736, -0.0698),
    (-0.017, -0.053, -0.0737, -0.0543, -0.0214, 0.0154),
    (-0.0417, -0.0726, -0.0543, 0.076, 0.2226, 0.3623),
    (-0.053, -0.0736, -0.0214, 0.2226, 0.447, 0.6507),
    (-0.0601, -0.0698, 0.0154, 0.3623, 0.6507, 0.9165),
))


def filter_kernel(name):
    """2D weights over sub-samples, centred on the pixel."""
    if name == 'BICUBIC':
        top = np.concatenate((_BICUBIC_Q, _BICUBIC_Q[:, ::-1]), axis=1)
        return np.concatenate((top, top[::-1]), axis=0) / 11.23477
    taps = {'PYRAMID2': (1, 2, 3, 4, 4, 3, 2, 1),      # 0x56ed50
            'PYRAMID15': (1, 2, 3, 3, 2, 1),           # 0x56f6c0
            'BOX': (1, 1, 1, 1)}[name]                 # 0x56eb40
    t = np.array(taps, np.float64)
    t /= t.sum()
    return np.outer(t, t)


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def normalize(a):
    length = np.linalg.norm(a, axis=-1, keepdims=True)
    return np.divide(a, length, out=np.zeros_like(a), where=length > 1e-20)


class Material:
    def __init__(self, **values):
        self.ambient = self.diffuse = (224 / 255,) * 3
        self.specular = self.emissive = (1.0, 1.0, 1.0)
        self.ka, self.kd, self.ks, self.ke = 0.3, 0.7, 0.2, 0.0
        self.phong, self.brilliance, self.alpha = 32.0, 1.0, 1.0
        self.lock, self.cull = True, False
        self.texture = None             # (h, w, 4) display-space RGBA, row 0 at v = 0
        self.use_texture_alpha = False
        self.art_class = 'AUTO'         # AUTO, REFLECTIVE, TRANSPARENT or DIELECTRIC (ART only)
        self.unit_distance = 10.0       # DIELECTRIC: path length that tints by the diffuse color
        self.kr, self.ior = 0.0, 1.3    # ART "Kr" and "IOR" attributes
        # Optional maps, sampled like ``texture``.
        self.environment = None         # sphere map (h, w, 3 or 4)
        self.environment_amount = 1.0   # percent / 100
        self.bump = None                # from bump_to_normals()
        self.bump_strength = 1.0        # percent / 100, may be negative
        self.normal_map = None          # tangent-space normal map
        for key, value in values.items():
            if not hasattr(self, key):
                raise TypeError(key)
            setattr(self, key, value)


def bump_to_normals(image):
    """Convert a height image (row 0 at v = 0) to Anim8or's (z, du, dv) texture (0x460260)."""
    bytes_ = np.floor(np.asarray(image)[..., :3] * 255.0 + 0.5).astype(np.int64)
    height = bytes_.sum(axis=2)

    def slope(axis):
        difference = np.roll(height, -1, axis) - np.roll(height, 1, axis)     # wraps around
        return (np.fix(difference / 6.0).astype(np.int64) + 128) & 0xff

    du, dv = slope(1), slope(0)
    x, y = (du - 128) / 128.0, (dv - 128) / 128.0
    z = np.floor(np.sqrt(np.maximum(1.0 - x * x - y * y, 0.0)) * 255.0)
    return (np.stack((z, du, dv), axis=2) / 255.0).astype(np.float32)


def bump_scale(percent_fraction, mode):
    """Strength applied to a bump map, from Anim8or's percent / 100."""
    scale = percent_fraction * 100.0 / 30.0
    if mode == 'ART':
        # The default ART material multiplies this by 3.33333 and limits it to -1..1.
        scale = min(max(scale * 3.33333, -1.0), 1.0)
    return scale


def perturb_normals(material, normals, tangent_u, tangent_v, uv, mode='SCANLINE'):
    """Apply the bump map and then the normal map (0x567b80).

    Scanline builds its frame from ``tangent_u``. ART builds it from ``tangent_v``
    alone: N x dP/du, which Anim8or 1.00 passes in without the object's rotation
    (0x4225e0). That is dP/dv, reversed where the texture is mirrored.
    """
    if mode == 'ART':
        t_axis = normalize(tangent_v - normals * dot(normals, tangent_v)[:, None])
        b_axis = np.cross(normals, t_axis)
        if material.bump is not None:
            t = sample_texture(material.bump, uv)
            scale = bump_scale(material.bump_strength, mode)
            # Anim8or stores the vertical slope the other way up: 256 - byte.
            along_t = (2.0 * (256.0 / 255.0 - t[:, 2:3]) - 1.0) * scale
            along_b = (2.0 * t[:, 1:2] - 1.0) * scale
            normals = normalize(normals * t[:, 0:1] + t_axis * along_t + b_axis * along_b)
        if material.normal_map is not None:
            t = sample_texture(material.normal_map, uv)
            normals = normalize(normals * t[:, 2:3] - b_axis * (2.0 * t[:, 0:1] - 1.0)
                                + t_axis * (2.0 * t[:, 1:2] - 1.0))
        return normals
    u = normalize(tangent_u - normals * dot(normals, tangent_u)[:, None])
    # Anim8or derives the other axis from the normal, so mirrored texture coordinates
    # do not turn it around. ``tangent_v`` is therefore not used.
    v = np.cross(normals, u)
    if material.bump is not None:
        t = sample_texture(material.bump, uv)
        scale = bump_scale(material.bump_strength, mode)
        du, dv = (2.0 * t[:, 1:2] - 1.0) * scale, (2.0 * t[:, 2:3] - 1.0) * scale
        normals = normalize(normals * t[:, 0:1] - u * du - v * dv)
    if material.normal_map is not None:
        t = sample_texture(material.normal_map, uv)
        # Blue is used as stored; only red and green are expanded to -1..1.
        normals = normalize(normals * t[:, 2:3] + u * (2.0 * t[:, 0:1] - 1.0)
                            + v * (2.0 * t[:, 1:2] - 1.0))
    return normals


def environment_uv(directions):
    """Sphere-map coordinates of world directions (Blender axes, Z up)."""
    u = np.arctan2(directions[:, 0], directions[:, 1]) / (2.0 * math.pi) + 0.5
    v = np.arcsin(np.clip(directions[:, 2], -1.0, 1.0)) / math.pi + 0.5
    return np.stack((u, v), axis=1)


def _corner_tangents(positions, normals, uvs):
    """Per-corner dP/du and dP/dv, averaged over corners sharing position and normal."""
    e1, e2 = positions[:, 1] - positions[:, 0], positions[:, 2] - positions[:, 0]
    d1, d2 = uvs[:, 1] - uvs[:, 0], uvs[:, 2] - uvs[:, 0]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    inv = np.divide(1.0, det, out=np.zeros_like(det), where=np.abs(det) > 1e-12)[:, None]
    faces = (normalize((e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * inv),
             normalize((e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * inv))
    if not len(positions):
        return np.zeros((0, 3, 3)), np.zeros((0, 3, 3))
    keys = np.round(np.concatenate((positions, normals), axis=2).reshape(-1, 6), 5)
    _, group = np.unique(keys, axis=0, return_inverse=True)
    group = group.reshape(-1)
    result = []
    for face in faces:
        total = np.zeros((group.max() + 1, 3))
        np.add.at(total, group, np.repeat(face, 3, axis=0))
        result.append(normalize(total)[group].reshape(-1, 3, 3))
    return result


class Light:
    def __init__(self, **values):
        self.type = LIGHT_INFINITE
        self.position = (0.0, 0.0, 0.0)
        self.direction = (0.0, 0.0, -1.0)       # direction the light shines in
        self.color = (1.0, 1.0, 1.0)            # already multiplied by intensity
        self.ambient = (0.3, 0.3, 0.3)          # Scanline only: 0.3 * intensity (0x562a00)
        self.falloff = False
        self.inner, self.outer = 500.0, 5000.0
        self.falloff_a, self.falloff_b = 0.0, 1.0       # spot cone: a * cos + b
        self.shadow = False
        self.darkness = 0.7                     # Anim8or percentshadow, default 70
        self.soft = False
        self.softsize = 0.0                     # radius; degrees for infinite lights
        self.min_samples, self.max_samples = 3, 12
        for key, value in values.items():
            if not hasattr(self, key):
                raise TypeError(key)
            setattr(self, key, value)


class BruteForce:
    """Reference intersector: every ray against every triangle. For tests and tiny scenes."""

    def __init__(self, positions):
        self.v0 = positions[:, 0]
        self.e1 = positions[:, 1] - positions[:, 0]
        self.e2 = positions[:, 2] - positions[:, 0]

    def cast(self, origins, directions, tmax):
        t_out = np.full(len(origins), np.inf)
        tri = np.full(len(origins), -1, np.int64)
        if not len(self.v0):
            return t_out, tri
        for start in range(0, len(origins), 2048):
            o, d = origins[start:start + 2048, None], directions[start:start + 2048, None]
            p = np.cross(d, self.e2[None])
            det = dot(self.e1[None], p)
            ok = np.abs(det) > 1e-12
            inv = np.divide(1.0, det, out=np.zeros_like(det), where=ok)
            s = o - self.v0[None]
            u = dot(s, p) * inv
            q = np.cross(s, self.e1[None])
            v = dot(d, q) * inv
            t = dot(self.e2[None], q) * inv
            ok &= (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 0)
            ok &= t <= tmax[start:start + 2048, None]
            t = np.where(ok, t, np.inf)
            best = np.argmin(t, axis=1)
            value = t[np.arange(len(t)), best]
            t_out[start:start + 2048] = value
            tri[start:start + 2048] = np.where(np.isfinite(value), best, -1)
        return t_out, tri


class Scene:
    def __init__(self, positions, normals, uvs, material_ids, materials, lights, intersector=None,
                 object_tangents=None):
        self.positions = np.asarray(positions, np.float64).reshape(-1, 3, 3)
        self.normals = np.asarray(normals, np.float64).reshape(-1, 3, 3)
        self.uvs = np.asarray(uvs, np.float64).reshape(-1, 3, 2)
        self.material_ids = np.asarray(material_ids, np.int64)
        self.materials = list(materials)
        self.lights = list(lights)
        self.intersector = intersector or BruteForce(self.positions)
        self.face_normals = normalize(np.cross(self.positions[:, 1] - self.positions[:, 0],
                                               self.positions[:, 2] - self.positions[:, 0]))
        self.cull = np.array([m.cull for m in self.materials], bool)
        self.tangents = None
        if any(m.bump is not None or m.normal_map is not None for m in self.materials):
            self.tangents = _corner_tangents(self.positions, self.normals, self.uvs)
        # ART's tangent N x dP/du, taken in each object's own space.
        self.object_tangents = (np.cross(self.normals, self.tangents[0])
                                if object_tangents is None and self.tangents else object_tangents)


class Settings:
    def __init__(self, **values):
        self.mode = 'SCANLINE'                  # or 'ART'
        self.background = (0.4, 0.4, 0.6)
        self.ambient = (0.2, 0.2, 0.2)
        self.transparent = False
        self.shadows = True
        self.bias = 0.001                       # Anim8or scene "shadowbias"
        self.local_viewer = False
        self.antialias = True
        self.aa_filter = 'BICUBIC'              # Scanline
        self.samples = 16                       # ART, per pixel (Anim8or's default)
        self.sampler = 'MULTIJITTERED'          # ART
        self.max_depth = 8
        self.ambient_occlusion = False
        self.ao_samples = 16
        self.ao_min = 0.0
        self.ao_distance = 1e20
        self.fog = 0.0
        self.fog_color = (0.5, 0.5, 0.5)
        self.fog_start, self.fog_end = 10.0, 100.0
        self.seed = 1
        for key, value in values.items():
            if not hasattr(self, key):
                raise TypeError(key)
            setattr(self, key, value)


class Camera:
    def __init__(self, view_matrix, projection_matrix):
        view = np.asarray(view_matrix, np.float64)
        self.inverse = np.linalg.inv(np.asarray(projection_matrix, np.float64) @ view)
        world = np.linalg.inv(view)
        self.position = world[:3, 3]
        self.direction = normalize(-world[:3, 2])

    def rays(self, ndc):
        """Rays from the near to the far clip plane through ``ndc`` (n, 2)."""
        def unproject(z):
            p = np.concatenate((ndc, np.full((len(ndc), 1), z), np.ones((len(ndc), 1))), axis=1)
            p = p @ self.inverse.T
            return p[:, :3] / p[:, 3:4]
        near = unproject(-1.0)
        delta = unproject(1.0) - near
        length = np.linalg.norm(delta, axis=1)
        return near, delta / length[:, None], length


def _barycentric(scene, tri, origins, directions):
    p = scene.positions[tri]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    h = np.cross(directions, e2)
    det = dot(e1, h)
    inv = np.divide(1.0, det, out=np.zeros_like(det), where=np.abs(det) > 1e-20)
    s = origins - p[:, 0]
    u = np.clip(dot(s, h) * inv, 0.0, 1.0)
    v = np.clip(dot(directions, np.cross(s, e1)) * inv, 0.0, 1.0)
    return np.stack((1.0 - u - v, u, v), axis=1)


def _cast_visible(scene, origins, directions, tmax, step):
    """Nearest hit, passing through the back faces of culled materials."""
    t, tri = scene.intersector.cast(origins, directions, tmax)
    if not scene.cull.any():
        return t, tri
    start = np.zeros(len(t))
    for _ in range(64):
        hit = np.flatnonzero(tri >= 0)
        back = hit[scene.cull[scene.material_ids[tri[hit]]]
                   & (dot(scene.face_normals[tri[hit]], directions[hit]) > 0.0)]
        if not len(back):
            break
        start[back] = t[back] + step
        nt, ntri = scene.intersector.cast(origins[back] + directions[back] * start[back, None],
                                          directions[back], tmax[back] - start[back])
        t[back], tri[back] = nt + start[back], ntri
    return t, tri


def sample_texture(texture, uv):
    """Repeating bilinear lookup in display space."""
    h, w = texture.shape[:2]
    x = (uv[:, 0] % 1.0) * w - 0.5
    y = (uv[:, 1] % 1.0) * h - 0.5
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]

    def texel(ix, iy):
        return texture[iy % h, ix % w]

    low = texel(x0, y0) * (1 - fx) + texel(x0 + 1, y0) * fx
    high = texel(x0, y0 + 1) * (1 - fx) + texel(x0 + 1, y0 + 1) * fx
    return low * (1 - fy) + high * fy


def _sphere_points(count, rng, n):
    """(n, count, 3) evenly spread unit vectors, randomly turned per ray."""
    i = np.arange(count) + 0.5
    z = 1.0 - 2.0 * i / count
    r = np.sqrt(1.0 - z * z)
    phi = i * math.pi * (3.0 - math.sqrt(5.0)) + rng.random((n, 1)) * 2.0 * math.pi
    return np.stack((r * np.cos(phi), r * np.sin(phi), np.broadcast_to(z, phi.shape)), axis=2)


def _shadow(scene, settings, light, points, rng):
    """Return (diffuse factor, specular factor) for each point."""
    n = len(points)
    # Scanline keeps part of the diffuse light in shadow; ART drops the light entirely
    # and has no percent shadow (0x41c0e0).
    residual = 0.0 if settings.mode == 'ART' else 1.0 - light.darkness
    position = np.asarray(light.position, np.float64)
    toward = -normalize(np.asarray(light.direction, np.float64))

    def blocked(index, offset):
        p = points[index]
        if light.type == LIGHT_INFINITE:
            d = normalize(toward + offset)
            limit = np.full(len(p), 1e30)
        else:
            delta = position + offset - p
            limit = np.linalg.norm(delta, axis=1)
            d = delta / np.maximum(limit, 1e-20)[:, None]
        eps = settings.bias
        _, tri = scene.intersector.cast(p + d * eps, d, np.maximum(limit - eps, 0.0))
        return tri >= 0

    everyone = np.arange(n)
    if not light.soft or light.softsize <= 0.0:
        hit = blocked(everyone, np.zeros((n, 3)))
        return np.where(hit, residual, 1.0), np.where(hit, 0.0, 1.0)

    size = math.radians(light.softsize) if light.type == LIGHT_INFINITE else light.softsize
    first = max(1, int(light.min_samples))
    total = max(first, int(light.max_samples))
    offsets = _sphere_points(total, rng, n) * size
    # Spread the first samples over the whole light instead of one end of the spiral.
    order = rng.permutation(total)
    offsets = offsets[:, order]
    hits = np.zeros(n)
    count = np.full(n, float(first))
    for k in range(first):
        hits += blocked(everyone, offsets[:, k])
    mixed = np.flatnonzero((hits > 0) & (hits < first))
    for k in range(first, total):
        if len(mixed):
            hits[mixed] += blocked(mixed, offsets[mixed, k])
    count[mixed] = total
    lit = count - hits
    return (hits * residual + lit) / count, np.where(lit > 0, 1.0, 0.0)


def _light_geometry(light, points):
    """Unit vectors to the light and the falloff/cone factor."""
    n = len(points)
    if light.type == LIGHT_INFINITE:
        toward = -normalize(np.asarray(light.direction, np.float64))
        return np.broadcast_to(toward, (n, 3)), np.ones(n)
    delta = np.asarray(light.position, np.float64) - points
    d2 = dot(delta, delta)
    toward = normalize(delta)
    factor = np.ones(n)
    if light.falloff:
        # Linear in distance squared (0x563d30).
        inner2, outer2 = light.inner ** 2, light.outer ** 2
        if outer2 > inner2:
            factor = np.clip((outer2 - d2) / (outer2 - inner2), 0.0, 1.0)
        factor = np.where(d2 > outer2, 0.0, factor)
    if light.type == LIGHT_SPOT:
        cos = -dot(toward, normalize(np.asarray(light.direction, np.float64)))
        x = np.clip(light.falloff_a * cos + light.falloff_b, 0.0, 1.0)
        factor = factor * ((x * 6.0 - 15.0) * x + 10.0) * x * x * x      # 0x5641a0
    return toward, factor


def _ambient_occlusion(scene, settings, points, normals, rng):
    n, count = len(points), max(1, int(settings.ao_samples))
    # Cosine-weighted hemisphere directions about the normal.
    dirs = normalize(normals[:, None] + _sphere_points(count, rng, n) * 0.999)
    origins = np.repeat(points + normals * settings.bias, count, axis=0)
    _, tri = scene.intersector.cast(origins, dirs.reshape(-1, 3),
                                    np.full(n * count, settings.ao_distance))
    open_fraction = (tri < 0).reshape(n, count).mean(axis=1)
    return settings.ao_min + (1.0 - settings.ao_min) * open_fraction


def _surface(scene, settings, material, points, normals, view, uv, rng):
    """Light one material. Returns (body colour, specular colour, opacity)."""
    n = len(points)
    art = settings.mode == 'ART'
    diffuse = np.broadcast_to(np.asarray(material.diffuse, np.float64), (n, 3))
    ambient = diffuse if material.lock else np.broadcast_to(
        np.asarray(material.ambient, np.float64), (n, 3))
    alpha = np.full(n, float(material.alpha))
    if material.texture is not None:
        texel = sample_texture(material.texture, uv)
        diffuse = texel[:, :3]
        if material.lock:
            ambient = diffuse
        if material.use_texture_alpha:
            alpha = alpha * texel[:, 3]
    ambient = ambient * material.ka
    diffuse = diffuse * material.kd
    specular = np.asarray(material.specular, np.float64) * material.ks

    body = np.asarray(material.emissive, np.float64) * material.ke + ambient * np.asarray(
        settings.ambient, np.float64)
    if art and settings.ambient_occlusion:
        body = np.asarray(material.emissive, np.float64) * material.ke + ambient * np.asarray(
            settings.ambient, np.float64) * _ambient_occlusion(scene, settings, points,
                                                               normals, rng)[:, None]
    gloss = np.zeros((n, 3))
    reflected = 2.0 * dot(normals, view)[:, None] * normals - view

    for light in scene.lights:
        toward, factor = _light_geometry(light, points)
        if not art:
            body = body + ambient * np.asarray(light.ambient, np.float64) * factor[:, None]
        n_dot_l = dot(normals, toward)
        index = np.flatnonzero((n_dot_l > 0.0) & (factor > 0.0))
        if not len(index):
            continue
        cos = n_dot_l[index]
        lambert = cos
        if material.brilliance != 1.0:
            lambert = cos ** min(max(material.brilliance, 0.001), 10000.0)
        r_dot_l = dot(reflected[index], toward[index])
        cutoff = math.exp(-SPEC_CUTOFF / material.phong) if material.phong > 0 else 0.0
        highlight = np.where(r_dot_l > cutoff, np.maximum(r_dot_l, 0.0) ** material.phong, 0.0)
        if light.shadow and settings.shadows:
            lit_d, lit_s = _shadow(scene, settings, light, points[index], rng)
        else:
            lit_d = lit_s = np.ones(len(index))
        energy = np.asarray(light.color, np.float64) * factor[index, None]
        body[index] += diffuse[index] * energy * (lambert * lit_d)[:, None]
        if art:
            highlight = highlight * cos          # ART weights the whole BRDF by N.L (0x41c0e0)
        gloss[index] += specular * energy * (highlight * lit_s)[:, None]
    return body, gloss, alpha


def _refract(directions, normals, ior):
    """Refracted directions and a total-internal-reflection mask."""
    cos_i = -dot(directions, normals)
    entering = cos_i > 0.0
    n = np.where(entering[:, None], normals, -normals)
    cos_i = np.abs(cos_i)
    eta = np.where(entering, 1.0 / ior, ior)
    k = 1.0 - eta * eta * (1.0 - cos_i * cos_i)
    out = directions * eta[:, None] + n * (eta * cos_i - np.sqrt(np.maximum(k, 0.0)))[:, None]
    return normalize(out), k < 0.0


def fresnel_reflectance(directions, normals, ior):
    """Reflected fraction, and the refraction index ratio n_transmitted / n_incident."""
    cos_i = -dot(directions, normals)
    eta = np.where(cos_i > 0.0, ior, 1.0 / ior)
    cos_i = np.abs(cos_i)
    k = 1.0 - (1.0 - cos_i * cos_i) / (eta * eta)
    cos_t = np.sqrt(np.maximum(k, 0.0))

    def ratio(a, b):
        return np.divide(a - b, a + b, out=np.zeros_like(a), where=np.abs(a + b) > 1e-12)

    kr = 0.5 * (ratio(eta * cos_i, cos_t) ** 2 + ratio(cos_i, eta * cos_t) ** 2)
    return np.where(k < 0.0, 1.0, kr), eta


def _dielectric(scene, settings, material, points, directions, normals, outward, rng, camera,
                depth):
    """Glass without diffuse light: Fresnel reflection and transmission (0x41d550).

    Rays travelling inside are tinted by diffuse ** (distance / unit_distance).
    ``outward`` are the geometric face normals.
    """
    n = len(points)
    color = np.zeros((n, 3))
    if depth >= settings.max_depth:
        return color
    kr, eta = fresnel_reflectance(directions, normals, material.ior)
    reflected = directions - 2.0 * dot(directions, normals)[:, None] * normals
    refracted, total = _refract(directions, normals, material.ior)
    tint = np.clip(np.asarray(material.diffuse, np.float64), 0.0, 1.0)
    unit = max(material.unit_distance, 1e-9)
    for rays, weight in ((reflected, kr), (refracted, np.where(total, 0.0, (1.0 - kr) / eta ** 2))):
        index = np.flatnonzero(weight > 0.002)      # skip rays that cannot be seen
        if not len(index):
            continue
        out = rays[index]
        seen, distance = trace(scene, settings, points[index] + out * settings.bias, out,
                               np.full(len(index), 1e30), rng, camera, depth + 1,
                               return_distance=True)
        rgb = np.where(seen[:, 3:4] > 0.0, seen[:, :3], np.asarray(settings.background))
        inside = (dot(out, outward[index]) < 0.0) & np.isfinite(distance)
        length = np.where(inside, distance + settings.bias, 0.0)
        rgb = rgb * np.power(tint, (length / unit)[:, None])
        color[index] += rgb * weight[index, None]
    return color


def trace(scene, settings, origins, directions, tmax, rng, camera=None, depth=0,
          return_distance=False):
    """Premultiplied RGBA of each ray, optionally with the distance to the first hit."""
    n = len(origins)
    background = np.asarray(settings.background, np.float64)
    result = np.zeros((n, 4))
    if not settings.transparent or depth:
        result[:, :3] = background
    if not settings.transparent:
        result[:, 3] = 1.0
    t, tri = _cast_visible(scene, origins, directions, tmax, settings.bias)
    hit = np.flatnonzero(tri >= 0)
    distances = np.where(tri >= 0, t, np.inf)
    if not len(hit):
        return (result, distances) if return_distance else result
    tri, t, d = tri[hit], t[hit], directions[hit]
    points = origins[hit] + d * t[:, None]
    weights = _barycentric(scene, tri, origins[hit], d)
    normals = normalize(np.einsum("ij,ijk->ik", weights, scene.normals[tri]))
    uv = np.einsum("ij,ijk->ik", weights, scene.uvs[tri])
    # A ray tracer always looks along the ray; the option belongs to Scanline.
    if settings.mode == 'ART' or settings.local_viewer or camera is None:
        view = -d
    else:
        view = np.broadcast_to(-camera.direction, (len(hit), 3))

    for mi in np.unique(scene.material_ids[tri]):
        sel = np.flatnonzero(scene.material_ids[tri] == mi)
        material = scene.materials[mi]
        if material.bump is not None or material.normal_map is not None:
            tangent_u, tangent_v = (np.einsum("ij,ijk->ik", weights[sel], t[tri[sel]])
                                    for t in scene.tangents)
            if settings.mode == 'ART':
                tangent_v = np.einsum("ij,ijk->ik", weights[sel], scene.object_tangents[tri[sel]])
            normals[sel] = perturb_normals(material, normals[sel], tangent_u, tangent_v, uv[sel],
                                           settings.mode)
        body, gloss, alpha = _surface(scene, settings, material, points[sel], normals[sel],
                                      view[sel], uv[sel], rng)
        if material.environment is not None:
            # Added to the lit colour, looked up along the mirrored view ray (0x568630).
            nn, vv = normals[sel], view[sel]
            mirrored = normalize(2.0 * dot(nn, vv)[:, None] * nn - vv)
            texel = sample_texture(material.environment, environment_uv(mirrored))
            body = body + texel[:, :3] * material.environment_amount
        art = settings.mode == 'ART'
        refracting = art and material.art_class == 'TRANSPARENT'
        dielectric = art and material.art_class == 'DIELECTRIC'
        if dielectric:
            body, alpha = np.zeros_like(body), np.ones_like(alpha)     # highlights only
        color = body * alpha[:, None] + gloss
        coverage = alpha.copy()

        through = np.flatnonzero((alpha < 1.0))
        if len(through):
            out = d[sel[through]]
            if refracting:
                out, total_reflection = _refract(out, normals[sel[through]], material.ior)
                if total_reflection.any():
                    nn = normals[sel[through]][total_reflection]
                    dd = d[sel[through]][total_reflection]
                    out[total_reflection] = dd - 2.0 * dot(dd, nn)[:, None] * nn
            if depth < settings.max_depth:
                behind = trace(scene, settings, points[sel[through]] + out * settings.bias, out,
                               np.full(len(through), 1e30), rng, camera, depth + 1)
            else:
                behind = np.tile((*background, 1.0), (len(through), 1))
            keep = (1.0 - alpha[through])[:, None]
            # A ray that leaves a transparent film's scene shows nothing, not the background.
            if settings.transparent:
                behind = behind.copy()
                behind[behind[:, 3] == 0.0, :3] = 0.0
            color[through] += behind[:, :3] * keep
            coverage[through] += behind[:, 3] * keep[:, 0]

        if dielectric:
            color = color + _dielectric(scene, settings, material, points[sel], d[sel],
                                        normals[sel], scene.face_normals[tri[sel]], rng, camera,
                                        depth)
        elif art and material.kr > 0.0 and material.art_class != 'AUTO' and depth < settings.max_depth:
            nn, dd = normals[sel], d[sel]
            out = dd - 2.0 * dot(dd, nn)[:, None] * nn
            seen = trace(scene, settings, points[sel] + out * settings.bias, out,
                         np.full(len(sel), 1e30), rng, camera, depth + 1)
            seen_rgb = np.where(seen[:, 3:4] > 0.0, seen[:, :3], background)
            color = color + seen_rgb * material.kr

        if settings.fog > 0.0 and camera is not None:
            distance = dot(points[sel] - camera.position, camera.direction)
            span = max(settings.fog_end - settings.fog_start, 1e-6)
            f = np.clip((distance - settings.fog_start) / span, 0.0, 1.0) * settings.fog
            color = color + (np.asarray(settings.fog_color) * coverage[:, None] - color) * f[:, None]

        limit = 1e30 if art else 1.0
        result[hit[sel], :3] = np.clip(color, 0.0, limit)
        result[hit[sel], 3] = np.clip(coverage, 0.0, 1.0)
    return (result, distances) if return_distance else result


class Anim8orSampler:
    """The sample positions of Anim8or's ART camera: multi-jittered, Fast AA off.

    A transcription of 0x420d50, 0x41f3c0, 0x41f540, 0x41f060 and 0x4200d0, set up as
    the camera sampler is in 0x428ac0.
    Anim8or seeds its own generator with 1, so the positions repeat in every render.
    """
    SETS = 83

    def __init__(self, samples):
        side = max(1, int(math.sqrt(samples)))
        self.count = count = side * side
        self.state = 1
        step = np.float32(1.0) / np.float32(count)
        coarse = np.float32(1.0) / np.float32(side)

        def jitter():
            n = self._next() >> 16
            n = (n ^ (n << 13)) & 0xffffffff
            bits = ((n * n * 0x3d73 + 0xc0ae5) * n + 0xd208dd0d) & 0x7fffffff
            noise = np.float32(bits) * np.float32(9.313226e-10)
            return ((np.float32(1.0) - noise) * np.float32(0.5) + np.float32(0.5)) * step

        points = np.zeros((self.SETS * count, 2), np.float32)
        k = 0
        for _ in range(self.SETS):
            for row in range(side):
                for col in range(side):
                    for_y, for_x = jitter(), jitter()
                    points[k, 0] = for_x + np.float32(col) * coarse + np.float32(row) * step
                    points[k, 1] = for_y + np.float32(col) * step + np.float32(row) * coarse
                    k += 1

        def swap_y(a, b):
            points[a, 1], points[b, 1] = points[b, 1], points[a, 1]

        for p in range(self.SETS):
            for i in range(side):
                start = count * p + i * side
                for j in range(side):
                    swap_y(start + j, start + (self._next() >> 16) % side)
        for p in range(self.SETS):
            for i in range(side):
                start = count * p + i
                for j in range(side):
                    swap_y(start + j * side, start + ((self._next() >> 16) % side) * side)

        indices = np.tile(np.arange(count), self.SETS)
        for p in range(self.SETS):
            base = count * p
            for i in range(1, count):
                r = base + (self._next() >> 16) % (i + 1)
                indices[base + i], indices[r] = indices[r], indices[base + i]
        self.points, self.indices = points, indices

    def _next(self):
        self.state = (self.state * 0x41c64e6d + 0x3039) & 0xffffffff
        return self.state

    def pixels(self, number):
        """Positions for the next ``number`` pixels, (number, count, 2) in 0..1."""
        jumps = np.empty(number, np.int64)
        for i in range(number):         # one set is picked per pixel
            jumps[i] = ((self._next() >> 16) % self.SETS) * self.count
        index = self.indices[jumps[:, None] + np.arange(self.count)] + jumps[:, None]
        return self.points[index].astype(np.float64)


def _pixel_offsets(settings, rng, pixels):
    """ART sample positions inside each pixel, (pixels, samples, 2) in 0..1."""
    if not settings.antialias:
        return np.full((pixels, 1, 2), 0.5)
    side = max(1, int(round(math.sqrt(settings.samples))))
    count = side * side
    gy, gx = np.divmod(np.arange(count), side)
    grid = np.stack((gx, gy), axis=1).astype(np.float64)
    if settings.sampler == 'REGULAR':
        return np.broadcast_to((grid + 0.5) / side, (pixels, count, 2))
    if settings.sampler == 'RANDOM':
        return rng.random((pixels, count, 2))
    return (grid + rng.random((pixels, count, 2))) / side          # JITTERED


def _trace_positions(scene, settings, camera, xy, width, height, rng, chunk):
    """Trace pixel-space positions ``xy`` (n, 2), y up."""
    out = np.empty((len(xy), 4))
    ndc = xy / (width, height) * 2.0 - 1.0
    for start in range(0, len(xy), chunk):
        o, d, tmax = camera.rays(ndc[start:start + chunk])
        out[start:start + chunk] = trace(scene, settings, o, d, tmax, rng, camera)
    return out


def render(scene, settings, camera, width, height, progress=None, band=16, chunk=16384):
    """Render to (height, width, 4) premultiplied display values, bottom row first.

    ``progress(fraction)`` may return False to cancel; None is then returned.
    """
    image = np.zeros((height, width, 4), np.float32)
    supersampled = settings.mode == 'SCANLINE' and settings.antialias
    # One stream of positions for the whole image: rows from the bottom, then columns.
    exact = None
    if settings.mode == 'ART' and settings.antialias and settings.sampler == 'MULTIJITTERED':
        exact = Anim8orSampler(settings.samples)
    kernel = filter_kernel(settings.aa_filter) if supersampled else None
    for y0 in range(0, height, band):
        rows = min(band, height - y0)
        rng = np.random.default_rng((settings.seed, y0))
        if supersampled:
            s = SUBSAMPLES
            taps = kernel.shape[0]
            margin = (taps - s) // 2
            # Anim8or's Scanline samples at the corner of each (sub)pixel, not its centre.
            xs = np.arange(-margin, width * s + margin) / s
            ys = y0 + np.arange(-margin, rows * s + margin) / s
            grid = np.stack(np.meshgrid(xs, ys), axis=2).reshape(-1, 2)
            samples = _trace_positions(scene, settings, camera, grid, width, height, rng, chunk)
            # Anim8or filters 8-bit samples and truncates the result.
            samples = np.floor(samples * 255.0 + 1e-6).reshape(len(ys), len(xs), 4)
            total = np.zeros((rows, width, 4))
            for j in range(taps):
                line = samples[j::s][:rows]
                for i in range(taps):
                    total += kernel[j, i] * line[:, i::s][:, :width]
            half = 0.5 if settings.aa_filter == 'BOX' else 0.0    # only the box filter rounds
            image[y0:y0 + rows] = np.floor(np.clip(total + half, 0.0, 255.0) + 1e-6) / 255.0
        else:
            py, px = np.mgrid[y0:y0 + rows, 0:width]
            base = np.stack((px, py), axis=2).reshape(-1, 1, 2).astype(np.float64)
            if exact is not None:
                offsets = exact.pixels(len(base))
            elif settings.mode == 'ART':
                offsets = _pixel_offsets(settings, rng, len(base))
            else:
                # Scanline: the pixel corner. ART without anti-aliasing: the centre.
                offsets = np.full((len(base), 1, 2), 0.0 if settings.mode == 'SCANLINE' else 0.5)
            xy = (base + offsets).reshape(-1, 2)
            samples = _trace_positions(scene, settings, camera, xy, width, height, rng, chunk)
            mean = samples.reshape(rows * width, -1, 4).mean(axis=1)
            mean = np.clip(mean, 0.0, 1.0)
            if settings.mode == 'SCANLINE':
                mean = np.floor(mean * 255.0 + 1e-6) / 255.0
            image[y0:y0 + rows] = mean.reshape(rows, width, 4)
        if progress is not None and progress((y0 + rows) / height) is False:
            return None
    return image
