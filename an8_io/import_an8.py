"""Import Anim8or .an8 files into Blender."""

import math
import os

import bpy
from mathutils import Matrix, Quaternion, Vector
from bpy_extras.image_utils import load_image

from . import an8_format
from .an8_format import Chunk

DEFAULT_MATERIAL = " -- default --"
DEFAULT_RGB = (224, 224, 224)
DEFAULT_PHONG = 32.0

# Anim8or is Y-up with +Z pointing at the viewer in the front view.
# Blender is Z-up with -Y pointing at the viewer in the front view.


def vec_a2b(p, scale=1.0):
    return (p[0] * scale, -p[2] * scale, p[1] * scale)


def quat_a2b(q):
    x, y, z, w = q
    return Quaternion((w, x, -z, y))


def srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def rgb_chunk_to_linear(chunk, default=DEFAULT_RGB):
    vals = chunk.values if chunk is not None and len(chunk.values) >= 3 else default
    return tuple(srgb_to_linear(max(0.0, min(255.0, float(v))) / 255.0) for v in vals[:3])


def _float(v, default=0.0):
    return float(v) if isinstance(v, (int, float)) else default


# ---------------------------------------------------------------------------
# Primitive generators (output is already in Blender axes, object-local)
# Each returns (verts, faces, face_uvs) where face_uvs[i] has one UV per corner.
# ---------------------------------------------------------------------------

def gen_cube(size, div):
    sx, sy, sz = size
    dx, dy, dz = div
    dims = (sx, sy, sz)
    counts = (dx, dy, dz)
    vert_index = {}
    verts = []
    faces = []
    uvs = []

    def vid(g):
        i = vert_index.get(g)
        if i is None:
            i = vert_index[g] = len(verts)
            verts.append(tuple((g[k] / counts[k] - 0.5) * dims[k] for k in range(3)))
        return i

    # (normal axis, side, u axis, v axis) with u x v == outward normal.
    sides = ((0, 1, 1, 2), (0, 0, 2, 1), (1, 1, 2, 0), (1, 0, 0, 2), (2, 1, 0, 1), (2, 0, 1, 0))
    for n, side, ua, va in sides:
        for a in range(counts[ua]):
            for b in range(counts[va]):
                corner = []
                corner_uv = []
                for da, db in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    g = [0, 0, 0]
                    g[n] = counts[n] if side else 0
                    g[ua] = a + da
                    g[va] = b + db
                    corner.append(vid(tuple(g)))
                    corner_uv.append(((a + da) / counts[ua], (b + db) / counts[va]))
                faces.append(corner)
                uvs.append(corner_uv)
    return verts, faces, uvs


def gen_cylinder(length, d_start, d_end, longitude, latitude, cap_start, cap_end):
    verts = []
    faces = []
    uvs = []
    rows = []
    for k in range(latitude + 1):
        t = k / latitude
        r = (d_end * t + d_start * (1.0 - t)) / 2.0
        z = t * length
        if r <= 0.0:
            verts.append((0.0, 0.0, z))
            rows.append([len(verts) - 1] * longitude)
            continue
        row = []
        for i in range(longitude):
            a = i * 2.0 * math.pi / longitude
            verts.append((math.cos(a) * r, math.sin(a) * r, z))
            row.append(len(verts) - 1)
        rows.append(row)

    for k in range(latitude):
        for i in range(longitude):
            j = (i + 1) % longitude
            quad = [rows[k][i], rows[k][j], rows[k + 1][j], rows[k + 1][i]]
            quv = [(i / longitude, k / latitude), ((i + 1) / longitude, k / latitude),
                   ((i + 1) / longitude, (k + 1) / latitude), (i / longitude, (k + 1) / latitude)]
            # Drop the collapsed corner of cone tips.
            keep = [n for n in range(4) if quad[n] != quad[(n + 1) % 4]]
            if len(keep) < 3:
                continue
            faces.append([quad[n] for n in keep])
            uvs.append([quv[n] for n in keep])

    def cap(row, reverse):
        if len(set(row)) < 3:
            return
        idx = list(row)
        uv = [(0.5 + 0.5 * math.cos(i * 2 * math.pi / longitude),
               0.5 + 0.5 * math.sin(i * 2 * math.pi / longitude)) for i in range(longitude)]
        if reverse:
            idx.reverse()
            uv.reverse()
        faces.append(idx)
        uvs.append(uv)

    if cap_start:
        cap(rows[0], True)
    if cap_end:
        cap(rows[-1], False)
    return verts, faces, uvs


def gen_uv_sphere(diameter, longitude, latitude):
    r = diameter / 2.0
    verts = [(0.0, 0.0, -r)]
    rows = [[0] * longitude]
    for k in range(1, latitude):
        phi = -math.pi / 2 + k * math.pi / latitude
        row = []
        for i in range(longitude):
            a = i * 2.0 * math.pi / longitude
            verts.append((r * math.cos(phi) * math.cos(a), r * math.cos(phi) * math.sin(a), r * math.sin(phi)))
            row.append(len(verts) - 1)
        rows.append(row)
    verts.append((0.0, 0.0, r))
    rows.append([len(verts) - 1] * longitude)

    faces = []
    uvs = []
    for k in range(latitude):
        for i in range(longitude):
            j = (i + 1) % longitude
            v0, v1 = k / latitude, (k + 1) / latitude
            u0, u1 = i / longitude, (i + 1) / longitude
            if k == 0:
                faces.append([rows[0][i], rows[1][j], rows[1][i]])
                uvs.append([((u0 + u1) / 2, v0), (u1, v1), (u0, v1)])
            elif k == latitude - 1:
                faces.append([rows[k][i], rows[k][j], rows[k + 1][i]])
                uvs.append([(u0, v0), (u1, v0), ((u0 + u1) / 2, v1)])
            else:
                # Start at the native quad diagonal without changing the winding.
                faces.append([rows[k][j], rows[k + 1][j], rows[k + 1][i], rows[k][i]])
                uvs.append([(u1, v0), (u1, v1), (u0, v1), (u0, v0)])
    return verts, faces, uvs


def gen_geodesic_sphere(diameter, n):
    """Octahedron with each edge split into ``n`` segments, projected onto a sphere."""
    r = diameter / 2.0
    verts = []
    index = {}

    def vid(p):
        key = tuple(round(c, 6) for c in p)
        i = index.get(key)
        if i is None:
            v = Vector(p).normalized() * r
            i = index[key] = len(verts)
            verts.append(tuple(v))
        return i

    faces = []
    for sx in (1, -1):
        for sy in (1, -1):
            for sz in (1, -1):
                a = Vector((sx, 0, 0))
                b = Vector((0, sy, 0))
                c = Vector((0, 0, sz))
                if sx * sy * sz < 0:
                    a, b = b, a

                def pt(i, j):
                    return a + (b - a) * (i / n) + (c - a) * (j / n)

                for i in range(n):
                    for j in range(n - i):
                        faces.append([vid(pt(i, j)), vid(pt(i + 1, j)), vid(pt(i, j + 1))])
                        if i + j < n - 1:
                            faces.append([vid(pt(i + 1, j)), vid(pt(i + 1, j + 1)), vid(pt(i, j + 1))])
    return verts, faces, None


# ---------------------------------------------------------------------------
# Importer
# ---------------------------------------------------------------------------

class An8Importer:
    def __init__(self, context, filepath, global_scale=1.0, import_primitives=True,
                 import_materials=True, use_smooth_angle=True, import_scenes=True, import_figures=True,
                 report=None):
        self.context = context
        self.import_scenes = import_scenes
        self.import_figures = import_figures
        self.filepath = filepath
        self.dirname = os.path.dirname(filepath)
        self.scale = global_scale
        self.import_primitives = import_primitives
        self.import_materials = import_materials
        self.use_smooth_angle = use_smooth_angle
        self.report = report or (lambda level, msg: print(msg))

        self.texture_defs = {}      # texture name -> (file path, invert)
        self.global_materials = {}  # material name -> Chunk
        self.material_cache = {}    # (scope, name) -> bpy material
        self.image_cache = {}
        self.skipped = {}
        self.created_objects = []

    # -- entry point -------------------------------------------------------

    def run(self):
        root = an8_format.parse_file(self.filepath)

        for tex in root.get_all("texture"):
            files = tex.get_all("file")
            path = files[0].values[0] if files and files[0].values else None
            self.texture_defs[tex.label] = (path, tex.get("invert") is not None)
        for mat in root.get_all("material"):
            self.global_materials[mat.label] = mat

        objects = root.get_all("object")
        if not objects:
            self.report({'WARNING'}, "No objects found in %s" % os.path.basename(self.filepath))

        scene_coll = self.context.view_layer.active_layer_collection.collection
        multiple = len(objects) > 1
        file_coll = None
        if multiple:
            file_coll = bpy.data.collections.new(os.path.splitext(os.path.basename(self.filepath))[0])
            scene_coll.children.link(file_coll)

        object_collections = {}
        object_components = {}
        for obj_chunk in objects:
            coll = bpy.data.collections.new(obj_chunk.label or "object")
            (file_coll or scene_coll).children.link(coll)
            object_collections.setdefault(obj_chunk.label, coll)
            local_mats = {m.label: m for m in obj_chunk.get_all("material")}
            registry = object_components.setdefault(obj_chunk.label, [])
            self._import_components(obj_chunk, coll, None, coll.name, local_mats, registry)

        figures = {}
        sequences = {}
        figure_chunks = root.get_all("figure")
        if figure_chunks and self.import_figures:
            from .import_figure import FigureImporter
            fig_importer = FigureImporter(self, object_collections, object_components)
            figures = fig_importer.run(figure_chunks, file_coll or scene_coll)
            sequences = fig_importer.import_sequences(root.get_all("sequence"))

        scenes = root.get_all("scene")
        if scenes and self.import_scenes:
            from .import_scene import SceneImporter
            SceneImporter(self, object_collections, figures, sequences).run(scenes, root)

        skipped_kinds = () if self.import_figures else ("figure", "sequence")
        if not self.import_scenes:
            skipped_kinds += ("scene",)
        for kind in skipped_kinds:
            n = len(root.get_all(kind))
            if n:
                self.skipped[kind] = self.skipped.get(kind, 0) + n

        if self.skipped:
            parts = ", ".join("%d %s" % (n, k) for k, n in sorted(self.skipped.items()))
            self.report({'WARNING'}, "Skipped unsupported data: " + parts)

        view_layer = self.context.view_layer
        for ob in view_layer.objects:
            ob.select_set(False)
        for ob in self.created_objects:
            if ob.name in view_layer.objects:
                ob.select_set(True)
        if self.created_objects and self.created_objects[0].name in view_layer.objects:
            view_layer.objects.active = self.created_objects[0]
        return self.created_objects

    # -- components --------------------------------------------------------

    def _import_components(self, chunk, coll, parent, scope, local_mats, registry=None):
        """Create objects for the components of ``chunk``; ``registry`` collects (chunk, object)."""
        for c in chunk.children:
            name = c.label or c.name
            ob = None
            if c.name in ("mesh", "subdivision"):
                me = self._mesh_from_chunk(c, name, scope, local_mats)
                ob = bpy.data.objects.new(name, me)
                if c.name == "subdivision":
                    mod = ob.modifiers.new("Subdivision", 'SUBSURF')
                    working = int(_float(c.value("working"), 1))
                    divisions = c.value("divisions")
                    mod.levels = max(0, working)
                    mod.render_levels = max(0, int(_float(divisions, working)))
            elif c.name in ("cube", "sphere", "cylinder"):
                if not self.import_primitives:
                    self.skipped[c.name] = self.skipped.get(c.name, 0) + 1
                    continue
                me = self._primitive_from_chunk(c, name, scope, local_mats)
                ob = bpy.data.objects.new(name, me)
            elif c.name == "group":
                ob = bpy.data.objects.new(name, None)
                ob.empty_display_type = 'PLAIN_AXES'
                ob.empty_display_size = max(self.scale, 1e-4)
            elif c.name in ("pathcom", "textcom", "modifier", "image"):
                self.skipped[c.name] = self.skipped.get(c.name, 0) + 1
                continue
            elif c.name == "morphtarget":
                continue  # only names the targets; the offsets live in the meshes
            else:
                continue

            coll.objects.link(ob)
            ob.parent = parent
            self._apply_base(ob, c.get("base"))
            if c.name in ("mesh", "subdivision"):
                self._add_morphs(ob, c)
            self.created_objects.append(ob)
            if registry is not None:
                registry.append((c, ob))

            if c.name == "group":
                self._import_components(c, coll, ob, scope, local_mats, registry)

    def _apply_base(self, ob, base):
        loc = Vector((0.0, 0.0, 0.0))
        rot = Quaternion()
        if base is not None:
            origin = base.value("origin")
            if isinstance(origin, tuple) and len(origin) >= 3:
                loc = Vector(vec_a2b(origin, self.scale))
            orient = base.value("orientation")
            if isinstance(orient, tuple) and len(orient) >= 4:
                rot = quat_a2b(orient)
                rot.normalize()
        ob.matrix_basis = Matrix.Translation(loc) @ rot.to_matrix().to_4x4()

    # -- mesh data ---------------------------------------------------------

    def _component_materials(self, c, scope, local_mats):
        names = []
        ml = c.get("materiallist")
        if ml is not None:
            names = [m.values[0] for m in ml.get_all("materialname") if m.values]
        if not names:
            default = c.get("material")
            names = [default.label if default is not None and default.label else DEFAULT_MATERIAL]
        if not self.import_materials:
            return names, []
        return names, [self._get_material(n, scope, local_mats) for n in names]

    def _add_morphs(self, ob, c):
        """Anim8or morph targets are per-point offsets, i.e. relative shape keys."""
        me = ob.data
        n = len(me.vertices)
        for morph in c.get_all("morphoffsets"):
            values = morph.values
            if not values or not isinstance(values[0], str):
                continue
            offsets = {}
            for i in range(1, len(values) - 1, 2):
                idx, off = values[i], values[i + 1]
                if isinstance(idx, int) and 0 <= idx < n and isinstance(off, tuple) and len(off) >= 3:
                    offsets[idx] = vec_a2b(off, self.scale)
            if me.shape_keys is None:
                ob.shape_key_add(name="Basis", from_mix=False)
            key = ob.shape_key_add(name=values[0], from_mix=False)
            key.slider_min, key.slider_max = -10.0, 10.0
            key.value = 0.0
            for idx, off in offsets.items():
                co = key.data[idx].co
                key.data[idx].co = (co[0] + off[0], co[1] + off[1], co[2] + off[2])

    def _mesh_from_chunk(self, c, name, scope, local_mats):
        s = self.scale
        pts_chunk = c.get("points")
        points = [vec_a2b(p, s) for p in (pts_chunk.values if pts_chunk else ()) if isinstance(p, tuple) and len(p) >= 3]
        tc_chunk = c.get("texcoords")
        texcoords = [p for p in (tc_chunk.values if tc_chunk else ()) if isinstance(p, tuple) and len(p) >= 2]
        mat_names, mats = self._component_materials(c, scope, local_mats)

        faces = []
        face_uvs = []
        mat_idx = []
        any_uv = False
        npts = len(points)
        ntc = len(texcoords)
        fv = c.get("faces").values if c.get("faces") else []
        i = 0
        while i + 4 < len(fv):
            _n, flags, matno, _flat, data = fv[i:i + 5]
            i += 5
            if not isinstance(data, tuple) or not isinstance(flags, int):
                continue
            has_normals = bool(flags & 2)
            has_tex = bool(flags & 4)
            idx = []
            uv = []
            ok = True
            for pd in data:
                if not isinstance(pd, tuple) or not pd:
                    ok = False
                    break
                p = pd[0]
                if not isinstance(p, int) or p < 0 or p >= npts:
                    ok = False
                    break
                idx.append(p)
                t = None
                if has_tex:
                    ti = 2 if has_normals else 1
                    if len(pd) > ti and isinstance(pd[ti], int) and 0 <= pd[ti] < ntc:
                        t = texcoords[pd[ti]]
                if t is not None:
                    any_uv = True
                    uv.append((float(t[0]), float(t[1])))
                else:
                    uv.append((0.0, 0.0))
            if not ok or len(idx) < 3:
                continue
            # Keep the first corner when reversing the winding so the quad diagonal is preserved.
            idx[1:] = reversed(idx[1:])
            uv[1:] = reversed(uv[1:])
            faces.append(idx)
            face_uvs.append(uv)
            mat_idx.append(matno if isinstance(matno, int) and 0 <= matno < len(mat_names) else 0)

        edges = c.get("edges")
        edge_flags = []
        if edges is not None:
            for e in edges.values:
                if isinstance(e, tuple) and len(e) >= 3 and all(isinstance(x, int) for x in e[:3]):
                    edge_flags.append(e[:3])

        return self._build_mesh(name, points, faces, face_uvs if any_uv else None, mat_idx, mats,
                                _float(c.value("smoothangle"), 45.0), edge_flags)

    def _primitive_from_chunk(self, c, name, scope, local_mats):
        s = self.scale
        use_radial_normals = False
        if c.name == "cube":
            sc = c.value("scale")
            sc = sc if isinstance(sc, tuple) and len(sc) >= 3 else (10, 10, 10)
            dv = c.value("divisions")
            dv = dv if isinstance(dv, tuple) and len(dv) >= 3 else (1, 1, 1)
            dv = [max(1, min(100, int(x))) for x in dv]
            # Anim8or (x, y, z) -> Blender (x, z, y) for sizes.
            verts, faces, uvs = gen_cube((max(0.0, sc[0]) * s, max(0.0, sc[2]) * s, max(0.0, sc[1]) * s),
                                         (dv[0], dv[2], dv[1]))
        elif c.name == "sphere":
            d = max(0.0, _float(c.value("diameter"), 10.0)) * s
            geo = int(_float(c.value("geodesic"), 0))
            if geo > 0:
                verts, faces, uvs = gen_geodesic_sphere(d, min(geo, 32))
            else:
                ll = c.value("longlat")
                ll = ll if isinstance(ll, tuple) and len(ll) >= 2 else (12, 8)
                verts, faces, uvs = gen_uv_sphere(d, max(3, min(int(ll[0]), 100)), max(2, min(int(ll[1]), 100)))
                use_radial_normals = self.use_smooth_angle and d > 0.0
        else:
            length = max(0.0, _float(c.value("length"), 1.0)) * s
            d0_raw = max(0.0, _float(c.value("diameter"), 1.0))
            d0 = d0_raw * s
            d1 = max(0.0, _float(c.value("topdiameter"), d0_raw)) * s
            ll = c.value("longlat")
            ll = ll if isinstance(ll, tuple) and len(ll) >= 2 else (12, 8)
            verts, faces, uvs = gen_cylinder(length, d0, d1, max(3, min(int(ll[0]), 100)),
                                             max(1, min(int(ll[1]), 100)),
                                             c.get("capstart") is not None, c.get("capend") is not None)

        _, mats = self._component_materials(c, scope, local_mats)
        mesh = self._build_mesh(name, verts, faces, uvs, [0] * len(faces), mats, 45.0, [])
        if use_radial_normals:
            mesh.normals_split_custom_set_from_vertices([Vector(v).normalized() for v in verts])
        return mesh

    def _build_mesh(self, name, verts, faces, face_uvs, mat_idx, mats, smooth_angle, edge_flags):
        me = bpy.data.meshes.new(name)
        me.from_pydata(verts, [], faces)
        for m in mats:
            me.materials.append(m)
        if faces:
            me.polygons.foreach_set("material_index", mat_idx)
            if face_uvs is not None:
                flat = [c for uv in face_uvs for co in uv for c in co]
                layer = me.uv_layers.new(name="UVMap")
                layer.data.foreach_set("uv", flat)
        me.validate(clean_customdata=False)
        me.update()

        if self.use_smooth_angle and me.polygons:
            if smooth_angle > 0.0:
                me.shade_smooth()
                if smooth_angle < 180.0:
                    me.set_sharp_from_angle(angle=math.radians(smooth_angle))
                # Anim8or re-evaluates the smoothing angle on the deformed (morphed) shape.
                me["an8_smoothangle"] = float(smooth_angle)
            else:
                me.shade_flat()

        if edge_flags and me.edges:
            lookup = {tuple(sorted(e.vertices)): e.index for e in me.edges}
            sharp_ids = []
            creases = []
            for a, b, sharpness in edge_flags:
                ei = lookup.get((min(a, b), max(a, b)))
                if ei is None:
                    continue
                if sharpness < 0:
                    sharp_ids.append(ei)
                elif sharpness > 0:
                    # Blender/OpenSubdiv sharpness is 10 * crease^2.
                    creases.append((ei, min(1.0, math.sqrt(sharpness / 10.0))))
            if sharp_ids:
                attr = me.attributes.get("sharp_edge") or me.attributes.new("sharp_edge", 'BOOLEAN', 'EDGE')
                own = me.attributes.new("an8_sharp_edge", 'BOOLEAN', 'EDGE')
                for ei in sharp_ids:
                    attr.data[ei].value = True
                    own.data[ei].value = True
            if creases:
                attr = me.attributes.get("crease_edge") or me.attributes.new("crease_edge", 'FLOAT', 'EDGE')
                for ei, v in creases:
                    attr.data[ei].value = v
        return me

    # -- materials ---------------------------------------------------------

    def _get_material(self, name, scope, local_mats):
        if name in local_mats:
            key = (scope, name)
            chunk = local_mats[name]
        else:
            key = ("", name)
            chunk = self.global_materials.get(name)
        mat = self.material_cache.get(key)
        if mat is None:
            mat = self.material_cache[key] = self._build_material(name, chunk)
        return mat

    def _image(self, tex_name):
        if tex_name in self.image_cache:
            return self.image_cache[tex_name]
        path, invert = self.texture_defs.get(tex_name, (None, False))
        img = None
        if path:
            # Paths are often absolute paths from another machine; also look next to the .an8.
            img = load_image(path, dirname=self.dirname, check_existing=True)
            if img is None:
                local = os.path.join(self.dirname, os.path.basename(path.replace("\\", "/")))
                img = load_image(local, check_existing=True)
            if img is None:
                self.report({'WARNING'}, "Texture not found: %s" % path)
                img = load_image(path, place_holder=True, check_existing=True)
        self.image_cache[tex_name] = (img, invert)
        return img, invert

    def _build_material(self, name, chunk):
        mat = bpy.data.materials.new(name)
        self._store_art_class(mat, chunk)
        if bpy.app.version < (5, 0, 0):
            mat.use_nodes = True
        nt = mat.node_tree
        nodes = nt.nodes
        links = nt.links
        nodes.clear()
        out = nodes.new("ShaderNodeOutputMaterial")
        out.location = (400, 0)
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.location = (0, 0)
        links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

        surf = chunk.get("surface") if chunk is not None else None
        diffuse = surf.get("diffuse") if surf is not None else None
        rgb = surf.get("rgb") if surf is not None else None
        if diffuse is not None:
            rgb = diffuse.get("rgb")
        color = rgb_chunk_to_linear(rgb)
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
        mat.diffuse_color = (*color, 1.0)

        specular = surf.get("specular") if surf is not None else None
        spec_factor = 0.2 if surf is None else 0.0
        if specular is not None:
            spec_factor = _float(specular.value("factor"), 0.2)
        bsdf.inputs["Specular IOR Level"].default_value = max(0.0, min(1.0, spec_factor * 2.5))
        phong = max(0.0, _float(surf.value("phongsize"), DEFAULT_PHONG)) if surf is not None else DEFAULT_PHONG
        roughness = max(0.0, min(1.0, math.sqrt(2.0 / (phong + 2.0))))
        bsdf.inputs["Roughness"].default_value = roughness
        mat.roughness = roughness
        if surf is None:
            self._store_anim8or_settings(mat, None, {})
            return mat

        emissive = surf.get("emissive")
        if emissive is not None:
            factor = _float(emissive.value("factor"), 0.0)
            if factor > 0.0:
                bsdf.inputs["Emission Color"].default_value = (*rgb_chunk_to_linear(emissive.get("rgb"), (0, 0, 0)), 1.0)
                bsdf.inputs["Emission Strength"].default_value = factor

        alpha = surf.value("alpha")
        if isinstance(alpha, (int, float)) and alpha < 255:
            a = max(0.0, min(1.0, alpha / 255.0))
            bsdf.inputs["Alpha"].default_value = a
            mat.diffuse_color[3] = a
            self._set_blended(mat)

        # Color textures may be given in the color chunk or in <map> chunks.
        tex_slots = {}
        for kind in ("diffuse", "emissive"):
            ch = surf.get(kind)
            if ch is not None and ch.value("texturename"):
                tex_slots[kind] = (ch.value("texturename"), ch.get("textureparams"))
        for m in surf.get_all("map"):
            kind = m.value("kind")
            if kind and m.value("texturename"):
                tex_slots[kind] = (m.value("texturename"), m.get("textureparams"))

        y = 300
        for kind, (tex_name, params) in tex_slots.items():
            if kind not in ("diffuse", "emissive", "transparency", "bumpmap"):
                continue
            img, invert = self._image(tex_name)
            if img is None:
                continue
            tex = nodes.new("ShaderNodeTexImage")
            tex.image = img
            tex.label = kind
            tex.location = (-500, y)
            if invert:
                uvnode = nodes.new("ShaderNodeTexCoord")
                uvnode.location = (-1000, y)
                mapping = nodes.new("ShaderNodeMapping")
                mapping.location = (-800, y)
                mapping.inputs["Location"].default_value[1] = 1.0
                mapping.inputs["Scale"].default_value[1] = -1.0
                links.new(uvnode.outputs["UV"], mapping.inputs["Vector"])
                links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
            y -= 300

            if kind == "diffuse":
                blend = params.value("blendmode") if params is not None else None
                alphamode = params.value("alphamode") if params is not None else None
                if blend in ("darken", "lighten"):
                    mix = nodes.new("ShaderNodeMix")
                    mix.data_type = 'RGBA'
                    mix.blend_type = 'MULTIPLY' if blend == "darken" else 'ADD'
                    mix.location = (-250, 300)
                    mix.inputs["Factor"].default_value = 1.0
                    mix.inputs[6].default_value = (*color, 1.0)
                    links.new(tex.outputs["Color"], mix.inputs[7])
                    links.new(mix.outputs[2], bsdf.inputs["Base Color"])
                else:
                    links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
                if alphamode == "final":
                    links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
                    self._set_blended(mat)
            elif kind == "emissive":
                links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
                bsdf.inputs["Emission Strength"].default_value = 1.0
            elif kind == "transparency":
                links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
                self._set_blended(mat)
            elif kind == "bumpmap":
                tex.image.colorspace_settings.is_data = True
                bump = nodes.new("ShaderNodeBump")
                bump.location = (-250, -300)
                percent = params.value("percent") if params is not None else None
                strength = _float(percent, 100.0) / 100.0
                bump.inputs["Strength"].default_value = abs(strength)
                bump.invert = strength < 0
                links.new(tex.outputs["Color"], bump.inputs["Height"])
                links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        self._store_anim8or_settings(mat, surf, tex_slots)
        return mat

    def _store_art_class(self, mat, chunk):
        """Read the material attributes that select an ART material (dielectric only so far)."""
        s = getattr(mat, "anim8or", None)
        if chunk is None or s is None or not hasattr(s, "unit_distance"):
            return
        # attribute { "name" type value }
        attributes = {a.values[0]: a.values[2] for a in chunk.get_all("attribute")
                      if len(a.values) >= 3}
        if attributes.get("class") != "dielectric":
            return
        s.art_class = 'DIELECTRIC'
        # Anim8or limits IOR to 1..3 and Unit Distance to 0.001..10000.
        s.ior = min(max(_float(attributes.get("IOR"), 1.3), 1.0), 3.0)
        unit = min(max(_float(attributes.get("UnitDistance"), 10.0), 0.001), 10000.0)
        s.unit_distance = unit * self.scale

    def _store_anim8or_settings(self, mat, surf, tex_slots):
        """Keep the exact Anim8or surface values when the Anim8or Render Engine extension is installed."""
        s = getattr(mat, "anim8or", None)
        if s is None or not hasattr(s, "use_settings"):
            return
        if surf is None:
            s.ambient_color = s.diffuse_color = tuple(channel / 255 for channel in DEFAULT_RGB)
            s.phong_size = DEFAULT_PHONG
            s.use_settings = True
            return

        def color(kind, color_attr, factor_attr, default_factor):
            ch = surf.get(kind)
            if kind == "ambient" and ch is None:
                ch = surf.get("ambiant")
            if ch is None:
                return False
            rgb = ch.get("rgb")
            if rgb is not None and len(rgb.values) >= 3:
                setattr(s, color_attr, tuple(max(0.0, min(255.0, float(v))) / 255.0 for v in rgb.values[:3]))
            setattr(s, factor_attr, _float(ch.value("factor"), default_factor))
            return True

        has_ambient = color("ambient", "ambient_color", "ambient_factor", 0.3)
        if not has_ambient:
            s.ambient_factor = 0.0      # omitted means zero, as for the other components
        if not color("diffuse", "diffuse_color", "diffuse_factor", 0.7):
            # Anim8or omits zero-factor components; keep the surface color for the ambient lock.
            s.diffuse_factor = 0.0
            legacy = surf.get("rgb")
            if has_ambient:
                s.diffuse_color = tuple(s.ambient_color)
            elif legacy is not None and len(legacy.values) >= 3:
                s.diffuse_color = tuple(max(0.0, min(255.0, float(v))) / 255.0 for v in legacy.values[:3])
        if not color("specular", "specular_color", "specular_factor", 0.2):
            s.specular_factor = 0.0
        color("emissive", "emissive_color", "emissive_factor", 0.0)
        s.lock_ambient_diffuse = (surf.get("lockambientdiffuse") is not None
                                  or surf.get("lockambiantdiffuse") is not None or not has_ambient)
        s.phong_size = max(0.0, _float(surf.value("phongsize"), DEFAULT_PHONG))
        s.brilliance = min(10000.0, max(0.0001, _float(surf.value("brilliance"), 1.0)))
        alpha = surf.value("alpha")
        s.alpha = max(0.0, min(1.0, alpha / 255.0)) if isinstance(alpha, (int, float)) else 1.0
        diffuse_tex = tex_slots.get("diffuse")
        if diffuse_tex is not None:
            img, _invert = self._image(diffuse_tex[0])
            s.diffuse_texture = img
            params = diffuse_tex[1]
            s.use_texture_alpha = params is not None and params.value("alphamode") == "final"
        if "transparency" in tex_slots and s.diffuse_texture is not None:
            s.use_texture_alpha = True
        for kind, prefix in (("environment", "environment"), ("bumpmap", "bump"),
                             ("normalmap", "normal")):
            if kind not in tex_slots or not hasattr(s, prefix + "_texture"):
                continue
            tex_name, params = tex_slots[kind]
            img, invert = self._image(tex_name)
            if img is None:
                continue
            if prefix != "environment":
                img.colorspace_settings.is_data = True
            setattr(s, prefix + "_texture", img)
            setattr(s, "flip_" + prefix, invert)
            percent = params.value("percent") if params is not None else None
            amount = _float(percent, 100.0) / 100.0
            if prefix == "bump":
                s.bump_strength = max(-1.0, min(1.0, amount))
            elif prefix == "environment":
                s.environment_amount = max(0.0, min(1.0, amount))
        s.use_settings = True

    @staticmethod
    def _set_blended(mat):
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = 'BLENDED'
        else:
            mat.blend_method = 'BLEND'


def load(context, filepath, report=None, **options):
    importer = An8Importer(context, filepath, report=report, **options)
    return importer.run()
