"""Export Blender scenes to Anim8or .an8 files."""

import os
import shutil

import bpy

from . import an8_format
from .an8_format import Ident, Writer, fmt_value
from .import_an8 import DEFAULT_MATERIAL

MESH_LIKE = {'MESH', 'CURVE', 'SURFACE', 'META', 'FONT'}


def vec_b2a(v, inv_scale):
    return (v[0] * inv_scale, v[2] * inv_scale, -v[1] * inv_scale)


def quat_b2a(q):
    return (q.x, q.z, -q.y, q.w)


def linear_to_srgb(c):
    c = max(0.0, min(1.0, c))
    return c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1.0 / 2.4) - 0.055


def to_rgb255(color):
    return tuple(int(round(linear_to_srgb(c) * 255)) for c in color[:3])


# ---------------------------------------------------------------------------
# Material extraction
# ---------------------------------------------------------------------------

def _find_upstream_image(socket, depth=0):
    """Return the first Image Texture node feeding ``socket`` (looking through other nodes)."""
    if socket is None or not socket.is_linked or depth > 8:
        return None
    node = socket.links[0].from_node
    if node.type == 'TEX_IMAGE':
        return node
    for inp in node.inputs:
        found = _find_upstream_image(inp, depth + 1)
        if found is not None:
            return found
    return None


def _principled(mat):
    if mat is None or mat.node_tree is None:
        return None
    nodes = mat.node_tree.nodes
    out = next((n for n in nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output), None)
    if out is not None and out.inputs["Surface"].is_linked:
        node = out.inputs["Surface"].links[0].from_node
        if node.type == 'BSDF_PRINCIPLED':
            return node
    return next((n for n in nodes if n.type == 'BSDF_PRINCIPLED'), None)


def _input(node, name, default):
    sock = node.inputs.get(name) if node is not None else None
    if sock is None or not hasattr(sock, "default_value"):
        return default
    return sock.default_value


class MaterialInfo:
    def __init__(self, mat):
        self.name = mat.name
        self.color = tuple(mat.diffuse_color[:3])
        self.alpha = mat.diffuse_color[3]
        self.roughness = mat.roughness
        self.specular = 0.5
        self.emission = (0.0, 0.0, 0.0)
        self.emission_strength = 0.0
        self.diffuse_image = None
        self.diffuse_alpha_final = False
        self.alpha_image = None
        self.emission_image = None
        self.bump_image = None
        self.bump_strength = 1.0

        bsdf = _principled(mat)
        if bsdf is None:
            return
        self.color = tuple(_input(bsdf, "Base Color", (*self.color, 1.0))[:3])
        self.alpha = _input(bsdf, "Alpha", 1.0)
        self.roughness = _input(bsdf, "Roughness", 0.5)
        self.specular = _input(bsdf, "Specular IOR Level", 0.5)
        self.emission = tuple(_input(bsdf, "Emission Color", (0, 0, 0, 1))[:3])
        self.emission_strength = _input(bsdf, "Emission Strength", 0.0)

        tex = _find_upstream_image(bsdf.inputs.get("Base Color"))
        if tex is not None and tex.image is not None:
            self.diffuse_image = tex.image
        alpha_tex = _find_upstream_image(bsdf.inputs.get("Alpha"))
        if alpha_tex is not None and alpha_tex.image is not None:
            if tex is not None and alpha_tex.image == tex.image:
                self.diffuse_alpha_final = True
            else:
                self.alpha_image = alpha_tex.image
        em_tex = _find_upstream_image(bsdf.inputs.get("Emission Color"))
        if em_tex is not None and em_tex.image is not None:
            self.emission_image = em_tex.image
            self.emission_strength = max(self.emission_strength, 1.0)
        normal = bsdf.inputs.get("Normal")
        if normal is not None and normal.is_linked:
            bump = normal.links[0].from_node
            if bump.type == 'BUMP':
                bump_tex = _find_upstream_image(bump.inputs.get("Height"))
                if bump_tex is not None and bump_tex.image is not None:
                    self.bump_image = bump_tex.image
                    strength = _input(bump, "Strength", 1.0)
                    self.bump_strength = -strength if bump.invert else strength


# ---------------------------------------------------------------------------
# Exporter
# ---------------------------------------------------------------------------

class An8Exporter:
    def __init__(self, context, filepath, global_scale=1.0, use_selection=False,
                 use_visible=True, apply_modifiers=True, object_mode='SINGLE',
                 object_name="object01", copy_textures=False, report=None):
        self.context = context
        self.filepath = filepath
        self.inv_scale = 1.0 / global_scale if global_scale else 1.0
        self.use_selection = use_selection
        self.use_visible = use_visible
        self.apply_modifiers = apply_modifiers
        self.object_mode = object_mode
        self.object_name = object_name or "object01"
        self.copy_textures = copy_textures
        self.report = report or (lambda level, msg: print(msg))
        self.textures = {}  # image -> texture name

    def _objects(self):
        if self.use_selection:
            objs = self.context.selected_objects
        else:
            objs = self.context.view_layer.objects
        result = [o for o in objs if o.type in MESH_LIKE]
        if self.use_visible:
            result = [o for o in result if o.visible_get()]
        return sorted(result, key=lambda o: o.name)

    def _texture_name(self, image):
        name = self.textures.get(image)
        if name is None:
            name = os.path.splitext(image.name)[0] or "texture"
            used = set(self.textures.values())
            base, n = name, 1
            while name in used:
                n += 1
                name = "%s_%d" % (base, n)
            self.textures[image] = name
        return name

    def _texture_path(self, image):
        """Absolute path of the texture file, copying/saving it next to the .an8 if needed."""
        src = bpy.path.abspath(image.filepath_raw or image.filepath, library=image.library)
        src = os.path.normpath(src) if src else ""
        exists = bool(src) and os.path.isfile(src)
        if exists and not self.copy_textures:
            return src

        out_dir = os.path.dirname(os.path.abspath(self.filepath))
        try:
            if exists:
                dest = os.path.join(out_dir, os.path.basename(src))
                if os.path.normcase(src) != os.path.normcase(dest):
                    shutil.copyfile(src, dest)
                return dest
            if image.has_data or image.packed_file is not None:
                dest = os.path.join(out_dir, bpy.path.clean_name(os.path.splitext(image.name)[0]) + ".png")
                copy = image.copy()
                try:
                    copy.filepath_raw = dest
                    copy.file_format = 'PNG'
                    copy.save()
                finally:
                    bpy.data.images.remove(copy)
                return dest
        except Exception as ex:  # noqa: BLE001 - a texture problem must not abort the export
            self.report({'WARNING'}, "Could not write texture '%s': %s" % (image.name, ex))
            return src
        self.report({'WARNING'}, "Texture file for image '%s' not found" % image.name)
        return src

    def run(self):
        depsgraph = self.context.evaluated_depsgraph_get()
        objs = self._objects()
        if not objs:
            self.report({'WARNING'}, "No mesh objects to export")

        groups = {}
        for ob in objs:
            if self.object_mode == 'COLLECTION':
                coll = ob.users_collection[0] if ob.users_collection else None
                if coll is None or coll == self.context.scene.collection:
                    key = self.object_name
                else:
                    key = coll.name
            elif self.object_mode == 'OBJECT':
                key = ob.name
            else:
                key = self.object_name
            groups.setdefault(key, []).append(ob)

        # Build object bodies first so all referenced textures are known for the header.
        bodies = []
        for name, members in groups.items():
            w = Writer(depth=1)
            self._write_object_body(w, members, depsgraph)
            bodies.append((name, w.getvalue()))

        w = Writer()
        w.open("header")
        w.chunk("version", "1.00")
        w.chunk("build", "2017.5.29")
        w.close()
        w.open("environment")
        w.chunk("grid", 1, 10, 50, 50)
        w.chunk("framerate", int(round(self.context.scene.render.fps / self.context.scene.render.fps_base)))
        w.close()
        for image, tex_name in self.textures.items():
            w.open("texture", tex_name)
            w.chunk("file", self._texture_path(image))
            w.close()

        text = w.getvalue()
        for name, body in bodies:
            text += "object { %s\n%s}\n" % (an8_format.quote(name), body)

        with open(self.filepath, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        return len(objs)

    # -- object ------------------------------------------------------------

    def _write_object_body(self, w, members, depsgraph):
        meshes = []
        used_materials = {}
        for ob in members:
            data = self._mesh_data(ob, depsgraph)
            if data is None:
                continue
            meshes.append(data)
            for mat in data["materials"]:
                if mat is not None and mat.name not in used_materials:
                    used_materials[mat.name] = mat

        for mat in used_materials.values():
            self._write_material(w, MaterialInfo(mat))
        for data in meshes:
            self._write_mesh(w, data)

    def _mesh_data(self, ob, depsgraph):
        if self.apply_modifiers:
            ob_src = ob.evaluated_get(depsgraph)
            me = ob_src.to_mesh()
        else:
            ob_src = ob
            try:
                me = ob.to_mesh()
            except RuntimeError:
                ob_src = ob.evaluated_get(depsgraph)
                me = ob_src.to_mesh()
        try:
            if me is None or not me.vertices:
                return None
            mw = ob.matrix_world
            loc, rot, _scale = mw.decompose()
            # Bake scale/shear into the points so only location+rotation remain on <base>.
            local = rot.to_matrix().inverted() @ mw.to_3x3()
            flip = local.determinant() < 0

            points = [vec_b2a(local @ v.co, self.inv_scale) for v in me.vertices]

            uv_layer = me.uv_layers.active
            texcoords = []
            tc_index = {}
            loop_tc = None
            if uv_layer is not None:
                loop_tc = []
                for d in uv_layer.data:
                    key = (round(d.uv[0], 6), round(d.uv[1], 6))
                    i = tc_index.get(key)
                    if i is None:
                        i = tc_index[key] = len(texcoords)
                        texcoords.append(key)
                    loop_tc.append(i)

            n_slots = max(1, len(ob.material_slots))
            faces = []
            any_smooth = False
            flat_faces = []
            for poly in me.polygons:
                verts = list(poly.vertices)
                loops = list(poly.loop_indices)
                # Preserve the quad diagonal when converting to Anim8or's clockwise winding.
                if not flip:
                    verts[1:] = reversed(verts[1:])
                    loops[1:] = reversed(loops[1:])
                if loop_tc is not None:
                    corners = tuple((v, loop_tc[l]) for v, l in zip(verts, loops))
                else:
                    corners = tuple((v,) for v in verts)
                matno = poly.material_index if poly.material_index < n_slots else 0
                faces.append((len(verts), 4 if loop_tc is not None else 0, matno, -1, corners))
                if poly.use_smooth:
                    any_smooth = True
                else:
                    flat_faces.append(poly)

            # Reproduce Blender shading exactly: fully smooth + explicit creased edges.
            edge_flags = {}
            if any_smooth:
                smoothangle = 180
                sharp = me.attributes.get("sharp_edge")
                if sharp is not None and sharp.domain == 'EDGE':
                    for e, s in zip(me.edges, sharp.data):
                        if s.value:
                            edge_flags[tuple(sorted(e.vertices))] = -1
                for poly in flat_faces:
                    for a, b in poly.edge_keys:
                        edge_flags[(min(a, b), max(a, b))] = -1
            else:
                smoothangle = 0
            crease = me.attributes.get("crease_edge")
            if crease is not None and crease.domain == 'EDGE':
                for e, c in zip(me.edges, crease.data):
                    if c.value > 0.0:
                        key = tuple(sorted(e.vertices))
                        if key not in edge_flags:
                            edge_flags[key] = max(1, int(round(10.0 * c.value * c.value)))

            return {
                "name": ob.name,
                "origin": vec_b2a(loc, self.inv_scale),
                "orientation": quat_b2a(rot),
                "points": points,
                "texcoords": texcoords,
                "faces": faces,
                "edges": sorted(edge_flags.items()),
                "smoothangle": smoothangle,
                "materials": [slot.material for slot in ob.material_slots] or [None],
            }
        finally:
            ob_src.to_mesh_clear()

    # -- writing -----------------------------------------------------------

    def _write_color(self, w, name, rgb, factor, texture=None, params=None):
        w.open(name)
        w.chunk("rgb", *rgb)
        w.chunk("factor", round(float(factor), 5))
        if texture is not None:
            w.chunk("texturename", self._texture_name(texture))
            if params:
                w.open("textureparams")
                for k, v in params:
                    w.chunk(k, v)
                w.close()
        w.close()

    def _write_material(self, w, info):
        if info.name == DEFAULT_MATERIAL:
            return
        rgb = to_rgb255(info.color)
        w.open("material", info.name)
        w.open("surface")
        w.chunk("rgb", *rgb)
        w.chunk("lockambientdiffuse")
        self._write_color(w, "ambient", rgb, 0.3)
        params = None
        if info.diffuse_image is not None:
            params = [("blendmode", Ident("decal")),
                      ("alphamode", Ident("final" if info.diffuse_alpha_final else "none"))]
        self._write_color(w, "diffuse", rgb, 0.7, info.diffuse_image, params)
        self._write_color(w, "specular", (255, 255, 255), max(0.0, min(1.0, info.specular / 2.5)))
        if info.emission_strength > 0.0 and (any(c > 0.0 for c in info.emission) or info.emission_image):
            self._write_color(w, "emissive", to_rgb255(info.emission), info.emission_strength,
                              info.emission_image)
        if info.alpha < 1.0:
            w.chunk("alpha", int(round(max(0.0, info.alpha) * 255)))
        r = max(0.01, float(info.roughness))
        w.chunk("phongsize", round(max(0.0, 2.0 / (r * r) - 2.0), 3))
        if info.alpha_image is not None:
            w.open("map")
            w.chunk("kind", "transparency")
            w.chunk("texturename", self._texture_name(info.alpha_image))
            w.close()
        if info.bump_image is not None:
            w.open("map")
            w.chunk("kind", "bumpmap")
            w.chunk("texturename", self._texture_name(info.bump_image))
            w.open("textureparams")
            w.chunk("percent", int(round(max(-1.0, min(1.0, info.bump_strength)) * 100)))
            w.close()
            w.close()
        w.close()
        w.close()

    def _write_mesh(self, w, d):
        mat_names = [m.name if m is not None else DEFAULT_MATERIAL for m in d["materials"]]
        w.open("mesh")
        w.chunk("name", d["name"])
        w.open("base")
        w.chunk("origin", d["origin"])
        w.chunk("orientation", d["orientation"])
        w.close()
        w.chunk("material", mat_names[0])
        w.chunk("smoothangle", d["smoothangle"])
        w.comment("%d points, %d faces, %d uvCoords" % (len(d["points"]), len(d["faces"]), len(d["texcoords"])))
        w.open("materiallist")
        for n in mat_names:
            w.chunk("materialname", n)
        w.close()
        w.open("points")
        w.values(d["points"], 4)
        w.close()
        if d["edges"]:
            w.open("edges")
            w.values([(a, b, s) for (a, b), s in d["edges"]], 6)
            w.close()
        if d["texcoords"]:
            w.open("texcoords")
            w.values(d["texcoords"], 6)
            w.close()
        w.open("faces")
        for n, flags, matno, flat, corners in d["faces"]:
            w.line("%d %d %d %d ( %s )" % (n, flags, matno, flat, " ".join(fmt_value(c) for c in corners)))
        w.close()
        w.close()


def save(context, filepath, report=None, **options):
    exporter = An8Exporter(context, filepath, report=report, **options)
    return exporter.run()
