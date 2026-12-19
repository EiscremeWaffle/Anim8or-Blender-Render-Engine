"""Import Anim8or figures (bone hierarchies with attached objects) and sequences."""

import math

import bpy
from mathutils import Matrix, Quaternion, Vector

from .import_an8 import _float
from .import_scene import _fcurve, _fill_curve, _keys, exclude_collections

# Anim8or (x, y, z) -> Blender (x, -z, y), as a matrix.
A2B = Matrix(((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, -1.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)))
B2A = A2B.transposed()
AXES = {"X": 0, "Y": 1, "Z": 2}
# Anim8or turns a joint about X, then Z, then Y, each in the already rotated bone frame
# (q = qX qZ qY). Blender's Euler 'YZX' order produces the same rotation.
JOINT_ORDER = 'YZX'
MIN_BONE_LENGTH = 0.01


def _quat(v):
    """Anim8or (x, y, z, w) to a normalized mathutils quaternion in Anim8or axes."""
    if isinstance(v, tuple) and len(v) >= 4:
        q = Quaternion((_float(v[3], 1.0), _float(v[0]), _float(v[1]), _float(v[2])))
        if q.magnitude > 1e-12:
            q.normalize()
            return q
    return Quaternion()


def _chain(ob):
    """Transform of ``ob`` relative to its root parent."""
    m = ob.matrix_basis.copy()
    while ob.parent is not None:
        m = ob.parent.matrix_basis @ ob.matrix_parent_inverse @ m
        ob = ob.parent
    return m


def _capsule_weight(p, start, end, in0, out0, in1, out1):
    """Anim8or's influence volume: full weight inside the inner capsule, none outside the outer."""
    axis = end - start
    length = axis.length
    if length > 1e-12:
        axis = axis / length
    t = axis.dot(p - start)
    if t < 0.0 or length <= 1e-12:
        dist, inner, outer = (p - start).length, in0, out0
    elif t > length:
        dist, inner, outer = (p - end).length, in1, out1
    else:
        f = t / length
        dist = (p - (start + axis * t)).length
        inner = f * in1 + (1.0 - f) * in0
        outer = f * out1 + (1.0 - f) * out0
    if dist <= inner:
        return 1.0
    if dist >= outer:
        return 0.0
    return min(max((outer - dist) / (outer - inner), 0.0), 1.0)


def _parse_weight_entry(entry, count):
    """``(n (bone weight) ...)`` to {weightedby index: weight}."""
    out = {}
    if not isinstance(entry, tuple):
        return out
    for pair in entry[1:]:
        if isinstance(pair, tuple) and len(pair) >= 2 and isinstance(pair[0], int):
            w = _float(pair[1])
            if 0 <= pair[0] < count and w > 0.0:
                out[pair[0]] = out.get(pair[0], 0.0) + w
    return out


def joint_channels(chunks, prefix=None):
    """Collect joint tracks as (bone, axis index, keys).

    Sequences store ``jointangle { "bone" "X" track }``; scene elements store
    ``controller { "joint.bone-X" track }``.
    """
    out = []
    for c in chunks:
        if prefix is None:
            if len(c.values) < 2 or not all(isinstance(v, str) for v in c.values[:2]):
                continue
            bone, axis = c.values[0], c.values[1]
        else:
            kind = c.values[0] if c.values and isinstance(c.values[0], str) else ""
            if not kind.startswith(prefix) or "-" not in kind:
                continue
            bone, axis = kind[len(prefix):].rsplit("-", 1)
        if axis not in AXES:
            continue
        keys = [k for k in _keys(c, "floatkey") if len(k) >= 2]
        if keys:
            out.append((bone, AXES[axis], keys))
    return out


class BoneInfo:
    __slots__ = ("label", "name", "chunk", "parent", "head", "rot", "length", "matrix")


class FigureDef:
    def __init__(self, label, collection, armature):
        self.label = label
        self.collection = collection
        self.armature = armature
        self.bones = {}          # Anim8or bone name -> BoneInfo
        self.attachments = []    # objects parented to the armature

    def write_joint_curves(self, action, arm, channels, skip):
        for bone, axis, keys in channels:
            info = self.bones.get(bone)
            if info is None:
                skip("joint track for a missing bone")
                continue
            frames = [float(k[0]) for k in keys]
            values = [math.radians(_float(k[1])) for k in keys]
            fwd = rev = None
            if all(len(k) >= 4 and isinstance(k[2], (int, float)) and isinstance(k[3], (int, float))
                   for k in keys):
                fwd = [math.radians(k[2]) for k in keys]
                rev = [math.radians(k[3]) for k in keys]
            path = 'pose.bones["%s"].rotation_euler' % bpy.utils.escape_identifier(info.name)
            _fill_curve(_fcurve(action, arm, path, axis, info.name), frames, values, fwd, rev)


class FigureImporter:
    def __init__(self, importer, object_collections, object_components):
        self.imp = importer
        self.scale = importer.scale
        self.object_collections = object_collections
        self.object_components = object_components
        self.figures = {}
        self.used_objects = set()

    def skip(self, kind, n=1):
        self.imp.skipped[kind] = self.imp.skipped.get(kind, 0) + n

    # -- figures -------------------------------------------------------------

    def run(self, figure_chunks, parent_coll):
        for chunk in figure_chunks:
            fd = self._figure(chunk, parent_coll)
            if fd is not None:
                self.figures.setdefault(chunk.label, fd)
        # The figures show these objects, so hide the plain object definitions.
        exclude_collections(self.imp.context, self.used_objects)
        return self.figures

    def _figure(self, chunk, parent_coll):
        label = chunk.label or "figure"
        root = chunk.get("bone")
        if root is None:
            self.skip("empty figure")
            return None
        coll = bpy.data.collections.new(label)
        parent_coll.children.link(coll)
        arm = bpy.data.objects.new(label, bpy.data.armatures.new(label))
        coll.objects.link(arm)
        self.imp.created_objects.append(arm)
        fd = FigureDef(label, coll, arm)

        bones = []
        self._collect(root, None, bones)
        self._build_bones(arm, bones)
        for b in bones:
            fd.bones.setdefault(b.label, b)
        self._pose_defaults(arm, bones)

        local_mats = {m.label: m for m in chunk.get_all("material")}
        layers = chunk.get("layers")
        visible_chunk = layers.get("visible") if layers is not None else None
        visible_layers = visible_chunk.values if visible_chunk is not None else ()
        default_layer = int(_float(layers.value("default"), 0)) if layers is not None else 0
        for b in bones:
            for named in b.chunk.get_all("namedobject"):
                self._attach(fd, b, named, visible_layers, default_layer)
            self._bone_components(fd, b, local_mats)
        return fd

    def _collect(self, chunk, parent, out):
        b = BoneInfo()
        b.label = chunk.label or "bone"
        b.chunk = chunk
        b.parent = parent
        b.length = max(_float(chunk.value("length"), 0.0), 0.0)
        q = _quat(chunk.value("orientation"))
        if parent is None:
            b.head = Vector()
            b.rot = q
        else:
            # Children start at the parent's tip, except that Anim8or ignores the root's length.
            offset = parent.length if parent.parent is not None else 0.0
            b.head = parent.head + parent.rot @ Vector((0.0, offset, 0.0))
            b.rot = (parent.rot @ q).normalized()
        # Bone frame in armature space: Anim8or bone-local axes map to Blender bone-local axes.
        rot = A2B.to_3x3() @ b.rot.to_matrix()
        b.matrix = Matrix.Translation(A2B @ (b.head * self.scale)) @ rot.to_4x4()
        out.append(b)
        for child in chunk.get_all("bone"):
            self._collect(child, b, out)

    def _build_bones(self, arm, bones):
        context = self.imp.context
        view_layer = context.view_layer
        previous = view_layer.objects.active
        if context.mode != 'OBJECT' and context.active_object is not None:
            bpy.ops.object.mode_set(mode='OBJECT')
        view_layer.objects.active = arm
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            edit_bones = arm.data.edit_bones
            for b in bones:
                eb = edit_bones.new(b.label)
                eb.head = (0.0, 0.0, 0.0)
                eb.tail = (0.0, max(b.length, MIN_BONE_LENGTH) * self.scale, 0.0)
                eb.matrix = b.matrix
                if b.parent is not None:
                    eb.parent = edit_bones[b.parent.name]
                b.name = eb.name
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')
            view_layer.objects.active = previous

    def _pose_defaults(self, arm, bones):
        for b in bones:
            pb = arm.pose.bones.get(b.name)
            if pb is None:
                continue
            pb.rotation_mode = JOINT_ORDER
            angles = [0.0, 0.0, 0.0]
            for dof in b.chunk.get_all("dof"):
                if len(dof.values) >= 3 and dof.values[0] in AXES:
                    axis = AXES[dof.values[0]]
                    angles[axis] = math.radians(_float(dof.values[2]))
                    if dof.get("locked") is not None:
                        pb.lock_rotation[axis] = True
            pb.rotation_euler = angles

    # -- attached objects ----------------------------------------------------

    def _parent_to_bone(self, ob, fd, b, matrix):
        """Parent ``ob`` to bone ``b`` so that it sits at ``matrix`` (armature space) at rest."""
        bone = fd.armature.data.bones[b.name]
        ob.parent = fd.armature
        ob.parent_type = 'BONE'
        ob.parent_bone = b.name
        # Bone children are relative to the bone's tail.
        ob.matrix_parent_inverse = (bone.matrix_local @ Matrix.Translation((0.0, bone.length, 0.0))).inverted()
        ob.matrix_basis = matrix

    def _attach(self, fd, b, named, visible_layers, default_layer):
        ref = named.label
        src = self.object_collections.get(ref)
        if src is None:
            self.skip("missing object reference")
            return
        self.used_objects.add(src.name)
        layer = int(_float(named.value("layer"), default_layer))
        visible = layer < 0 or layer >= len(visible_layers) or bool(visible_layers[layer])
        s = self.scale
        loc = Vector()
        rot = Quaternion()
        base = named.get("base")
        if base is not None:
            origin = base.value("origin")
            if isinstance(origin, tuple) and len(origin) >= 3:
                loc = Vector([_float(c) for c in origin[:3]]) * s
            rot = _quat(base.value("orientation"))
        size = _float(named.value("scale"), 1.0) or 1.0
        local = Matrix.Translation(loc) @ rot.to_matrix().to_4x4() @ Matrix.Scale(size, 4)
        # Imported object geometry is in Blender axes; convert back into the Anim8or bone frame.
        place = b.matrix @ local @ B2A
        name = named.value("name") if isinstance(named.value("name"), str) else ref

        weighted_by = [w.values[0] for w in named.get_all("weightedby")
                       if w.values and isinstance(w.values[0], str)]
        if not weighted_by:
            ob = bpy.data.objects.new(name, None)
            ob.instance_type = 'COLLECTION'
            ob.instance_collection = src
            ob.empty_display_size = max(s, 1e-4)
            fd.collection.objects.link(ob)
            self._parent_to_bone(ob, fd, b, place)
            ob.hide_viewport = not visible
            ob.hide_render = not visible
            fd.attachments.append(ob)
            self.imp.created_objects.append(ob)
            return

        weights = {}
        for w in named.get_all("weights"):
            if w.values and isinstance(w.values[0], str):
                weights.setdefault(w.values[0], w.values[1:])
        for chunk, src_ob in self.object_components.get(ref, ()):
            if src_ob.type != 'MESH':
                continue
            ob = src_ob.copy()
            ob.data = src_ob.data.copy()
            fd.collection.objects.link(ob)
            to_arm = place @ _chain(src_ob)
            ob.parent = fd.armature
            ob.matrix_parent_inverse = Matrix()
            ob.matrix_basis = to_arm
            ob.hide_viewport = not visible
            ob.hide_render = not visible
            self._skin(fd, ob, chunk, weighted_by, weights.get(chunk.label), to_arm)
            fd.attachments.append(ob)
            self.imp.created_objects.append(ob)

    def _skin(self, fd, ob, chunk, weighted_by, data, to_arm):
        me = ob.data
        n = len(me.vertices)
        if data and chunk.name in ("mesh", "subdivision") and len(data) == n:
            per_vertex = [_parse_weight_entry(e, len(weighted_by)) for e in data]
        elif data:
            # Primitives are rebuilt here, so their vertex order differs from Anim8or's.
            # Blend each bone's average weight over the whole primitive instead.
            total = {}
            for e in data:
                for i, w in _parse_weight_entry(e, len(weighted_by)).items():
                    total[i] = total.get(i, 0.0) + w
            per_vertex = [total] * n
        else:
            per_vertex = self._capsule_weights(fd, me, to_arm, weighted_by)

        groups = {}
        for v, ws in enumerate(per_vertex):
            if not ws:
                ws = {0: 1.0}  # Anim8or falls back to the first weighting bone.
            norm = sum(ws.values())
            for i, w in ws.items():
                info = fd.bones.get(weighted_by[i])
                if info is None:
                    continue
                vw = groups.setdefault(info.name, {})
                vw[v] = vw.get(v, 0.0) + w / norm
        for bone_name, vw in groups.items():
            vg = ob.vertex_groups.get(bone_name) or ob.vertex_groups.new(name=bone_name)
            by_weight = {}
            for v, w in vw.items():
                by_weight.setdefault(round(min(w, 1.0), 6), []).append(v)
            for w, verts in by_weight.items():
                vg.add(verts, w, 'REPLACE')

        mod = ob.modifiers.new("Armature", 'ARMATURE')
        mod.object = fd.armature
        mod.use_vertex_groups = True
        mod.use_bone_envelopes = False
        # Anim8or poses the control mesh before smoothing it.
        if len(ob.modifiers) > 1 and hasattr(ob.modifiers, "move"):
            ob.modifiers.move(len(ob.modifiers) - 1, 0)

    def _capsule_weights(self, fd, me, to_arm, weighted_by):
        s = self.scale
        capsules = []
        for label in weighted_by:
            info = fd.bones.get(label)
            if info is None:
                capsules.append(None)
                continue
            length = info.length
            influence = info.chunk.get("influence")
            if influence is not None and len(influence.values) >= 6:
                c0, in0, out0, c1, in1, out1 = [_float(v) for v in influence.values[:6]]
            else:
                # Anim8or's default influence volume.
                c0, in0, out0, c1, in1, out1 = 0.25, 0.15 * length, 0.4 * length, 0.75, 0.15 * length, 0.4 * length
            head = info.matrix.translation
            axis = info.matrix.to_3x3() @ Vector((0.0, length * s, 0.0))
            capsules.append((head + axis * c0, head + axis * c1, in0 * s, out0 * s, in1 * s, out1 * s))
        out = []
        for v in me.vertices:
            p = to_arm @ v.co
            ws = {}
            for i, cap in enumerate(capsules):
                if cap is not None:
                    w = _capsule_weight(p, *cap)
                    if w > 0.0:
                        ws[i] = w
            out.append(ws)
        return out

    def _bone_components(self, fd, b, local_mats):
        created = []
        self.imp._import_components(b.chunk, fd.collection, None, "figure:" + fd.label, local_mats, created)
        for _chunk, ob in created:
            if ob.parent is None:
                # _apply_base stored the Anim8or placement in Blender axes; put it in the bone frame.
                self._parent_to_bone(ob, fd, b, b.matrix @ B2A @ ob.matrix_basis)
                fd.attachments.append(ob)

    # -- sequences -----------------------------------------------------------

    def import_sequences(self, chunks):
        sequences = {}
        assigned = set()
        for chunk in chunks:
            fig_name = chunk.value("figure")
            fd = self.figures.get(fig_name)
            if fd is None and len(self.figures) == 1 and not isinstance(fig_name, str):
                fd = next(iter(self.figures.values()))
            if fd is None:
                self.skip("sequence for a missing figure")
                continue
            name = chunk.label or "sequence"
            action = bpy.data.actions.new(name)
            action.use_fake_user = True
            frames = int(_float(chunk.value("frames"), 0))
            if frames > 0:
                action.use_frame_range = True
                action.frame_start = 0
                action.frame_end = max(frames - 1, 1)
                action.use_cyclic = False
            arm = fd.armature
            ad = arm.animation_data or arm.animation_data_create()
            previous = ad.action
            ad.action = action
            fd.write_joint_curves(action, arm, joint_channels(chunk.get_all("jointangle")), self.skip)
            # Show the figure's first sequence on the figure itself.
            if fd.label in assigned:
                ad.action = previous
            assigned.add(fd.label)
            sequences.setdefault(name, (fd, action))
        return sequences
