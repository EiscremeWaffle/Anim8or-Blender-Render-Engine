"""Import Anim8or scenes: cameras, lights, object placement and animation."""

import math

import bpy
from mathutils import Matrix, Quaternion, Vector

from .import_an8 import _float, quat_a2b, srgb_to_linear, vec_a2b

DEFAULT_BACKGROUND = (102, 102, 153)
DEFAULT_ZNEAR = 1.0
DEFAULT_ZFAR = 10000.0
DEFAULT_SPOT_IN = 30.0
DEFAULT_SPOT_OUT = 45.0

# Anim8or cameras and lights look along local +Z with +Y up; Blender's look along local -Z.
# Applied after the converted Anim8or orientation, this turns Blender's -Z into Anim8or's +Z.
VIEW_FIX = Quaternion((1.0, 0.0, 0.0), math.pi / 2) @ Quaternion((0.0, 1.0, 0.0), math.pi)

ELEMENT_KINDS = ("objectelement", "figureelement", "camera", "light", "null")


def _rgb01(values):
    """Light colors are 0..1 in the spec but Anim8or itself writes 0..255."""
    rgb = [max(0.0, _float(v)) for v in values[:3]]
    if any(c > 1.0 for c in rgb):
        rgb = [c / 255.0 for c in rgb]
    return [min(c, 1.0) for c in rgb]


def _keys(controller, kind):
    track = controller.get("track")
    if track is None:
        return []
    keys = []
    for k in track.get_all(kind):
        if k.values and isinstance(k.values[0], (int, float)):
            keys.append(k.values)
    keys.sort(key=lambda v: v[0])
    return keys


def _fcurve(action, datablock, data_path, index, group):
    if hasattr(action, "fcurve_ensure_for_datablock"):
        return action.fcurve_ensure_for_datablock(datablock, data_path, index=index, group_name=group)
    # Blender 4.2/4.3 only have the legacy flat F-Curve list.
    fc = action.fcurves.find(data_path, index=index)
    return fc or action.fcurves.new(data_path, index=index, action_group=group)


def _action_for(datablock, name):
    ad = datablock.animation_data or datablock.animation_data_create()
    if ad.action is None:
        ad.action = bpy.data.actions.new(name)
    return ad.action


def _fill_curve(fc, frames, values, forward=None, reverse=None, smooth=True):
    """Fill ``fc`` with keys. ``forward``/``reverse`` are Anim8or's per-key Bezier offsets.

    Anim8or stores each smooth key's outgoing and incoming tangent as a value offset to the
    Bezier control point placed a third of the way to the neighbouring key.
    """
    n = len(frames)
    fc.keyframe_points.clear()
    fc.keyframe_points.add(n)
    for i, kp in enumerate(fc.keyframe_points):
        f, v = frames[i], values[i]
        kp.co = (f, v)
        if forward is None or n < 2:
            kp.interpolation = 'BEZIER' if smooth else 'LINEAR'
            kp.handle_left_type = kp.handle_right_type = 'AUTO_CLAMPED'
            continue
        kp.interpolation = 'BEZIER'
        kp.handle_left_type = kp.handle_right_type = 'FREE'
        if i + 1 < n:
            kp.handle_right = (f + (frames[i + 1] - f) / 3.0, v + forward[i])
        else:
            kp.handle_right = (f + 1.0 / 3.0, v)
        if i > 0:
            kp.handle_left = (f - (f - frames[i - 1]) / 3.0, v + reverse[i])
        else:
            kp.handle_left = (f - 1.0 / 3.0, v)
    fc.update()


def exclude_collections(context, names):
    """Exclude the named collections from the view layer (instances of them still show)."""
    if not names:
        return

    def walk(layer_coll):
        if layer_coll.collection.name in names:
            layer_coll.exclude = True
            return
        for child in layer_coll.children:
            walk(child)

    walk(context.view_layer.layer_collection)


class SceneImporter:
    def __init__(self, importer, object_collections, figures=None, sequences=None):
        self.imp = importer
        self.scale = importer.scale
        self.object_collections = object_collections
        self.figures = figures or {}
        self.sequences = sequences or {}
        self.instanced = set()
        self._coll = None
        self._figure_parts = {}
        self._figure_rigs = {}
        self.by_name = {}
        self.pending_targets = []
        self.first_camera = None

    def skip(self, kind, n=1):
        self.imp.skipped[kind] = self.imp.skipped.get(kind, 0) + n

    # -- scenes --------------------------------------------------------------

    def run(self, scene_chunks, root):
        fps = None
        self.ambient_intensity = None
        env = root.get("environment")
        if env is not None:
            lighting = env.get("lighting")
            if lighting is not None:
                self.ambient_intensity = lighting.value("ambientintensity")
            rate = env.value("framerate")
            if isinstance(rate, (int, float)) and rate > 0:
                fps = int(round(rate))

        current = self.imp.context.scene
        for i, chunk in enumerate(scene_chunks):
            name = chunk.label or "scene%02d" % (i + 1)
            if i == 0:
                bl_scene = current
            else:
                bl_scene = bpy.data.scenes.new(name)
                bl_scene.render.engine = current.render.engine
                bl_scene.view_settings.view_transform = current.view_settings.view_transform
                bl_scene.view_settings.look = current.view_settings.look
            self._import_scene(chunk, name, bl_scene, fps)

        self._hide_instanced_definitions()

    def _import_scene(self, chunk, name, bl_scene, fps):
        self.by_name = {}
        self.pending_targets = []
        self.first_camera = None
        coll = bpy.data.collections.new(name)
        bl_scene.collection.children.link(coll)

        frames = int(_float(chunk.value("frames"), 1))
        bl_scene.frame_start = 0
        bl_scene.frame_end = max(frames - 1, 0)
        bl_scene.frame_current = 0
        if fps:
            bl_scene.render.fps = fps
            bl_scene.render.fps_base = 1.0

        self.znear = _float(chunk.value("znear"), DEFAULT_ZNEAR) * self.scale
        self.zfar = _float(chunk.value("zfar"), DEFAULT_ZFAR) * self.scale
        self._scene_settings(chunk, bl_scene)
        if chunk.get("image") is not None:
            self.skip("background image")

        self._elements(chunk, coll, None, None)
        self._resolve_targets()
        if self.first_camera is not None:
            bl_scene.camera = self.first_camera

    def _scene_settings(self, chunk, bl_scene):
        settings = getattr(bl_scene, "anim8or", None)
        if settings is None:
            return
        bg = chunk.get("background")
        rgb = bg.values if bg is not None and len(bg.values) >= 3 else DEFAULT_BACKGROUND
        settings.background_color = [min(max(_float(c), 0.0), 255.0) / 255.0 for c in rgb[:3]]
        if isinstance(self.ambient_intensity, (int, float)):
            level = min(max(self.ambient_intensity, 0.0), 1.0)
            settings.ambient_color = (level, level, level)
        fog = chunk.get("fog")
        bias = chunk.value("shadowbias")
        if isinstance(bias, (int, float)) and bias > 0:
            settings.ray_bias = bias * self.scale
        # Blender's dither adds noise that Anim8or's 8-bit output does not have.
        bl_scene.render.dither_intensity = 0.0
        settings.use_fog = fog is not None
        if fog is not None:
            color = fog.get("color")
            if color is not None and len(color.values) >= 3:
                settings.fog_color = [min(max(_float(c), 0.0), 255.0) / 255.0 for c in color.values[:3]]
            settings.fog_start = _float(fog.value("fogstart"), 0.0) * self.scale
            settings.fog_end = _float(fog.value("fogend"), 100.0) * self.scale
            settings.fog_percent = min(max(_float(fog.value("fogpercent"), 100.0) / 100.0, 0.0), 1.0)

    # -- elements ------------------------------------------------------------

    def _elements(self, chunk, coll, parent, parent_fix):
        for c in chunk.children:
            if c.name not in ELEMENT_KINDS:
                continue
            self._coll = coll
            ob = getattr(self, "_new_" + c.name)(c)
            if ob is None:
                continue
            coll.objects.link(ob)
            self.imp.created_objects.append(ob)
            name = c.label
            if name and name not in self.by_name:
                self.by_name[name] = ob

            fix = VIEW_FIX if c.name in ("camera", "light") else None
            if parent is not None:
                ob.parent = parent
                if parent_fix is not None:
                    # Children follow the Anim8or frame, not the view-axis correction.
                    ob.matrix_parent_inverse = parent_fix.inverted().to_matrix().to_4x4()
            self._transform(ob, c, fix)
            visible = c.value("visibility")
            if isinstance(visible, (int, float)) and not visible:
                ob.hide_viewport = ob.hide_render = True
                for part in self._figure_parts.get(ob.name, ()):
                    part.hide_viewport = part.hide_render = True
            self._target(ob, c)
            self._controllers(ob, c, fix)
            if c.name == "figureelement":
                self._figure_animation(ob, c)
            self._elements(c, coll, ob, fix)

    def _new_objectelement(self, c):
        ref = c.values[1] if len(c.values) > 1 and isinstance(c.values[1], str) else None
        src = self.object_collections.get(ref)
        if src is None:
            self.skip("missing object reference")
            return None
        ob = bpy.data.objects.new(c.label or ref, None)
        ob.empty_display_size = max(self.scale, 1e-4)
        self.instanced.add(src.name)
        if self._has_morphs(c):
            # Morph weights live on the mesh data, so this element needs geometry of its own.
            self._figure_parts[ob.name] = self._realize(src, ob)
        else:
            ob.instance_type = 'COLLECTION'
            ob.instance_collection = src
        return ob

    @staticmethod
    def _has_morphs(c):
        return any(ctrl.values and isinstance(ctrl.values[0], str) and ctrl.values[0].startswith("morph.")
                   for ctrl in c.get_all("controller"))

    def _realize(self, src, owner):
        copies = {}
        for part in src.all_objects:
            dup = part.copy()
            if part.type == 'MESH' and part.data.shape_keys is not None:
                dup.data = part.data.copy()
            dup.animation_data_clear()
            copies[part] = dup
        for part, dup in copies.items():
            if part.parent in copies:
                dup.parent = copies[part.parent]
            else:
                dup.parent = owner
                dup.matrix_parent_inverse = Matrix()
            self._coll.objects.link(dup)
        parts = list(copies.values())
        self.imp.created_objects.extend(parts)
        return parts

    def _animate_morph(self, ob, ctrl):
        target = ctrl.values[0][len("morph."):]
        keys = _keys(ctrl, "floatkey")
        if not keys:
            return
        frames, values, fwd, rev = self._float_keys(keys)
        found = False
        for part in self._figure_parts.get(ob.name, ()):
            shape_keys = part.data.shape_keys if part.type == 'MESH' else None
            block = shape_keys.key_blocks.get(target) if shape_keys is not None else None
            if block is None:
                continue
            found = True
            block.value = values[0]
            action = _action_for(shape_keys, shape_keys.name + "Action")
            path = 'key_blocks["%s"].value' % bpy.utils.escape_identifier(target)
            _fill_curve(_fcurve(action, shape_keys, path, 0, "Shape Keys"), frames, values, fwd, rev)
        if not found:
            self.skip("morph animation without offsets")

    def _new_figureelement(self, c):
        """An empty carrying the element transform, with a private copy of the figure's rig."""
        ref = c.values[1] if len(c.values) > 1 and isinstance(c.values[1], str) else None
        fd = self.figures.get(ref)
        if fd is None:
            self.skip("figure element" if not self.figures else "missing figure reference")
            return None
        ob = bpy.data.objects.new(c.label or ref, None)
        ob.empty_display_type = 'PLAIN_AXES'
        ob.empty_display_size = max(self.scale * 5.0, 1e-4)
        arm = fd.armature.copy()
        arm.animation_data_clear()
        arm.name = (c.label or ref) + ".rig"
        arm.parent = ob
        arm.matrix_parent_inverse = Matrix()
        arm.matrix_basis = Matrix()
        self._coll.objects.link(arm)
        parts = [arm]
        morphs = self._has_morphs(c)
        for src in fd.attachments:
            part = src.copy()
            if morphs and part.type == 'MESH' and part.data.shape_keys is not None:
                part.data = src.data.copy()
            part.animation_data_clear()
            part.parent = arm
            part.matrix_parent_inverse = src.matrix_parent_inverse.copy()
            part.matrix_basis = src.matrix_basis.copy()
            for mod in part.modifiers:
                if mod.type == 'ARMATURE' and mod.object == fd.armature:
                    mod.object = arm
            self._coll.objects.link(part)
            parts.append(part)
        self.imp.created_objects.extend(parts)
        self.instanced.add(fd.collection.name)
        self._figure_parts[ob.name] = parts
        self._figure_rigs[ob.name] = (fd, arm)
        return ob

    def _figure_animation(self, ob, c):
        rig = self._figure_rigs.get(ob.name)
        if rig is None:
            return
        fd, arm = rig
        from .import_figure import joint_channels
        channels = joint_channels(c.get_all("controller"), prefix="joint.")
        if channels:
            action = _action_for(arm, arm.name + "Action")
            fd.write_joint_curves(action, arm, channels, self.skip)
        strips = [s for s in c.get_all("namedsequence") if s.values and isinstance(s.values[0], str)]
        if not strips:
            return
        ad = arm.animation_data or arm.animation_data_create()
        track = ad.nla_tracks.new()
        track.name = "Sequences"
        for s in sorted(strips, key=lambda s: _float(s.values[1]) if len(s.values) > 1 else 0.0):
            entry = self.sequences.get(s.values[0])
            if entry is None:
                self.skip("missing sequence")
                continue
            start = int(_float(s.values[1])) if len(s.values) > 1 else 0
            try:
                strip = track.strips.new(s.values[0], start, entry[1])
            except RuntimeError:
                # Overlapping strips go on their own track.
                track = ad.nla_tracks.new()
                strip = track.strips.new(s.values[0], start, entry[1])
            if hasattr(strip, "action_slot") and entry[1].slots:
                strip.action_slot = entry[1].slots[0]

    def _new_null(self, c):
        ob = bpy.data.objects.new(c.label or "null", None)
        ob.empty_display_type = 'PLAIN_AXES'
        ob.empty_display_size = max(self.scale * 5.0, 1e-4)
        return ob

    def _new_camera(self, c):
        name = c.label or "camera"
        cam = bpy.data.cameras.new(name)
        cam.type = 'PERSP'
        cam.sensor_fit = 'HORIZONTAL'  # Anim8or's fov is measured from left to right.
        cam.angle = math.radians(min(max(_float(c.value("fov"), 45.0), 0.1), 179.0))
        cam.clip_start = max(self.znear, 1e-6)
        cam.clip_end = max(self.zfar, cam.clip_start * 2.0)
        ob = bpy.data.objects.new(name, cam)
        if self.first_camera is None:
            self.first_camera = ob
        return ob

    def _new_light(self, c):
        name = c.label or "light"
        if c.get("spotlight") is not None:
            kind = 'SPOT'
        elif c.get("local") is not None:
            kind = 'POINT'
        else:
            kind = 'SUN'
        light = bpy.data.lights.new(name, kind)
        color = c.value("color")
        rgb = _rgb01(color) if isinstance(color, tuple) and len(color) >= 3 else (1.0, 1.0, 1.0)
        light.color = [srgb_to_linear(v) for v in rgb]
        light.use_shadow = c.get("castshadow") is not None
        if kind == 'SPOT':
            inner = _float(c.value("inangle"), DEFAULT_SPOT_IN)
            outer = max(_float(c.value("outangle"), DEFAULT_SPOT_OUT), 0.05)
            light.spot_size = math.radians(min(2.0 * outer, 180.0))
            light.spot_blend = min(max(1.0 - inner / outer, 0.0), 1.0)
        settings = getattr(light, "anim8or", None)
        if settings is not None:
            inner = c.value("inradius")
            outer = c.value("outradius")
            if isinstance(inner, (int, float)):
                settings.inner_radius = inner * self.scale
            if isinstance(outer, (int, float)):
                settings.outer_radius = outer * self.scale
            settings.soft_shadows = c.get("soft") is not None
            # Defaults from Anim8or's light constructor (0x53e0c0).
            settings.shadow_darkness = min(max(_float(c.value("percentshadow"), 70.0), 0.0),
                                           100.0) / 100.0
            size = _float(c.value("softsize"), 0.0)
            settings.soft_size = size if kind == 'SUN' else size * self.scale
            settings.min_samples = int(_float(c.value("minsamples"), 3))
            settings.max_samples = int(_float(c.value("maxsamples"), 12))
            if kind != 'SUN':
                settings.offline_falloff = True
                if not isinstance(inner, (int, float)):
                    settings.inner_radius = 500.0 * self.scale
                if not isinstance(outer, (int, float)):
                    settings.outer_radius = 5000.0 * self.scale
        return bpy.data.objects.new(name, light)

    def _transform(self, ob, c, fix):
        loc = c.value("loc")
        loc = Vector(vec_a2b(loc, self.scale)) if isinstance(loc, tuple) and len(loc) >= 3 else Vector()
        q = c.value("orientation")
        rot = quat_a2b(q) if isinstance(q, tuple) and len(q) >= 4 else Quaternion()
        rot.normalize()
        if fix is not None:
            rot = rot @ fix
        ob.rotation_mode = 'QUATERNION'
        ob.location = loc
        ob.rotation_quaternion = rot
        s = c.value("scale")
        if c.name in ("objectelement", "figureelement", "null") and isinstance(s, (int, float)) and s > 0:
            ob.scale = (s, s, s)

    def _target(self, ob, c):
        mode = None
        if c.get("facestarget") is not None:
            mode = "face"
        elif c.get("orienttarget") is not None:
            mode = "orient"
        elif c.get("facespath") is not None:
            self.skip("path-following orientation")
            return
        if mode is None:
            return
        name = None
        for chunk_name in ("boundtarget", "facestarget", "orienttarget"):
            v = c.value(chunk_name)
            if isinstance(v, str) and v:
                name = v
                break
        if name:
            self.pending_targets.append((ob, c.name, mode, name))

    def _resolve_targets(self):
        for ob, kind, mode, name in self.pending_targets:
            target = self.by_name.get(name)
            if target is None:
                self.skip("missing orientation target")
                continue
            if mode == "face":
                con = ob.constraints.new('TRACK_TO')
                if kind in ("camera", "light"):
                    con.track_axis, con.up_axis = 'TRACK_NEGATIVE_Z', 'UP_Y'
                else:
                    # Anim8or's +Z (towards the front view) is Blender's -Y.
                    con.track_axis, con.up_axis = 'TRACK_NEGATIVE_Y', 'UP_Z'
            else:
                con = ob.constraints.new('COPY_ROTATION')
            con.target = target

    # -- animation -----------------------------------------------------------

    def _controllers(self, ob, c, fix):
        for ctrl in c.get_all("controller"):
            kind = ctrl.values[0] if ctrl.values and isinstance(ctrl.values[0], str) else ""
            if kind == "position":
                self._animate_position(ob, ctrl)
            elif kind == "orientation":
                self._animate_orientation(ob, ctrl, fix)
            elif kind == "scale":
                if c.name in ("objectelement", "figureelement", "null"):
                    self._animate_scale(ob, ctrl)
            elif kind.startswith("joint.") and c.name == "figureelement":
                continue  # handled by _figure_animation
            elif kind == "fov" and ob.type == 'CAMERA':
                self._animate_fov(ob, ctrl)
            elif kind == "color" and ob.type == 'LIGHT':
                self._animate_color(ob, ctrl)
            elif kind == "active":
                continue
            elif kind.startswith("morph."):
                if c.name in ("objectelement", "figureelement"):
                    self._animate_morph(ob, ctrl)
                else:
                    self.skip("morph animation")
            else:
                self.skip("%s animation" % (kind or "unknown"))

    @staticmethod
    def _float_keys(keys):
        frames = [float(k[0]) for k in keys]
        values = [_float(k[1]) for k in keys]
        if all(len(k) >= 4 and isinstance(k[2], (int, float)) and isinstance(k[3], (int, float))
               for k in keys):
            return frames, values, [float(k[2]) for k in keys], [float(k[3]) for k in keys]
        return frames, values, None, None

    def _animate_position(self, ob, ctrl):
        keys = [k for k in _keys(ctrl, "pointkey") if len(k) >= 2 and isinstance(k[1], tuple)]
        if not keys:
            return
        frames = [float(k[0]) for k in keys]
        pts = [vec_a2b(k[1], self.scale) for k in keys]
        tangents = all(len(k) >= 4 and isinstance(k[2], tuple) and isinstance(k[3], tuple) for k in keys)
        fwd = [vec_a2b(k[2], self.scale) for k in keys] if tangents else None
        rev = [vec_a2b(k[3], self.scale) for k in keys] if tangents else None
        ob.location = pts[0]
        action = _action_for(ob, ob.name + "Action")
        for axis in range(3):
            fc = _fcurve(action, ob, "location", axis, "Object Transforms")
            _fill_curve(fc, frames, [p[axis] for p in pts],
                        [t[axis] for t in fwd] if fwd else None,
                        [t[axis] for t in rev] if rev else None)

    def _animate_orientation(self, ob, ctrl, fix):
        keys = [k for k in _keys(ctrl, "qkey") if len(k) >= 2 and isinstance(k[1], tuple) and len(k[1]) >= 4]
        if not keys:
            return
        frames = [float(k[0]) for k in keys]
        quats = []
        for k in keys:
            q = quat_a2b(k[1])
            q.normalize()
            if fix is not None:
                q = q @ fix
            if quats and quats[-1].dot(q) < 0.0:
                q.negate()  # keep the shortest path between keys
            quats.append(q)
        ob.rotation_mode = 'QUATERNION'
        ob.rotation_quaternion = quats[0]
        action = _action_for(ob, ob.name + "Action")
        for axis in range(4):
            fc = _fcurve(action, ob, "rotation_quaternion", axis, "Object Transforms")
            _fill_curve(fc, frames, [q[axis] for q in quats])

    def _animate_scale(self, ob, ctrl):
        keys = _keys(ctrl, "floatkey")
        if not keys:
            return
        frames, values, fwd, rev = self._float_keys(keys)
        ob.scale = (values[0],) * 3
        action = _action_for(ob, ob.name + "Action")
        for axis in range(3):
            _fill_curve(_fcurve(action, ob, "scale", axis, "Object Transforms"), frames, values, fwd, rev)

    def _animate_fov(self, ob, ctrl):
        keys = _keys(ctrl, "floatkey")
        if not keys:
            return
        cam = ob.data
        frames, fovs, fwd, rev = self._float_keys(keys)

        def lens(fov):
            return cam.sensor_width / (2.0 * math.tan(math.radians(min(max(fov, 0.1), 179.0)) / 2.0))

        values = [lens(f) for f in fovs]
        if fwd is not None:
            # Convert the control points, which keeps the timing of each eased transition.
            fwd = [lens(f + d) - v for f, d, v in zip(fovs, fwd, values)]
            rev = [lens(f + d) - v for f, d, v in zip(fovs, rev, values)]
        cam.lens = values[0]
        action = _action_for(cam, cam.name + "Action")
        _fill_curve(_fcurve(action, cam, "lens", 0, "Camera"), frames, values, fwd, rev)

    def _animate_color(self, ob, ctrl):
        keys = [k for k in _keys(ctrl, "pointkey") if len(k) >= 2 and isinstance(k[1], tuple)]
        if not keys:
            return
        light = ob.data
        frames = [float(k[0]) for k in keys]
        colors = [[srgb_to_linear(c) for c in _rgb01(k[1])] for k in keys]
        light.color = colors[0]
        action = _action_for(light, light.name + "Action")
        for axis in range(3):
            _fill_curve(_fcurve(action, light, "color", axis, "Light"), frames, [c[axis] for c in colors])

    # -- object definitions --------------------------------------------------

    def _hide_instanced_definitions(self):
        """Scene elements instance the object definitions, so hide the originals from view."""
        exclude_collections(self.imp.context, self.instanced)
