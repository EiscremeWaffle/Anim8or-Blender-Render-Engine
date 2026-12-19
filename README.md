# Anim8or Render and .an8 Tools

**Stoopid Ass Copilot Description I'll replace someday:**
This Blender extension includes the Anim8or render engine and `.an8` import and export.

If upgrading from separate add-ons, first disable **Anim8or (.an8) Format** in
**Preferences > Add-ons** to avoid duplicate import/export operators. Then use
**Preferences > Get Extensions > Install from Disk** to install the combined
renderer ZIP. It replaces the previous renderer, preserves its engine ID and
settings, and does not require reimporting existing projects.

- Import: **File > Import > Anim8or (.an8)**.
- Export: **File > Export > Anim8or (.an8)**.
- Render: select **Anim8or** as the render engine, then choose **OpenGL Image**
  or **Viewport Shader** under **Anim8or Lighting**. New scenes default to
  Viewport Shader with anti-aliasing off, and selecting the engine switches the
  scene to the Standard view transform. Scenes saved with other settings keep
  them.

With **Scenes** enabled on import, the file's first scene is set up in the
current Blender scene and any further scenes become new Blender scenes:

- Object elements become collection instances of the imported objects. Instanced
  object collections are excluded from the view layer so they don't render twice.
  Re-enable them in the Outliner to edit the source objects.
- Cameras keep Anim8or's horizontal field of view and near/far planes. The
  first camera becomes the active scene camera.
- Infinite, local and spot lights keep their color, cone and shadow setting.
- Null elements become empties, and child elements stay parented.
- Background color, fog, frame count (starting at frame 0) and frame rate are applied.
- Position, orientation, scale, field-of-view and light-color keyframes are
  imported. Smooth keys use Anim8or's own tangents.
- Face-target and orient-target elements get Track To and Copy Rotation
  constraints.
- Morph controllers animate shape keys. An element with morph animation gets
  its own copy of the object's meshes instead of a collection instance, so
  other elements using the same object are unaffected.

With **Figures** enabled on import, each figure becomes an armature in its own
collection:

- Bones are placed the way Anim8or chains them: each bone starts at its
  parent's tip, and the root bone's length is ignored. Joint angles use the
  bones' local X, Y and Z axes (Euler order YZX, matching Anim8or's X, then Z,
  then Y). Default DOF angles become the rest pose, and locked DOFs are locked.
- Objects attached to a bone without skin weights follow that bone rigidly.
- Figure-layer visibility is honored for named bone attachments.
- Skinned objects get vertex groups and an Armature modifier, placed before any
  Subdivision modifier. Mesh and subdivision components use the stored
  weights. Primitive components use the average of their stored weights,
  because Blender rebuilds primitives with a different vertex order. Objects
  without stored weights use Anim8or's bone influence volumes.
- The plain object definitions used by figures are excluded from the view layer.
- Each sequence becomes an action (with a fake user) using the sequence's
  frame range.
- In scenes, each figure element gets its own copy of the armature and attached
  objects. Joint controllers are keyframed, and named sequences become NLA
  strips at their start frames.

Morph targets are imported as relative shape keys (slider range -10 to 10).

If a material defines a surface but omits `diffuse` or `specular`, the missing
component contributes nothing. Materials without a surface keep the default
lighting values.

Magnified 8-bit sRGB textures interpolate in display RGB to match Anim8or.
Final 8-bit PNG renders without anti-aliasing convert colors to bytes as set by
Anim8or Output > 8-bit Conversion. Round (the default) matches Anim8or's
screen-sized renders. Truncate matches its large image renders, such as the
4096 px Bully references. Float output and the interactive viewport are not
affected.

Morphs on rigidly attached figure objects, path following, camera switching,
figure export and background images are not imported yet. The importer reports
anything it skips.

Imported longitude/latitude spheres use Anim8or's quad diagonal and retain
radial normals when smoothing is enabled. Smooth non-planar quads derive their
face normals from their final three corners before equal-face vertex averaging.
Imported meshes keep their `smoothangle` and rebuild smoothing groups on the
deformed shape every frame, like Anim8or: faces sharing an edge smooth together
only while their normals stay within that angle, so morphs can create or remove
creases. Explicit sharp edges from the file always split. Reimport existing
.an8 files to apply this.
Reimport existing sphere primitives to apply geometry changes.
