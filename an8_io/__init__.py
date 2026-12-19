"""Anim8or (.an8) import/export for Blender."""

import os

import bpy
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty,
                       FloatProperty, StringProperty)
from bpy_extras.io_utils import ExportHelper, ImportHelper, poll_file_object_drop

from . import an8_format, import_an8, export_an8


class IMPORT_SCENE_OT_an8(bpy.types.Operator, ImportHelper):
    """Import an Anim8or .an8 file"""
    bl_idname = "import_scene.an8"
    bl_label = "Import Anim8or"
    bl_options = {'REGISTER', 'UNDO', 'PRESET'}

    filename_ext = ".an8"
    filter_glob: StringProperty(default="*.an8", options={'HIDDEN'})
    files: CollectionProperty(type=bpy.types.OperatorFileListElement, options={'HIDDEN', 'SKIP_SAVE'})
    directory: StringProperty(subtype='DIR_PATH', options={'HIDDEN', 'SKIP_SAVE'})

    global_scale: FloatProperty(
        name="Scale", default=1.0, min=1e-6, max=1e6, soft_min=0.001, soft_max=1000.0,
        description="Scale factor applied to Anim8or units")
    import_primitives: BoolProperty(
        name="Primitives", default=True,
        description="Convert Anim8or cubes, spheres and cylinders to meshes")
    import_materials: BoolProperty(
        name="Materials", default=True, description="Import materials and textures")
    use_smooth_angle: BoolProperty(
        name="Smooth Angle", default=True,
        description="Shade smooth using each mesh's Anim8or smoothing angle")
    import_scenes: BoolProperty(
        name="Scenes", default=True,
        description="Import scenes with their cameras, lights, object placement and animation. "
                    "The first scene goes into the current Blender scene, others become new scenes")
    import_figures: BoolProperty(
        name="Figures", default=True,
        description="Import figures as armatures with their attached objects, skin weights and "
                    "sequences, and animate figure elements in scenes")

    def execute(self, context):
        paths = [os.path.join(self.directory, f.name) for f in self.files if f.name]
        if not paths:
            paths = [self.filepath]
        options = self.as_keywords(ignore=("filepath", "filter_glob", "files", "directory"))
        count = 0
        for path in paths:
            try:
                count += len(import_an8.load(context, path, report=self.report, **options))
            except (OSError, an8_format.An8ParseError) as ex:
                self.report({'ERROR'}, "%s: %s" % (os.path.basename(path), ex))
                return {'CANCELLED'}
        self.report({'INFO'}, "Imported %d object(s)" % count)
        return {'FINISHED'}

    def invoke(self, context, event):
        # Drag and drop sets ``directory``; otherwise open the file browser.
        if self.directory:
            return context.window_manager.invoke_props_dialog(self)
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}


class EXPORT_SCENE_OT_an8(bpy.types.Operator, ExportHelper):
    """Export to an Anim8or .an8 file"""
    bl_idname = "export_scene.an8"
    bl_label = "Export Anim8or"
    bl_options = {'PRESET'}

    filename_ext = ".an8"
    filter_glob: StringProperty(default="*.an8", options={'HIDDEN'})

    use_selection: BoolProperty(name="Selected Only", default=False,
                                description="Export only selected objects")
    use_visible: BoolProperty(name="Visible Only", default=True,
                              description="Skip hidden objects")
    apply_modifiers: BoolProperty(name="Apply Modifiers", default=True,
                                  description="Export the evaluated mesh with modifiers applied")
    object_mode: EnumProperty(
        name="Anim8or Objects",
        items=(('SINGLE', "Single Object", "Put all meshes into one Anim8or object"),
               ('COLLECTION', "Per Collection", "One Anim8or object per Blender collection"),
               ('OBJECT', "Per Object", "One Anim8or object per Blender object")),
        default='SINGLE')
    object_name: StringProperty(name="Object Name", default="object01",
                                description="Anim8or object name used in Single Object mode")
    global_scale: FloatProperty(
        name="Scale", default=1.0, min=1e-6, max=1e6, soft_min=0.001, soft_max=1000.0,
        description="Blender units are divided by this value (use the same value as on import)")
    copy_textures: BoolProperty(
        name="Copy Textures", default=False,
        description="Copy texture images next to the .an8 file")

    def execute(self, context):
        options = self.as_keywords(ignore=("filepath", "filter_glob", "check_existing"))
        try:
            count = export_an8.save(context, self.filepath, report=self.report, **options)
        except OSError as ex:
            self.report({'ERROR'}, str(ex))
            return {'CANCELLED'}
        self.report({'INFO'}, "Exported %d mesh object(s)" % count)
        return {'FINISHED'}

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        col = layout.column(heading="Include")
        col.prop(self, "use_selection")
        col.prop(self, "use_visible")
        layout.prop(self, "object_mode")
        row = layout.row()
        row.enabled = self.object_mode == 'SINGLE'
        row.prop(self, "object_name")
        layout.prop(self, "global_scale")
        layout.prop(self, "apply_modifiers")
        layout.prop(self, "copy_textures")


class IO_FH_an8(bpy.types.FileHandler):
    bl_idname = "IO_FH_an8"
    bl_label = "Anim8or"
    bl_import_operator = "import_scene.an8"
    bl_file_extensions = ".an8"

    @classmethod
    def poll_drop(cls, context):
        return poll_file_object_drop(context)


def menu_func_import(self, context):
    self.layout.operator(IMPORT_SCENE_OT_an8.bl_idname, text="Anim8or (.an8)")


def menu_func_export(self, context):
    self.layout.operator(EXPORT_SCENE_OT_an8.bl_idname, text="Anim8or (.an8)")


classes = (IMPORT_SCENE_OT_an8, EXPORT_SCENE_OT_an8, IO_FH_an8)


def check_registration():
    for cls in classes:
        if cls.__base__.bl_rna_get_subclass_py(cls.__name__) is not None:
            raise RuntimeError(
                "Disable the standalone 'Anim8or (.an8) Format' add-on before enabling "
                "Anim8or Render and .an8 Tools."
            )


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.TOPBAR_MT_file_import.append(menu_func_import)
    bpy.types.TOPBAR_MT_file_export.append(menu_func_export)


def unregister():
    bpy.types.TOPBAR_MT_file_export.remove(menu_func_export)
    bpy.types.TOPBAR_MT_file_import.remove(menu_func_import)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
