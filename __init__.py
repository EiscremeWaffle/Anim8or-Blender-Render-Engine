"""Anim8or rendering and .an8 import/export for Blender."""

import importlib
import sys

# Blender can discard the package after a failed enable while keeping its submodules.
if not globals().get("__addon_enabled__", False):
    for _name in (
        "properties", "shaders", "scene_data", "an8_trace", "offline", "renderer", "engine", "ui",
        "an8_io.an8_format", "an8_io.import_an8", "an8_io.import_scene",
        "an8_io.import_figure", "an8_io.export_an8",
        "an8_io",
    ):
        _module = sys.modules.get(f"{__name__}.{_name}")
        if _module is not None:
            importlib.reload(_module)

from . import properties, shaders, scene_data, renderer, engine, ui, an8_io  # noqa: E402,F401


def register():
    an8_io.check_registration()
    properties.register()
    engine.register()
    ui.register()
    an8_io.register()


def unregister():
    an8_io.unregister()
    ui.unregister()
    engine.unregister()
    properties.unregister()
