# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Helpers for the checks, which `tools/blood/compare.py` runs inside Blender.

A check calls `case` once per feature. Each case starts in an empty scene, uses a ported feature,
and returns everything that came out. `case` prints a hash of it: `RES <name> <hash>`.
A case must also `require` that the feature did something, so it can't pass by doing nothing. If something else in the
scene has an effect too, use `with_and_without`.
"""

import base64
import hashlib
import os
import random
import sys
import tempfile
import traceback
import zlib
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
FILES = ROOT / "tests" / "files"
TMP_FOLDER = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # `case` empties the one from Blender.
TMP = Path(TMP_FOLDER.name)

VALUES = {  # Attribute type: property to read, numbers per element, type of the numbers.
    'FLOAT': ("value", 1, "f4"), 'INT': ("value", 1, "i4"), 'INT8': ("value", 1, "i4"), 'BOOLEAN': ("value", 1, "?"),
    'FLOAT2': ("vector", 2, "f4"), 'FLOAT_VECTOR': ("vector", 3, "f4"), 'QUATERNION': ("value", 4, "f4"),
    'FLOAT_COLOR': ("color", 4, "f4"), 'BYTE_COLOR': ("color", 4, "f4"), 'FLOAT4X4': ("value", 16, "f4"),
    'INT16_2D': ("value", 2, "i4"), 'INT32_2D': ("value", 2, "i4"),
}


def update_hash(sha, value):
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "f":
            value = np.where(np.isnan(value), np.nan, value).astype(value.dtype)  # NaN has many bit patterns.
        sha.update(repr((value.dtype.str, value.shape)).encode() + value.tobytes())
    elif isinstance(value, dict):
        update_hash(sha, sorted(value.items(), key=lambda item: str(item[0])))
    elif isinstance(value, (list, tuple)):
        sha.update(b"[")
        for item in value:
            update_hash(sha, item)
        sha.update(b"]")
    else:
        sha.update(repr(value).encode() + b",")


def digest(value):
    sha = hashlib.sha256()
    update_hash(sha, value)
    return sha.hexdigest()[:16]


def case(name, func, *args, **kwargs):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    random.seed(name)
    try:
        result = digest(func(*args, **kwargs))
    except Exception as ex:
        lines = [f.lineno for f in traceback.extract_tb(ex.__traceback__) if f.filename != __file__]
        result = f"FAILED line {lines[-1] if lines else 0}: {ex!r}"[:300].replace("\n", " ")
    show(name, result)


def case_near(name, limit, func, *args, **kwargs):
    """
    For a port that may round in other places than C++, see "Good to know" in `blood/README.md`. `func` returns an
    array. No number in it may be off by more than `limit`, and the zeros must be the same. Most ports must use `case`.
    """
    bpy.ops.wm.read_factory_settings(use_empty=True)
    random.seed(name)
    try:
        values = np.asarray(func(*args, **kwargs), dtype="f4").ravel()
        result = f"NEAR {limit} {base64.b64encode(zlib.compress(values.tobytes())).decode()}"
    except Exception as ex:
        lines = [f.lineno for f in traceback.extract_tb(ex.__traceback__) if f.filename != __file__]
        result = f"FAILED line {lines[-1] if lines else 0}: {ex!r}"[:300].replace("\n", " ")
    show(name, result)


def show(name, result):
    # One write, on a line of its own, so Blender's log can't land inside it.
    sys.stdout.flush()
    os.write(1, f"\nRES {name.replace(' ', '_')} {result}\n".encode("ascii", "replace"))


def skip(name, reason):
    """For a feature that this build doesn't have. `compare.py` shows the reason."""
    show(name, f"SKIPPED {reason}")


def require(condition, message="no effect"):
    if not condition:
        raise AssertionError(message)


def with_and_without(func, feature, *args, **shared):
    """The result of `func` with the settings in `feature`. Fails if it's the same without them, in an equal scene."""
    state, results = random.getstate(), []
    for settings in ({}, feature):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        random.setstate(state)
        results.append(func(*args, **shared | settings))
    require(changed(*results))
    return results[1]


def require_distinct(results, allowed_equal=0):
    """Fails if two of the results, a dictionary, are the same. Then a setting had no effect."""
    names = {}
    for name, value in results.items():
        names.setdefault(digest(value), []).append(name)
    same = [group for group in names.values() if len(group) > 1]
    require(len(results) - len(names) <= allowed_equal, f"no effect, equal results: {same}")
    return results


def attempt(func, *args, **kwargs):
    """The result, or the error message as text. For input that Blender is allowed to refuse."""
    try:
        return func(*args, **kwargs)
    except Exception as ex:
        return f"{type(ex).__name__}: {ex}".replace(str(TMP), "").replace(TMP.as_posix(), "")


def read(items, prop, width=1, dtype="f4"):
    values = np.zeros(len(items) * width, dtype)
    if len(items):
        items.foreach_get(prop, values)
    return values


def attributes(data):
    result = {}
    for attribute in data.attributes:
        if attribute.data_type == 'STRING':
            values = [item.value for item in attribute.data]
        else:
            values = read(attribute.data, *VALUES[attribute.data_type])
        result[attribute.name] = (attribute.domain, attribute.data_type, values)
    return result


CURVE_TYPES = ('CATMULL_ROM', 'POLY', 'BEZIER', 'NURBS')


def require_curve_type(data, kind):
    """`data` has the `attributes` of curves. Without a type, they are Catmull-Rom."""
    types = data["curve_type"][2] if "curve_type" in data else [0]
    require(set(types) == {CURVE_TYPES.index(kind)}, f"not {kind}")


def mesh_data(mesh):
    return {
        "attributes": attributes(mesh),
        "faces": read(mesh.polygons, "loop_start", 1, "i4"),
        "normals": read(mesh.corner_normals, "vector", 3),
        "groups": [(group.group, group.weight) for vert in mesh.vertices for group in vert.groups],
    }


def positions(data):
    return read(data.attributes["position"].data, "vector", 3)


def changed(a, b, distance=1e-3):
    """Like `!=` for any result of a check, but numbers have to differ by more than rounding does."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() != b.keys() or any(changed(a[key], b[key], distance) for key in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) != len(b) or any(changed(x, y, distance) for x, y in zip(a, b))
    if isinstance(a, (float, np.ndarray)) and isinstance(b, (float, np.ndarray)):
        return np.shape(a) != np.shape(b) or not np.allclose(a, b, rtol=0, atol=distance, equal_nan=True)
    return a != b


def evaluated(obj):
    return obj.evaluated_get(bpy.context.evaluated_depsgraph_get())


def evaluated_mesh(obj):
    """The mesh of any object that has one, after its modifiers."""
    obj = evaluated(obj)
    result = mesh_data(obj.to_mesh())
    obj.to_mesh_clear()
    return result


def coords(obj):
    obj = evaluated(obj)
    result = read(obj.to_mesh().vertices, "co", 3)
    obj.to_mesh_clear()
    return result


def moved(a, b, distance=0.01):
    return len(a) != len(b) or np.abs(a - b).max(initial=0) > distance


def add(data, name="object", location=(0, 0, 0)):
    """Adds an object to the scene, and makes it the only selected one."""
    obj = bpy.data.objects.new(name, data)
    obj.location = location
    bpy.context.scene.collection.objects.link(obj)
    activate(obj)
    return obj


def activate(obj):
    for other in bpy.context.selected_objects:
        other.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def primitive(kind, **kwargs):
    getattr(bpy.ops.mesh, f"primitive_{kind}_add")(**kwargs)
    return bpy.context.object


def modifier(obj, kind, **kwargs):
    result = obj.modifiers.new(kind, kind)
    require(result, f"no {kind} modifier")
    set_all(result, kwargs)
    return result


def set_all(target, values):
    for name, value in values.items():
        setattr(target, name, value)


def new_file(name):
    """A path in the temporary folder. Removes the file of an earlier case, so nobody can read that by mistake."""
    path = TMP / name
    path.unlink(missing_ok=True)
    return path


def uniform(low, high, count=3):
    return [random.uniform(low, high) for _ in range(count)]


def weights(obj, name="group"):
    """A vertex group with a different weight in each vertex, some without."""
    group = obj.vertex_groups.new(name=name)
    for index in range(len(obj.data.points if obj.type == 'LATTICE' else obj.data.vertices)):
        if index % 7:
            group.add([index], index % 6 / 5, 'REPLACE')
    return name


def jitter(obj, amount=0.1):
    for vert in obj.data.vertices:
        vert.co += type(vert.co)(uniform(-amount, amount))


def play(obj, last, frames):
    """Coordinates of the object at the given frames of a simulation."""
    result = []
    for frame in range(1, last + 1):
        bpy.context.scene.frame_set(frame)
        if frame in frames:
            result.append(coords(obj))
    return result


def edit_mode(obj):
    activate(obj)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')


def object_mode():
    bpy.ops.object.mode_set(mode='OBJECT')


def editor(area_type, ui_type=None):
    """Context for operators that only work inside an editor. Background Blender has a window as well."""
    window = bpy.context.window_manager.windows[0]
    area = next((a for a in window.screen.areas if a.type == area_type), window.screen.areas[0])
    area.type = area_type
    if ui_type:
        area.ui_type = ui_type
    region = next(r for r in area.regions if r.type == 'WINDOW')
    return bpy.context.temp_override(window=window, area=area, region=region, space_data=area.spaces.active)


def noise_image(width, height, name="noise", low=0.0, high=1.0, is_float=True):
    image = bpy.data.images.new(name, width, height, float_buffer=is_float, alpha=True)
    image.colorspace_settings.name = 'Non-Color'
    values = np.random.RandomState(random.randrange(10000)).uniform(low, high, width * height * 4)
    image.pixels.foreach_set(values.astype("f4"))
    image.update()
    return image


def pixels(image):
    return read_flat(image.pixels)


def read_flat(prop):
    values = np.zeros(len(prop), "f4")
    prop.foreach_get(values)
    return values


def render(width=160, height=90, **kwargs):
    """Renders the scene and returns the exact pixels."""
    settings = bpy.context.scene.render
    settings.resolution_x, settings.resolution_y, settings.resolution_percentage = width, height, 100
    settings.image_settings.file_format = 'OPEN_EXR'
    settings.image_settings.color_mode = 'RGBA'
    settings.image_settings.color_depth = '32'
    settings.image_settings.exr_codec = 'NONE'
    settings.dither_intensity = 0
    set_all(settings, kwargs)
    settings.filepath = str(new_file("render.exr"))
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(settings.filepath, check_existing=False)
    image.colorspace_settings.name = 'Non-Color'
    result = pixels(image)
    bpy.data.images.remove(image)
    return result


def add_camera(location=(0, -6, 2), rotation=(1.25, 0, 0), **kwargs):
    camera = add(bpy.data.cameras.new("camera"), "camera", location)
    camera.rotation_euler = rotation
    set_all(camera.data, kwargs)
    bpy.context.scene.camera = camera
    return camera


def use_cycles(samples=1):
    scene = bpy.context.scene
    # With Embree, Cycles leaves out its own BVH, which has ports. The choice only counts with these preferences.
    bpy.context.preferences.view.show_developer_ui = True
    bpy.context.preferences.experimental.use_cycles_debug = True
    scene.cycles.debug_bvh_layout = 'BVH2'
    scene.render.engine = 'CYCLES'
    set_all(scene.cycles, dict(
        device='CPU', samples=samples, seed=3, use_denoising=False, use_adaptive_sampling=False, max_bounces=3,
        use_light_tree=True, debug_use_spatial_splits=False, debug_bvh_time_steps=0, debug_use_hair_bvh=True))
