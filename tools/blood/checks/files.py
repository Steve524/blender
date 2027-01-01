# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Importers and exporters, with the files in `tests/files` and damaged copies of them."""

import random
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

sys.path.append(str(Path(__file__).parent))
from common import (
    FILES, TMP, add, add_camera, attempt, attributes, case, evaluated, mesh_data, modifier, noise_image, pixels, read,
    require)


def f_curves(action):
    return [(bag.slot.identifier, curve.data_path, curve.array_index, read(curve.keyframe_points, "co", 2),
             read(curve.keyframe_points, "handle_left", 2), read(curve.keyframe_points, "handle_right", 2))
            for layer in action.layers for strip in layer.strips for bag in strip.channelbags for curve in bag.fcurves]


def custom_properties(item):
    return [(key, str(value)) for key, value in item.items() if not key.startswith("cycles")]


def everything():
    """All data in the file."""
    data = bpy.data
    result = [(mesh.name, mesh_data(mesh), custom_properties(mesh), [key.name for key in mesh.materials if key])
              for mesh in data.meshes]
    for mesh in data.meshes:
        if mesh.shape_keys:
            result += [(key.name, key.value, key.slider_min, key.slider_max, read(key.data, "co", 3))
                       for key in mesh.shape_keys.key_blocks]
    result += [(spline.type, spline.order_u, spline.use_cyclic_u, read(spline.points, "co", 4),
                read(spline.bezier_points, "co", 3), read(spline.bezier_points, "handle_left", 3))
               for curve in data.curves for spline in curve.splines]
    result += [(cloud.name, attributes(cloud)) for cloud in data.pointclouds]
    # C++ leaves these unset for some strokes from an SVG.
    unset = {"fill_id": None, "hide_stroke": None}
    result += [(layer.name, attributes(frame.drawing) | unset, [len(stroke.points) for stroke in frame.drawing.strokes])
               for pencil in data.grease_pencils for layer in pencil.layers for frame in layer.frames]
    result += [(bone.name, bone.parent and bone.parent.name, bone.length, np.array(bone.matrix_local))
               for armature in data.armatures for bone in armature.bones]
    result += [(obj.name, obj.type, np.array(obj.matrix_world), obj.parent and obj.parent.name, obj.parent_bone,
                [(item.name, item.type) for item in obj.modifiers], custom_properties(obj)) for obj in data.objects]
    result += [(material.name, tuple(material.diffuse_color)) for material in data.materials]
    result += [(camera.name, camera.lens, camera.clip_start, camera.shift_x,
                camera.ortho_scale) for camera in data.cameras]
    result += [(light.name, light.type, light.energy, tuple(light.color)) for light in data.lights]
    return result + [(action.name, tuple(action.frame_range), f_curves(action)) for action in data.actions]


def clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def exported(func, name, **settings):
    path = TMP / name
    outcome = attempt(func, filepath=str(path), **settings)
    files = [file.read_bytes().replace(TMP.as_posix().encode(), b"") for file in sorted(TMP.glob(f"{path.stem}.*"))]
    for file in TMP.glob(f"{path.stem}.*"):
        file.unlink()
    return str(outcome), files


def export_all():
    if not bpy.data.objects:
        return []
    # C++ fails an assertion when it writes several meshes with UVs to one PLY file.
    uv = len(bpy.data.objects) == 1
    wm = bpy.ops.wm
    return [
        exported(wm.obj_export, "a.obj"),
        exported(wm.obj_export, "a.obj", export_colors=True, export_triangulated_mesh=True, export_vertex_groups=True,
                 export_curves_as_nurbs=True, forward_axis='Y', up_axis='Z', global_scale=2.5),
        exported(wm.obj_export, "a.obj", export_smooth_groups=True, smooth_group_bitflags=True),
        exported(wm.ply_export, "a.ply", ascii_format=True, export_normals=True, export_attributes=True, export_uv=uv),
        exported(wm.ply_export, "a.ply", ascii_format=False, export_uv=uv, export_colors='LINEAR'),
        exported(wm.stl_export, "a.stl", ascii_format=True), exported(wm.stl_export, "a.stl", use_scene_unit=True)]


def damaged(path, count):
    """Copies of a file, cut off or with a few wrong bytes."""
    data = path.read_bytes()
    for index in range(count if len(data) < 1000000 else 0):
        copy = bytearray(data)
        if index % 2:
            for _ in range(random.randint(1, 6)):
                copy[random.randrange(len(copy))] = random.choice(b"0123456789 -.\nexnf/\\\xff\x00")
        else:
            copy = copy[:random.randrange(len(copy) + 1)]
        target = TMP / f"damaged{index}{path.suffix}"
        target.write_bytes(copy)
        yield target


def import_files(func, paths, variants, damages, export):
    result, found, opened, written = [], 0, 0, set()
    for path in paths:
        for settings in variants:
            clear()
            outcome = str(attempt(func, filepath=str(path), **settings)).replace(str(path), "")
            result.append((path.name, outcome, everything()))
            found += len(bpy.data.objects) > 0
            if export and not settings:
                exports = export_all()
                result.append(exports)
                written.update(index for index, (_, files) in enumerate(exports) if any(files))
        for file in damaged(path, damages):
            clear()
            result.append((str(attempt(func, filepath=str(file))), everything()))
            opened += len(bpy.data.objects) > 0
    require(found > 0, "nothing imported")
    require(not export or len(written) == 7, f"only exports {sorted(written)} wrote something")
    require(not damages or opened > 0, "no damaged file could be opened")
    return result


def groups(suffix, count):
    """The test files of one kind, in groups, so they show which part differs."""
    paths = sorted((FILES / "io_tests").rglob(f"*{suffix}"))
    require(len(paths) >= count, f"no {suffix} files in {FILES}")
    return [paths[i::count] for i in range(count)]


OPTIONS = dict(global_scale=0.37, forward_axis='Y', up_axis='Z')
for suffix, name, extra in ((".obj", "obj_import", {}), (".ply", "ply_import", dict(use_scene_unit=True)),
                            (".stl", "stl_import", dict(use_scene_unit=True))):
    for index, paths in enumerate(groups(suffix, 5)):
        case(f"{name}_{index}", import_files, getattr(bpy.ops.wm, name), paths, ({}, OPTIONS | extra), 4, True)
for index, paths in enumerate(groups(".fbx", 10)):
    case(f"fbx_import_{index}", import_files, bpy.ops.wm.fbx_import, paths, ({}, dict(
        global_scale=0.5, use_custom_normals=False, import_colors='LINEAR', ignore_leaf_bones=True, anim_offset=3.5)),
        3, False)


SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="200" height="100">
<g id="outer" transform="rotate(20) scale(1.5,-2)">
<path id="path" d="M10,10 L50,10 50,50 Z m5,5 c1,2 3,4 5,6 q3,3 9,1 t4,4
a5,8 30 0 1 9,9 z M2,2 L3,3"/></g><path d="M0 0 H 10 V 10 Z" stroke="#ff8800" stroke-width="2" fill="none"/>
<circle cx="50" cy="50" r="20" fill="rgba(3,200,9,0.4)"/><rect width="9" height="8" rx="2"/>
<polyline points="1,1 2,5 9,9 1,1"/><line x1="0" y1="0" x2="5" y2="5" stroke="red"/></svg>"""


def svg():
    odd = TMP / "odd.svg"
    odd.write_text(SVG)
    result, written = [], 0
    for path in [odd, *sorted((FILES / "io_tests").rglob("*.svg"))]:
        clear()
        result.append((str(attempt(bpy.ops.wm.grease_pencil_import_svg, filepath=str(path))), everything()))
        # C++ rounds some points differently each time in the biggest file.
        if bpy.data.grease_pencils and "complex" not in path.parts:
            add_camera((0.3, -8, 0.4), (1.5, 0.05, 0.1))
            bpy.context.view_layer.update()
            result.append(exported(bpy.ops.wm.grease_pencil_export_svg, "a.svg", selected_object_type='VISIBLE',
                                   use_fill=True))
            written += any(result[-1][1])
    require(written >= 2, f"only {written} files exported")
    return result


def csv():
    """The Import CSV node."""
    big = TMP / "big.csv"
    big.write_text('a,b,"c ""q""",d\n' + "".join(
        f"{i},{random.uniform(-1e4, 1e4)!r},{random.choice(('1', '2.5', ' +3', '-4e2',
                                                            ''))},x\n" for i in range(20000)))
    paths = [big, *sorted(FILES.rglob("*.csv"))]
    paths += [file.replace(file.with_name(f"{path.stem}_{file.name}")) for path in paths[1:] for file in damaged(path,
                                                                                                                 6)]
    result = []
    for path in paths:
        tree = bpy.data.node_groups.new("tree", 'GeometryNodeTree')
        tree.interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
        node = tree.nodes.new('GeometryNodeImportCSV')
        node.inputs[0].default_value = str(path)
        tree.links.new(node.outputs[0], tree.nodes.new('NodeGroupOutput').inputs[0])
        obj = add(bpy.data.meshes.new("mesh"))
        modifier(obj, 'NODES').node_group = tree
        geometry = evaluated(obj).evaluated_geometry()
        result.append((path.name, attributes(geometry.pointcloud) if geometry.pointcloud else None))
    require(len(result[0][1]["a"][2]) == 20000, "nothing imported")
    return result


def cineon():
    """Writes images, then changes the header, so the file uses other sample sizes and layouts."""
    result = []
    for width in (48, 61):
        image = noise_image(width, 31)
        path = TMP / f"image{width}.cin"
        image.file_format, image.filepath_raw = 'CINEON', str(path)
        image.save()
        data = path.read_bytes()
        result.append(data[2048:])  # The header has the time in it.
        data += random.randbytes(40000)
        for bits in (1, 8, 10, 12, 16):
            for packing in (0, 5, 6):
                for interleave in (0, 2):
                    copy = bytearray(data)
                    copy[680], copy[681], copy[198] = interleave, packing, bits
                    copy[224:252] = copy[252:280] = copy[196:224]
                    path.write_bytes(copy)
                    loaded = bpy.data.images.load(str(path), check_existing=False)
                    require(tuple(loaded.size) == (width, 31), "not loaded")
                    result.append(pixels(loaded))
                    bpy.data.images.remove(loaded)
    require(len({np.asarray(values).tobytes() for values in result[1:31]}) > 15)
    return result


case("svg", svg)
case("csv", csv)
case("cineon", cineon)


def glb_export(shared, **settings):
    """The exact bytes of a file with what our faster exporter handles: shape keys, bones, seams and loose parts."""
    bpy.ops.mesh.primitive_monkey_add()
    obj = bpy.context.object
    mesh = obj.data
    mesh.vertices.add(3)
    mesh.edges.add(1)
    mesh.edges[-1].vertices = (len(mesh.vertices) - 3, len(mesh.vertices) - 2)
    for polygon in mesh.polygons:
        polygon.use_smooth = random.random() < 0.6
    for name in ("first", "second"):
        mesh.materials.append(bpy.data.materials.new(name))
        for item in mesh.uv_layers.new(name=name).uv:
            item.vector = random.choice((0, 0.5)), random.random()
    mesh.polygons.foreach_set("material_index", [random.randrange(2) for _ in mesh.polygons])
    obj.shape_key_add(name="basis")
    for name in ("smile", "blink"):
        for point in obj.shape_key_add(name=name).data:
            if random.random() < 0.3:
                point.co.z += random.uniform(-0.1, 0.1)
    bpy.ops.object.armature_add()
    armature = bpy.context.object
    bpy.ops.object.mode_set(mode='EDIT')
    for i in range(6):
        bone = armature.data.edit_bones.new(f"bone{i}")
        bone.head, bone.tail = (i, 0, 0), (i, 0, 1)
    bpy.ops.object.mode_set(mode='OBJECT')
    for bone in armature.data.bones:
        group = obj.vertex_groups.new(name=bone.name)
        for i in range(len(mesh.vertices) - 1):
            if random.random() < 0.7:
                group.add([i], random.choice((0.25, 0.5, random.random())), 'REPLACE')
    obj.parent = armature
    modifier(obj, 'ARMATURE', object=armature)
    path = TMP / "export.glb"
    bpy.ops.export_scene.gltf(filepath=str(path), export_shared_accessors=shared, use_mesh_edges=True,
                              use_mesh_vertices=True, export_all_influences=True, **settings)
    data = path.read_bytes()
    require(len(data) > 50000)
    return data


case("glb_export", glb_export, False)
case("glb_export_shared", glb_export, True, export_morph_tangent=True, export_tangents=True)


def usd_export(copies=True, **settings):
    """Many objects with the same parent, some with children, materials and copies, in the order of the file."""
    from pxr import Sdf

    collection = bpy.context.collection
    materials = [bpy.data.materials.new(name) for name in ("red", "Blue", "_x")]
    meshes = []
    for i in range(4):
        bpy.ops.mesh.primitive_cube_add(size=random.random() + 0.1)
        obj = bpy.context.object
        meshes.append(obj.data)
        if i:  # Without materials on the first, they come somewhere between the objects.
            obj.data.materials.append(random.choice(materials))
        bpy.data.objects.remove(obj)
    objects = []
    for i in range(40):
        name = random.choice(("a", "B", "_c", "Z", "mesh", "red", "1", "ä", "a b", meshes[0].name))
        obj = bpy.data.objects.new(name, random.choice((None, *meshes, *meshes)))
        obj.location = [random.uniform(-5, 5) for _ in range(3)]
        obj.parent = random.choice((None, None, *objects[:3])) if objects else None
        collection.objects.link(obj)
        objects.append(obj)
    if copies:  # On each vertex. Only of one plain object, because C++ itself is random with several or nested ones.
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4)
        bpy.context.object.instance_type = 'VERTS'
        child = bpy.data.objects.new("copy", meshes[1])
        child.parent = bpy.context.object
        collection.objects.link(child)
    objects[5].keyframe_insert("location", frame=1)
    objects[5].location.x += 1
    objects[5].keyframe_insert("location", frame=3)
    bpy.context.scene.frame_end = 3
    path = TMP / "export.usdc"
    bpy.ops.wm.usd_export(filepath=str(path), **settings)
    layer = Sdf.Layer.OpenAsAnonymous(str(path))
    text = layer.ExportToString()
    require(text.count("def ") > 40 and text.count("def Scope \"_materials\"") == 1)
    return text


for index in range(6):
    case(f"usd_export_{index}", usd_export)


def usd_export_late():
    """An object with the first material appears in a later frame. And an object has the name of an empty volume."""
    from pxr import Sdf

    bpy.ops.mesh.primitive_plane_add()
    parent = bpy.context.object
    parent.instance_type = 'VERTS'
    child = bpy.data.objects.new("child", parent.data.copy())
    child.data.materials.append(bpy.data.materials.new("late"))
    child.parent = parent
    bpy.context.collection.objects.link(child)
    for frame, value in ((1, True), (2, False)):
        child.hide_render = child.hide_viewport = value
        child.keyframe_insert("hide_render", frame=frame)
        child.keyframe_insert("hide_viewport", frame=frame)
    volume = bpy.data.objects.new("a", bpy.data.volumes.new("same"))
    for name, above in (("y", None), ("z", None), ("zz", None), ("a", None), ("same", volume), ("b", volume),
                        ("c", volume)):
        obj = volume if name == "a" else bpy.data.objects.new(name, None)
        obj.parent = above
        bpy.context.collection.objects.link(obj)
    bpy.context.scene.frame_end = 3
    path = TMP / "export.usdc"
    bpy.ops.wm.usd_export(filepath=str(path), export_animation=True)
    text = Sdf.Layer.OpenAsAnonymous(str(path)).ExportToString()
    require(text.count('def Scope "_materials"') == 1)
    return text


case("usd_export_late", usd_export_late)
case("usd_export_root", usd_export, root_prim_path="")
case("usd_export_deep_root", usd_export, root_prim_path="/one/two")
case("usd_export_animation", usd_export, export_animation=True)
case("usd_export_instancing", usd_export, False, use_instancing=True)
case("usd_export_merged", usd_export, merge_parent_xform=True)


def obj_names():
    """Thousands of objects with the same few names, which get numbers and stay sorted by name in the file's data."""
    names = ["leaf", "Leaf", "leaf.1", "leaf_b", "b", "é"] + [f"leaf.{random.randrange(3000):03}" for _ in range(20)]
    for name in random.sample(names, 8):
        bpy.data.objects.new(name, bpy.data.meshes.new(random.choice(names)))
    lines = []
    for i in range(3000):
        name = "leaf" if random.random() < 0.8 else random.choice(names)
        lines += [f"o {name}", f"v {i} 0 0", f"v {i} 1 0", f"v {i} 0 1", "f -3 -2 -1"]
        if i % 500 == 9:
            lines += ["o curve", "cstype bspline", "deg 1", "curv 0 1 -3 -2 -1", "parm u 0 0 0.5 1 1", "end"]
    path = TMP / "names.obj"
    path.write_text("\n".join(lines), encoding="utf8")
    bpy.ops.wm.obj_import(filepath=str(path))
    require(len(bpy.data.objects) >= 3000)
    return ([(obj.name, obj.data.name, obj.data.vertices[0].co.x if obj.type == 'MESH' and obj.data.vertices else None)
             for obj in bpy.data.objects], [mesh.name for mesh in bpy.data.meshes],
            [obj.name for obj in bpy.context.collection.objects])


for index in range(4):
    case(f"obj_names_{index}", obj_names)


def custom_normals():
    """Normals from NumPy arrays and lists of all kinds, also wrong ones, where the error must be the same too."""
    bpy.ops.mesh.primitive_monkey_add()
    mesh = bpy.context.object.data
    result = []
    for name, count in (("normals_split_custom_set", len(mesh.loops)),
                        ("normals_split_custom_set_from_vertices", len(mesh.vertices))):
        good = np.array([[random.uniform(-1.5, 1.5) for _ in range(3)] for _ in range(count)], np.float32)
        good[::7] = 0
        broken = good.copy()
        broken[3] = np.nan, np.inf, -np.inf
        for normals in (good, good.astype(np.float64), good.astype(np.int32), good.astype(">f4"), good[::-1],
                        np.asfortranarray(good), good.tolist(), good.ravel(), good[:, :2], good[:-1], good[:0], np.asmatrix(good), Matrix.Identity(3),
                        good.reshape(1, -1, 3), good.astype(np.complex64), memoryview(good), b"no", None, broken):
            mesh.normals_split_custom_set([(0, 0, 0)] * len(mesh.loops))
            result.append((attempt(getattr(mesh, name), normals), read(mesh.corner_normals, "vector", 3)))
    return result


case("custom_normals", custom_normals)


def glb_import(**settings):
    """Plain meshes, and ones that need a temporary object for their skin or shape keys."""
    glb_export(False)
    for i in range(6):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, location=(i, 0, 0))
        bpy.context.object.data.materials.append(bpy.data.materials[i % 2])
        for polygon in bpy.context.object.data.polygons:
            polygon.use_smooth = random.random() < 0.5
    path = str(TMP / "import.glb")
    bpy.ops.export_scene.gltf(filepath=path)
    clear()
    bpy.ops.import_scene.gltf(filepath=path, **settings)
    require(len(bpy.data.meshes) >= 7)
    return everything(), [(obj.name, [group.name for group in obj.vertex_groups]) for obj in bpy.data.objects]


case("glb_import", glb_import)
case("glb_import_flat", glb_import, import_shading='FLAT')
