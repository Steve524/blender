# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Mesh modifiers and mesh operators, on closed, open and broken meshes."""

import math
import random
import sys
import time
from collections import namedtuple
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

sys.path.append(str(Path(__file__).parent))
from common import (
    activate, add, add_camera, attempt, attributes, case, case_near, changed, coords, edit_mode, editor, evaluated,
    evaluated_mesh, jitter, mesh_data, modifier, moved, noise_image, object_mode, pixels, play, positions,
    primitive, read, render, require, require_distinct, set_all, TMP, uniform, use_cycles, weights,
    with_and_without)

choice = random.choice
Place = namedtuple("Place", "location rotation scale", defaults=((0, 0, 0), (1, 1, 1)))


def with_modifier(kind, base="monkey", **settings):
    """The mesh of a primitive with one modifier. A setting that is a `Place` becomes an object there."""
    obj = primitive(base, location=(0.1, 0.2, -0.1), rotation=(0.2, 0, 0.4))
    if "vertex_group" in settings:
        weights(obj)
    before = evaluated_mesh(obj)
    places = {name: value for name, value in settings.items() if isinstance(value, Place)}
    objects = {name: add(None, name) for name in places}
    bpy.context.view_layer.update()
    modifier(obj, kind, **settings | objects)
    # Only now, because a hook starts from where its object is when it gets it.
    for name, place in places.items():
        objects[name].location, objects[name].rotation_euler, objects[name].scale = place
    after = evaluated_mesh(obj)
    require(changed(before, after))
    return after


# --- Modifiers ---

GROUP = {"vertex_group": "group"}
FALLOFFS = ("NONE", "CURVE", "SMOOTH", "SPHERE", "ROOT", "SHARP", "LINEAR", "CONSTANT", "INVERSE_SQUARE")
MODIFIERS = {
    'REMESH': [dict(mode=mode, octree_depth=5) for mode in ('SHARP', 'SMOOTH', 'BLOCKS')],
    'WELD': [dict(merge_threshold=0.1), dict(merge_threshold=0.3, mode='CONNECTED'), dict(merge_threshold=1)],
    'EDGE_SPLIT': [dict(split_angle=0.1), dict(split_angle=0.6)],
    'SUBSURF': [
        dict(levels=2, subdivision_type=kind, uv_smooth=uv) for kind in ('CATMULL_CLARK', 'SIMPLE')
        for uv in ('NONE', 'PRESERVE_CORNERS', 'PRESERVE_BOUNDARIES', 'SMOOTH_ALL')],
    'SOLIDIFY': [
        dict(thickness=0.2, solidify_mode='EXTRUDE'), dict(thickness=0.2, offset=0.5, use_even_offset=True, **GROUP),
        dict(thickness=0.2, solidify_mode='EXTRUDE', use_rim_only=True, use_quality_normals=True),
        *(dict(thickness=0.2, solidify_mode='NON_MANIFOLD', nonmanifold_thickness_mode=thickness,
               nonmanifold_boundary_mode=boundary)
          for thickness in ('FIXED', 'EVEN', 'CONSTRAINTS') for boundary in ('NONE', 'ROUND', 'FLAT'))],
    'SCREW': [
        dict(screw_offset=0.4, iterations=2, steps=9), dict(angle=2, axis='X', use_merge_vertices=True),
        dict(use_smooth_shade=False, use_normal_calculate=True, use_stretch_u=True, screw_offset=1, axis='Y')],
    'DECIMATE': [dict(ratio=0.3), dict(ratio=0.5, use_symmetry=True), dict(ratio=0.4, **GROUP)],
    'TRIANGULATE': [dict(ngon_method='BEAUTY', quad_method='BEAUTY'), dict(quad_method='LONGEST_DIAGONAL')],
    'LAPLACIANSMOOTH': [dict(lambda_factor=1, iterations=2)],
    'WIREFRAME': [dict(thickness=0.05)],
    'ARRAY': [
        dict(count=4), dict(count=5, use_merge_vertices=True, merge_threshold=0.05, offset_u=0.1),
        dict(count=3, use_merge_vertices=True, merge_threshold=0.2, base="grid"),
        dict(count=6, use_relative_offset=False, use_object_offset=True,
             offset_object=Place((0.5, 1.1, 0.2), (0, 0, 0.5), (0.9, 0.9, 0.9)))],
    'CAST': [
        dict(cast_type='SPHERE'), dict(cast_type='CUBOID', size=0.8, **GROUP),
        dict(cast_type='CYLINDER', radius=1.2, factor=0.9, object=Place((0.3, 0, 0.2), (0, 0.4, 0))),
        dict(cast_type='SPHERE', use_transform=True, factor=-0.6, object=Place((0.3, 0, 0.2), (0, 0.4, 0)))],
    'SIMPLE_DEFORM': [
        dict(deform_method='TWIST', deform_axis='Z', limits=(0.1, 0.8), angle=1.5),
        dict(deform_method='BEND', deform_axis='X', angle=-2, origin=Place((0.2, 0.1, 0), (0.3, 0, 0.2)), **GROUP),
        dict(deform_method='TAPER', deform_axis='Y', factor=0.7, lock_x=True),
        dict(deform_method='STRETCH', factor=-0.4, origin=Place((0.2, 0.1, 0)), invert_vertex_group=True, **GROUP)],
    'WARP': [dict(object_from=Place((0.1, 0, 0)), object_to=Place((0.4, 0.5, 0.6), (0.3, 0.2, 0), (1.2, 1, 1)),
                  falloff_type=falloff, falloff_radius=1.4, use_volume_preserve=index % 2 == 0,
                  **(GROUP if index % 3 == 0 else {})) for index, falloff in enumerate(FALLOFFS)],
    'HOOK': [dict(object=Place((0.4, 0.5, 0.6), (0.3, 0.2, 0)), falloff_type=falloff, falloff_radius=1.4, strength=0.8,
                  use_falloff_uniform=index % 2 == 0, **GROUP) for index, falloff in enumerate(FALLOFFS)],
    'WAVE': [
        dict(time_offset=-12), dict(time_offset=-9, use_normal=True, **GROUP),
        dict(time_offset=-4, use_cyclic=False, falloff_radius=4, use_y=False, base="grid"),
        dict(time_offset=-15, lifetime=12, width=0.6, narrowness=3)],
    'MASK': [
        dict(threshold=0.4, **GROUP), dict(threshold=0.4, use_smooth=True, **GROUP),
        dict(threshold=0.6, use_smooth=True, invert_vertex_group=True, **GROUP)],
}
for kind, variants in MODIFIERS.items():
    for index, settings in enumerate(variants):
        case(f"{kind.lower()}_{index}", with_modifier, kind, **settings)

SKIP = {'NODES', 'FLUID', 'COLLISION', 'SURFACE', 'EXPLODE', 'PARTICLE_INSTANCE', 'PARTICLE_SYSTEM', 'MULTIRES'}
LINE = [(i * 0.37 % 1, i * 0.61 % 1, i * 0.13 % 1) for i in range(12)]
BARE = {
    "empty": ([], [], []),
    "points": (LINE, [], []),
    "wire": (LINE, [(i, i + 1) for i in range(11)], []),
    "loose": ([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0.2), (2, 2, 2), (3, 2, 2)], [(4, 5)], [(0, 1, 2, 3)]),
}
OPERATORS = {
    'remove_doubles': dict(threshold=0.3), 'normals_make_consistent': {}, 'beautify_fill': {},
    'decimate': dict(ratio=0.5),
    'vertices_smooth_laplacian': {}, 'bevel': dict(offset=0.1, segments=2), 'edge_split': {}, 'convex_hull': {},
    'quads_convert_to_tris': {}, 'set_normals_from_faces': {}}


def bare(shape):
    """Meshes without faces, edges or anything at all. Blood refuses slices that C++ never looked at."""
    result = {}
    for kind in [item.identifier for item in bpy.types.Modifier.bl_rna.properties['type'].enum_items]:
        if kind in SKIP or kind.startswith(('GREASE', 'LINEART')):
            continue
        mesh = bpy.data.meshes.new("mesh")
        mesh.from_pydata(*BARE[shape])
        obj = add(mesh)
        if obj.modifiers.new(kind, kind):
            for frame in (1, 2, 3):
                bpy.context.scene.frame_set(frame)
            result[kind] = evaluated_mesh(obj)
        bpy.data.objects.remove(obj)
    for name, settings in OPERATORS.items():
        mesh = bpy.data.meshes.new("mesh")
        mesh.from_pydata(*BARE[shape])
        edit_mode(add(mesh))
        attempt(getattr(bpy.ops.mesh, name), **settings)
        object_mode()
        result[name] = mesh_data(mesh)
    return result


for shape in BARE:
    case(f"bare_{shape}", bare, shape)


def ocean(**settings):
    result = with_modifier('OCEAN', "grid", viewport_resolution=6, resolution=6, time=1.7, wave_scale=1.5,
                           use_foam=True,
                           foam_layer_name="foam", foam_coverage=0.3, use_normals=True, use_spray=True,
                           spray_layer_name="spray", **settings)
    require({"foam", "spray"} <= result["attributes"].keys(), "no foam")
    return result


for spectrum in ('PHILLIPS', 'PIERSON_MOSKOWITZ', 'JONSWAP', 'TEXEL_MARSEN_ARSLOE'):
    case(f"ocean_{spectrum}", ocean, spectrum=spectrum, geometry_mode='GENERATE')
case("ocean_displace", ocean, geometry_mode='DISPLACE', invert_spray=True, choppiness=0.4)
case("ocean_calm", ocean, geometry_mode='GENERATE', choppiness=0)


def boolean(solver, operation, offset):
    obj = primitive("monkey")
    cutter = primitive("cube", size=1.2, location=(offset, offset, 0.1), rotation=(0.2, 0.1, 0.3))
    faces = len(obj.data.polygons)
    modifier(obj, 'BOOLEAN', object=cutter, solver=solver, operation=operation)
    result = evaluated_mesh(obj)
    require(len(result["faces"]) != faces)
    mesh = evaluated(obj).data
    # C++ orders the edges by memory address, so leave them out.
    return coords(obj), result["faces"], read(mesh.loops, "vertex_index", 1, "i4"), read(mesh.uv_layers[0].uv,
                                                                                         "vector", 2)


for solver in ('FLOAT', 'EXACT'):
    for operation in ('UNION', 'DIFFERENCE', 'INTERSECT'):
        case(f"boolean_{solver}_{operation}", boolean, solver, operation, 0.3)


def boolean_manifold(operation):
    obj = primitive("uv_sphere", segments=24, ring_count=12)
    modifier(obj, 'BOOLEAN', object=primitive("cube", size=1.3, location=(0.3, 0.3, 0.1)), solver='MANIFOLD',
             operation=operation)
    result = coords(obj)
    require(len(result) != 24 * 11 * 3 + 6)
    return result, evaluated_mesh(obj)["faces"]


for operation in ('UNION', 'DIFFERENCE', 'INTERSECT'):
    case(f"boolean_MANIFOLD_{operation}", boolean_manifold, operation)


def wall_with_windows(count):
    """This makes large faces from many triangles."""
    wall = primitive("cube", size=1)
    wall.scale = (3 * count + 1, 1, 3 * count + 1)
    verts, faces = [], []
    for i in range(count * count):
        x, z = 3 * (i % count) - 1.5 * count + 0.7, 3 * (i // count) - 1.5 * count + 0.7
        width, height = random.uniform(0.5, 1), random.uniform(0.5, 1)
        corners = [(x + a * width, b, z + c * height) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
        faces += [[8 * i + k for k in face] for face in
                  ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))]
        verts += corners
    mesh = bpy.data.meshes.new("windows")
    mesh.from_pydata(verts, [], faces)
    windows = bpy.data.objects.new("windows", mesh)
    bpy.context.collection.objects.link(windows)
    modifier(wall, 'BOOLEAN', object=windows, solver='MANIFOLD', operation='DIFFERENCE')
    return wall


def boolean_windows(count):
    wall = wall_with_windows(count)
    result = coords(wall)
    require(len(result) >= 3 * 8 * count * count)  # Each window has 8 corners in the wall.
    return result, evaluated_mesh(wall)["faces"]


for count in (3, 20):
    case(f"boolean_windows_{count}", boolean_windows, count)


def bevel_windows(layer):
    """Bevels faces with many corners, which interpolates all data on corners and points."""
    wall = wall_with_windows(6)
    bpy.ops.object.convert(target='MESH')
    while wall.data.uv_layers:
        wall.data.uv_layers.remove(wall.data.uv_layers[0])
    values = None
    if layer == 'UV':
        values = wall.data.uv_layers.new(name="layer").uv
    elif layer != 'NONE':
        values = wall.data.attributes.new("layer", 'FLOAT2', layer).data
    if values:
        values.foreach_set("vector", [random.random() for _ in range(2 * len(values))])
    before = len(wall.data.vertices)
    modifier(wall, 'BEVEL', width=0.03, segments=3, limit_method='ANGLE')
    result = evaluated_mesh(wall)
    require(len(evaluated(wall).data.vertices) > 2 * before)
    require(layer == 'NONE' or "layer" in evaluated(wall).data.attributes)
    return result


for layer in ('NONE', 'UV', 'CORNER', 'POINT'):
    case(f"bevel_windows_{layer}", bevel_windows, layer)


def copied_weights(mapping, max_distance=0):
    """Copies weights from a body to denser clothes. Many points are equally near to several faces."""
    body = primitive("grid", x_subdivisions=24, y_subdivisions=24)
    body.data.vertices.foreach_set("co", [x + (random.random() < 0.05) * 0.03 for x in read(
        body.data.vertices, "co", 3)])
    for i in range(3):
        group = body.vertex_groups.new(name=f"bone{i}")
        for vertex in body.data.vertices:
            if random.random() < 0.7:
                group.add([vertex.index], random.random(), 'REPLACE')
    clothes = primitive("grid", x_subdivisions=96, y_subdivisions=72)
    clothes.data.vertices.foreach_set("co", [x + (i % 3 == 2) * 0.02 * (i // 3000 % 3) for i, x in enumerate(read(
        clothes.data.vertices, "co", 3))])
    settings = modifier(clothes, 'DATA_TRANSFER', object=body, use_vert_data=True, data_types_verts={'VGROUP_WEIGHTS'},
                        vert_mapping=mapping)
    if max_distance:
        settings.use_max_distance, settings.max_distance = True, max_distance
    bpy.ops.object.datalayout_transfer(modifier=settings.name)
    result = [[(group.group, group.weight) for group in vertex.groups] for vertex in evaluated(clothes).data.vertices]
    require(sum(map(bool, result)) > len(result) / 4)
    require(not max_distance or not all(result))
    return result


def copied_weights_edges():
    """
    Copies weights to points around the ridges of roofs, so two faces are always equally near. For many points in a row
    the nearest place is the same. Blender then keeps the face it found first, also from one chunk of points to the next.
    """
    verts, faces, points = [], [], []
    for i in range(12):
        x, y, length = 10 * i, random.random(), 1 + random.random()
        first = len(verts)
        for side in (-1, 0, 1):
            verts += [(x + side * random.uniform(0.5, 1), y, -abs(side)), (x + side, y + length, -abs(side))]
        faces += [[first + k for k in face] for face in ((0, 2, 3, 1), (2, 4, 5, 3))]
        for _ in range(4):
            place = y + random.random() * length
            points += [(x + random.uniform(-0.2, 0.2), place, random.uniform(0.5, 2)) for _ in range(700)]
    meshes = [bpy.data.meshes.new(name) for name in ("roofs", "points")]
    meshes[0].from_pydata(verts, [], faces)
    meshes[1].from_pydata(points, [], [])
    roofs, clothes = map(add, meshes)
    for i in range(3):
        group = roofs.vertex_groups.new(name=f"bone{i}")
        for k in range(len(verts)):
            group.add([k], random.random(), 'REPLACE')
    modifier(clothes, 'DATA_TRANSFER', object=roofs, use_vert_data=True, data_types_verts={'VGROUP_WEIGHTS'},
             vert_mapping='POLYINTERP_NEAREST')
    bpy.ops.object.datalayout_transfer(modifier=clothes.modifiers[0].name)
    result = [[(group.group, group.weight) for group in vertex.groups] for vertex in evaluated(clothes).data.vertices]
    require(all(result))
    return result


case("copied_weights_edges", copied_weights_edges)
for mapping in ('POLYINTERP_NEAREST', 'POLY_NEAREST'):
    case(f"copied_weights_{mapping}", copied_weights, mapping)
    case(f"copied_weights_{mapping}_limit", copied_weights, mapping, 0.03)


def skin():
    count = random.randint(4, 25)
    mesh = bpy.data.meshes.new("mesh")
    mesh.from_pydata([uniform(-3, 3) for _ in range(count)], [(random.randrange(i), i) for i in range(1, count)], [])
    obj = add(mesh)
    activate(obj)
    bpy.ops.object.modifier_add(type='SKIN')
    obj.modifiers[0].branch_smoothing = random.random()
    for vert in mesh.skin_vertices[0].data:
        vert.radius = uniform(0.05, 0.6, 2)
    result = evaluated_mesh(obj)
    require(len(result["faces"]) > count)
    return result


for index in range(12):
    case(f"skin_{index}", skin)


def explode():
    obj = primitive("ico_sphere", subdivisions=3)
    settings = modifier(obj, 'PARTICLE_SYSTEM').particle_system.settings
    settings.count, settings.frame_end = 100, 5
    modifier(obj, 'EXPLODE', use_edge_cut=True, particle_uv="UVMap")
    result = play(obj, 15, (2, 8, 15))
    require(moved(result[0], result[-1], 0.1))
    return result


def surface_deform(sparse):
    cage = primitive("ico_sphere", radius=1.6, subdivisions=2)
    obj = primitive("monkey")
    before = coords(obj)
    settings = dict(use_sparse_bind=True, vertex_group=weights(obj)) if sparse else {}
    deform = modifier(obj, 'SURFACE_DEFORM', target=cage, **settings)
    bpy.ops.object.surfacedeform_bind(modifier=deform.name)
    require(deform.is_bound, "not bound")
    jitter(cage, 0.3)
    cage.data.update()
    require(moved(before, coords(obj)))
    return coords(obj)


def bound(kind, operator, prop, change, **settings):
    """Modifiers that remember the shape when they are bound. `change` then moves something for them to follow."""
    obj = primitive("monkey")
    weights(obj)
    cage = primitive("ico_sphere", radius=1.9, subdivisions=2) if kind == 'MESH_DEFORM' else None
    item = modifier(obj, kind, **settings, **({"object": cage} if cage else {}))
    activate(obj)
    bpy.context.view_layer.update()
    getattr(bpy.ops.object, operator)(modifier=item.name)
    require(getattr(item, prop), "not bound")
    change(obj, cage)
    item.show_viewport = False
    before = coords(obj)
    item.show_viewport = True
    require(moved(before, coords(obj)))
    return evaluated_mesh(obj)


def move_cage(_obj, cage):
    for vert in cage.data.vertices:
        vert.co *= 1 + 0.3 * math.sin(vert.index * 2.1)
    cage.data.update()


def cast_first(obj, _cage):
    modifier(obj, 'CAST', factor=0.6)
    obj.modifiers.move(1, 0)


def array_caps():
    start, end = primitive("cube", size=0.5), primitive("plane", size=2)
    return with_modifier('ARRAY', count=3, start_cap=start, end_cap=end, use_merge_vertices=True,
                         use_merge_vertices_cap=True, merge_threshold=0.05)


def shrinkwrap():
    obj = primitive("monkey")
    before = coords(obj)
    target = primitive("uv_sphere", radius=0.8)
    result = {}
    for method in ('NEAREST_SURFACEPOINT', 'NEAREST_VERTEX', 'TARGET_PROJECT'):
        wrap = modifier(obj, 'SHRINKWRAP', target=target, wrap_method=method)
        result[method] = coords(obj)
        require(moved(before, result[method]))
        obj.modifiers.remove(wrap)
    return require_distinct(result)


def data_transfer():
    source, obj = primitive("monkey"), primitive("monkey")
    obj.scale = (1.05, 1.02, 0.98)
    layer = obj.data.uv_layers[0].uv
    layer.foreach_set("vector", [0.0] * len(layer) * 2)
    result = {}
    for mapping in ('NEAREST_NORMAL', 'NEAREST_POLYNOR', 'NEAREST_POLY', 'POLYINTERP_NEAREST', 'POLYINTERP_LNORPROJ'):
        transfer = modifier(obj, 'DATA_TRANSFER', object=source, use_loop_data=True, data_types_loops={'UV'},
                            loop_mapping=mapping, islands_precision=0.5)
        result[mapping] = read(evaluated(obj).data.uv_layers[0].uv, "vector", 2)
        require(result[mapping].max() > 0.3)
        obj.modifiers.remove(transfer)
    return result


def lineart(**settings):
    primitive("monkey")
    primitive("cube", location=(1, 1, -1))
    add_camera()
    bpy.ops.object.grease_pencil_add(type='LINEART_SCENE')
    set_all(bpy.context.object.modifiers[0], settings)
    drawing = evaluated(bpy.context.object).data.layers[0].current_frame().drawing
    require(len(drawing.strokes) > 5, "no lines")
    return attributes(drawing), [len(stroke.points) for stroke in drawing.strokes]


case("explode", explode)
case("surface_deform", surface_deform, False)


def baked_ocean():
    """Bakes the waves to images. Blender only uses them after a script has ended."""
    obj = primitive("plane")
    folder = TMP / "ocean"
    folder.mkdir()
    ocean = modifier(obj, 'OCEAN', viewport_resolution=5, resolution=5, use_foam=True, use_normals=True, time=1.5,
                     foam_layer_name="foam", foam_coverage=0.4, frame_start=1, frame_end=2, filepath=str(folder))
    bpy.ops.object.ocean_bake(modifier=ocean.name)
    start, size, files = time.monotonic(), -1, []
    while len(files) < 6 or size != (size := sum(file.stat().st_size for file in files)):
        require(time.monotonic() - start < 60, "the bake didn't finish")
        time.sleep(0.5)
        files = sorted(folder.rglob("*.exr"))
    result = [pixels(bpy.data.images.load(str(file))) for file in files]
    require(min(np.ptp(values) for values in result) > 0.01, "flat")
    return result


case("ocean_baked", baked_ocean)
case("surface_deform_group", surface_deform, True)
case("shrinkwrap", shrinkwrap)
case("array_caps", array_caps)
for index, settings in enumerate((dict(precision=4), dict(precision=4, use_dynamic_bind=True),
                                  dict(precision=3, **GROUP))):
    case(f"mesh_deform_{index}", bound, 'MESH_DEFORM', "meshdeform_bind", "is_bound", move_cage, **settings)
for iterations in (1, 3):
    case(f"laplacian_deform_{iterations}", bound, 'LAPLACIANDEFORM', "laplaciandeform_bind", "is_bind", cast_first,
         iterations=iterations, **GROUP)
case("data_transfer", data_transfer)
case("lineart", lineart)
case("lineart_smooth", with_and_without, lineart, dict(smooth_tolerance=0.4), split_angle=0.6,
     use_offset_towards_custom_camera=True, stroke_depth_offset=0.1, use_image_boundary_trimming=True,
     use_detail_preserve=True)


# --- Normals ---

def normals():
    obj = primitive("monkey")
    result = {"flat": mesh_data(obj.data)["normals"]}
    bpy.ops.object.shade_smooth()
    result["smooth"] = mesh_data(obj.data)["normals"]
    for angle in (20, 45, 70):
        obj.data.set_sharp_from_angle(angle=math.radians(angle))
        result[angle] = mesh_data(obj.data)["normals"]
    require_distinct(result)
    result["groups"] = [obj.data.calc_smooth_groups(use_bitflags=flags) for flags in (False, True)]
    obj.data.calc_tangents()
    result["tangents"] = read(obj.data.loops, "tangent", 3)
    return result


def custom_normals():
    obj = primitive("monkey")
    bpy.ops.object.shade_smooth()
    mesh = obj.data
    result = {}

    def record(name):
        result[name] = evaluated_mesh(obj)["normals"]

    record("before")
    mesh.normals_split_custom_set([Vector(uniform(-1, 1)).normalized() for _ in mesh.loops])
    record("corners")
    mesh.normals_split_custom_set([(0, 0, 0) if i % 3 else (0, 0, 1) for i in range(len(mesh.loops))])
    record("some_zero")
    mesh.normals_split_custom_set_from_vertices([vert.co.normalized() for vert in mesh.vertices])
    record("verts")
    for mode in ('RADIAL', 'DIRECTIONAL'):
        edit = modifier(obj, 'NORMAL_EDIT', mode=mode, target=add(None, "empty", (1, 2, 3)))
        record(mode)
        obj.modifiers.remove(edit)
    for mode in ('FACE_AREA', 'CORNER_ANGLE', 'FACE_AREA_WITH_ANGLE'):
        edit = modifier(obj, 'WEIGHTED_NORMAL', mode=mode, weight=20)
        record(mode)
        obj.modifiers.remove(edit)
    return require_distinct(result)


case("normals", normals)
case("custom_normals", custom_normals)


def shape_key_normals():
    """The normals of shape keys, with sharp edges and custom normals. Ours can give them to numpy without a tuple."""
    obj = primitive("monkey")
    mesh = obj.data
    for polygon in mesh.polygons:
        polygon.use_smooth = random.random() < 0.8
    for edge in mesh.edges:
        edge.use_edge_sharp = random.random() < 0.2
    obj.shape_key_add(name="basis")
    for point in obj.shape_key_add(name="other").data:
        point.co += Vector(uniform(-0.1, 0.1))
    result = []
    for has_custom in (False, True):
        if has_custom:
            mesh.normals_split_custom_set([Vector(uniform(-1, 1)).normalized() for _ in mesh.loops])
        for key in mesh.shape_keys.key_blocks:
            get = getattr(key, "normals_split_get_vector", key.normals_split_get)
            result.append(np.array(get(), dtype="f4"))
            require(len(result[-1]) == len(mesh.loops) * 3)
    return result


case("shape_key_normals", shape_key_normals)


# --- Operators, on random meshes ---

SIZES = (1, 0.5, 0, -1.5)
PRIMITIVES = {
    'create_grid': lambda: dict(x_segments=random.randrange(14), y_segments=random.randrange(14), size=choice(SIZES)),
    'create_icosphere': lambda: dict(subdivisions=random.randrange(5), radius=choice(SIZES)),
    'create_monkey': dict,
    'create_cube': lambda: dict(size=choice(SIZES)),
    'create_circle': lambda: dict(cap_ends=choice((True, False)), cap_tris=choice((True, False)),
                                  segments=random.randrange(3, 60), radius=choice(SIZES)),
    'create_cone': lambda: dict(cap_ends=choice((True, False)), cap_tris=choice((True, False)), depth=choice(SIZES),
                                segments=random.randrange(3, 40), radius1=choice(SIZES), radius2=choice(SIZES)),
}


def to_data(bm):
    mesh = bpy.data.meshes.new("mesh")
    bm.normal_update()
    bm.to_mesh(mesh)
    result = mesh_data(mesh)
    bpy.data.meshes.remove(mesh)
    return result


def create(name):
    result = []
    for _ in range(100):
        bm = bmesh.new()
        bm.loops.layers.uv.new("UVMap")
        for _ in range(choice((1, 1, 3))):  # Later shapes are added to a mesh that has others.
            matrix = Matrix.Translation(uniform(-5, 5)) @ Matrix.Rotation(random.uniform(-7, 7), 4, uniform(-1, 1))
            getattr(bmesh.ops, name)(bm, matrix=matrix, calc_uvs=choice((True, False)), **PRIMITIVES[name]())
        result.append(to_data(bm))
        bm.free()
    require(sum(len(data["faces"]) > 0 for data in result) > 50, "no faces")
    return result


def random_bmesh(triangles):
    bm = bmesh.new()
    uv = dict(calc_uvs=bool(bm.loops.layers.uv.new("UVMap")))
    kind = random.randrange(4)
    if kind == 0:
        bmesh.ops.create_grid(bm, x_segments=random.randrange(2, 16), y_segments=9, size=1, **uv)
    elif kind == 1:
        bmesh.ops.create_icosphere(bm, subdivisions=random.randrange(1, 4), radius=1, **uv)
    elif kind == 2:
        bmesh.ops.create_monkey(bm, **uv)
    else:
        verts = [bm.verts.new(uniform(-1, 1)) for _ in range(random.randrange(6, 40))]
        for _ in range(len(verts) * 2):  # Random triangles share edges in ways that aren't manifold.
            corners = random.sample(verts, 3)
            if not bm.faces.get(corners):
                bm.faces.new(corners)
    amount = choice((0, 0.02, 0.15, 0.6))
    for vert in bm.verts:
        vert.co += Vector(uniform(-amount, amount))
    if random.random() < 0.3:
        bmesh.ops.delete(bm, geom=random.sample(list(bm.faces), len(bm.faces) // 6 + 1), context='FACES')
    if triangles:
        bm.normal_update()
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
    bm.normal_update()
    return bm


def smooth_laplacian(bm):
    verts = random.sample(list(bm.verts), len(bm.verts) * 3 // 4)
    bmesh.ops.smooth_laplacian_vert(
        bm, verts=verts, lambda_factor=choice((0.01, 0.5, 5, -0.3)), lambda_border=choice((0.01, 0.5, 4)), use_x=True,
        use_y=random.random() < 0.8, use_z=random.random() < 0.8, preserve_volume=random.random() < 0.6)


def beautify(bm):
    edges = [e for e in bm.edges if e.is_manifold and random.random() < 0.95]
    bmesh.ops.beautify_fill(bm, faces=list(bm.faces), edges=edges, method=choice(('AREA', 'ANGLE')))


def triangulate(bm):
    bmesh.ops.triangulate(bm, faces=list(bm.faces), ngon_method=choice(('BEAUTY', 'EAR_CLIP')),
                          quad_method=choice(('BEAUTY', 'FIXED', 'ALTERNATE', 'SHORT_EDGE', 'LONG_EDGE')))


def triangulate_ngons(corners):
    """Small polygons go to C++, and larger ones to Blood. The limits are 8 and 16 corners."""
    result = []
    for method in ('BEAUTY', 'EAR_CLIP'):
        bm = bmesh.new()
        for index in range(30):
            angles = [(i + random.uniform(0, 0.9)) / corners * math.tau for i in range(corners)]
            bm.faces.new([bm.verts.new((index * 3 + math.cos(angle) * size, math.sin(angle) * size, size * 0.1))
                          for angle in angles for size in uniform(0.2, 1, 1)])
        bm.normal_update()
        bm.verts.index_update()
        mesh = bpy.data.meshes.new("mesh")
        bm.to_mesh(mesh)
        mesh.calc_loop_triangles()
        result.append(read(mesh.loop_triangles, "vertices", 3, "i4"))
        bmesh.ops.triangulate(bm, faces=list(bm.faces), ngon_method=method)
        require(len(bm.faces) == len(mesh.loop_triangles) == 30 * (corners - 2))
        result.append([[vert.index for vert in face.verts] for face in bm.faces])
        bm.free()
    return result


def convex_hull(bm):
    bmesh.ops.convex_hull(bm, input=list(bm.verts))


def on_random_meshes(func, triangles):
    result, count = [], 0
    for _ in range(100):
        bm = random_bmesh(triangles)
        before = to_data(bm)
        func(bm)
        result.append(to_data(bm))
        count += changed(before, result[-1])
        bm.free()
    require(count > 25, f"only {count} changed")
    return result


for name in PRIMITIVES:
    case(name, create, name)
for func, triangles in ((smooth_laplacian, False), (beautify, True), (triangulate, False), (convex_hull, False)):
    for index in range(3):
        case(f"{func.__name__}_{index}", on_random_meshes, func, triangles)


def random_decimate():
    result, fewer = [], 0
    for _ in range(100):
        bm = random_bmesh(False)
        mesh = bpy.data.meshes.new("mesh")
        bm.to_mesh(mesh)
        bm.free()
        obj = add(mesh)
        group = dict(vertex_group=weights(obj), invert_vertex_group=choice((True, False)),
                     vertex_group_factor=choice((1, 0.3, 20))) if random.random() < 0.4 else {}
        modifier(obj, 'DECIMATE', ratio=choice((0.1, 0.3, 0.5, 0.8)), use_collapse_triangulate=choice((True, False)),
                 use_symmetry=choice((True, False)), symmetry_axis=choice('XYZ'), **group)
        result.append(evaluated_mesh(obj))
        fewer += len(result[-1]["faces"]) < len(mesh.polygons)
    require(fewer > 50, f"only {fewer} have fewer faces")
    return result


def edge_loops(relax, counts=(3, 5, 12, 40), repeats=40):
    result = []
    for _ in range(repeats):
        bm = bmesh.new()
        count = choice(counts)
        verts = [bm.verts.new((i * 0.3, *uniform(-1, 1, 2))) for i in range(count)]
        edges = [bm.edges.new((verts[i], verts[i + 1])) for i in range(count - 1)]
        if random.random() < 0.5:
            edges.append(bm.edges.new((verts[-1], verts[0])))
        before = [vert.co.copy() for vert in verts]
        settings = dict(geom=edges, interpolation=choice(('CUBIC', 'LINEAR')))
        if relax:
            bmesh.ops.relax_edge_loops(bm, iterations=3, even_spacing=choice((True, False)), **settings)
        else:
            bmesh.ops.space_edge_loops_evenly(bm, factor=choice((1, 0.4)), lock_x=choice((True, False)), **settings)
        require(any((a - vert.co).length > 1e-4 for a, vert in zip(before, verts)))
        result.append(to_data(bm))
        bm.free()
    return result


def curve_between():
    """Bends the edge loops of a grid between a few selected points."""
    result = []
    for _ in range(20):
        bm = bmesh.new()
        bmesh.ops.create_grid(bm, x_segments=12, y_segments=5, size=2)
        for vert in bm.verts:
            vert.co.z = random.uniform(-0.3, 0.3)
        before = [vert.co.copy() for vert in bm.verts]
        bmesh.ops.curve_edge_loops_between_selected(
            bm, geom=[vert for vert in bm.verts if random.random() < 0.3], factor=choice((1, 0.5)),
            regular=choice((True, False)),
            extend_loop=choice((True, False)), interpolation=choice(('CUBIC', 'LINEAR')))
        require(any((a - vert.co).length > 1e-3 for a, vert in zip(before, bm.verts)))
        result.append(to_data(bm))
        bm.free()
    return result


case("curve_between_selected", curve_between)
case("random_decimate_0", random_decimate)
case("random_decimate_1", random_decimate)
case("relax_edge_loops", edge_loops, True)
case("space_edge_loops", edge_loops, False)
# Loops with more than 512 points are sampled in several parts.
for name, relax in (("relax", True), ("space", False)):
    case(f"{name}_edge_loops_long", edge_loops, relax, (513, 700, 1537, 3000), 12)


def transform(name, base="monkey", rotation=(0, 0, 0), **settings):
    """A transform tool, on a part of a mesh."""
    obj = primitive(base, location=(1, 0.5, 0), rotation=rotation)
    before = coords(obj)
    edit_mode(obj)
    bpy.ops.mesh.select_mode(type='VERT')
    bpy.ops.mesh.select_random(ratio=0.6, seed=3)
    with editor('VIEW_3D'):
        getattr(bpy.ops.transform, name)(**settings)
    object_mode()
    require(moved(before, coords(obj)))
    return coords(obj)


PROPORTIONAL = dict(use_proportional_edit=True, proportional_size=0.7, proportional_edit_falloff='SPHERE')
for name, variants in {
        "tosphere": [dict(value=1), dict(value=0.4, rotation=(0.3, 0.2, 0.1)), dict(value=0.7, **PROPORTIONAL)],
        "shear": [dict(angle=0.5), dict(angle=-0.8, orient_axis='X', orient_axis_ortho='Z', rotation=(0.3, 0.2, 0.1)),
                  dict(angle=0.4, orient_type='LOCAL', rotation=(0.3, 0.2, 0.1)),
                  dict(angle=0.6, **PROPORTIONAL)]}.items():
    for index, settings in enumerate(variants):
        case(f"{name}_{index}", transform, name, **settings)


def quadriflow(base, **settings):
    obj = primitive(base)
    faces = len(obj.data.polygons)
    bpy.ops.object.quadriflow_remesh(**settings)
    require(len(obj.data.polygons) != faces)
    return mesh_data(obj.data)


for base in ("monkey", "torus", "grid"):
    for index, settings in enumerate((
            dict(target_faces=600), dict(target_faces=1500, seed=5), dict(target_faces=800, use_mesh_symmetry=True),
            dict(target_faces=700, use_preserve_sharp=True, use_preserve_boundary=True, smooth_normals=True))):
        case(f"quadriflow_{base}_{index}", quadriflow, base, mode='FACES', **settings)


def fair(mode):
    bpy.ops.ed.undo_push()  # Sculpt mode needs a first undo step.
    obj = primitive("monkey")
    before = coords(obj)
    bpy.ops.object.mode_set(mode='SCULPT')
    faces = obj.data.attributes.new(".sculpt_face_set", 'INT', 'FACE').data
    faces.foreach_set("value", [1 + (polygon.center.x > 0.3) for polygon in obj.data.polygons])
    with editor('VIEW_3D'):
        bpy.ops.sculpt.face_set_edit(mode=mode, active_face_set=2, strength=1)
    object_mode()
    require(moved(before, coords(obj)))
    return coords(obj)


for mode in ('FAIR_POSITIONS', 'FAIR_TANGENCY'):
    case(mode.lower(), fair, mode)


def unsubdivide():
    obj = primitive("monkey")
    for _ in range(2):
        modifier(obj, 'SUBSURF', levels=1)
    for item in list(obj.modifiers):
        bpy.ops.object.modifier_apply(modifier=item.name)
    count = len(obj.data.vertices)
    jitter(obj, 0.01)
    bpy.ops.object.modifier_add(type='MULTIRES')
    bpy.ops.object.multires_rebuild_subdiv(modifier=obj.modifiers[0].name)
    require(len(obj.data.vertices) < count / 4)
    return mesh_data(obj.data), coords(obj)


case("multires_unsubdivide", unsubdivide)


for corners in (7, 8, 9, 15, 16, 17):
    case(f"triangulate_{corners}_corners", triangulate_ngons, corners)


# --- UV maps and baking ---

def uv_operator(name, **settings):
    obj = primitive("monkey")
    before = read(obj.data.uv_layers[0].uv, "vector", 2)
    edit_mode(obj)
    if name == "unwrap":
        for edge in bmesh.from_edit_mesh(obj.data).edges:
            edge.seam = edge.index % 9 == 0
    getattr(bpy.ops.uv, name)(**settings)
    object_mode()
    after = read(obj.data.uv_layers[0].uv, "vector", 2)
    require(moved(before, after))
    return after


for index, (name, settings) in enumerate((
        ("smart_project", {}), ("unwrap", dict(method='ANGLE_BASED')), ("unwrap", dict(method='CONFORMAL')),
        ("unwrap", dict(method='MINIMUM_STRETCH')), ("pack_islands", dict(rotate=True, shape_method='CONVEX')),
        ("pack_islands", dict(rotate=False, shape_method='AABB')), ("pack_islands", dict(shape_method='CONCAVE')))):
    case(f"uv_{name}_{index}", uv_operator, name, **settings)


def set_pins(mesh, is_pinned):
    layer = mesh.uv_layers[0]
    layer.pin_ensure()
    # `layer.pin` gives items of the wrong type.
    pins = mesh.attributes[f".pn.{mesh.uv_layers[0].name}"].data
    for loop in mesh.loops:
        pins[loop.index].value = is_pinned(loop)


def uv_pinned(method):
    """Unwraps around some pinned corners."""
    obj = primitive("monkey")
    set_pins(obj.data, lambda loop: loop.index % 5 == 0)
    return uv_unwrapped(obj, "unwrap", method=method, margin=0)


def uv_unwrapped(obj, name, **settings):
    before = read(obj.data.uv_layers[0].uv, "vector", 2)
    edit_mode(obj)
    with editor('IMAGE_EDITOR', 'UV'):
        bpy.ops.uv.select_all(action='SELECT')
        getattr(bpy.ops.uv, name)(**settings)
    object_mode()
    after = read(obj.data.uv_layers[0].uv, "vector", 2)
    require(moved(before, after))
    return after


for method in ('ANGLE_BASED', 'CONFORMAL', 'MINIMUM_STRETCH'):
    case(f"uv_pinned_{method}", uv_pinned, method)
case("uv_minimize_stretch", lambda: uv_unwrapped(primitive("monkey"), "minimize_stretch", iterations=20))


def uv_dense(method, kind):
    """Unwraps islands with at least 500 vertices, which have their own solver."""
    obj = primitive("monkey")
    mesh = obj.data
    edit_mode(obj)
    bm = bmesh.from_edit_mesh(mesh)
    for edge in bm.edges:
        edge.seam = all(abs(vert.co.x) < 1e-4 for vert in edge.verts)
    object_mode()
    bpy.ops.object.modifier_apply(modifier=modifier(obj, 'SUBSURF', levels=2).name)
    for vert in mesh.vertices:
        vert.co += Vector(uniform(-0.002, 0.002))
    if kind == "odd":
        # Holes, flipped faces, faces without area and loose ones.
        edit_mode(obj)
        bm = bmesh.from_edit_mesh(mesh)
        faces = list(bm.faces)
        for face in random.sample(faces, 60):
            face.normal_flip()
        for face in random.sample(faces, 40):
            face.verts[0].co = face.verts[1].co
        bmesh.ops.delete(bm, geom=random.sample(faces, 60), context='FACES')
        bm.faces.new([bm.verts.new(co) for co in ((3, 0, 0), (3, 1, 0), (3, 0, 1))])
        bmesh.update_edit_mesh(mesh)
        object_mode()
    elif kind == "pinned":
        set_pins(mesh, lambda loop: loop.vertex_index % 97 == 0)
    elif kind == "far":
        # Too far from the origin for that solver.
        for vert in mesh.vertices:
            vert.co.x += 1000
    require(len(mesh.vertices) > 5000)
    uvs = uv_unwrapped(obj, "unwrap", method=method, margin=0.01)
    if kind != "odd":
        return uvs
    # The last digits can make packing put an island somewhere else. The lengths of edges only depend on its
    # shape, and the way that faces turn only changes if it's mirrored.
    uvs = np.asarray(uvs, dtype="f8").reshape(-1, 2)
    following = np.arange(1, len(uvs) + 1)
    for polygon in mesh.polygons:
        following[polygon.loop_indices[-1]] = polygon.loop_start
    edges = uvs[following] - uvs
    edges /= np.linalg.norm(edges)
    lengths = np.linalg.norm(edges, axis=1)
    starts = [polygon.loop_start for polygon in mesh.polygons]
    first = np.repeat(uvs[starts], np.diff([*starts, len(uvs)]), axis=0)
    a, b = uvs - first, uvs[following] - first
    areas = np.add.reduceat(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], starts)
    # Faces that are nearly flat can turn either way with the last digits.
    is_clear = np.abs(areas) > 1e-6 * np.add.reduceat(lengths, starts)
    require(is_clear.mean() > 0.9)
    return np.concatenate([lengths, np.sign(areas) * is_clear])


def uv_dense_live():
    """Moves one pin with live unwrap on, which solves for the other UVs again."""
    uv_dense('CONFORMAL', "pinned")
    obj = bpy.context.object
    before = read(obj.data.uv_layers[0].uv, "vector", 2)
    edit_mode(obj)
    settings = bpy.context.scene.tool_settings
    settings.use_uv_select_sync = False
    with editor('IMAGE_EDITOR', 'UV'):
        bpy.context.space_data.uv_editor.use_live_unwrap = True
        bm = bmesh.from_edit_mesh(obj.data)
        # A pin in the large island, away from its border.
        pin = next(vert for vert in bm.verts if vert.index % 97 == 0 and vert.co.y > 0.3 and abs(vert.co.x) > 0.1
                   and not any(edge.seam or edge.is_boundary for edge in vert.link_edges))
        for face in bm.faces:
            for loop in face.loops:
                loop.uv_select_vert = loop.vert == pin
                loop.uv_select_edge = False
        bmesh.update_edit_mesh(obj.data)
        bpy.ops.transform.translate(value=(0.03, 0.02, 0))
    object_mode()
    after = read(obj.data.uv_layers[0].uv, "vector", 2)
    require((before != after).sum() > 1000, "only the pin moved")
    return after


for method in ('ANGLE_BASED', 'CONFORMAL'):
    for kind in ("plain", "odd", "pinned"):
        # The solver of these isn't the one of C++.
        case_near(f"uv_dense_{kind}_{method}", 1e-6, uv_dense, method, kind)
    case(f"uv_dense_far_{method}", uv_dense, method, "far")
case_near("uv_dense_live", 1e-6, uv_dense_live)


def uv_paste():
    """Copies UVs to a mesh of the same shape, with its elements in another order."""
    width, height = choice(((3, 2), (4, 3), (5, 2)))
    verts = [(x, y, 0) for y in range(height + 1) for x in range(width + 1)]
    faces = [[y * (width + 1) + x, y * (width + 1) + x + 1, (y + 1) * (width + 1) + x + 1, (y + 1) * (width + 1) + x]
             for y in range(height) for x in range(width)]
    del faces[1]
    order = random.sample(range(len(verts)), len(verts))
    objects = []
    for shuffle in (False, True):
        if shuffle:
            verts = [verts[i] for i in order]
            faces = random.sample([[order.index(i) for i in face] for face in faces], len(faces))
        mesh = bpy.data.meshes.new("mesh")
        mesh.from_pydata(verts, [], faces)
        layer = mesh.uv_layers.new(name="UVMap").uv
        scale = 0.01 if shuffle else 0.1
        for loop in mesh.loops:
            x, y, _ = verts[loop.vertex_index]
            layer[loop.index].vector = (x * scale, y * scale + x * x * scale * 0.1)
        objects.append(add(mesh))
    for obj, func in zip(objects, (bpy.ops.uv.copy, bpy.ops.uv.paste)):
        edit_mode(obj)
        with editor('IMAGE_EDITOR', 'UV'):
            bpy.ops.uv.select_all(action='SELECT')
            func()
        object_mode()
    return read(objects[1].data.uv_layers[0].uv, "vector", 2)


def uv_pastes():
    result = [uv_paste() for _ in range(12)]
    require(sum(uv.max() > 0.15 for uv in result) >= 4)  # Blender doesn't recognize every shape.
    return result


case("uv_paste", uv_pastes)


def bake(kind, use_selected_to_active=False, normal_space='TANGENT', some_smooth=False, **settings):
    use_cycles()
    obj = primitive("monkey")
    image = noise_image(64, 64, high=0)
    material = bpy.data.materials.new("material")
    material.use_nodes = True
    texture = material.node_tree.nodes.new('ShaderNodeTexImage')
    texture.image = image
    material.node_tree.nodes.active = texture
    obj.data.materials.append(material)
    if use_selected_to_active:
        sphere = primitive("uv_sphere", radius=1.1)
        sphere.select_set(True)
        if some_smooth:
            for polygon in (*obj.data.polygons, *sphere.data.polygons):
                polygon.use_smooth = random.random() < 0.5
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
    bpy.ops.object.bake(type=kind, margin=6, use_selected_to_active=use_selected_to_active, normal_space=normal_space,
                        **settings)
    result = pixels(image)
    # If all rays miss, the image has only one or two colors. A flat mesh without other objects does too.
    if (kind, use_selected_to_active, normal_space) != ('NORMAL', False, 'TANGENT'):
        require(len(np.unique(result.reshape(-1, 4).round(2), axis=0)) > 50, "flat")
    return result


SELECTED = dict(use_selected_to_active=True, cage_extrusion=0.3)
case("bake_normal", bake, 'NORMAL', normal_space='OBJECT', margin_type='EXTEND')
case("bake_selected", with_and_without, bake, SELECTED, 'NORMAL', margin_type='EXTEND')
case("bake_selected_object", with_and_without, bake, SELECTED, 'NORMAL', normal_space='OBJECT',
     margin_type='ADJACENT_FACES')
case("bake_selected_smooth", with_and_without, bake, dict(some_smooth=True), 'NORMAL', margin_type='EXTEND', **SELECTED)
case("bake_position", bake, 'POSITION', margin_type='ADJACENT_FACES')


def freestyle(use_freestyle=False, bezier=False):
    primitive("torus")
    add_camera()
    use_cycles()
    bpy.context.view_layer.use_freestyle = True
    lines = bpy.context.view_layer.freestyle_settings.linesets.new("lines")
    lines.linestyle = bpy.data.linestyles.new("white")
    lines.linestyle.color = (1, 1, 1)
    if bezier:
        lines.linestyle.geometry_modifiers.new("bezier", 'BEZIER_CURVE')
    return render(use_freestyle=use_freestyle)


case("freestyle", with_and_without, freestyle, dict(use_freestyle=True))
case("freestyle_bezier", with_and_without, freestyle, dict(bezier=True), use_freestyle=True)


def mesh_centers():
    """Moves the origin to a center of the mesh, and hides a part of it."""
    result = {}
    for kind in ('ORIGIN_GEOMETRY', 'ORIGIN_CENTER_OF_MASS', 'ORIGIN_CENTER_OF_VOLUME'):
        obj = primitive("monkey", location=(1, 2, 3))
        bpy.ops.object.origin_set(type=kind, center='MEDIAN')
        result[kind] = tuple(obj.location)
    require_distinct(result)
    edit_mode(obj)
    bpy.ops.mesh.select_all(action='DESELECT')
    bpy.ops.mesh.select_random(ratio=0.3, seed=2)
    bpy.ops.mesh.hide()
    object_mode()
    mesh = obj.data
    result["hidden"] = [read(items, "hide", 1, "?") for items in (mesh.vertices, mesh.edges, mesh.polygons)]
    require(all(0 < hidden.sum() < len(hidden) for hidden in result["hidden"]), "nothing hidden")
    return result


case("mesh_centers", mesh_centers)


def warp(**settings):
    """Bends the vertices around the 3D cursor."""
    obj = primitive("grid", x_subdivisions=12, y_subdivisions=5, size=3)
    obj.rotation_euler, obj.scale = (0.2, 0.3, 0.4), (1, 1.5, 0.8)
    bpy.context.scene.cursor.location = (0.3, -1.2, 0.4)
    before = positions(obj.data)
    edit_mode(obj)
    bpy.ops.transform.vertex_warp(**settings)
    object_mode()
    require(moved(before, positions(obj.data)))
    return mesh_data(obj.data)


VIEW = tuple(tuple(row) for row in Euler((0.5, 0.2, 0.9)).to_matrix().to_4x4())
for index, settings in enumerate((
        dict(warp_angle=2.0), dict(warp_angle=-6.2, offset_angle=0.7), dict(warp_angle=1.0, min=-0.5, max=0.8),
        dict(warp_angle=3.0, viewmat=VIEW, center=(0.1, 2, -0.3)))):
    case(f"warp_tool_{index}", warp, **settings)


def transfer_tool(**settings):
    """Copies UVs to another mesh, and first finds how the two fit together."""
    source = primitive("monkey")
    target = primitive("monkey", location=(0.6, 0.2, 0.1), rotation=(0.3, 0.2, 0.1))
    uvs = target.data.uv_layers[0].uv
    uvs.foreach_set("vector", [0.0] * len(uvs) * 2)
    target.select_set(True)
    source.select_set(True)
    bpy.context.view_layer.objects.active = source
    bpy.ops.object.data_transfer(data_type='UV', layers_select_src='ACTIVE', layers_select_dst='ACTIVE', **settings)
    result = read(target.data.uv_layers[0].uv, "vector", 2)
    require(result.max() > 0.1, "no UVs")
    return result


case("transfer_fitted", transfer_tool, use_auto_transform=True, loop_mapping='NEAREST_POLYNOR')
case("transfer_islands", transfer_tool, islands_precision=0.7, loop_mapping='POLYINTERP_NEAREST')
