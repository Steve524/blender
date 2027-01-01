# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Things that deform: lattices, armatures, curves, bevel profiles and inverse kinematics."""

import math
import random
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.append(str(Path(__file__).parent))
from common import (
    add, attributes, case, case_near, coords, editor, evaluated, evaluated_mesh, modifier, moved, object_mode, positions,
    primitive, require, require_curve_type, require_distinct, set_all, uniform, weights, with_and_without)


def grease_pencil():
    bpy.ops.object.grease_pencil_add(type='MONKEY')
    return bpy.context.object


def stroke_coords(obj):
    layers = evaluated(obj).data.layers
    return np.concatenate([positions(layer.current_frame().drawing) for layer in layers])


def try_all(obj, kind, variants, read=coords, **shared):
    """The result of one modifier with different settings. Each has to move the object, in its own way."""
    before = read(obj)
    result = {}
    for name, settings in variants.items():
        item = modifier(obj, kind, **shared, **settings)
        result[name] = read(obj)
        require(moved(before, result[name]), f"{name} has no effect")
        obj.modifiers.remove(item)
    return require_distinct(result)


# --- Lattice ---

def lattice(kinds=('KEY_BSPLINE',) * 3, size=(3, 4, 2), group=False):
    data = bpy.data.lattices.new("lattice")
    data.points_u, data.points_v, data.points_w = size
    data.interpolation_type_u, data.interpolation_type_v, data.interpolation_type_w = kinds
    obj = add(data)
    obj.scale, obj.rotation_euler = (3, 2.5, 2.2), (0.2, 0.1, 0.3)
    for point in data.points:
        point.co_deform = [x + random.uniform(-0.2, 0.2) for x in point.co_deform]
    if group:
        data.vertex_group = weights(obj)
    return obj


def lattice_mesh():
    kinds = ('KEY_LINEAR', 'KEY_CARDINAL', 'KEY_CATMULL_ROM', 'KEY_BSPLINE')
    obj = primitive("monkey")
    group = weights(obj)
    cage = lattice()
    return try_all(obj, 'LATTICE', {
        **{kind: dict(object=lattice((kind, kinds[i - 1], kinds[i - 2]))) for i, kind in enumerate(kinds)},
        "group": dict(object=cage, vertex_group=group), "strength": dict(object=cage, strength=0.4),
        "inverted": dict(object=cage, vertex_group=group, invert_vertex_group=True),
        "lattice_group": dict(object=lattice(group=True)), "flat": dict(object=lattice(size=(5, 1, 3)))})


def lattice_other():
    cage = lattice()
    pencil = grease_pencil()
    bpy.ops.object.text_add()
    return (try_all(bpy.context.object, 'LATTICE', {"text": {}}, object=cage),
            try_all(pencil, 'GREASE_PENCIL_LATTICE', {"full": {}, "half": dict(strength=0.5)}, stroke_coords,
                    object=cage))


# --- Armature ---

def armature(segments=1):
    obj = add(bpy.data.armatures.new("armature"))
    bpy.ops.object.mode_set(mode='EDIT')
    parent = None
    for i in range(3):
        bone = obj.data.edit_bones.new(f"bone{i}")
        bone.head, bone.tail = (0.1 * i, 0, i * 0.8 - 1), (0.1 * i + 0.1, 0, i * 0.8 - 0.2)
        set_all(bone, dict(parent=parent, bbone_segments=segments, envelope_distance=0.5, head_radius=0.3,
                           tail_radius=0.2))
        parent = bone
    object_mode()
    for i, bone in enumerate(obj.pose.bones):
        set_all(bone, dict(rotation_mode='XYZ', rotation_euler=(0.3 * i, 0.5, 0.9), scale=(1, 1 + 0.1 * i, 1),
                           bbone_curveinx=0.1))
    return obj


def bone_weights(obj, points):
    for i in range(3):
        group = obj.vertex_groups.new(name=f"bone{i}")
        for index, point in enumerate(points):
            if index % 6:
                group.add([index], max(0, 1 - abs(point.co[2] + 0.5 - i * 0.7)), 'REPLACE')


ENVELOPES = dict(use_vertex_groups=False, use_bone_envelopes=True)
VOLUME = dict(use_deform_preserve_volume=True)


def armature_mesh(segments):
    obj = primitive("monkey")
    bone_weights(obj, obj.data.vertices)
    group = weights(obj)
    rig = armature(segments)
    result = try_all(obj, 'ARMATURE', {
        "groups": {}, "envelopes": ENVELOPES, "both": dict(use_bone_envelopes=True), "volume": VOLUME,
        "envelope_volume": ENVELOPES | VOLUME, "mask": dict(vertex_group=group),
        "inverted": dict(vertex_group=group, invert_vertex_group=True)}, object=rig)
    modifier(obj, 'ARMATURE', object=rig)
    second = modifier(obj, 'ARMATURE', object=armature(2), vertex_group=group)
    result["chain"] = coords(obj)
    second.use_multi_modifier = True
    result["multi"] = coords(obj)
    obj.modifiers.remove(second)
    rig.data.bones["bone1"].use_deform = False
    result["not_deforming"] = coords(obj)
    require_distinct(result)
    modifier(obj, 'CORRECTIVE_SMOOTH', factor=0.5, iterations=5)  # Asks the armature for matrices.
    return result, coords(obj)


def armature_other():
    rig = armature(4)
    pencil = grease_pencil()
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.parent_set(type='ARMATURE_AUTO')
    pencil.modifiers.clear()
    cage = add(bpy.data.lattices.new("lattice"))
    cage.data.points_u = cage.data.points_v = cage.data.points_w = 4
    cage.scale = (2, 2, 2)
    bone_weights(cage, cage.data.points)
    modifier(cage, 'ARMATURE', object=rig)
    bpy.ops.curve.primitive_bezier_circle_add(radius=0.35)
    curve = bpy.context.object
    return (try_all(primitive("monkey"), 'LATTICE', {"lattice": {}}, object=cage),
            try_all(curve, 'ARMATURE', {"curve": ENVELOPES}, object=rig),
            try_all(pencil, 'GREASE_PENCIL_ARMATURE', {"plain": ENVELOPES, "volume": ENVELOPES | VOLUME},
                    stroke_coords, object=rig))


def armature_constraint():
    rig = armature(4)
    empty = add(None, "empty", (0.5, 0.2, 0.3))
    constraint = empty.constraints.new('ARMATURE')
    for i, weight in enumerate((0.3, 0.7, 0.4)):
        set_all(constraint.targets.new(), dict(target=rig, subtarget=f"bone{i}", weight=weight))
    result = {}
    for name, settings in {"plain": {}, "envelopes": dict(use_bone_envelopes=True), "volume": VOLUME}.items():
        set_all(constraint, settings)
        bpy.context.view_layer.update()
        result[name] = np.array(evaluated(empty).matrix_world)
    return require_distinct(result)


case("lattice_mesh", lattice_mesh)
case("lattice_other", lattice_other)
case("armature_mesh", armature_mesh, 1)
case("armature_bendy", armature_mesh, 6)
case("armature_other", armature_other)
case("armature_constraint", armature_constraint)


def automatic_weights():
    obj, rig = primitive("monkey"), armature()
    obj.select_set(True)
    bpy.ops.object.parent_set(type='ARMATURE_AUTO')
    result = weight_table(obj)
    require((result.max(axis=0) > 0).sum() == 3, "no weights")
    return result


def weight_table(obj):
    result = np.zeros((len(obj.data.vertices), len(obj.vertex_groups)), dtype="f4")
    for vert in obj.data.vertices:
        for group in vert.groups:
            result[vert.index, group.group] = group.weight
    return result


def automatic_weights_body(bones, loose):
    """Something like a body, with many bones that have several segments. `loose` adds vertices without a face."""
    points = [(0, 0, z) for z in (0, 0.5, 1, 1.4)] + [(x, 0, 1) for x in (0.5, 1, -0.5, -1)]
    points += [(x, 0, z) for x in (0.2, -0.2) for z in (-0.6, -1.2)]
    mesh = bpy.data.meshes.new("body")
    mesh.from_pydata(points, [(0, 1), (1, 2), (2, 3), (2, 4), (4, 5), (2, 6), (6, 7), (0, 8), (8, 9), (0, 10), (10, 11)], [])
    obj = add(mesh)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    for kind, settings in (('SKIN', {}), ('SUBSURF', dict(levels=2))):
        bpy.ops.object.modifier_apply(modifier=modifier(obj, kind, **settings).name)
    for vert in obj.data.vertices:
        vert.co += Vector(uniform(-0.002, 0.002))
    if loose:
        obj.data.vertices.add(5)
        for vert in obj.data.vertices[-5:]:
            vert.co = uniform(-1, 1)
    bpy.ops.object.armature_add()
    rig = bpy.context.object
    bpy.ops.object.mode_set(mode='EDIT')
    for i in range(bones):
        bone = rig.data.edit_bones.new(f"bone{i}")
        bone.head = uniform(-0.8, 0.8)
        bone.tail = bone.head + Vector(uniform(-0.3, 0.3))
        bone.bbone_segments = 3 if i % 4 == 3 else 1
    bpy.ops.object.mode_set(mode='OBJECT')
    obj.select_set(True)
    bpy.ops.object.parent_set(type='ARMATURE_AUTO')
    result = weight_table(obj)
    require((result.max(axis=0) > 0).sum() > 3, "no weights")
    return result


# The solver of this port isn't the one of C++.
case_near("automatic_weights", 1e-6, automatic_weights)
case_near("automatic_weights_body", 1e-6, automatic_weights_body, 12, False)
case_near("automatic_weights_many_bones", 1e-6, automatic_weights_body, 50, False)
case_near("automatic_weights_loose_verts", 1e-6, automatic_weights_body, 12, True)


# --- Curves ---

def random_spline(curve, kind, count):
    spline = curve.splines.new(kind)
    points = spline.bezier_points if kind == 'BEZIER' else spline.points
    points.add(count - 1)
    spline.use_cyclic_u = random.random() < 0.5
    spline.resolution_u = random.choice((1, 3, 12))
    spline.tilt_interpolation = random.choice(('LINEAR', 'CARDINAL', 'BSPLINE', 'EASE'))
    spline.radius_interpolation = random.choice(('LINEAR', 'CARDINAL', 'BSPLINE', 'EASE'))
    for index, point in enumerate(points):
        place = [index * 0.4, *uniform(-1, 1, 2)]
        if kind == 'BEZIER':
            point.co, point.handle_left, point.handle_right = place, uniform(-1, 1), uniform(-1, 1)
            point.handle_left_type = random.choice(('FREE', 'VECTOR', 'ALIGNED', 'AUTO'))
            point.handle_right_type = random.choice(('FREE', 'VECTOR', 'ALIGNED', 'AUTO'))
        else:
            point.co = (*place, random.uniform(0.3, 2) if kind == 'NURBS' else 1)
        point.tilt, point.radius = random.uniform(-2, 2), random.uniform(0.2, 1.5)
    if kind == 'NURBS':
        spline.order_u, spline.use_endpoint_u = random.randint(2, 6), random.random() < 0.5
        spline.use_bezier_u = random.random() < 0.3


def curve_mesh(kind):
    result = []
    for _ in range(40):
        curve = bpy.data.curves.new("curve", 'CURVE')
        curve.dimensions = random.choice(('2D', '3D'))
        obj = add(curve)
        for _ in range(random.randint(1, 3)):
            random_spline(curve, kind, random.choice((1, 2, 4, 7, 20)))
        set_all(curve, dict(
            twist_mode=random.choice(('MINIMUM', 'TANGENT', 'Z_UP')), twist_smooth=random.choice((0, 3)),
            bevel_depth=random.choice((0, 0.1)), extrude=random.choice((0, 0.2)), offset=random.choice((0, 0.1)),
            bevel_resolution=random.randint(0, 4), bevel_factor_start=random.choice((0, 0.3)),
            use_fill_caps=random.random() < 0.5))
        result.append(evaluated_mesh(obj))
    require(sum(len(data["faces"]) > 0 for data in result) > 15, "no faces")
    return result


def curve_decimate():
    curve = bpy.data.curves.new("curve", 'CURVE')
    curve.dimensions = '3D'
    obj = add(curve)
    random_spline(curve, 'BEZIER', 60)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.curve.select_all(action='SELECT')
    bpy.ops.curve.decimate(ratio=0.4)
    object_mode()
    require(len(curve.splines[0].bezier_points) < 40)
    return coords(obj)


def curve_modifier():
    bpy.ops.curve.primitive_bezier_curve_add(radius=2, rotation=(0.1, 0.3, 0.2))
    curve = bpy.context.object
    for point in curve.data.splines[0].bezier_points:
        point.radius, point.tilt = random.uniform(0.5, 1.5), random.uniform(-1, 1)
    obj = primitive("monkey")
    group = weights(obj)
    result = []
    for settings in ({}, dict(use_stretch=True), dict(use_radius=False), dict(use_deform_bounds=False)):
        set_all(curve.data, settings)
        result.append(try_all(obj, 'CURVE', {
            **{axis: dict(deform_axis=axis) for axis in ('POS_X', 'POS_Y', 'POS_Z', 'NEG_X', 'NEG_Y', 'NEG_Z')},
            "group": dict(vertex_group=group), "inverted": dict(vertex_group=group, invert_vertex_group=True)},
            object=curve))
    return result


for kind in ('BEZIER', 'NURBS', 'POLY'):
    case(f"curve_{kind}", curve_mesh, kind)
case("curve_decimate", curve_decimate)
case("curve_modifier", curve_modifier)


def curve_draw(method, cyclic):
    """Fits a curve through a drawn stroke."""
    curve = bpy.data.curves.new("curve", 'CURVE')
    curve.dimensions = '3D'
    add(curve)
    bpy.ops.object.mode_set(mode='EDIT')
    stroke = [dict(name="", is_start=i == 0, mouse=(i, i), mouse_event=(i, i), pressure=0.5 + 0.4 * math.sin(i * 0.1),
                   location=(i * 0.03, math.sin(i * 0.13) * 0.6 + 0.4 * (i // 25 % 2), math.cos(i * 0.05) * 0.2),
                   size=1, time=i * 0.1, x_tilt=0, y_tilt=0) for i in range(120)]
    with editor('VIEW_3D'):
        bpy.ops.curve.draw(error_threshold=0.02, fit_method=method, corner_angle=0.6, use_cyclic=cyclic, stroke=stroke)
    object_mode()
    points = curve.splines[0].bezier_points
    require(len(points) > 3, "nothing drawn")
    return [(*p.handle_left, *p.co, *p.handle_right, p.radius) for p in points]


for method in ('REFIT', 'SPLIT'):
    for cyclic in (False, True):
        case(f"curve_draw_{method}_{cyclic:d}", curve_draw, method, cyclic)


def extrude_curves(kind, cyclic):
    """Extrudes the selected points of hair curves, at the ends and in the middle."""
    curves = bpy.data.hair_curves.new("curves")
    obj = add(curves)
    sizes = [random.choice((1, 2, 3, 8, 20)) for _ in range(30)]
    curves.add_curves(sizes)
    curves.attributes["position"].data.foreach_set("vector", uniform(-1, 1, sum(sizes) * 3))
    curves.set_types(type=kind)
    if cyclic:
        curves.attributes.new("cyclic", 'BOOLEAN', 'CURVE').data.foreach_set("value", [i % 2 == 0 for i in range(30)])
    curves.attributes.new("weight", 'FLOAT', 'POINT').data.foreach_set("value", uniform(0, 1, sum(sizes)))
    curves.selection_domain = 'POINT'
    curves.attributes.new(".selection", 'BOOLEAN', 'POINT').data.foreach_set(
        "value", [random.random() < 0.4 for _ in range(sum(sizes))])
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.curves.extrude()
    object_mode()
    require(len(curves.points) > sum(sizes))
    require_curve_type(attributes(curves), kind)
    return attributes(curves), [curve.points_length for curve in curves.curves]


for kind in ('POLY', 'NURBS', 'BEZIER'):
    for cyclic in (False, True):
        case(f"extrude_curves_{kind}_{cyclic:d}", extrude_curves, kind, cyclic)


# --- Bevel profiles ---

def profiles():
    obj = primitive("cube")
    bevel = modifier(obj, 'BEVEL', width=0.4, segments=7)
    result = {"round": coords(obj)}
    bevel.profile_type = 'CUSTOM'
    profile = bevel.custom_profile

    def record(name):
        profile.update()
        obj.update_tag()
        result[name] = coords(obj)

    record("line")
    for place in ((0.2, 0.7), (0.7, 0.3), (0.5, 0.9)):
        profile.points.add(*place)
        record(str(place))
    for handle in ('VECTOR', 'AUTO', 'FREE', 'ALIGN'):
        for point in profile.points:
            point.handle_type_1 = point.handle_type_2 = handle
        record(handle)
    profile.use_sample_even_lengths = True
    record("even")
    require_distinct(result, 2)  # Some kinds of handles look the same here.
    profile.initialize(24)
    return result, [tuple(profile.evaluate(length_portion=i / 32)) for i in range(33)]


case("bevel_profiles", profiles)


# --- Inverse kinematics ---

def inverse_kinematics(kind, constraint={}, limits=False, pole=False, **settings):
    rig = add(bpy.data.armatures.new("armature"))
    bpy.ops.object.mode_set(mode='EDIT')
    parent = None
    for i in range(5):
        bone = rig.data.edit_bones.new(f"bone{i}")
        bone.head, bone.tail = (0, 0.1 * (i % 2), i), (0, 0.1 * ((i + 1) % 2), i + 1)
        bone.parent = parent
        parent = bone
    object_mode()
    target = add(None, "target")
    for frame, place in ((1, (0.5, 0.5, 4)), (20, (2, -1, 2)), (40, (-1, 1.5, 1))):
        target.location = place
        target.keyframe_insert("location", frame=frame)
    rig.pose.ik_solver = kind
    if settings:
        set_all(rig.pose.ik_param, settings)
    goal = rig.pose.bones["bone4"].constraints.new('IK')
    set_all(goal, dict(target=target) | constraint)
    if pole:
        goal.pole_target, goal.pole_angle = add(None, "pole", (3, 1, 2)), 0.4
    if limits:
        set_all(rig.pose.bones["bone1"], dict(use_ik_limit_x=True, ik_min_x=-0.2, ik_max_x=0.3, lock_ik_z=True))
        set_all(rig.pose.bones["bone2"], dict(use_ik_limit_y=True, use_ik_limit_z=True, ik_stiffness_x=0.5,
                                              ik_stretch=0.3))
    result = []
    for frame in range(1, 41):
        bpy.context.scene.frame_set(frame)
        result.append([tuple(bone.tail) for bone in evaluated(rig).pose.bones])
    require(math.dist(result[-1][-1], (0, 0.1, 5)) > 0.5)
    return result


case("ik", inverse_kinematics, 'LEGACY')
for name, settings in {"pole": dict(pole=True), "limits": dict(limits=True),
                       "rotation": dict(constraint=dict(use_rotation=True))}.items():
    case(f"ik_{name}", with_and_without, inverse_kinematics, settings, 'LEGACY')
for solver in ('SDLS', 'DLS'):
    for mode in ('ANIMATION', 'SIMULATION'):
        case(f"itasc_{solver}_{mode}", inverse_kinematics, 'ITASC', solver=solver, mode=mode)
