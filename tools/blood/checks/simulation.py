# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Physics: soft bodies, cloth, hair, rigid bodies, dynamic paint and fluids."""

import gzip
import random
import sys
import time
from pathlib import Path

import bpy
import numpy as np

sys.path.append(str(Path(__file__).parent))
from common import (
    TMP, activate, add, case, evaluated, evaluated_mesh, modifier, moved, pixels, play, primitive, require,
    require_distinct, set_all, skip, uniform, weights, with_and_without)


def grid(count, size, height=0.0):
    return primitive("grid", x_subdivisions=count, y_subdivisions=count, size=size, location=(0, 0, height))


def collider(radius=0.5, location=(0, 0, 0), **settings):
    obj = primitive("ico_sphere", radius=radius, subdivisions=3, location=location)
    modifier(obj, 'COLLISION')
    set_all(obj.collision, settings)
    return obj


# --- Soft body ---

def soft_body(shape="grid", collide=False, wind=False, **settings):
    if collide:
        collider(0.6, thickness_outer=0.1)
    if wind:
        bpy.ops.object.effector_add(type='WIND', location=(0, 0, -1))
        bpy.context.object.field.strength = 30
    if shape == "grid":
        obj = grid(9, 1.6, 0.9)
    elif shape == "ball":
        obj = primitive("ico_sphere", radius=0.5, subdivisions=2, location=(0, 0, 1.2))
    elif shape == "lattice":
        obj = add(bpy.data.lattices.new("lattice"))
        obj.data.points_u = obj.data.points_v = obj.data.points_w = 4
    else:
        bpy.ops.curve.primitive_nurbs_circle_add()
        obj = bpy.context.object
        obj.data.splines[0].type = shape
    modifier(obj, 'SOFT_BODY')
    if "GROUP" in settings.values():
        group = weights(obj)
        settings = {key: group if value == "GROUP" else value for key, value in settings.items()}
    set_all(obj.soft_body, dict(use_goal=False, use_edges=True) | settings)
    if shape == "lattice":
        cage = obj
        obj = grid(6, 0.8)
        modifier(obj, 'LATTICE', object=cage)
    result = play(obj, 24, (1, 12, 24))
    require(moved(result[0], result[-1], 0.002))
    return result


def soft_bodies(variants, **shared):
    return require_distinct({name: soft_body(**shared, **settings) for name, settings in variants.items()})


GOAL = dict(use_goal=True, goal_default=0.5)
case("soft_body_goal", soft_bodies, {
    "free": {}, "goal": GOAL, "stiff": GOAL | dict(goal_spring=0.9, goal_friction=20),
    "weights": dict(use_goal=True, vertex_group_goal="GROUP", goal_min=0.1, goal_max=0.95),
    "wind": GOAL | dict(wind=True)})
case("soft_body_edges", soft_bodies, {
    "none": dict(use_edges=False), "plain": {}, "quads": dict(use_stiff_quads=True, shear=0.8), "bend": dict(bend=5),
    "aero": dict(aero=300), "lift": dict(aero=300, aerodynamics_type='LIFT_FORCE'), "plastic": dict(plastic=50),
    "length": dict(spring_length=70), "mass": dict(vertex_group_mass="GROUP", vertex_group_spring="GROUP")},
    vertex_group_goal="GROUP", pull=0.2, push=0.2, **GOAL)
case("soft_body_self_collision", soft_bodies, {
    kind: dict(collision_type=kind) for kind in ('MANUAL', 'AVERAGE', 'MINIMAL', 'MAXIMAL', 'MINMAX')},
    use_self_collision=True, ball_size=1.2, ball_stiff=2)
case("soft_body_collision", soft_bodies, {
    "through": {}, "points": dict(collide=True), "edges": dict(collide=True, use_edge_collision=True),
    "faces": dict(collide=True, use_face_collision=True)}, shape="ball")
for shape in ("lattice", 'NURBS', 'POLY'):
    case(f"soft_body_{shape}", soft_body, shape, **GOAL)


# --- Cloth ---

def cloth(collide=True, fold=False, ball={}, count=18, last=25, **settings):
    # Several cloths in one scene give another result in each run on Linux, in C++ too.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if collide:
        obstacle = collider(**ball)
        obstacle.keyframe_insert("location", frame=1)
        obstacle.location.x = 0.4
        obstacle.keyframe_insert("location", frame=20)
    obj = grid(count, 1.8, 0.6)
    if fold:
        for vert in obj.data.vertices:
            vert.co = (vert.co.x, 0.35 * np.cos(vert.co.y * 5), vert.co.y + 1)
    item = modifier(obj, 'CLOTH')
    item.settings.quality = 4
    group = weights(obj)
    set_all(item.collision_settings, {"use_collision": collide} | {
        key: group if value == "GROUP" else value for key, value in settings.items()})
    result = play(obj, last, (1, 10, last))
    require(moved(result[0], result[-1], 0.1))
    return result


def cloths(variants, **shared):
    return require_distinct({name: cloth(**shared, **settings) for name, settings in variants.items()})


case("cloth_collision", cloths, {
    "off": dict(collide=False), "on": {}, "friction": dict(ball=dict(cloth_friction=80)),
    "clamp": dict(impulse_clamp=0.01),
    "group": dict(vertex_group_object_collisions="GROUP"), "thick": dict(distance_min=0.05, collision_quality=5)})
case("cloth_self_collision", cloths, {
    "off": {}, "on": dict(use_self_collision=True), "far": dict(use_self_collision=True, self_distance_min=0.04),
    "clamp": dict(use_self_collision=True, self_distance_min=0.04, self_impulse_clamp=0.01),
    "group": dict(use_self_collision=True, self_distance_min=0.04, vertex_group_self_collisions="GROUP")}, fold=True)
# Blood only searches for collisions if the cloth has more than 1,024 triangles.
case("cloth_collision_large", with_and_without, cloth, dict(collide=True), collide=False, count=25)
case("cloth_self_collision_large", with_and_without, cloth, dict(use_self_collision=True, self_distance_min=0.04),
     collide=False, fold=True, count=25)
# The solver only uses several threads if the cloth has more than 1,024 points. This one has 2,304.
case("cloth_threads", cloths, {
    "off": dict(collide=False), "collider": {}, "both": dict(use_self_collision=True, self_distance_min=0.02)},
    fold=True, count=48, last=12)


# --- Hair and particles ---

def hair_dynamics(collide=False, **settings):
    if collide:
        collider(location=(0, 0, -0.55))
    obj = grid(5, 1)
    particles = modifier(obj, 'PARTICLE_SYSTEM').particle_system
    set_all(particles.settings, dict(type='HAIR', count=60, hair_length=0.5, hair_step=5, use_advanced_hair=True,
                                     normal_factor=0, tangent_factor=0.02))
    particles.use_hair_dynamics = True
    set_all(particles.cloth.settings, dict(quality=5) | settings)
    particles.cloth.collision_settings.use_collision = collide
    result = []
    for frame in range(1, 26):
        bpy.context.scene.frame_set(frame)
        if frame in {1, 10, 25}:
            result.append(hair_coords(obj, range(60), 6))
    require(moved(result[0], result[-1], 0.02))
    return result


def hair_coords(obj, which, steps):
    obj = evaluated(obj)
    particles = obj.particle_systems[0]
    return np.array([particles.co_hair(obj, particle_no=i, step=k) for i in which for k in range(steps)], "f4")


case("hair", hair_dynamics)
case("hair_collision", with_and_without, hair_dynamics, dict(collide=True))
case("hair_grid", with_and_without, hair_dynamics, dict(density_target=5, density_strength=0.2, internal_friction=0.3),
     voxel_cell_size=0.1)


def children(kind, guide=None, **settings):
    obj = grid(6, 2)
    particles = modifier(obj, 'PARTICLE_SYSTEM').particle_system
    set_all(particles.settings, dict(type='HAIR', count=25, hair_length=1, hair_step=6, display_step=4, child_type=kind,
                                     child_percent=8))
    if guide:
        bpy.ops.object.effector_add(type='GUIDE', location=(0.2, 0.1, 0))
        set_all(bpy.context.object.field, dict(
            guide_minimum=2, falloff_power=0, guide_clump_amount=0.6, guide_kink_type=guide, guide_kink_amplitude=0.2,
            guide_kink_frequency=3, guide_kink_shape=0.2))
        particles.settings.apply_guide_to_children = True
    set_all(particles.settings, settings)
    for name in ("clump", "roughness", "twist"):
        if settings.get(f"use_{name}_curve"):
            curve = getattr(particles.settings, f"{name}_curve")
            curve.curves[0].points[0].location = (0, 0.2)
            curve.curves[0].points[1].location = (1, 0.9)
            curve.update()
    obj.update_tag()
    first = len(evaluated(obj).particle_systems[0].particles)
    count = len(evaluated(obj).particle_systems[0].child_particles)
    require(count > 100, "no children")
    result = hair_coords(obj, range(first, first + count), 30)
    for item in list(bpy.data.objects):
        bpy.data.objects.remove(item)
    return result


CHILDREN = {
    "plain": {}, "clump": dict(clump_factor=0.7, clump_shape=0.3), "unclump": dict(clump_factor=-0.5),
    "clump_curve": dict(use_clump_curve=True), "clump_noise": dict(clump_factor=0.6, use_clump_noise=True,
                                                                   clump_noise_size=0.4),
    "rough_1": dict(roughness_1=0.2, roughness_1_size=0.5), "rough_end": dict(roughness_endpoint=0.3,
                                                                              roughness_end_shape=2),
    "rough_2": dict(roughness_2=0.2, roughness_2_size=0.4, roughness_2_threshold=0.3),
    "rough_curve": dict(use_roughness_curve=True, roughness_1=0.3), "length": dict(child_length=0.6),
    "length_threshold": dict(child_length=0.6, child_length_threshold=0.4),
    **{f"{kink}_{axis}": dict(kink=kink, kink_axis=axis, kink_amplitude=0.2, kink_frequency=3, kink_shape=0.2)
       for kink in ('CURL', 'RADIAL', 'WAVE', 'BRAID', 'SPIRAL') for axis in 'XZ'},
    "flat": dict(kink='CURL', kink_amplitude=0.2, clump_factor=0.5, kink_amplitude_clump=0.6, kink_flat=0.4),
    "spiral": dict(kink='SPIRAL', kink_amplitude=0.2, kink_axis_random=0.6, kink_amplitude_random=0.5,
                   kink_extra_steps=12),
}
TWISTS = {"twist": dict(twist=3, child_radius=0.3),
          "twist_curve": dict(twist=3, use_twist_curve=True, child_radius=0.3, clump_factor=0.2)}
GUIDES = {kind: dict(guide=kind) for kind in ('NONE', 'BRAID', 'CURL', 'RADIAL', 'ROLL', 'ROTATION', 'WAVE')}


def all_children(kind, variants):
    return require_distinct({name: children(kind, **settings) for name, settings in variants.items()}, 2)


case("children_simple", all_children, 'SIMPLE', CHILDREN | TWISTS)
case("children_interpolated", all_children, 'INTERPOLATED', CHILDREN)
case("children_guides", all_children, 'SIMPLE', GUIDES)


def emitter_children():
    """Children of moving particles, drawn as objects."""
    instance = primitive("cube", size=0.05)
    result = {}
    for kink in ('NO', 'CURL', 'RADIAL', 'WAVE', 'BRAID'):
        obj = grid(5, 2)
        settings = modifier(obj, 'PARTICLE_SYSTEM').particle_system.settings
        set_all(settings, dict(
            count=40, frame_end=5, child_type='SIMPLE', child_percent=6, child_radius=0.3, render_type='OBJECT',
            instance_object=instance, particle_size=0.5, kink=kink, kink_amplitude=0.3, clump_factor=0.2,
            roughness_1=0.1))
        for frame in range(1, 21):
            bpy.context.scene.frame_set(frame)
        instances = bpy.context.evaluated_depsgraph_get().object_instances
        result[kink] = np.array([item.matrix_world.copy() for item in instances if item.is_instance], "f4")
        require(len(result[kink]) > 100, "no children")
        bpy.context.scene.frame_set(1)
        bpy.data.objects.remove(obj)
    return require_distinct(result)


case("children_of_emitter", emitter_children)


# --- Rigid bodies ---

SHAPES = ('BOX', 'SPHERE', 'CAPSULE', 'CYLINDER', 'CONE', 'CONVEX_HULL', 'MESH')


def rigid_bodies(shape):
    scene = bpy.context.scene
    bpy.ops.rigidbody.world_add()
    ground = grid(24, 14)
    for vert in ground.data.vertices:
        vert.co.z = 0.6 * np.sin(vert.co.x * 1.3) * np.cos(vert.co.y * 1.1) + 0.04 * vert.co.length_squared
    bpy.ops.rigidbody.object_add(type='PASSIVE')
    ground.rigid_body.collision_shape, ground.rigid_body.mesh_source = 'MESH', 'BASE'
    objects = []
    for index in range(18):
        kind = random.choice(("cube", "ico_sphere", "cone", "cylinder", "torus", "monkey"))
        obj = primitive(kind, location=(*uniform(-2.5, 2.5, 2), 2 + index * 0.45), rotation=uniform(-3, 3))
        obj.scale = uniform(0.3, 0.6)
        bpy.ops.rigidbody.object_add(type='ACTIVE')
        set_all(obj.rigid_body, dict(
            collision_shape=shape or random.choice(SHAPES), mass=random.uniform(0.2, 5), friction=random.random(),
            restitution=random.random() * 0.6, use_margin=random.random() < 0.5, collision_margin=0.02))
        objects.append(obj)
    if not shape:
        for first, second in zip(objects[::4], objects[1::4]):
            bpy.ops.object.empty_add(location=first.location)
            bpy.ops.rigidbody.constraint_add(type=random.choice(('HINGE', 'POINT', 'GENERIC_SPRING', 'SLIDER')))
            set_all(bpy.context.object.rigid_body_constraint, dict(object1=first, object2=second))
    result = []
    for frame in range(1, 101):
        scene.frame_set(frame)
        if frame % 20 == 1:
            result.append(np.array([evaluated(obj).matrix_world for obj in objects], "f4"))
    require(moved(result[0], result[-1], 1))
    return result


for shape in (*SHAPES, None):
    for index in range(2):
        case(f"rigid_bodies_{shape or 'MIXED'}_{index}", rigid_bodies, shape)


# --- Dynamic paint ---

def paint_canvas(obj, **settings):
    canvas = modifier(obj, 'DYNAMIC_PAINT')
    canvas.ui_type = 'CANVAS'
    bpy.ops.dpaint.type_toggle(type='CANVAS')
    surface = canvas.canvas_settings.canvas_surfaces[0]
    set_all(surface, dict(frame_end=12) | settings)
    return surface


def paint_brush(**settings):
    obj = primitive("ico_sphere", radius=0.3, location=(-0.5, 0, 0.05))
    brush = modifier(obj, 'DYNAMIC_PAINT')
    brush.ui_type = 'BRUSH'
    bpy.ops.dpaint.type_toggle(type='BRUSH')
    set_all(brush.brush_settings, dict(paint_color=(0.9, 0.3, 0.1)) | settings)
    obj.keyframe_insert("location", frame=1)
    obj.location.x = 0.6
    obj.keyframe_insert("location", frame=12)


def paint_vertices(kind, brush=None, tilt=0, **settings):
    obj = grid(20, 2)
    obj.rotation_euler.x = tilt
    if kind == 'PAINT':
        for name in ("a", "b"):
            obj.data.color_attributes.new(name, 'BYTE_COLOR', 'CORNER')
        settings |= dict(output_name_a="a", output_name_b="b")
    elif kind == 'WEIGHT':
        settings |= dict(output_name_a=weights(obj))
    paint_canvas(obj, surface_type=kind, **settings)
    if brush is not None:
        paint_brush(**brush)
    for frame in range(1, 13):
        bpy.context.scene.frame_set(frame)
    return evaluated_mesh(obj)


def paint_image(kind, brush=None, flat=False, **settings):
    folder = TMP / f"paint{time.monotonic_ns()}"
    obj = primitive("grid", x_subdivisions=10, y_subdivisions=10, size=2)
    if flat:  # A canvas without any size. Nothing can be painted on it.
        for vert in obj.data.vertices:
            vert.co = (0, 0, 0)
    surface = paint_canvas(obj, surface_format='IMAGE', image_resolution=64, uv_layer="UVMap", frame_end=7)
    set_all(surface, dict(surface_type=kind, image_output_path=str(folder), use_output_a=True) | settings)
    if brush is not None:
        paint_brush(**brush)
    activate(obj)
    bpy.ops.dpaint.bake()
    # Blender bakes in the background. The last file may be half done, but then the ones before it are complete.
    start = time.monotonic()
    while len(files := sorted(folder.glob("*.png"))) < 7:
        require(time.monotonic() - start < 60, "the bake didn't finish")
        time.sleep(0.1)
    return [pixels(bpy.data.images.load(str(file), check_existing=False)) for file in files[:6]]


SPREAD = dict(use_spread=True, spread_speed=3)
for kind in ('PAINT', 'DISPLACE', 'WAVE', 'WEIGHT'):
    case(f"paint_{kind}", with_and_without, paint_vertices, dict(brush={}), kind)
for name, effect in {
        "spread": SPREAD, "drip": dict(use_drip=True, drip_velocity=1, drip_acceleration=0.5),
        "shrink": dict(use_shrink=True, shrink_speed=2), "dissolve": dict(use_dissolve=True, dissolve_speed=6),
        "smudge": dict(brush=dict(use_smudge=True, smudge_strength=0.8)),
        "velocity": dict(brush=dict(use_velocity_alpha=True, use_velocity_color=True, velocity_max=0.2)),
        "near": dict(brush=dict(paint_source='VOLUME_DISTANCE', paint_distance=0.4))}.items():
    case(f"paint_{name}", with_and_without, paint_vertices, effect, 'PAINT', brush={}, tilt=0.6,
         init_color_type='COLOR', init_color=(0.2, 0.7, 0.4, 1))
for kind in ('PAINT', 'WAVE'):
    case(f"paint_image_{kind}", with_and_without, paint_image, dict(brush={}), kind)
case("paint_image_spread", with_and_without, paint_image, SPREAD, 'PAINT', brush={})
case("paint_image_flat", paint_image, 'PAINT', brush={}, flat=True)


# --- Fluids ---

def fluid_grids(folder):
    """Every grid and mesh in the cache of a fluid."""
    import openvdb
    result = []
    for path in sorted(folder.rglob("*")):
        if path.name.endswith(".gz"):
            result.append((path.name, gzip.decompress(path.read_bytes())))
        elif path.suffix == ".vdb":
            for grid in sorted(openvdb.readAll(str(path))[0], key=lambda grid: grid.name):
                result.append((path.name, grid.name, grid.activeVoxelCount()))
                if "Point" not in type(grid).__name__ and result[-1][2]:
                    low, high = grid.evalActiveVoxelBoundingBox()
                    size = [b - a + 1 for a, b in zip(low, high)] + [3] * ("vec3" in grid.valueTypeName)
                    values = np.zeros(size, "f4")
                    grid.copyToArray(values, ijk=low)
                    result.append((low, values))
    return result


def fluid(kind, flow={}, obstacle=None, particles=(), **settings):
    scene = bpy.context.scene
    scene.frame_end = 10
    folder = TMP / f"fluid{time.monotonic_ns()}"
    is_gas = kind == 'GAS'
    box = primitive("cube", size=4, location=(0, 0, 2))
    domain = modifier(box, 'FLUID', fluid_type='DOMAIN').domain_settings
    domain.domain_type = kind
    set_all(domain, dict(
        resolution_max=32, cache_directory=folder.as_posix(), cache_type='ALL', cache_frame_start=1, cache_frame_end=10,
        cache_data_format='OPENVDB', openvdb_data_depth='32') | settings)
    source = primitive("uv_sphere", radius=0.7, location=(0.2, 0.1, 0.9 if is_gas else 2.6))
    set_all(modifier(source, 'FLUID', fluid_type='FLOW').flow_settings, flow)
    if obstacle:
        cube = primitive("cube", size=1, location=(0.3, 0, 0.9), rotation=(0.3, 0.4, 0.1))
        modifier(cube, 'FLUID', fluid_type='EFFECTOR').effector_settings.effector_type = obstacle
        cube.keyframe_insert("location", frame=1)
        cube.location.x -= 0.8
        cube.keyframe_insert("location", frame=10)
    activate(box)
    bpy.context.view_layer.update()
    require(bpy.ops.fluid.bake_all() == {'FINISHED'}, "not baked")
    grids = fluid_grids(folder)
    require(any(isinstance(item[1], np.ndarray) and np.abs(item[1]).max() > 0.01 for item in grids), "empty grids")
    scene.frame_set(10)
    points = {system.settings.type: np.array([particle.location for particle in system.particles], "f4")
              for system in evaluated(box).particle_systems}
    for name in particles:
        require(len(points.get(name, ())) > 0, f"no {name} particles, only {sorted(points)}")
    if settings.get("use_guide"):
        require(list(folder.glob("guiding/*")), "not guided")
    if settings.get("use_mesh"):
        require(any("mesh" in item[0] and isinstance(item[1], bytes) and len(item[1]) > 1000 for item in grids),
                "no mesh")
    return grids, points


FIRE = dict(flow_type='BOTH', flow_behavior='INFLOW', temperature=1.5, fuel_amount=1.2)
LIQUID = dict(flow_type='LIQUID', flow_behavior='GEOMETRY')
FLUIDS = {
    "fire_noise": dict(kind='GAS', flow=FIRE, burning_rate=0.9, flame_smoke=1, flame_vorticity=0.6, use_noise=True,
                       noise_scale=2,
                       vorticity=0.3),
    "smoke_dissolve": dict(kind='GAS', flow=FIRE, use_dissolve_smoke=True, dissolve_speed=3,
                           use_dissolve_smoke_log=False),
    "smoke_dissolve_slow": dict(kind='GAS', flow=FIRE, use_dissolve_smoke=True, dissolve_speed=40,
                                use_dissolve_smoke_log=True),
    "liquid_mesh": dict(kind='LIQUID', flow=LIQUID, obstacle='COLLISION', particles=['FLIP'],
                        use_mesh=True,
                        mesh_generator='UNION', use_fractions=True),
    "liquid_apic": dict(kind='LIQUID', flow=LIQUID, obstacle='COLLISION', particles=['FLIP'],
                        simulation_method='APIC'),
    "smoke_guided": dict(kind='GAS', flow=FIRE, obstacle='GUIDE', use_guide=True, guide_source='EFFECTOR'),
    "liquid_viscous": dict(kind='LIQUID', flow=LIQUID, particles=['FLIP'], use_viscosity=True,
                           viscosity_value=0.3),
    "liquid_spray": dict(kind='LIQUID', flow=LIQUID, particles=['SPRAY'], use_spray_particles=True,
                         use_foam_particles=True,
                         use_bubble_particles=True, sndparticle_combined_export='OFF'),
}
for name, settings in FLUIDS.items():
    if bpy.app.build_options.fluid and bpy.app.build_options.openvdb:
        case(name, fluid, **settings)
    else:
        skip(name, "this build has WITH_MOD_FLUID=OFF or WITH_OPENVDB=OFF")
