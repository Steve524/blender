# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Cycles on the CPU: building the BVH and light tree, subdivision, hair, IES lights and the sky."""

import math
import random
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.append(str(Path(__file__).parent))
from common import (
    add, add_camera, case, modifier, moved, primitive, render, require, require_distinct, set_all, uniform, use_cycles)


def material(color=(0.8, 0.8, 0.8, 1), emission=0):
    result = bpy.data.materials.new("material")
    result.use_nodes = True
    shader = next(node for node in result.node_tree.nodes if node.type == 'BSDF_PRINCIPLED')
    shader.inputs["Base Color"].default_value = shader.inputs["Emission Color"].default_value = color
    shader.inputs["Emission Strength"].default_value = emission
    return result


def waves(count, size, height, **kwargs):
    """A grid of `count` by `count` faces, with waves in it."""
    obj = primitive("grid", x_subdivisions=count, y_subdivisions=count, size=size * 2, **kwargs)
    points = np.empty(len(obj.data.vertices) * 3, "f4")
    obj.data.vertices.foreach_get("co", points)
    points = points.reshape(-1, 3)
    points[:, 2] = height * np.sin(points[:, 0] * 3) * np.cos(points[:, 1] * 2.3)
    obj.data.vertices.foreach_set("co", points.ravel())
    obj.data.materials.append(material(uniform(0.2, 1, 4)))
    return obj


def sun(energy=3):
    light = add(bpy.data.lights.new("sun", 'SUN'))
    light.data.energy = energy
    light.rotation_euler = (0.6, 0.3, 0)


def scene():
    use_cycles(4)
    add_camera((0, -7, 4), (1.1, 0, 0))
    waves(30, 6, 0.1)


def renders(build, variants):
    """Renders a scene with different Cycles settings."""
    scene()
    before = render()
    build()
    result = {}
    for name, settings in variants.items():
        use_cycles(4)  # Undoes the settings of the variant before.
        set_all(bpy.context.scene.cycles, settings)
        result[name] = render()
        require(moved(before, result[name]) and np.isfinite(result[name]).all())
    return result


# People usually render with Embree. The other variants use the BVH of Cycles, which has ports.
SPLITS = {"plain": {}, "spatial_splits": dict(debug_use_spatial_splits=True), "embree": dict(debug_bvh_layout='EMBREE')}


def lights():
    for index in range(150):
        light = bpy.data.lights.new("light", ('POINT', 'SPOT', 'AREA')[index % 3])
        light.energy, light.color = random.uniform(1, 12), uniform(0, 1)
        if light.type == 'AREA':
            light.shape, light.size = random.choice(('SQUARE', 'RECTANGLE', 'DISK', 'ELLIPSE')), random.uniform(0.05,
                                                                                                                0.5)
        obj = add(light, location=(random.uniform(-5, 5), random.uniform(-4, 5), random.uniform(0.5, 2.5)))
        obj.rotation_euler = uniform(-0.7, 0.7)
    waves(12, 0.8, 0.3, location=(0, 1, 1.5)).data.materials[0] = material((1, 0.4, 0.1, 1), 4)
    sun(0.3)


def motion():
    sun()
    bpy.context.scene.render.use_motion_blur = True
    for index in range(5):
        obj = waves(20, 0.6, 0.2, location=(index - 2, 0, 1))
        obj.cycles.motion_steps = 3
        for frame in (0, 1, 2):
            obj.location.z, obj.rotation_euler, obj.scale.y = 1 + frame * 0.2, (frame * 0.5, frame * 0.1 * index,
                                                                                0), 1 + frame * 0.2
            for prop in ("location", "rotation_euler", "scale"):
                obj.keyframe_insert(prop, frame=frame)
        obj.shape_key_add(name="basis")
        key = obj.shape_key_add(name="key")
        for point in key.data:
            point.co.z += 0.4 * math.sin(point.co.x * 6)
        for frame in (0, 2):
            key.value = frame / 2
            key.keyframe_insert("value", frame=frame)


def hair():
    sun()
    data = bpy.data.hair_curves.new("hair")
    count, steps = 4000, 7
    data.add_curves([steps] * count)
    roots, height = np.random.RandomState(2).rand(count, 1, 5), np.linspace(0, 1, steps)[None, :]
    points = np.stack([roots[..., 0] * 4 - 2 + (roots[..., 2] - 0.5) * height,
                       roots[..., 1] * 4 - 2 + (roots[..., 3] - 0.5) * height,
                       height * (1 + roots[..., 4])], 2)
    data.attributes["position"].data.foreach_set("vector", points.astype("f4").ravel())
    radius = data.attributes.new("radius", 'FLOAT', 'POINT')
    radius.data.foreach_set("value", np.tile((1 - height[0]) * 0.01, count).astype("f4"))
    add(data).data.materials.append(material())


def instances():
    sun()
    mesh = waves(40, 0.3, 0.15).data
    for _ in range(300):
        obj = add(mesh, location=(random.uniform(-5, 5), random.uniform(-3, 6), random.uniform(0, 2)))
        obj.rotation_euler, obj.scale = uniform(0, 6), uniform(0.5, 1.5)


def dense():
    """Many small triangles in a mess, and a point cloud."""
    sun()
    place = np.random.RandomState(1).rand(10000, 1, 3) * (6, 6, 2) + (-3, -2, 0.3)
    points = place + (np.random.RandomState(3).rand(10000, 3, 3) - 0.5) * 0.35
    mesh = bpy.data.meshes.new("mesh")
    mesh.from_pydata(points.reshape(-1, 3).tolist(), [], np.arange(30000).reshape(-1, 3).tolist())
    add(mesh)
    cloud = bpy.data.pointclouds.new("cloud")
    cloud.resize(3000)
    cloud.attributes["position"].data.foreach_set(
        "vector", (np.random.RandomState(4).rand(3000, 3) * (6, 4, 2) + (-3, 0, 1)).astype("f4").ravel())
    add(cloud)


case("lights", renders, lights, {"tree": dict(use_light_tree=True), "flat": dict(use_light_tree=False)})
case("motion", renders, motion, SPLITS | {"time_steps": dict(debug_bvh_time_steps=2)})
case("hair", renders, hair, SPLITS | {"no_hair_bvh": dict(debug_use_hair_bvh=False)})
case("instances", renders, instances, SPLITS)
case("dense", renders, dense, SPLITS)


def subdivision(kind):
    def build():
        sun()
        shader = material()
        tree = shader.node_tree
        noise, displace = tree.nodes.new('ShaderNodeTexNoise'), tree.nodes.new('ShaderNodeDisplacement')
        displace.inputs["Scale"].default_value = 0.25
        tree.links.new(noise.outputs[0], displace.inputs["Height"])
        output = next(node for node in tree.nodes if node.type == 'OUTPUT_MATERIAL')
        tree.links.new(displace.outputs[0], output.inputs["Displacement"])
        shader.displacement_method = 'DISPLACEMENT'
        for name, location in (("ico_sphere", (0, -1, 1.8)), ("cone", (2.6, -1, 1.5)), ("cube", (-2.6, -1, 1.5))):
            obj = primitive(name, location=location)
            obj.data.materials.append(shader)
            modifier(obj, 'SUBSURF', subdivision_type=kind, use_adaptive_subdivision=True, adaptive_pixel_size=2)
    return renders(build, {"plain": {}})


for kind in ('CATMULL_CLARK', 'SIMPLE'):
    case(f"subdivision_{kind}", subdivision, kind)


def ies(kind, verticals, horizontals):
    rows = [" ".join(
        f"{abs(math.cos(math.radians(v))) * (100 + 50 * math.sin(h * 0.1 + i)) + 3:.2f}" for v in verticals)
            for i, h in enumerate(horizontals)]
    return "\n".join((
        "IESNA:LM-63-2002", "TILT=NONE", f"1 1000 1 {len(verticals)} {len(horizontals)} {kind} 2 0 0 0", "1 1 100",
        " ".join(map(str, verticals)), " ".join(map(str, horizontals)), *rows))


def ies_lights():
    settings = (
        (1, range(0, 91, 10), [0]), (1, range(0, 181, 15), range(0, 91, 30)), (1, range(0, 91, 15), range(0, 181, 45)),
        (1, range(0, 91, 15), range(0, 316, 45)), (1, range(0, 91, 15), range(90, 271, 45)),
        (2, range(0, 91, 15), range(0, 91, 30)),
        (2, range(-90, 91, 30), range(-90, 91, 30)), (3, range(-90, 91, 30), range(0, 91, 30)))
    for index, values in enumerate(settings):
        text = bpy.data.texts.new("ies")
        text.write(ies(*values))
        light = bpy.data.lights.new("light", 'POINT')
        light.energy, light.use_nodes = 40, True
        tree = light.node_tree
        emission = tree.nodes.get("Emission") or tree.nodes.new('ShaderNodeEmission')
        texture = tree.nodes.new('ShaderNodeTexIES')
        texture.mode, texture.ies = 'INTERNAL', text
        tree.links.new(texture.outputs[0], emission.inputs["Strength"])
        add(light, location=(index % 3 * 2.6 - 2.6, index // 3 * 2 - 1, 1.3))


case("ies_lights", renders, ies_lights, {"plain": {}})


def sky(kind):
    use_cycles()
    add_camera((0, 0, 0), (1.6, 0, 0.4), lens=14)
    world = bpy.data.worlds.new("world")
    bpy.context.scene.world = world
    world.use_nodes = True
    tree = world.node_tree
    texture = tree.nodes.new('ShaderNodeTexSky')
    background = next(node for node in tree.nodes if node.type == 'BACKGROUND')
    background.inputs["Strength"].default_value = 0.1
    tree.links.new(texture.outputs[0], background.inputs["Color"])
    texture.sky_type = kind
    result = {}
    for elevation in (0.05, 0.6):
        texture.sun_elevation = elevation
        texture.sun_direction = (math.cos(elevation), 0, math.sin(elevation))
        result[elevation] = render()
        require(result[elevation].max() > 0.01, "black")
    return require_distinct(result)


for item in bpy.types.ShaderNodeTexSky.bl_rna.properties['sky_type'].enum_items:
    case(f"sky_{item.identifier}", sky, item.identifier)
