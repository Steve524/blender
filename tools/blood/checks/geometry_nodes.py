# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Geometry nodes, on many kinds of meshes with random attributes and settings."""

import math
import random
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.append(str(Path(__file__).parent))
from common import (
    CURVE_TYPES, VALUES, add, attributes, case, changed, evaluated, mesh_data, modifier, moved, primitive, require,
    require_curve_type, uniform, with_and_without)

choice = random.choice


class Tree:
    """A node group, in the modifier of an object."""

    def __init__(self, obj):
        self.tree = bpy.data.node_groups.new("tree", 'GeometryNodeTree')
        for direction in ('INPUT', 'OUTPUT'):
            self.tree.interface.new_socket("Geometry", in_out=direction, socket_type='NodeSocketGeometry')
        self.input = self.tree.nodes.new('NodeGroupInput').outputs[0]
        self.output = self.tree.nodes.new('NodeGroupOutput').inputs[0]
        self.obj = obj
        modifier(obj, 'NODES').node_group = self.tree

    def node(self, kind, inputs, **props):
        """Adds a node. `inputs` maps a socket name to a value, or to the output of another node."""
        node = self.tree.nodes.new(kind)
        for name, value in props.items():
            setattr(node, name, value)
        for name, value in inputs.items():
            sockets = [s for s in node.inputs if s.name == name and s.enabled]
            require(sockets, f"{kind} has no input {name}, only {[s.name for s in node.inputs]}")
            if isinstance(value, bpy.types.NodeSocket):
                self.tree.links.new(value, sockets[0])
            else:
                sockets[0].default_value = value
        return node

    def store(self, geometry, name, data_type, domain, value):
        return self.node('GeometryNodeStoreNamedAttribute', {"Geometry": geometry, "Name": name, "Value": value},
                         data_type=data_type, domain=domain).outputs[0]

    def named(self, name, data_type):
        return self.node('GeometryNodeInputNamedAttribute', {"Name": name}, data_type=data_type).outputs["Attribute"]

    def random(self, data_type, **inputs):
        inputs = {name.replace("_", " "): value for name, value in inputs.items()}
        node = self.node('FunctionNodeRandomValue', inputs | {"Seed": random.randrange(99)}, data_type=data_type)
        return next(s for s in node.outputs if s.enabled)

    def some(self, probability=0.5):
        return self.random('BOOLEAN', Probability=probability)

    def evaluate(self, geometry):
        self.tree.links.new(geometry, self.output)
        result = evaluated(self.obj).evaluated_geometry()
        data = {}
        if result.mesh:
            data["mesh"] = mesh_data(result.mesh)
        if result.curves:
            data["curves"] = attributes(result.curves), [c.points_length for c in result.curves.curves]
        if result.pointcloud:
            data["points"] = attributes(result.pointcloud)
        return data


# --- Nodes that change a mesh ---

def grid(width, height, holes=0.0, scale=1.0):
    verts = [(x * scale, y * scale, random.uniform(-0.2, 0.2)) for y in range(height + 1) for x in range(width + 1)]
    faces = []
    for y in range(height):
        for x in range(width):
            corner = y * (width + 1) + x
            quad = (corner, corner + 1, corner + width + 2, corner + width + 1)
            if random.random() >= holes:
                faces += [quad] if random.random() < 0.7 else [quad[:3], (quad[0], quad[2], quad[3])]
    random.shuffle(faces)
    return verts, [], faces


def soup():
    faces = {tuple(sorted(random.sample(range(30), choice((3, 3, 4, 5))))) for _ in range(40)}
    return [uniform(0, 1) for _ in range(30)], [(0, 1), (2, 3)], sorted(faces)


def fan():
    """Six faces that share one edge."""
    rim = [(math.cos(i), math.sin(i), 0.5) for i in range(6)]
    return [(0, 0, 0), (0, 0, 1), *rim], [], [(0, 1, i + 2) if i % 2 else (1, 0, i + 2) for i in range(6)]


def ngon():
    rim = [(math.cos(i * math.tau / 20), math.sin(i * math.tau / 20), 0) for i in range(20)]
    return [*rim, (0, 0, 1)], [], [tuple(range(20)), *((i + 1, i, 20) for i in range(19))]


LINE = [(i * 0.37 % 1, i * 0.61 % 1, i * 0.13 % 1) for i in range(12)]
SHAPES = {
    "empty": lambda: ([], [], []),
    "points": lambda: (LINE, [], []),
    "wire": lambda: (LINE, [(i, i + 1) for i in range(11)], []),
    "loose": lambda: ([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0.2), (2, 2, 2), (3, 2, 2), (5, 5, 5)],
                      [(4, 5)], [(0, 1, 2, 3)]),
    "grid": lambda: grid(random.randint(2, 9), random.randint(2, 9)),
    "holes": lambda: grid(14, 11, holes=0.3),
    "fan": fan,
    "soup": soup,
    "ngon": ngon,
    "big": lambda: grid(60, 50, holes=0.02, scale=0.1),
}


def new_object(shape):
    verts, edges, faces = SHAPES[shape]()
    mesh = bpy.data.meshes.new("mesh")
    mesh.from_pydata(verts, edges, faces)
    for domain in ('POINT', 'EDGE', 'FACE', 'CORNER'):
        for data_type in ('FLOAT', 'INT', 'FLOAT_VECTOR', 'FLOAT_COLOR', 'BOOLEAN'):
            values = mesh.attributes.new(f"{domain}_{data_type}", data_type, domain).data
            if data_type in {'FLOAT_VECTOR', 'FLOAT_COLOR'}:
                size, prop = (3, "vector") if data_type == 'FLOAT_VECTOR' else (4, "color")
                values.foreach_set(prop, uniform(-1, 1, len(values) * size))
            else:
                kind = {'FLOAT': float, 'INT': int, 'BOOLEAN': lambda x: x > 0}[data_type]
                values.foreach_set("value", [kind(x) for x in uniform(-9, 9, len(values))])
    return add(mesh)


def extrude(tree, mesh):
    mode = choice(('VERTICES', 'EDGES', 'FACES'))
    inputs = {"Mesh": mesh, "Selection": tree.some(choice((0.3, 0.7, 1.0))), "Offset Scale": 0.4}
    if random.random() < 0.5:
        inputs["Offset"] = tree.random('FLOAT_VECTOR')
    if mode == 'FACES':
        inputs["Individual"] = random.random() < 0.5
    node = tree.node('GeometryNodeExtrudeMesh', inputs, mode=mode)
    result = tree.store(node.outputs["Mesh"], "top", 'BOOLEAN', 'FACE' if mode == 'FACES' else 'EDGE',
                        node.outputs["Top"])
    return tree.store(result, "side", 'BOOLEAN', 'EDGE' if mode == 'VERTICES' else 'FACE', node.outputs["Side"])


def dual(tree, mesh):
    return tree.node('GeometryNodeDualMesh', {"Mesh": mesh, "Keep Boundaries": random.random() < 0.5}).outputs[0]


def distribute(tree, mesh):
    inputs = {"Mesh": mesh, "Selection": tree.some(0.8), "Seed": random.randint(-5, 50)}
    method = choice(('RANDOM', 'POISSON'))
    if method == 'RANDOM':
        inputs["Density"] = tree.random('FLOAT', Min=0.0, Max=40.0)
    else:
        inputs |= {"Distance Min": choice((0.0, 0.1)), "Density Max": 40.0, "Density Factor": tree.random('FLOAT')}
    node = tree.node('GeometryNodeDistributePointsOnFaces', inputs, distribute_method=method)
    result = tree.store(node.outputs["Points"], "normal", 'FLOAT_VECTOR', 'POINT', node.outputs["Normal"])
    return tree.store(result, "rotation", 'QUATERNION', 'POINT', node.outputs["Rotation"])


def blur(tree, mesh):
    data_type = choice(('FLOAT', 'INT', 'FLOAT_VECTOR', 'FLOAT_COLOR'))
    domain = choice(('POINT', 'EDGE', 'FACE', 'CORNER'))
    node = tree.node('GeometryNodeBlurAttribute', {
        "Value": tree.named(f"{domain}_{data_type}", data_type), "Iterations": choice((1, 3, 7)),
        "Weight": tree.random('FLOAT', Min=-0.5, Max=1.5)}, data_type=data_type)
    return tree.store(mesh, "blurred", data_type, domain, next(s for s in node.outputs if s.enabled))


def shortest_paths(tree):
    return tree.node('GeometryNodeInputShortestEdgePaths', {
        "End Vertex": tree.some(0.1), "Edge Cost": tree.random('FLOAT', Min=choice((0.0, -1.0)), Max=3.0)})


def paths(tree, mesh):
    node = shortest_paths(tree)
    result = tree.store(mesh, "next", 'INT', 'POINT', node.outputs["Next Vertex Index"])
    result = tree.store(result, "cost", 'FLOAT', 'POINT', node.outputs["Total Cost"])
    selection = tree.node('GeometryNodeEdgePathsToSelection', {
        "Start Vertices": tree.some(0.3), "Next Vertex Index": node.outputs["Next Vertex Index"]})
    return tree.store(result, "on_path", 'BOOLEAN', 'EDGE', selection.outputs[0])


def path_curves(tree, mesh):
    return tree.node('GeometryNodeEdgePathsToCurves', {
        "Mesh": mesh, "Start Vertices": tree.some(0.5),
        "Next Vertex Index": shortest_paths(tree).outputs["Next Vertex Index"]}).outputs[0]


def split(tree, mesh):
    return tree.node('GeometryNodeSplitEdges', {"Mesh": mesh,
                                                "Selection": tree.some(choice((0.2, 0.6, 1.0)))}).outputs[0]


def merge(tree, mesh):
    return tree.node('GeometryNodeMergeByDistance', {
        "Geometry": mesh, "Distance": choice((0.05, 0.4, 1.1, 9.0))}).outputs[0]


def uv_unwrap(tree, mesh):
    node = tree.node('GeometryNodeUVUnwrap', {"Seam": tree.some(0.3)})
    packed = tree.node('GeometryNodeUVPackIslands', {"UV": node.outputs[0], "Margin": 0.01})
    result = tree.store(mesh, "uv", 'FLOAT_VECTOR', 'CORNER', node.outputs[0])
    return tree.store(result, "packed", 'FLOAT_VECTOR', 'CORNER', packed.outputs[0])


def has_effect(before, after):
    """If a node made something, or changed the mesh. All stored fields have to vary, and none can be a copy."""
    made = after["curves"][0] if "curves" in after else after.get("points")
    if made:
        return len(made["position"][2]) > 0
    if "mesh" not in before or "mesh" not in after:
        return False
    made, known = after["mesh"]["attributes"], before["mesh"]["attributes"]
    for name in made.keys() - known.keys():
        _, kind, values = made[name]
        rows = values.reshape(-1, VALUES[kind][1])
        if (rows == rows[:1]).all() or sum(np.array_equal(values, other) for _, _, other in made.values()) > 1:
            return False
    return made.keys() > known.keys() or changed(before["mesh"], after["mesh"])


def on_mesh(func, shape):
    result = []
    effect = False
    for _ in range(6):
        tree = Tree(new_object(shape))
        before = tree.evaluate(tree.input)
        after = tree.evaluate(func(tree, tree.input))
        effect |= has_effect(before, after)
        result.append(after)
    require(effect or shape in {"empty", "points", "wire", "loose"})
    return result


for name, func in dict(
        extrude=extrude, dual=dual, distribute=distribute, blur=blur, paths=paths, path_curves=path_curves,
        split=split, merge=merge, uv_unwrap=uv_unwrap).items():
    for shape in SHAPES:
        # C++ orders the edges by memory address where the dual of these is not manifold.
        if not (name == "dual" and shape in {"holes", "soup"}):
            case(f"{name}_{shape}", on_mesh, func, shape)


# --- Nodes that make something new ---

def generate(func, minimum=1, curve_type=None):
    """Evaluates a node without input. `func` returns its output."""
    tree = Tree(add(bpy.data.meshes.new("mesh")))
    result = tree.evaluate(func(tree))
    data = result["curves"][0] if "curves" in result else result["mesh"]["attributes"]
    require(len(data["position"][2]) >= minimum * 3, "nothing generated")
    if curve_type:
        require_curve_type(data, curve_type)
    return result


def mesh_node(kind, **props):
    """Makes a function that adds a mesh primitive."""
    def func(tree, inputs):
        return tree.node(f'GeometryNodeMesh{kind}', inputs, **props).outputs[0]
    return func


for x, y in ((1, 5), (2, 2), (40, 30), (200, 150)):
    case(f"grid_{x}_{y}", generate, lambda t: mesh_node('Grid')(t, {"Vertices X": x, "Vertices Y": y}))
for x, y, z in ((2, 2, 2), (3, 2, 4), (6, 5, 7), (1, 3, 3)):
    case(f"cube_{x}_{y}_{z}", generate,
         lambda t: mesh_node('Cube')(t, {"Vertices X": x, "Vertices Y": y, "Vertices Z": z}))
for segments, rings in ((3, 2), (32, 16), (100, 60)):
    case(f"uv_sphere_{segments}", generate,
         lambda t: mesh_node('UVSphere')(t, {"Segments": segments, "Rings": rings}))
for fill in ('NONE', 'NGON', 'TRIANGLE_FAN'):
    extra = {} if fill == 'NONE' else {"Fill Segments": 2}
    for top, bottom in ((1.0, 1.0), (0.0, 1.0), (1.0, 0.0), (0.0, 0.0)):
        case(f"cone_{fill}_{top:.0f}_{bottom:.0f}", generate, lambda t: mesh_node('Cone', fill_type=fill)(
            t, {"Vertices": 9, "Side Segments": 3, "Radius Top": top, "Radius Bottom": bottom} | extra))


def fillet(tree, mode, count, radius, limit, bezier):
    curve = tree.node('GeometryNodeCurveStar', {"Points": 7, "Twist": 0.4}).outputs[0]
    if bezier:
        curve = tree.node('GeometryNodeCurveSplineType', {"Curve": curve}, spline_type='BEZIER').outputs[0]
    inputs = {"Curve": curve, "Radius": radius, "Limit Radius": limit, "Mode": mode}
    return tree.node('GeometryNodeFilletCurve', inputs | ({"Count": count} if mode == 'Poly' else {})).outputs[0]


for mode, count in (('Bézier', 1), ('Poly', 1), ('Poly', 5)):
    for radius in (0.0, 0.1, 3.0):
        for limit in (False, True):
            for bezier in (False, True):
                case(f"fillet_{mode[0]}{count}_{radius}_{limit:d}{bezier:d}", generate,
                     lambda t: fillet(t, mode, count, radius, limit, bezier), 14)


def curve_like(tree, kind):
    """A star, bent out of its plane, as this kind of curve."""
    star = tree.node('GeometryNodeCurveStar', {"Points": 7, "Twist": 0.4}).outputs[0]
    curve = tree.node('GeometryNodeSetPosition', {"Geometry": star, "Offset": tree.random('FLOAT_VECTOR')}).outputs[0]
    return tree.node('GeometryNodeCurveSplineType', {"Curve": curve}, spline_type=kind).outputs[0]


def spline_type(kind, other):
    result = generate(lambda t: t.node(
        'GeometryNodeCurveSplineType', {"Curve": curve_like(t, kind)}, spline_type=other).outputs[0], 14, other)
    if (kind, other) == ('BEZIER', 'NURBS'):
        # C++ keeps the handles without filling them in, so they are random.
        for name in ("handle_left", "handle_right", "handle_type_left", "handle_type_right"):
            result["curves"][0].pop(name, None)
    return result


for kind in CURVE_TYPES:
    for cuts in (1, 5):
        case(f"subdivide_curve_{kind}_{cuts}", generate, lambda t: t.node('GeometryNodeSubdivideCurve', {
            "Curve": curve_like(t, kind), "Cuts": cuts}).outputs[0], 14 * (cuts + 1), kind)
    for other in CURVE_TYPES:
        if other != kind:
            case(f"spline_type_{kind}_{other}", spline_type, kind, other)


def blur_curves(data_type, iterations=0):
    def build(tree):
        node = tree.node('GeometryNodeBlurAttribute', {
            "Value": tree.random(data_type), "Iterations": iterations, "Weight": 0.7}, data_type=data_type)
        return tree.store(curve_like(tree, 'POLY'), "blurred", data_type, 'POINT',
                          next(s for s in node.outputs if s.enabled))
    return generate(build, 14)


for data_type in ('FLOAT', 'INT', 'FLOAT_VECTOR'):
    case(f"blur_curves_{data_type}", with_and_without, blur_curves, dict(iterations=3), data_type)


def curve_to_mesh(profile, cyclic):
    def build(tree):
        kinds = tree.node('GeometryNodeJoinGeometry', {})
        for kind in CURVE_TYPES:
            tree.tree.links.new(curve_like(tree, kind), kinds.inputs[0])
        curve = tree.node('GeometryNodeSetSplineCyclic', {"Curve": kinds.outputs[0], "Cyclic": cyclic}).outputs[0]
        for domain in ('POINT', 'CURVE'):
            curve = tree.store(curve, f"main_{domain}", 'FLOAT', domain, tree.random('FLOAT'))
        inputs = {"Curve": curve, "Scale": tree.random('FLOAT', Min=0.5, Max=1.5), "Miter Scale": cyclic}
        if profile == "line":
            inputs["Profile Curve"] = tree.node('GeometryNodeCurvePrimitiveLine', {"End": (0.1, 0.2, 0)}).outputs[0]
        elif profile:
            shape = tree.node('GeometryNodeCurvePrimitiveCircle', {"Radius": 0.1, "Resolution": 7}).outputs[0]
            shape = tree.store(shape, "around", 'FLOAT', 'POINT', tree.random('FLOAT'))
            if profile == "sharp":
                shape = tree.node('GeometryNodeCurveSplineType', {"Curve": shape}, spline_type='BEZIER').outputs[0]
                shape = tree.node('GeometryNodeCurveSetHandles', {"Curve": shape}, handle_type='VECTOR').outputs[0]
            inputs |= {"Profile Curve": shape, "Fill Caps": profile == "caps"}
        return tree.node('GeometryNodeCurveToMesh', inputs).outputs[0]
    result = generate(build, 14 * len(CURVE_TYPES))
    require((len(result["mesh"]["faces"]) > 0) == bool(profile), "faces")
    if profile == "sharp" or profile == "caps" and not cyclic:
        require(result["mesh"]["attributes"]["sharp_edge"][2].any(), "no sharp edges")
    return result


def no_curves():
    """Curve to Mesh on objects without any curves, and with a profile without any."""
    result = []
    for data in (bpy.data.meshes.new("mesh"), bpy.data.hair_curves.new("curves")):
        for is_profile in (False, True):
            tree = Tree(add(data))
            circle = tree.node('GeometryNodeCurvePrimitiveCircle', {"Resolution": 5}).outputs[0]
            curve, profile = (circle, tree.input) if is_profile else (tree.input, circle)
            result.append(tree.evaluate(tree.node(
                'GeometryNodeCurveToMesh', {"Curve": curve, "Profile Curve": profile}).outputs[0]))
    return result


for cyclic in (False, True):
    for profile in (None, "line", "circle", "caps", "sharp"):
        case(f"curve_to_mesh_{profile}_{cyclic:d}", curve_to_mesh, profile, cyclic)
case("curve_to_mesh_no_curves", no_curves)


def bevel(tree, shape, settings):
    if shape == "cone":
        mesh = mesh_node('Cone')(tree, {"Vertices": 7, "Radius Top": 0.4})
    elif shape == "open":
        mesh = split(tree, mesh_node('UVSphere')(tree, {"Segments": 7, "Rings": 5}))
    else:
        mesh = mesh_node('Cube')(tree, {"Vertices X": 3})
    node = tree.node('GeometryNodeMeshBevel', {"Mesh": mesh} | settings)
    if settings.get("Segments", 1) == 5:
        curve = tree.node('GeometryNodeCurveQuadraticBezier', {
            "Resolution": 5, "Start": (0, 1, 0), "Middle": (0.2, 0.1, 0), "End": (1, 0, 0)}).outputs[0]
        tree.tree.links.new(curve, node.inputs["Profile"])
    result = node.outputs[0]
    for output in node.outputs[1:]:
        result = tree.store(result, output.name, 'BOOLEAN', 'FACE' if "Face" in output.name else 'EDGE', output)
    return result


for shape in ("cube", "cone", "open"):
    for affect in ('Vertices', 'Edges'):
        for segments in range(1, 7):
            for profile in (0.0, 0.5, 0.8):
                case(f"bevel_{shape}_{affect}_{segments}_{profile}", generate, lambda t: bevel(t, shape, {
                    "Affect Kind": affect, "Segments": segments, "Shape": profile, "Miter": segments % 2 == 0}))


# --- Tangents, hair and the physics solver ---

def uv_tangent(method):
    primitive('monkey')
    tree = Tree(bpy.context.object)
    node = tree.node('GeometryNodeUVTangent', {"Method": method, "UV": tree.named("UVMap", 'FLOAT_VECTOR')})
    result = tree.evaluate(tree.store(tree.input, "tangent", 'FLOAT_VECTOR', 'CORNER', node.outputs[0]))
    require(abs(result["mesh"]["attributes"]["tangent"][2]).max() > 0.5)
    return result


def interpolate_curves(even, groups, neighbors, counts=(1, 2, 5, 9), wobble=0.1):
    guides = bpy.data.hair_curves.new("guides")
    sizes = [counts[-1] if even else choice(counts) for _ in range(30)]
    guides.add_curves(sizes)
    points = iter(guides.points)
    for size in sizes:
        x, y, _ = uniform(0, 6)
        for index in range(size):
            next(points).position = (x + random.uniform(-wobble, wobble), y + random.uniform(-wobble, wobble),
                                     index * 0.1)
    guides_object = add(guides)
    tree = Tree(new_object("grid"))
    info = tree.node('GeometryNodeObjectInfo', {"Object": guides_object})
    points = tree.node('GeometryNodeMeshToPoints', {"Mesh": tree.input}).outputs[0]
    inputs = {"Guide Curves": info.outputs["Geometry"], "Points": points, "Max Neighbors": neighbors,
              "Guide Up": tree.random('FLOAT_VECTOR'), "Point Up": tree.random('FLOAT_VECTOR')}
    if groups:
        inputs |= {"Guide Group ID": tree.random('INT', Min=0, Max=2),
                   "Point Group ID": tree.random('INT', Min=0, Max=3)}
    node = tree.node('GeometryNodeInterpolateCurves', inputs)
    result = tree.store(node.outputs["Curves"], "index", 'INT', 'CURVE', node.outputs["Closest Index"])
    result = tree.evaluate(tree.store(result, "weight", 'FLOAT', 'CURVE', node.outputs["Closest Weight"]))
    require(len(result["curves"][1]) > 5, "no curves")
    require(max(result["curves"][1]) >= counts[-2], "only short curves")
    return result


def solver(kind, collide=False):
    """One step of the solver behind the hair and cloth simulation nodes."""
    tree = Tree(new_object("grid"))
    geometry = tree.input
    if kind == "curves":
        geometry = tree.node('GeometryNodeMeshToCurve', {"Mesh": geometry}).outputs[0]
    vector, number = (lambda: tree.random('FLOAT_VECTOR')), (lambda low, high: tree.random('FLOAT', Min=low, Max=high))
    rotation = tree.node('FunctionNodeAxisAngleToRotation', {"Axis": vector(), "Angle": number(-1.0, 1.0)}).outputs[0]
    values = {
        "velocity": ('FLOAT_VECTOR', vector()), "mass": ('FLOAT', number(0.1, 2.0)),
        "radius": ('FLOAT', number(0.0, 0.2)),
        "external_force": ('FLOAT_VECTOR', (0, 0, -9.81)), "static_friction": ('FLOAT', 0.5),
        "dynamic_friction": ('FLOAT', number(0.0, 1.0)), "rotation": ('QUATERNION', rotation),
        "moment_of_inertia": ('FLOAT_VECTOR', (0.1, 0.2, 0.3)), "angular_velocity": ('FLOAT_VECTOR', vector())}
    effects = {}

    def effect(key, name, properties, **items):
        effects[key] = bundle({"Type": ('STRING', name)} | items)
        for prop, (data_type, domain, value) in properties.items():
            values[f"sim:prop:{key}:{prop}"] = data_type, value, domain

    def bundle(items):
        node = tree.tree.nodes.new('NodeCombineBundle')
        for name, (socket_type, _) in items.items():
            node.bundle_items.new(socket_type, name)
        for name, (_, value) in items.items():
            if isinstance(value, bpy.types.NodeSocket):
                tree.tree.links.new(value, node.inputs[name])
            else:
                node.inputs[name].default_value = value
        return node.outputs[0]

    if kind == "curves":
        effect("stretch", 'Blender.Constraint.RodStretchShear', {
            "rest_length": ('FLOAT', 'POINT', number(0.2, 0.8)), "compliance": ('FLOAT', 'POINT', 1e-4)})
        effect("bend", 'Blender.Constraint.RodBendTwist', {
            "rest_bend_rotation": ('QUATERNION', 'POINT', rotation), "compliance": ('FLOAT', 'POINT', 1e-3)})
    else:
        effect("edge", 'Blender.Constraint.EdgeLength', {
            "rest_length": ('FLOAT', 'EDGE', number(0.3, 1.0)), "compliance": ('FLOAT', 'EDGE', 1e-4)})
        effect("cross", 'Blender.Constraint.CrossEdgeLength', {
            "rest_position": ('FLOAT_VECTOR', 'POINT', vector()), "compliance": ('FLOAT', 'EDGE', 1e-3)})
    effect("pin", 'Blender.Constraint.PinPosition', {
        "selection": ('BOOLEAN', 'POINT', tree.some(0.2)), "position": ('FLOAT_VECTOR', 'POINT', vector()),
        "compliance": ('FLOAT', 'POINT', 1e-3)})
    if kind == "curves":
        effect("turn", 'Blender.Constraint.PinRotation', {
            "selection": ('BOOLEAN', 'POINT', tree.some(0.2)), "rotation": ('QUATERNION', 'POINT', rotation),
            "compliance": ('FLOAT', 'POINT', 1e-3)})
    effect("damping", 'Blender.Damping', {"linear": ('FLOAT', 'POINT', number(0.0, 3.0))})
    if collide:
        ball = tree.node('GeometryNodeMeshIcoSphere', {"Radius": 1.5, "Subdivisions": 3}).outputs[0]
        effect("ball", 'Blender.Collider.Mesh', {}, geometry=('GEOMETRY', ball), margin=('FLOAT', 0.05),
               friction=('FLOAT', 0.6), compliance=('FLOAT', 0.0), use_edge_contacts=('BOOLEAN', True))
    for name, (data_type, value, *domain) in values.items():
        geometry = tree.store(geometry, name, data_type, domain[0] if domain else 'POINT', value)
    before = tree.evaluate(geometry)
    world = bundle({"geo": ('GEOMETRY', geometry)} | {key: ('BUNDLE', value) for key, value in effects.items()})
    world = tree.node('GeometryNodeXPBDSolver', {
        "World": world, "Delta Time": 0.04, "Substeps": 4, "Constraint Iterations": 3}).outputs[0]
    separate = tree.tree.nodes.new('NodeSeparateBundle')
    separate.bundle_items.new('GEOMETRY', "geo")
    tree.tree.links.new(world, separate.inputs[0])
    after = tree.evaluate(separate.outputs["geo"])

    def place(result):
        return (result["curves"][0] if "curves" in result else result["mesh"]["attributes"])["position"][2]
    require(moved(place(before), place(after)))
    return after


for method in ('Fast', 'Exact'):
    case(f"uv_tangent_{method}", uv_tangent, method)
for index, settings in enumerate(((True, False, 4), (False, False, 4), (True, True, 2), (False, True, 6),
                                  (False, False, 1))):
    case(f"interpolate_curves_{index}", interpolate_curves, *settings)
# Curves with more than 512 points are sampled in several parts. On straight ones, samples land right on a point.
for even in (False, True):
    for wobble in (0, 0.1):
        case(f"interpolate_curves_long_{even:d}{'_straight' if not wobble else ''}", interpolate_curves, even, False, 4,
             (3, 600, 1025, 1537), wobble)
for kind in ("mesh", "curves"):
    for variant in range(4):
        case(f"solver_{kind}_0_{variant}", solver, kind)
        case(f"solver_{kind}_1_{variant}", with_and_without, solver, dict(collide=True), kind)
