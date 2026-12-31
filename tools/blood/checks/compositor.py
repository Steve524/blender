# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Compositor nodes on the CPU and the GPU, with random images and settings."""

import math
import random
import sys
from pathlib import Path

import bpy
import gpu
import numpy as np

sys.path.append(str(Path(__file__).parent))
from common import TMP, case, editor, moved, pixels, render, require, set_all, skip

choice = random.choice


def image(kind, width, height, special=False):
    y, x = np.mgrid[0:height, 0:width].astype("f4")
    noise = np.random.RandomState(random.randrange(10000)).rand(height, width, 4)
    turn, zoom = random.uniform(-1, 1), choice((0.5, 1.0, 1.7))
    result = np.ones((height, width, 4))
    if kind == "noise":
        result = noise
    elif kind == "bright":
        result[..., :3] = noise[..., :3] * np.where(noise[..., 3:] < 0.05, 20, 0.3)
    elif kind == "smooth":
        result[..., 0], result[..., 1] = 0.5 + 0.5 * np.sin(x * 0.3), 0.5 + 0.5 * np.cos(y * 0.21 + x * 0.05)
        result[..., 2] = (x + y) % 16 / 16
    elif kind == "speed":
        result[..., 0], result[..., 1] = 20 * np.sin(x * 0.1), 20 * np.cos(y * 0.1)
        result[..., 2:] = 20 * noise[..., 2:] - 10
    elif kind == "mask":
        result[..., :3] = (np.hypot(x - width * 0.4, y - height * 0.6) < width * 0.3)[..., None]
    elif kind == "uv":
        u, v = (x + 0.5) / width - 0.5, (y + 0.5) / height - 0.5
        result[..., 0] = 0.5 + zoom * (u * math.cos(turn) - v * math.sin(turn)) + 0.05 * np.sin(y * 0.4)
        result[..., 1] = 0.5 + zoom * (u * math.sin(turn) + v * math.cos(turn))
    elif kind == "offset":
        result[..., 0], result[..., 1] = 8 * np.sin(y * 0.3 + turn), 6 * np.cos(x * 0.2)
    result = result.astype("f4").ravel()
    if special:
        places = np.random.RandomState(random.randrange(10000)).randint(0, len(result), len(result) // 200 + 1)
        result[places] = [choice((math.nan, math.inf, -math.inf, 1e30, -5.0, -0.0)) for _ in places]
    data = bpy.data.images.new(kind, width, height, float_buffer=True, alpha=True)
    data.colorspace_settings.name = 'Non-Color'
    data.alpha_mode = 'CHANNEL_PACKED'
    data.pixels.foreach_set(result)
    data.update()
    return data


# For each node: the inputs that get an image, and values for the other inputs. The runs go through a list in turn.
INTERPOLATION = {"Interpolation": ['Nearest', 'Bilinear', 'Bicubic', 'Anisotropic'],
                 "Extension X": ['Clip', 'Extend', 'Repeat'], "Extension Y": ['Clip', 'Extend', 'Repeat']}
GLARE = {"Quality": ['High', 'Medium', 'Low'], "Highlights Threshold": [0.0, 0.2, 1.0],
         "Clamp Highlights": [True, False],
         "Strength": [0.4, 1.0], "Saturation": [1.0, 0.5], "Size": [0.2, 0.5, 1.0], "Streaks": [2, 4, 7],
         "Streaks Angle": [0.0, 0.7], "Iterations": [2, 4], "Fade": [0.8, 0.95], "Color Modulation": [0.0, 0.6],
         "Diagonal Star": [True, False], "Sun Position": [(0.2, 0.8), (1.2, -0.1)], "Jitter": [0.0, 0.4]}
NODES = {
    **{f"glare_{kind}": ('Glare', {"Image": "bright"}, GLARE | {"Type": kind})
       for kind in ('Bloom', 'Ghosts', 'Streaks', 'Fog Glow', 'Simple Star', 'Sun Beams')},
    "kuwahara_classic": ('Kuwahara', {"Image": "noise"}, {
        "Type": 'Classic', "Size": [1.0, 3.7, 11.0], "High Precision": [False, True]}),
    "kuwahara_variable": ('Kuwahara', {"Image": "noise", "Size": "offset"}, {"Type": ['Classic', 'Anisotropic']}),
    "kuwahara_anisotropic": ('Kuwahara', {"Image": "noise"}, {
        "Type": 'Anisotropic', "Size": [1.0, 6.0], "Uniformity": [0, 2, 6], "Sharpness": [0.2, 1.0],
        "Eccentricity": [0.5, 2.0]}),
    "vector_blur": ('VecBlur', {"Image": "bright", "Speed": "speed", "Z": "noise"}, {
        "Samples": [3, 16], "Shutter": [0.5, 2.0]}),
    "bokeh_blur": ('BokehBlur', {"Image": "bright", "Bokeh": "mask"},
                   {"Size": [1.0, 4.0, 9.0], "Extend Bounds": [True, False]}),
    "bokeh_blur_variable": ('BokehBlur', {"Image": "bright", "Bokeh": "mask", "Size": "speed", "Mask": "mask"}, {}),
    "defocus": ('Defocus', {"Image": "bright", "Z": "smooth"}, {}),
    "double_edge_mask": ('DoubleEdgeMask', {"Outer Mask": "mask", "Inner Mask": "smooth"}, {
        "Image Edges": [True, False], "Only Inside Outer": [True, False]}),
    "lens_radial": ('Lensdist', {"Image": "smooth"}, {
        "Type": 'Radial', "Distortion": [-0.5, 0.3, 1.0], "Dispersion": [0.0, 0.4], "Jitter": [True, False],
        "Fit": [True, False]}),
    "lens_horizontal": ('Lensdist', {"Image": "smooth"}, {"Type": 'Horizontal', "Dispersion": [0.4, 1.0]}),
    "blur": ('Blur', {"Image": "bright"}, {
        "Size": [(3.5, 8.0), (8.0, 1.0), (1.0, 2.5)], "Extend Bounds": [True, False], "Separable": [True, False],
        "Type": ['Flat', 'Tent', 'Quadratic', 'Cubic', 'Gaussian', 'Catrom', 'Mitch']}),
    "blur_fast": ('Blur', {"Image": "bright"}, {"Type": 'Fast Gaussian',
                                                "Size": [(3.0, 2.0), (12.0, 40.0), (0.5, 9.0)]}),
    "blur_variable": ('Blur', {"Image": "bright", "Size": "offset"}, {"Type": ['Gaussian', 'Tent']}),
    "keying": ('Keying', {"Image": "smooth"}, {
        "Preprocess Blur Size": [0, 3], "Key Color": [(0.1, 0.8, 0.2, 1), (0.0, 0.0, 1.0, 1.0)],
        "White Level": [1.0, 0.7],
        "Edge Search Size": [1, 3], "Postprocess Blur Size": [0, 2], "Postprocess Dilate Size": [2, -2],
        "Postprocess Feather Size": [0, 3], "Despill Strength": [0.0, 1.5]}),
    "inpaint": ('Inpaint', {"Image": "bright"}, {"Size": [1, 5, 30]}),
    "map_uv": ('MapUV', {"Image": "smooth", "UV": "uv"}, INTERPOLATION),
    "displace": ('Displace', {"Image": "smooth", "Displacement": "offset"}, INTERPOLATION),
    "corner_pin": ('CornerPin', {"Image": "smooth"}, INTERPOLATION | {
        "Lower Left": [(0.1, 0.05)], "Lower Right": [(0.9, 0.2), (1.1, -0.1)], "Upper Right": [(0.8, 0.9)],
        "Upper Left": [(0.05, 0.8)]}),
    **{f"dilate_{kind}": ('DilateErode', {"Mask": "mask"}, {"Type": kind, "Size": [1, 7, -3],
                                                            "Falloff Size": [1.0, 6.0]})
       for kind in ('Steps', 'Threshold', 'Distance', 'Feather')},
    "despeckle": ('Despeckle', {"Image": "noise"}, {"Color Threshold": [0.1, 0.3], "Neighbor Threshold": [0.2, 0.5]}),
    **{f"filter_{kind}": ('Filter', {"Image": "smooth"}, {"Type": kind})
       for kind in ('Soften', 'Box Sharpen', 'Laplace', 'Sobel', 'Prewitt', 'Kirsch', 'Shadow', 'Diamond Sharpen')},
    "directional_blur": ('DBlur', {"Image": "smooth"}, {
        "Samples": [3, 5], "Translation Amount": [0.0, 0.3], "Rotation": [0.0, 0.7], "Scale": [0.5, 1.8]}),
    "bilateral_blur": ('Bilateralblur', {"Image": "noise", "Determinator": "smooth"},
                       {"Size": [1, 4], "Threshold": [0.1, 0.5]}),
    "color_balance": ('ColorBalance', {"Image": "smooth"}, {
        "Type": ['Lift/Gamma/Gain', 'Offset/Power/Slope (ASC-CDL)', 'White Point'], "Color Lift": (0.8, 1.1, 0.9, 1),
        "Color Gamma": (1.2, 0.9, 1, 1), "Color Gain": (1.1, 1, 0.7, 1), "Base Offset": 0.05,
        "Color Power": (1.2, 0.8, 1, 1),
        "Color Slope": (0.9, 1.2, 1, 1), "Input Temperature": 4000}),
    "color_correction": ('ColorCorrection', {"Image": "smooth", "Mask": "mask"}, {
        "Master Saturation": [1.4, 0.3], "Highlights Gain": 1.3, "Midtones Gamma": 0.8, "Shadows Offset": 0.1,
        "Shadows Contrast": 1.2, "Apply On Green": [True, False]}),
    "anti_aliasing": ('AntiAliasing', {"Image": "mask"}, {"Threshold": [0.1, 0.02], "Corner Rounding": [0.0, 0.4]}),
    "tonemap": ('Tonemap', {"Image": "bright"}, {"Type": ['Rh Simple', 'R/D Photoreceptor']}),
    "normalize": ('Normalize', {"Value": "bright"}, {}),
    "levels": ('Levels', {"Image": "smooth"}, {}),
}


# C++ itself doesn't always give the same result for these on the CPU.
GPU_NODES = NODES | {
    f"glare_kernel_{kind}": ('Glare', {"Image": "bright", f"{kind} Kernel": "noise"},
                             GLARE | {"Type": 'Kernel', "Kernel Data Type": kind}) for kind in ('Float', 'Color')}


def composite(build):
    """Renders a compositor tree. `build` adds a node to it. Returns an image for each output of that node."""
    tree = bpy.data.node_groups.new("tree", 'CompositorNodeTree')
    tree.interface.new_socket("Image", in_out='OUTPUT', socket_type='NodeSocketColor')
    node, target = build(tree), tree.nodes.new('NodeGroupOutput').inputs[0]
    scene = bpy.context.scene
    scene.compositing_node_group = tree
    scene.view_settings.view_transform = 'Raw'
    result = []
    for output in node.outputs:
        if output.enabled:
            tree.links.new(output, target)
            result.append(render(*size, use_compositing=True, use_sequencer=False, compositor_device=device,
                                 compositor_precision='FULL'))
    bpy.data.node_groups.remove(tree)
    return result


size = (0, 0)
device = 'CPU'


def run(name):
    global size
    kind, images, values = GPU_NODES[name]
    result, effect = [], False
    for index in range(8):
        size = choice(((1, 5), (7, 2), (33, 16), (48, 31), (64, 40), (64, 40)))
        sources = {key: image(value, *size, special=index == 7 and device == 'CPU') for key, value in images.items()}

        def build(tree):
            node = tree.nodes.new(f'CompositorNode{kind}')
            if kind == 'Defocus':
                set_all(node, dict(blur_max=6, f_stop=2, use_zbuffer=index % 2 == 0,
                                   bokeh=('OCTAGON', 'CIRCLE')[index // 2 % 2]))
            for key, value in values.items():
                node.inputs[key].default_value = value[index % len(value)] if isinstance(value, list) else value
            for key, source in sources.items():
                texture = tree.nodes.new('CompositorNodeImage')
                texture.image = source
                tree.links.new(texture.outputs[0], node.inputs[key])
            return node

        result.append(composite(build))
        effect |= moved(pixels(next(iter(sources.values()))), result[-1][0], 1e-3)
    require(effect)
    return result


for name in NODES:
    case(name, run, name)


def plane_track():
    """Puts an image on a tracked plane."""
    global size
    size = (64, 40)
    source = image("smooth", *size)
    still = bpy.data.images.new("still", *size)
    still.filepath_raw, still.file_format = str(TMP / "clip.png"), 'PNG'
    still.save()
    clip = bpy.data.movieclips.load(still.filepath_raw)
    corners = ((0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8))
    with editor('CLIP_EDITOR'):
        bpy.context.space_data.clip = clip
        bpy.context.space_data.mode = 'TRACKING'
        for corner in corners:
            track = clip.tracking.objects[0].tracks.new(name="track", frame=1)
            track.markers[0].co = corner
            track.select = True
        bpy.ops.clip.create_plane_track()
    plane = clip.tracking.objects[0].plane_tracks[0]
    for frame in (1, 2, 3):
        marker = plane.markers.find_frame(frame) or plane.markers.insert_frame(frame)
        marker.corners = [(x + random.uniform(-0.1, 0.1), y + random.uniform(-0.1, 0.1)) for x, y in corners]
    bpy.context.scene.frame_set(2)
    result = []
    for blur in (False, True):
        def build(tree):
            node = tree.nodes.new('CompositorNodePlaneTrackDeform')
            node.clip, node.tracking_object, node.plane_track_name = clip, clip.tracking.objects[0].name, plane.name
            node.inputs["Motion Blur"].default_value = blur
            texture = tree.nodes.new('CompositorNodeImage')
            texture.image = source
            tree.links.new(texture.outputs[0], node.inputs["Image"])
            return node
        result.append(composite(build))
    require(moved(result[0][0], result[1][0]))
    return result


def mask(solver):
    global size
    size = (160, 100)
    data = bpy.data.masks.new("mask")
    for index, (blend, falloff) in enumerate((('MERGE_ADD', 'SMOOTH'), ('SUBTRACT', 'LINEAR'),
                                              ('DIFFERENCE', 'SPHERE'))):
        layer = data.layers.new(name=str(index))
        layer.fill_solver, layer.blend, layer.falloff = solver, blend, falloff
        for side in range(2):
            spline = layer.splines.new()
            spline.points.add(6 - len(spline.points))
            spline.use_cyclic = index != 2
            spline.offset_mode, spline.use_self_intersection_check = ('EVEN', 'SMOOTH')[side], side == 1
            for i, point in enumerate(spline.points):
                angle, radius = -i / 6 * math.tau, random.uniform(0.16, 0.22)
                point.co = (0.3 + 0.3 * side + radius * math.cos(angle), 0.45 + radius * math.sin(angle))
                point.handle_left_type = point.handle_right_type = 'AUTO'
                point.weight = 0.08 * random.random() * (i % 3)

    def build(tree):
        node = tree.nodes.new('CompositorNodeMask')
        node.mask = data
        node.inputs["Feather"].default_value = True
        return node
    result = composite(build)[0]
    require(len(np.unique(result)) > 50, "empty mask")
    return result


case("plane_track", plane_track)
for item in bpy.types.MaskLayer.bl_rna.properties['fill_solver'].enum_items:
    case(f"mask_{item.identifier}", mask, item.identifier)


# --- The same on the GPU ---

def has_gpu():
    """Without a GPU, Blender would use the CPU and not tell."""
    try:
        gpu.init()
        return gpu.platform.backend_type_get() not in {'NONE', 'UNKNOWN'}
    except SystemError:
        return False


# No port runs there, but the shims have a copy of the C++ code that starts the shaders. A wrong name only shows here.
device = 'GPU'
if has_gpu():
    for name in GPU_NODES:
        case(f"gpu_{name}", run, name)
    case("gpu_plane_track", plane_track)
else:
    skip("gpu", "this computer has no GPU that works without a window")
