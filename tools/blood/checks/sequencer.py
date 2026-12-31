# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Video sequencer: strip effects, strip modifiers and text strips."""

import random
import sys
from pathlib import Path

import bpy

sys.path.append(str(Path(__file__).parent))
from common import (
    TMP, add_camera, case, moved, new_file, noise_image, pixels, primitive, render, require, require_distinct, set_all,
    uniform, use_cycles, with_and_without)

choice = random.choice
WIDTH, HEIGHT = 96, 54


def strips():
    return (bpy.context.scene.sequence_editor or bpy.context.scene.sequence_editor_create()).strips


def show(width=WIDTH, height=HEIGHT):
    return render(width, height, use_sequencer=True, use_compositing=False)


def image_strip(channel, is_float, width=WIDTH, height=HEIGHT):
    image = noise_image(width, height, high=3.0 if is_float else 1.0, is_float=is_float)
    image.file_format = 'OPEN_EXR' if is_float else 'PNG'
    image.filepath_raw = str(TMP / f"strip{channel}.{'exr' if is_float else 'png'}")
    image.save()
    return strips().new_image(f"strip{channel}", image.filepath_raw, channel, 1)


# --- Effects ---

TWO_INPUTS = ('CROSS', 'GAMMA_CROSS', 'ADD', 'SUBTRACT', 'MULTIPLY', 'ALPHA_OVER', 'ALPHA_UNDER', 'WIPE', 'COLORMIX')
BLENDS = ('DARKEN', 'LIGHTEN', 'SCREEN', 'OVERLAY', 'SOFT_LIGHT', 'HARD_LIGHT', 'DODGE', 'BURN',
          'LINEAR_BURN',
          'PIN_LIGHT', 'VIVID_LIGHT', 'LINEAR_LIGHT', 'DIFFERENCE', 'EXCLUSION', 'HUE', 'SATURATION', 'VALUE', 'COLOR')


def effect(kind, is_float, **settings):
    first, second = image_strip(1, is_float), image_strip(2, is_float)
    for strip in (first, second):
        strip.right_handle = 20
        strip.blend_alpha = 0.8
        strip.use_float = is_float
    before = show()
    inputs = dict(input1=first, input2=second) if kind in TWO_INPUTS else dict(input1=first)
    strip = strips().new_effect("effect", kind, 3, 1, length=20, **inputs)
    set_all(strip, settings)
    bpy.context.scene.frame_set(7)
    after = show()
    require(moved(before, after))
    return after


def blend(kind, is_float):
    image_strip(1, is_float).use_float = is_float
    strip = image_strip(2, is_float)
    strip.use_float = is_float
    before = show()
    strip.blend_type, strip.blend_alpha = kind, 0.7
    after = show()
    require(moved(before, after))
    return after


WIPES = [dict(transition_type=kind, angle=0.4, blur_width=0.2) for kind in ('SINGLE', 'DOUBLE', 'IRIS', 'CLOCK')]
for is_float in (False, True):
    kind = "float" if is_float else "byte"
    for name in TWO_INPUTS[:-2]:
        case(f"{name}_{kind}", effect, name, is_float)
    for settings in WIPES:
        case(f"wipe_{settings['transition_type']}_{kind}", effect, 'WIPE', is_float, **settings)
    for name in BLENDS:
        case(f"mix_{name}_{kind}", effect, 'COLORMIX', is_float, blend_effect=name, factor=0.6)
    for name in ('REPLACE', 'ALPHA_OVER', 'ADD', 'MULTIPLY', 'OVERLAY', 'GAMMA_CROSS'):
        case(f"blend_{name}_{kind}", blend, name, is_float)
    case(f"glow_{kind}", effect, 'GLOW', is_float, threshold=0.2, blur_radius=5, boost_factor=2)
    case(f"blur_{kind}", effect, 'GAUSSIAN_BLUR', is_float, size_x=9, size_y=4)


# --- Modifiers ---

def random_curve(mapping):
    for curve in mapping.curves:
        curve.points[len(curve.points) // 2].location = (0.4, random.random())
        curve.points.new(random.uniform(0.6, 0.9), random.random())
    mapping.update()


def modified(kind, is_float, masked):
    result = []
    for variant in range(2):
        for old in list(strips()):
            strips().remove(old)
        cover = image_strip(1, not is_float, 40, 30) if masked else None
        strip = image_strip(2, is_float)
        strip.use_float = variant == 1
        before = show()
        item = strip.modifiers.new("modifier", kind)
        if masked:
            item.input_mask_type, item.input_mask_strip = 'STRIP', cover
        if kind == 'BRIGHT_CONTRAST':
            item.bright, item.contrast = uniform(-50, 50, 2)
        elif kind == 'COLOR_BALANCE':
            method, names = (('LIFT_GAMMA_GAIN', ("lift", "gamma", "gain")),
                             ('OFFSET_POWER_SLOPE', ("offset", "power", "slope")))[variant]
            item.color_balance.correction_method = method
            set_all(item.color_balance, {name: uniform(0.5, 1.6) for name in names})
            item.color_multiply = 1.3
        elif kind in {'CURVES', 'HUE_CORRECT'}:
            random_curve(item.curve_mapping)
        elif kind == 'WHITE_BALANCE':
            item.white_value = uniform(0.5, 0.9)
        elif kind == 'TONEMAP':
            item.tonemap_type = ('RD_PHOTORECEPTOR', 'RH_SIMPLE')[variant]
            set_all(item, dict(key=0.2, gamma=1.4, intensity=-1, contrast=0.3, adaptation=0.6, correction=0.4))
        result.append(show())
        require(moved(before, result[-1]))
    return result


for kind in ('BRIGHT_CONTRAST', 'COLOR_BALANCE', 'CURVES', 'HUE_CORRECT', 'MASK', 'TONEMAP', 'WHITE_BALANCE'):
    for is_float in (False, True):
        for masked in (False, True) if kind != 'MASK' else (True,):
            case(f"{kind}_{is_float:d}{masked:d}", modified, kind, is_float, masked)


def picture(is_float, crop=0, transform={}, **settings):
    strip = image_strip(1, is_float)
    strip.crop.min_x = crop
    set_all(strip.transform, transform)
    set_all(strip, settings)
    return show()


def filters(is_float):
    """The same rotated strip with each filter."""
    strip = image_strip(1, is_float)
    result = {}
    for method in ('NEAREST', 'BILINEAR', 'CUBIC_BSPLINE', 'CUBIC_MITCHELL', 'BOX', 'AUTO'):
        set_all(strip.transform, TRANSFORM | dict(filter=method))
        result[method] = show()
    return require_distinct(result, 1)  # `AUTO` picks one of the others.


TRANSFORM = dict(scale_x=1.3, scale_y=0.4, rotation=0.5, offset_x=7)
CHANGES = {"saturation": dict(color_saturation=0.3), "multiply": dict(color_multiply=1.7, multiply_alpha=True),
           "deinterlace": dict(use_deinterlace=True), "flip": dict(use_flip_x=True, use_flip_y=True),
           "crop": dict(crop=5), "transform": dict(transform=TRANSFORM)}
for is_float in (False, True):
    case(f"filters_{is_float:d}", filters, is_float)
for name, settings in CHANGES.items():
    for is_float in (False, True):
        case(f"{name}_{is_float:d}", with_and_without, picture, settings, is_float)


def stereo(mode, **settings):
    """Two cameras in one picture. EXR files ignore this, so it saves a PNG."""
    scene = bpy.context.scene
    primitive("monkey")
    bpy.ops.object.light_add(type='SUN', rotation=(0.6, 0.3, 0))
    add_camera().data.stereo.interocular_distance = 1.5
    use_cycles()
    render(WIDTH, HEIGHT, use_sequencer=False)  # Sets the size too.
    scene.render.use_multiview = True
    output = scene.render.image_settings
    result = []
    for depth in ('8', '16'):
        set_all(output, dict(file_format='PNG', color_depth=depth, views_format='STEREO_3D'))
        for values in (dict(display_mode='ANAGLYPH', anaglyph_type='GREEN_MAGENTA'),
                       dict(display_mode=mode) | settings):
            set_all(output.stereo_3d_format, values)
            scene.render.filepath = str(new_file("stereo.png"))
            bpy.ops.render.render(write_still=True)
            image = bpy.data.images.load(scene.render.filepath, check_existing=False)
            result.append(pixels(image))
            bpy.data.images.remove(image)
        require(moved(result[-1], result[-2]))
    return result


for index, (mode, settings) in enumerate((
        ('ANAGLYPH', dict(anaglyph_type='RED_CYAN')), ('ANAGLYPH', dict(anaglyph_type='YELLOW_BLUE')),
        ('INTERLACE', dict(interlace_type='ROW_INTERLEAVED')),
        ('INTERLACE', dict(interlace_type='CHECKERBOARD_INTERLEAVED')),
        ('SIDEBYSIDE', {}), ('TOPBOTTOM', dict(use_squeezed_frame=True)))):
    case(f"stereo_{mode}_{index}", stereo, mode, **settings)


# --- Text strips ---

TEXTS = ("Some words here", "Mixed Text\nmore", "xyz " * 9, "", " ", "\n", "A",
         "Blood wraps, é ü 漢字 Ω averyveryverylongword a b c")


def text_strips():
    result = []
    for text in TEXTS:
        for _ in range(3):
            for old in list(strips()):
                strips().remove(old)
            strip = strips().new_effect("text", 'TEXT', 1, 1, length=2)
            set_all(strip, dict(
                text=text, font_size=choice((14, 30, 60)), wrap_width=choice((0, 0.3, 0.6)),
                space_line=choice((0.7, 1, 1.8)),
                location=uniform(0.3, 0.7, 2), color=(*uniform(0, 1), choice((1, 0.5))), use_bold=choice((True, False)),
                alignment_x=choice(('LEFT', 'CENTER', 'RIGHT')), anchor_x=choice(('LEFT', 'CENTER', 'RIGHT')),
                anchor_y=choice(('TOP', 'CENTER', 'BOTTOM')), use_italic=choice((True, False)),
                use_shadow=choice((True, False)), shadow_angle=random.uniform(0, 6), shadow_offset=0.04,
                shadow_blur=choice((0, 0.5)),
                use_outline=choice((True, False)), outline_color=(*uniform(0, 1), 0.6),
                outline_width=choice((0.05, 0.3)),
                use_box=choice((True, False)), box_margin=0.02, box_roundness=choice((0, 0.4))))
            result.append(show(160, 90))
    require(sum(values.max() > 0 for values in result) > len(result) / 2, "no text")
    return result


for index in range(3):
    case(f"text_{index}", text_strips)
