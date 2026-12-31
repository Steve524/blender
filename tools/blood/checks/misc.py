# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Images, metaballs and driver expressions."""

import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.append(str(Path(__file__).parent))
from common import add, case, editor, evaluated_mesh, noise_image, pixels, require, require_distinct


def image_scale(is_float):
    image = noise_image(97, 61, is_float=is_float)
    result = [pixels(image)]
    for size in ((40, 33), (151, 120), (151, 7)):
        image.scale(*size)
        require(len(pixels(image)) == size[0] * size[1] * 4)
        result.append(pixels(image))
    return result


def generated(is_float):
    result = {}
    for kind in ('COLOR_GRID', 'UV_GRID', 'BLANK'):
        image = bpy.data.images.new("image", 333, 129, float_buffer=is_float)
        image.generated_type = kind
        result[kind] = pixels(image)
    return require_distinct(result)


def image_flip(is_float):
    result = {}
    for x, y in ((True, False), (False, True), (True, True)):
        image = noise_image(97, 61, is_float=is_float)
        before = pixels(image)
        with editor('IMAGE_EDITOR', 'IMAGE_EDITOR'):
            bpy.context.space_data.image = image
            bpy.ops.image.flip(use_flip_x=x, use_flip_y=y)
        result[x, y] = pixels(image)
        require(not np.array_equal(before, result[x, y]))
    return result


def metaballs():
    bpy.ops.object.metaball_add(type='BALL')
    obj = bpy.context.object
    obj.data.resolution = 0.12
    result = {"ball": evaluated_mesh(obj)}
    for kind, place in (('CUBE', (-1, 0.5, 0.4)), ('CAPSULE', (1.1, 0.2, 0)), ('PLANE', (-1, 0.4, 0.2)),
                        ('ELLIPSOID', (0, 1.2, 0.3))):
        obj.data.elements.new(type=kind).co = place
        obj.update_tag()
        result[kind] = evaluated_mesh(obj)
    obj.data.elements[2].use_negative = True
    obj.update_tag()
    result["negative"] = evaluated_mesh(obj)
    return require_distinct(result)


def drivers():
    obj = add(None, "empty")
    driver = obj.driver_add("location", 0).driver
    result = {}
    for expression in ("sin(1.3)*pow(2.1,3)+atan2(1,3)", "max(1,2,frame/3)+smoothstep(0,2,.7)", "log(7)+sqrt(3)%0.7",
                       "lerp(1, 5, 0.3) if frame > 0 else -1", "clamp(3.7, 0, 2.5) - floor(-1.5)"):
        driver.expression = expression
        bpy.context.view_layer.update()
        require(driver.is_valid, expression)
        result[expression] = obj.location.x
    return require_distinct(result)


for is_float in (False, True):
    case(f"image_scale_{is_float:d}", image_scale, is_float)
    case(f"image_generated_{is_float:d}", generated, is_float)
    case(f"image_flip_{is_float:d}", image_flip, is_float)
case("metaballs", metaballs)
case("drivers", drivers)
