# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Motion tracking: finding features, following them, and removing lens distortion."""

import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.append(str(Path(__file__).parent))
from common import TMP, case, editor, moved, render, require, set_all, skip

WIDTH, HEIGHT = 240, 160


def movie(count=6):
    """A few images of soft spots that move, turn and grow a bit."""
    folder = TMP / "movie"
    if not folder.exists():
        folder.mkdir()
        state = np.random.RandomState(1)
        spots = state.rand(120, 6) * (WIDTH * 1.4, HEIGHT * 1.4, 5, 1, 1, 1) + (-WIDTH * 0.2, -HEIGHT * 0.2, 2, 0, 0, 0)
        y, x = np.mgrid[0:HEIGHT, 0:WIDTH].astype("f4")
        for frame in range(count):
            angle, zoom = frame * 0.015, 1 + frame * 0.01
            u = ((x - 120) * np.cos(angle) - (y - 80) * np.sin(angle)) / zoom + 120 - frame * 2.3
            v = ((x - 120) * np.sin(angle) + (y - 80) * np.cos(angle)) / zoom + 80 + frame * 1.1
            pixels = np.full((HEIGHT, WIDTH, 4), 0.2)
            pixels[..., 3] = 1
            for place_x, place_y, radius, *color in spots:
                strength = np.exp(-((u - place_x) ** 2 + (v - place_y) ** 2) / radius ** 2)
                pixels[..., :3] += strength[..., None] * np.array(color)
            image = bpy.data.images.new("frame", WIDTH, HEIGHT)
            image.pixels.foreach_set(np.clip(pixels, 0, 1).astype("f4").ravel())
            image.file_format, image.filepath_raw = 'PNG', str(folder / f"frame_{frame + 1:04}.png")
            image.save()
    clip = bpy.data.movieclips.load(str(folder / "frame_0001.png"))
    require(clip.frame_duration == count, f"{clip.frame_duration} frames")
    bpy.context.scene.frame_end = count
    return clip


def show(clip):
    bpy.context.space_data.clip = clip
    bpy.context.space_data.mode = 'TRACKING'


def places(clip):
    return [(track.name, [(marker.frame, marker.mute, tuple(marker.co),
                           [tuple(place) for place in marker.pattern_corners])
                          for marker in track.markers]) for track in clip.tracking.objects[0].tracks]


def detect(**settings):
    clip = movie()
    with editor('CLIP_EDITOR'):
        show(clip)
        bpy.ops.clip.detect_features(**settings)
    result = places(clip)
    require(len(result) > 5, f"only {len(result)} features")
    return result


def track(model, backwards=False, **settings):
    clip = movie()
    start = 6 if backwards else 1
    bpy.context.scene.frame_set(start)
    for x, y in ((0.4, 0.4), (0.6, 0.45), (0.5, 0.6), (0.35, 0.65)):
        item = clip.tracking.objects[0].tracks.new(name="track", frame=start)
        item.markers[0].co = (x, y)
        set_all(item, dict(motion_model=model, select=True, correlation_min=0.5) | settings)
    with editor('CLIP_EDITOR'):
        show(clip)
        bpy.context.space_data.clip_user.frame_current = start
        bpy.ops.clip.track_markers(backwards=backwards, sequence=True)
    result = places(clip)
    followed = [markers for _, markers in result if len([m for m in markers if not m[1]]) >= 5]
    require(len(followed) >= 2, f"only {len(followed)} tracks were followed")
    require(all(np.hypot(*np.subtract(m[0][2], m[4][2])) > 0.005 for m in followed), "the markers stay in place")
    return result


def undistort(model, settings, is_float):
    """The video editor can show a clip without the distortion of its lens."""
    clip = movie()
    scene = bpy.context.scene
    scene.view_settings.view_transform = 'Raw'
    camera = clip.tracking.camera
    camera.distortion_model, camera.focal_length_pixels = model, 300
    strip = scene.sequence_editor_create().strips.new_clip("clip", clip, 1, 1)
    strip.use_float = is_float
    before = render(WIDTH, HEIGHT, use_sequencer=True)
    set_all(camera, settings)
    strip.undistort = True
    after = render(WIDTH, HEIGHT, use_sequencer=True)
    require(moved(before, after))
    return after


if not bpy.app.build_options.libmv:
    skip("tracking", "this build has WITH_LIBMV=OFF")
    raise SystemExit

for index, settings in enumerate((dict(threshold=0.05, min_distance=20),
                                  dict(threshold=0.01, min_distance=5, margin=30))):
    case(f"detect_{index}", detect, **settings)
for model in ('Loc', 'LocRot', 'LocScale', 'LocRotScale', 'Affine', 'Perspective'):
    case(f"track_{model}", track, model)
    case(f"track_{model}_options", track, model, pattern_match='PREV_FRAME', use_brute=False, use_normalization=True)
case("track_brute_normalized", track, 'LocRotScale', use_brute=True, use_normalization=True)
case("track_backwards", track, 'LocRotScale', True)
case("track_red", track, 'Loc', use_green_channel=False, use_blue_channel=False)
for model, settings in (('POLYNOMIAL', dict(k1=0.2, k2=-0.05, k3=0.01)),
                        ('DIVISION', dict(division_k1=0.1, division_k2=0.02)),
                        ('NUKE', dict(nuke_k1=0.1, nuke_k2=0.02)),
                        ('BROWN', dict(brown_k1=0.2, brown_k2=-0.05, brown_p1=0.01))):
    for is_float in (False, True):
        case(f"undistort_{model}_{'float' if is_float else 'byte'}", undistort, model, settings, is_float)
