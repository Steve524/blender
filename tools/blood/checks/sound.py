# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Sound: the `aud` module, and sequences that are mixed down to files."""

import random
import sys
import wave
from pathlib import Path

import aud
import bpy
import numpy as np

sys.path.append(str(Path(__file__).parent))
from common import TMP, case, digest, editor, new_file, require, set_all

uniform, choice = random.uniform, random.choice
RATES = ((44100, 1, 2), (48000, 2, 2), (22050, 2, 2), (96000, 1, 3), (8000, 1, 1), (32000, 2, 4), (48000, 6, 2))


def sound_file(index):
    """A few seconds of tones and noise in some sample rate, number of channels and sample size."""
    path = TMP / f"sound{index}.wav"
    if not path.exists():
        rate, channels, width = RATES[index]
        time = np.arange(rate * 3) / rate
        noise = np.random.RandomState(index).uniform(-0.15, 0.15, (channels, len(time)))
        tones = [0.3 * np.sin(2 * np.pi * (220 + 110 * i) * time) * (1 + np.sin(time * 5)) for i in range(channels)]
        samples = np.clip(tones + noise, -1, 1).T.ravel()
        if width == 1:
            data = (samples * 127 + 128).astype("u1").tobytes()
        else:  # The highest bytes of a 32 bit number.
            data = (samples * 0x7fffff00).astype("<i4").view("u1").reshape(-1, 4)[:, 4 - width:].tobytes()
        with wave.open(str(path), "wb") as file:
            file.setnchannels(channels)
            file.setsampwidth(width)
            file.setframerate(rate)
            file.writeframes(data)
    return str(path)


def some_file():
    return sound_file(random.randrange(len(RATES)))


EFFECTS = {
    "resample": lambda s: s.resample(choice((44100, 48000, 22050, 96000, 12345)), choice((0, 1, 2, 3))),
    "rechannel": lambda s: s.rechannel(choice((1, 2, 4, 6, 8))),
    "volume": lambda s: s.volume(uniform(0.1, 1.5)),
    "fade_in": lambda s: s.fadein(uniform(0, 1), uniform(0.1, 1)),
    "fade_out": lambda s: s.fadeout(uniform(0, 1), uniform(0.1, 1)),
    "lowpass": lambda s: s.lowpass(uniform(100, 5000)),
    "highpass": lambda s: s.highpass(uniform(100, 5000)),
    "delay": lambda s: s.delay(uniform(0.1, 1)),
    "limit": lambda s: s.limit(uniform(0.1, 1), uniform(1, 2.5)),
    "pitch": lambda s: s.pitch(uniform(0.5, 2)),
    "envelope": lambda s: s.envelope(0.01, 0.1, 0.05, 0.1),
    "accumulate": lambda s: s.accumulate(choice((True, False))),
    "reverse": lambda s: s.cache().reverse(),
    "adsr": lambda s: s.ADSR(0.1, 0.2, 0.5, 0.1),
    "compress": lambda s: s.compress(s, 0.3, 4, 0.01, 0.1, 1, 1),
    "mix": lambda s: s.mix(aud.Sound.file(some_file()).resample(s.specs[0], 1).rechannel(s.specs[1])),
}


def effect(name):
    """One effect, followed by others in half of the sounds."""
    result = []
    for index in range(8):
        sound = aud.Sound.file(sound_file(index % len(RATES)))
        before = sound.specs, sound.data()
        sound = EFFECTS[name](sound)
        after = sound.data()
        require(digest(before) != digest((sound.specs, after)))
        if index % 2:
            for other in random.sample(sorted(EFFECTS), 2):
                sound = EFFECTS[other](sound)
            after = sound.data()
        result.append((sound.specs, after))
    return result


def generator(name):
    result = [getattr(aud.Sound, name)(uniform(50, 5000), rate).limit(0, 1).data() for rate in (44100, 48000)]
    require(min(np.ptp(samples) for samples in result) > 0.5, "silent")
    return result


def written(echo):
    """A file in every sample format. An echo only starts with the second block, and `data` reads all at once."""
    sound = aud.Sound.file(sound_file(1)).volume(0.7)
    if echo:
        sound = sound.echo(0.2, 0.5, 0.5)
    result = []
    for index, kind in enumerate((aud.FORMAT_U8, aud.FORMAT_S16, aud.FORMAT_S24, aud.FORMAT_S32, aud.FORMAT_FLOAT64)):
        path = new_file(f"written{index}.wav")
        sound.write(str(path), 44100, 2, kind, aud.CONTAINER_WAV, aud.CODEC_PCM, 0, 1000)
        result.append(without_time(path.read_bytes()))
        require(len(result[-1]) > 100000)
    return result


def without_time(data):
    """A float WAV holds the time it was written, in its `PEAK` part."""
    place = data.find(b"PEAK", 0, 200)
    return data if place < 0 else data[:place + 12] + bytes(4) + data[place + 16:]


for name in EFFECTS:
    case(name, effect, name)
for name in ("sine", "sawtooth", "square", "triangle"):
    case(name, generator, name)
case("written", written, False)
case("echo", written, True)


def add_modifier(strip, kind):
    bpy.context.scene.sequence_editor.active_strip = strip
    bpy.ops.sequencer.strip_modifier_add(type=kind)
    item = strip.modifiers[-1]
    if kind == 'SOUND_EQUALIZER':
        graph = item.graphics[0] if len(item.graphics) else item.new_graphic(20, 20000)
        for place in ((300, 5), (2000, -12), (9000, 8)):
            graph.curve_mapping.curves[0].points.new(*place)
        graph.curve_mapping.update()
    elif kind == 'PITCH':
        item.semitones = choice((-4, 3, 7))
    elif kind == 'ECHO':
        set_all(item, dict(delay=uniform(0.05, 0.6), feedback=uniform(0.1, 0.8), mix=uniform(0.2, 0.9)))
    elif kind == 'COMPRESSOR':
        set_all(item, dict(threshold=uniform(-30, -5), ratio=uniform(2, 9)))


def mixdown(channels, rate, kinds):
    scene = bpy.context.scene
    scene.render.fps, scene.frame_end = 30, 120
    scene.render.ffmpeg.audio_channels, scene.render.ffmpeg.audio_mixrate = channels, rate
    strips = scene.sequence_editor_create().strips
    bpy.context.workspace.sequencer_scene = scene
    with editor('SEQUENCE_EDITOR'):
        for index in range(3):
            strip = strips.new_sound(f"strip{index}", some_file(), index + 1, random.randint(1, 40))
            strip.sound.use_mono = index < 2  # Only mono sounds can be panned.
            for prop, limit in (("volume", 1.3), ("pan", 1.5)):
                for frame in range(1, 120, random.randint(8, 30)):
                    setattr(strip, prop, uniform(-limit if prop == "pan" else 0, limit))
                    strip.keyframe_insert(prop, frame=frame)
            for kind in kinds:
                add_modifier(strip, kind)
            if index == 0:
                for other in strips:
                    other.select = other == strip
                scene.sequence_editor.active_strip = strip
                bpy.ops.sequencer.retiming_segment_speed_set(speed=choice((60, 150, 200)))
    result = []
    for kind, accuracy in (('S16', 1024), ('S24', 256), ('F32', 1024)):
        path = new_file(f"mixdown_{kind}.wav")
        bpy.ops.sound.mixdown(filepath=str(path), container='WAV', codec='PCM', format=kind, accuracy=accuracy,
                              check_existing=False)
        result.append(without_time(path.read_bytes()))
    samples = np.frombuffer(result[0][100:100 + len(result[0]) // 4 * 2], "<i2")
    require(samples.max() > 1000, "silent")
    return result


for channels in ('MONO', 'STEREO', 'SURROUND51'):
    for rate in (22050, 44100, 48000):
        case(f"mixdown_{channels}_{rate}", mixdown, channels, rate, ())
for kind in ('SOUND_EQUALIZER', 'PITCH', 'ECHO', 'COMPRESSOR'):
    case(f"mixdown_{kind}", mixdown, 'STEREO', 48000, (kind,))
