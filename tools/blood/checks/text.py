# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Text in all its forms: units, path templates, translations, text objects and the text editor."""

import math
import random
import re
import sys
from pathlib import Path

import bpy

sys.path.append(str(Path(__file__).parent))
from common import ROOT, TMP, add, attempt, case, editor, evaluated_mesh, require, set_all, uniform

choice = random.choice
UNITS = bpy.utils.units
WORDS = ('1', '2.5', '.5', '1e3', '10', '0.001', 'm', 'cm', 'mm', 'km', 'um', 'ft', "'", '"', 'in', 'mi', 'yd', 'thou',
         'lb', 'kg',
         'oz', 'deg', '°', 'rad', 's', 'ms', 'hr', 'min', 'fps', 'W', 'kW', 'K', 'C', 'F', '+', '-', '*', '/', '(',
         ')', ' ', 'sqrt(4)',
         'pi', 'm/s', 'mph', 'x', 'µm', 'm2', 'sq ft', 'cm³', ',')


def units(system, category):
    result = []
    values = [0.0, -0.0, 1.0, 0.3048, 1609.344, 1e-7, 123456.789, 1e12, 59.99, 3661.5, math.inf, math.nan]
    for value in values + [random.uniform(-1, 1) * 10 ** random.randint(-6, 8) for _ in range(12)]:
        for precision in (0, 1, 3, 6):
            for split in (False, True):
                text = UNITS.to_string(system, category, value, precision=precision, split_unit=split)
                result.append((text, attempt(UNITS.to_value, system, category, text)))
    for _ in range(300):
        text = "".join(random.choices(WORDS, k=random.randint(1, 7)))
        result.append((text, attempt(UNITS.to_value, system, category, text,
                                     str_ref_unit=choice(("m", "ft", "1in", "deg", "C")))))
    for length in range(225, 262):  # Around the size of Blender's buffer for this, 256 bytes.
        for text in ("1" * (length - 2) + "mm", ("1+" * length)[:length - 1] + "1", "-1m" + " " * (length - 6) + "2cm"):
            result.append(attempt(UNITS.to_value, system, category, text))
    require(sum(isinstance(value, float) for _, value in result[:200]) > 50, "no numbers")
    return result


for system in UNITS.systems:
    for category in UNITS.categories:
        case(f"units_{system}_{category}", units, system, category)


def path_templates():
    render = bpy.context.scene.render
    bpy.ops.wm.save_as_mainfile(filepath=str(TMP / "my.scene v1.blend"))
    names = ("blend_name", "blend_dir", "resolution_x", "fps", "scene_name", "camera_name", "node_name", "nothing", "")
    formats = ("", ":", ":04", ":##", ":.3", ":.##", ":#.##", ":x", ":04d", ":.3f", ": 5", ":#.", ":e")
    paths = ["//{blend_name}/{fps}_####", "{{literal}}_{fps:.2f}", "//{blend_name", "//}x",
             "//" + "a" * 900 + "{blend_name}" * 10]
    for _ in range(600):
        parts = [choice(("a", "_", "##", "#", "/", ".", "{{", "}}", "{", "}", "é", " ", ":",
                         *["{" + choice(names) + choice(formats) + "}"] * 9)) for _ in range(random.randint(1, 6))]
        paths.append("//" + "".join(parts))
    result = []
    for path in paths:
        render.filepath, render.fps_base = path, choice((1, 1.001))
        result.append(attempt(render.frame_path, frame=random.randint(-20, 2000)))
        result[-1] = result[-1] and result[-1].replace(str(TMP), "").replace(TMP.as_posix(), "")
    require("my.scene v1" in result[0], result[0])
    return result


def translations(language, name):
    set_all(bpy.context.preferences.view, dict(
        language=language, use_translate_interface=True, use_translate_tooltips=True, use_translate_reports=True))
    texts = re.findall(r'^msgid "((?:[^"\\]|\\.)+)"$', (ROOT / f"locale/po/{name}.po").read_text(encoding="utf-8"),
                       re.M)
    result = [bpy.app.translations.pgettext(text) for text in texts]
    require(sum(a != b for a, b in zip(texts, result)) > 1000, "not translated")
    return result


case("path_templates", path_templates)
case("translations_ja", translations, "ja_JP", "ja")
case("translations_de", translations, "de_DE", "de")


# --- Text objects ---

TEXTS = ("Hello World", "The quick brown fox jumps over the lazy dog. " * 3, "one\ntwo two\n\nthree",
         "  lead and trail  ",
         "averylongwordthatdoesnotfitanywhere at all", "Tabs\tand\ttabs", "AVAWA To Ty fi ffl", "Ünïcödé ß € 漢字 かな",
         "שלום عربي",
         "", "\n\n", "x " * 60, "e\u0301 \u200b soft\u00adhyphen", "😀 emoji")
MOVES = ('LINE_BEGIN', 'LINE_END', 'PREVIOUS_CHARACTER', 'NEXT_CHARACTER', 'PREVIOUS_WORD', 'NEXT_WORD',
         'PREVIOUS_LINE', 'NEXT_LINE')


def edit_text():
    """Moves the cursor around and types."""
    font = bpy.ops.font
    log = []
    bpy.ops.object.mode_set(mode='EDIT')
    for _ in range(14):
        func, settings = choice((
            (font.move, dict(type=choice(MOVES))), (font.move_select, dict(type=choice(MOVES))),
            (font.text_insert, dict(text=choice(("x", "word ", "é")))), (font.line_break, {}),
            (font.delete, dict(type=choice(('NEXT_CHARACTER', 'PREVIOUS_WORD', 'SELECTION')))),
            (font.style_toggle, dict(style=choice(('BOLD', 'UNDERLINE', 'SMALL_CAPS'))))))
        log.append(str(attempt(func, **settings)))
    bpy.ops.object.mode_set(mode='OBJECT')
    return log


def text_objects():
    folder = Path(bpy.utils.system_resource('DATAFILES')) / "fonts"
    paths = [path for path in sorted(folder.glob("*.woff2")) if "Inter" in path.name or "Math" in path.name]
    fonts = [bpy.data.fonts.load(str(path)) for path in paths]
    result = []
    for index in range(40):
        curve = bpy.data.curves.new("text", 'FONT')
        obj = add(curve)
        curve.body = choice(TEXTS)
        set_all(curve, dict(
            font=choice(fonts), resolution_u=random.randint(1, 3), size=choice((1, 0.5, 3.7)),
            shear=choice((0, 0.3, -1)),
            align_x=choice(('LEFT', 'CENTER', 'RIGHT', 'JUSTIFY', 'FLUSH')),
            align_y=choice(('TOP', 'CENTER', 'BOTTOM')),
            overflow=choice(('NONE', 'SCALE', 'TRUNCATE')), space_character=choice((1, 0.7, 2)),
            space_word=choice((1, 3)),
            space_line=choice((1, 0.5, 2)), offset_x=choice((0, 1.5)), extrude=choice((0, 0, 0.1))))
        for item in curve.body_format:
            if random.random() < 0.3:
                set_all(item, dict(use_bold=choice((True, False)), use_underline=choice((True, False)),
                                   kerning=choice((0, 1, -2)),
                                   use_small_caps=choice((True, False))))
        if index % 3 == 0:
            bpy.ops.font.textbox_add()
        for box in curve.text_boxes:
            box.width, box.height, (box.x, box.y) = choice((0, 3, 6, 0.4)), choice((0, 2, 5)), uniform(-5, 5, 2)
        result.append(edit_text() if index % 2 else [])
        result.append((curve.body, evaluated_mesh(obj)))
    require(sum(len(data["faces"]) > 0 for _, data in result[1::2]) > 20, "no letters")
    return result


for index in range(6):
    case(f"text_objects_{index}", text_objects)


# --- Text editor ---

def text_editor(suffix):
    folder = Path(bpy.utils.system_resource('SCRIPTS')) / "startup" / "bl_operators"
    source = (folder / "wm.py").read_text(encoding="utf-8")
    text_ops, result, worked = bpy.ops.text, [], 0
    for _ in range(20):
        text = bpy.data.texts.new(f"text{suffix}")
        start = random.randrange(len(source) - 3000)
        text.write(source[start:start + random.randint(0, 3000)])
        text.indentation = choice(('SPACES', 'TABS'))
        with editor('TEXT_EDITOR'):
            space = bpy.context.space_data
            space.text, space.show_syntax_highlight = text, True
            for _ in range(30):
                last = len(text.lines) - 1
                func, args, settings = choice((
                    (text.cursor_set, (random.randint(-1, last + 1),), dict(character=random.randint(0, 60))),
                    (text.select_set, (random.randint(0, last), 5, random.randint(0, last), 9), {}),
                    (text.write, (choice(("x", "new\nline", "\t")),), {}), (text.region_as_string, (), {}),
                    (text.region_from_string, (choice(("R", "a\nb", "")),), {}),
                    (text_ops.insert, (), dict(text=choice(("(", "word", "\n", '"q"')))),
                    (text_ops.move, (), dict(type=choice(MOVES))), (text_ops.move_select, (), dict(type=choice(MOVES))),
                    (text_ops.move_lines, (), dict(direction=choice(('UP', 'DOWN')))),
                    (text_ops.delete, (), dict(type=choice(('NEXT_CHARACTER', 'PREVIOUS_WORD')))),
                    *((getattr(text_ops, name), (), {}) for name in (
                        "indent", "unindent", "comment_toggle", "duplicate_line", "line_break", "select_line"))))
                outcome = str(attempt(func, *args, **settings))
                worked += "rror" not in outcome
                result.append((outcome, text.current_line_index, text.current_character, text.select_end_character))
        result.append(text.as_string())
    require(worked > 400, f"only {worked} worked")
    return result


for suffix in (".py", ".osl", ".pov", ".ini", ".glsl"):
    case(f"text_editor{suffix}", text_editor, suffix)
