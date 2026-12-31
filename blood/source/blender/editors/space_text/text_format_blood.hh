/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Shared by the shims of the syntax highlighting. */

#pragma once

#include <cstdint>
#include <cstring>

#include "text_format.hh"

namespace blender {

/** A `format_line` of Blood. Returns what continues on the next line. */
using TextFormatLineFn = uint8_t (*)(
    const uint8_t *text, size_t text_len, uint8_t *format, size_t format_len, uint8_t cont);

/** Formats the line, and with `do_next` also the ones after it while they are affected. */
void text_format_line_with(SpaceText *st,
                           TextLine *line,
                           bool do_next,
                           TextFormatLineFn format_line);

}  // namespace blender
