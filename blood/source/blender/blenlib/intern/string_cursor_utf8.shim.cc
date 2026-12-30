/* SPDX-FileCopyrightText: 2011 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `string_cursor_utf8.blood`. */

#include <algorithm>

#include "BLI_assert.hh"
#include "BLI_string_cursor_utf8.hh"
#include "BLI_string_utf8.hh"

#include "blender_blood.h"

namespace blender {

/* The values used in `string_cursor_utf8.blood`. */
static_assert(STRCUR_DIR_PREV == 0 && STRCUR_DIR_NEXT == 1);
static_assert(STRCUR_JUMP_NONE == 0 && STRCUR_JUMP_DELIM == 1 && STRCUR_JUMP_ALL == 2);

static uint64_t width_fn()
{
  return reinterpret_cast<uint64_t>(&BLI_wcwidth_or_error);
}

static const uint8_t *text_data(const char *str)
{
  return reinterpret_cast<const uint8_t *>(str);
}

static const uint32_t *text_data(const char32_t *str)
{
  return reinterpret_cast<const uint32_t *>(str);
}

/** The most that may be read: the null terminator and a character that is cut off by the length.
 * As in C++, reading stops at the first byte that ends the character. */
static size_t text_span(const char *str, const int str_maxlen, const int /*pos*/)
{
  /* An empty `StringRef` has no text at all. */
  return str ? size_t(str_maxlen) + BLI_UTF8_MAX : 0;
}

static size_t text_span(const char32_t *str, const int str_maxlen, const int pos)
{
  return str ? size_t(std::max(str_maxlen, pos)) : 0;
}

/** Move by one character. */
static bool apply_step(const int new_pos, int *pos)
{
  if (new_pos < 0) {
    return false;
  }
  *pos = new_pos;
  return true;
}

bool BLI_str_cursor_step_next_utf8(const char *str, const int str_maxlen, int *pos)
{
  BLI_assert(str_maxlen >= 0 && *pos >= 0);
  return apply_step(bld_string_cursor_step_char_utf8(text_data(str),
                                                    text_span(str, str_maxlen, *pos),
                                                    uint64_t(str_maxlen),
                                                    width_fn(),
                                                    *pos,
                                                    STRCUR_DIR_NEXT),
                    pos);
}

bool BLI_str_cursor_step_prev_utf8(const char *str, const int str_maxlen, int *pos)
{
  BLI_assert(str_maxlen >= 0 && *pos >= 0);
  return apply_step(bld_string_cursor_step_char_utf8(text_data(str),
                                                    text_span(str, str_maxlen, *pos),
                                                    uint64_t(str_maxlen),
                                                    width_fn(),
                                                    *pos,
                                                    STRCUR_DIR_PREV),
                    pos);
}

bool BLI_str_cursor_step_next_utf32(const char32_t *str, const int str_maxlen, int *pos)
{
  BLI_assert(str_maxlen >= 0 && *pos >= 0);
  return apply_step(bld_string_cursor_step_char_utf32(text_data(str),
                                                    text_span(str, str_maxlen, *pos),
                                                    uint64_t(str_maxlen),
                                                    width_fn(),
                                                    *pos,
                                                    STRCUR_DIR_NEXT),
                    pos);
}

bool BLI_str_cursor_step_prev_utf32(const char32_t *str, const int str_maxlen, int *pos)
{
  BLI_assert(str_maxlen >= 0 && *pos >= 0);
  return apply_step(bld_string_cursor_step_char_utf32(text_data(str),
                                                    text_span(str, str_maxlen, *pos),
                                                    uint64_t(str_maxlen),
                                                    width_fn(),
                                                    *pos,
                                                    STRCUR_DIR_PREV),
                    pos);
}

void BLI_str_cursor_step_utf8(const char *str,
                              const int str_maxlen,
                              int *pos,
                              eStrCursorJumpDirection direction,
                              eStrCursorJumpType jump,
                              bool use_init_step)
{
  BLI_assert(str_maxlen >= 0);
  BLI_assert(use_init_step || jump == STRCUR_JUMP_DELIM);
  *pos = bld_string_cursor_step_utf8(text_data(str),
                                    text_span(str, str_maxlen, *pos),
                                    uint64_t(str_maxlen),
                                    width_fn(),
                                    *pos,
                                    direction,
                                    jump,
                                    use_init_step);
}

void BLI_str_cursor_step_utf32(const char32_t *str,
                              const int str_maxlen,
                              int *pos,
                              eStrCursorJumpDirection direction,
                              eStrCursorJumpType jump,
                              bool use_init_step)
{
  BLI_assert(str_maxlen >= 0);
  BLI_assert(use_init_step || jump == STRCUR_JUMP_DELIM);
  *pos = bld_string_cursor_step_utf32(text_data(str),
                                    text_span(str, str_maxlen, *pos),
                                    uint64_t(str_maxlen),
                                    width_fn(),
                                    *pos,
                                    direction,
                                    jump,
                                    use_init_step);
}

void BLI_str_cursor_step_bounds_utf8(
    const char *str, const int str_maxlen, const int pos, int *r_start, int *r_end)
{
  BLI_assert(str_maxlen >= 0);
  BLI_assert(pos >= 0 && pos <= str_maxlen);
  const uint64_t bounds = bld_string_cursor_step_bounds_utf8(
      text_data(str), text_span(str, str_maxlen, pos), uint64_t(str_maxlen), width_fn(), pos);
  *r_start = int(bounds & 0xffffffff);
  *r_end = int(bounds >> 32);
}

void BLI_str_cursor_step_bounds_utf32(
    const char32_t *str, const int str_maxlen, const int pos, int *r_start, int *r_end)
{
  BLI_assert(str_maxlen >= 0);
  BLI_assert(pos >= 0 && pos <= str_maxlen);
  const uint64_t bounds = bld_string_cursor_step_bounds_utf32(
      text_data(str), text_span(str, str_maxlen, pos), uint64_t(str_maxlen), width_fn(), pos);
  *r_start = int(bounds & 0xffffffff);
  *r_end = int(bounds >> 32);
}

}  // namespace blender
