/* SPDX-FileCopyrightText: 2001-2002 NaN Holding BV. All rights reserved.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `text_format.blood`. Has the lines and the list of formats. */

#include <cstring>

#include "MEM_guardedalloc.h"

#include "BLI_listbase.hh"
#include "BLI_path_utils.hh"
#include "BLI_string.hh"
#include "BLI_string_utf8.hh"
#include "BLI_string_utils.hh"

#include "DNA_space_types.h"
#include "DNA_text_types.h"

#include "ED_text.hh"

#include "text_format_blood.hh"

#include "blender_blood.h"

namespace blender {

static uint8_t *text_data(char *str)
{
  return reinterpret_cast<uint8_t *>(str);
}

static const uint8_t *text_data(const char *str)
{
  return reinterpret_cast<const uint8_t *>(str);
}

int flatten_string(const SpaceText *st, FlattenString *fs, const char *in)
{
  memset(fs, 0, sizeof(FlattenString));
  fs->buf = fs->fixedbuf;
  fs->accum = fs->fixedaccum;
  fs->len = sizeof(fs->fixedbuf);

  const size_t in_len = strlen(in);
  int total = 0;
  while (true) {
    const size_t needed = bld_text_format_flatten(text_data(in),
                                                  in_len,
                                                  st->tabnumber,
                                                  text_data(fs->buf),
                                                  size_t(fs->len),
                                                  fs->accum,
                                                  size_t(fs->len),
                                                  &total);
    fs->pos = int(needed);
    if (fs->pos <= fs->len) {
      return total;
    }
    while (fs->len < fs->pos) {
      fs->len *= 2;
    }
    fs->buf = MEM_new_array_zeroed<char>(fs->len, "fs->buf");
    fs->accum = MEM_new_array_zeroed<int>(fs->len, "fs->accum");
  }
}

void flatten_string_free(FlattenString *fs)
{
  if (fs->buf != fs->fixedbuf) {
    MEM_delete(fs->buf);
  }
  if (fs->accum != fs->fixedaccum) {
    MEM_delete(fs->accum);
  }
}

int flatten_string_strlen(FlattenString *fs, const char *str)
{
  const int len = (fs->pos - int(str - fs->buf)) - 1;
  BLI_assert(strlen(str) == len);
  return len;
}

int text_check_format_len(TextLine *line, uint len)
{
  if (line->format) {
    if (strlen(line->format) < len) {
      MEM_delete(line->format);
      line->format = MEM_new_array_uninitialized<char>(len + 2, "SyntaxFormat");
      if (!line->format) {
        return 0;
      }
    }
  }
  else {
    line->format = MEM_new_array_uninitialized<char>(len + 2, "SyntaxFormat");
    if (!line->format) {
      return 0;
    }
  }

  return 1;
}

/** What continues on the next line, which is after the null-terminator. */
static uint8_t format_continuation(const char *format)
{
  const char cont = format[strlen(format) + 1];
  BLI_assert((FMT_CONT_ALL & cont) == cont);
  return uint8_t(cont);
}

void text_format_line_with(SpaceText *st,
                           TextLine *line,
                           const bool do_next,
                           const TextFormatLineFn format_line)
{
  for (; line; line = line->next) {
    const uint8_t cont_prev = (line->prev && line->prev->format) ?
                                  format_continuation(line->prev->format) :
                                  uint8_t(FMT_CONT_NOP);
    const uint8_t cont_orig = line->format ? format_continuation(line->format) : 0xFF;

    FlattenString fs;
    const int len = flatten_string(st, &fs, line->line);
    if (!text_check_format_len(line, len)) {
      flatten_string_free(&fs);
      return;
    }
    const uint8_t cont = format_line(text_data(fs.buf),
                                     size_t(fs.pos) - 1,
                                     text_data(line->format),
                                     size_t(len) + 2,
                                     cont_prev);
    flatten_string_free(&fs);

    /* The next line only changes when the continuation did. */
    if (cont == cont_orig || !do_next) {
      return;
    }
  }
}

/* *** Registration *** */
static ListBaseT<TextFormatType> tft_lb = {nullptr, nullptr};
void ED_text_format_register(TextFormatType *tft)
{
  BLI_addtail(&tft_lb, tft);
}

TextFormatType *ED_text_format_get(Text *text)
{
  if (text) {
    const char *text_ext = strchr(text->id.name + 2, '.');
    if (text_ext) {
      text_ext++; /* Skip the `.`. */
      /* Check all text formats in the static list. */
      for (TextFormatType &tft : tft_lb) {
        /* All formats should have an ext, but just in case. */
        const char **ext;
        for (ext = tft.ext; *ext; ext++) {
          /* If extension matches text name, return the matching tft. */
          if (BLI_strcasecmp(text_ext, *ext) == 0) {
            return &tft;
          }
        }
      }
    }

    /* If we make it here we never found an extension that worked - return
     * the "default" text format. */
    return tft_lb.first();
  }

  /* Return the "default" text format. */
  return tft_lb.first();
}

const char *ED_text_format_comment_line_prefix(Text *text)
{
  const TextFormatType *format = ED_text_format_get(text);
  return format->comment_line;
}

bool ED_text_is_syntax_highlight_supported(Text *text)
{
  if (text == nullptr) {
    return false;
  }

  const char *text_ext = BLI_path_extension(text->id.name + 2);
  if (text_ext == nullptr) {
    /* Extensionless data-blocks are considered highlightable as Python. */
    return true;
  }
  text_ext++; /* Skip the `.`. */
  if (BLI_string_is_decimal(text_ext)) {
    /* `Text.001` is treated as extensionless, and thus highlightable. */
    return true;
  }

  /* Check all text formats in the static list. */
  for (TextFormatType &tft : tft_lb) {
    /* All formats should have an ext, but just in case. */
    const char **ext;
    for (ext = tft.ext; *ext; ext++) {
      /* If extension matches text name, return the matching tft. */
      if (BLI_strcasecmp(text_ext, *ext) == 0) {
        return true;
      }
    }
  }

  /* The filename has a non-numerical extension that we could not highlight. */
  return false;
}

}  // namespace blender
