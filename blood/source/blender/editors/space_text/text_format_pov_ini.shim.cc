/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `text_format_pov_ini.blood`. Registers the format. */

#include "text_format_blood.hh"

#include "blender_blood.h"

namespace blender {

static char txtfmt_pov_ini_format_identifier(const char *str)
{
  return char(
      bld_text_format_pov_ini_identifier(reinterpret_cast<const uint8_t *>(str), strlen(str)));
}

static void txtfmt_pov_ini_format_line(SpaceText *st, TextLine *line, const bool do_next)
{
  text_format_line_with(st, line, do_next, bld_text_format_pov_ini_line);
}

void ED_text_format_register_pov_ini()
{
  static TextFormatType tft = {nullptr};
  static const char *ext[] = {"ini", nullptr};

  tft.format_identifier = txtfmt_pov_ini_format_identifier;
  tft.format_line = txtfmt_pov_ini_format_line;
  tft.ext = ext;
  tft.comment_line = "//";

  ED_text_format_register(&tft);
}

}  // namespace blender
