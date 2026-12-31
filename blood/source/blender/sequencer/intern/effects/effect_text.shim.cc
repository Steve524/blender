/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `effect_text.blood`: fonts, threads and DNA. */

#include <cmath>

#include "BKE_lib_id.hh"
#include "BKE_library.hh"
#include "BKE_main.hh"

#include "BLI_map.hh"
#include "BLI_math_base.hh"
#include "BLI_math_rotation_c.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_path_utils.hh"
#include "BLI_rect.hh"
#include "BLI_string.hh"
#include "BLI_string_utf8.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "BLF_api.hh"

#include "DNA_packedFile_types.h"
#include "DNA_scene_types.h"
#include "DNA_sequence_types.h"
#include "DNA_space_types.h"
#include "DNA_vfont_types.h"

#include "IMB_colormanagement.hh"
#include "IMB_imbuf_types.hh"

#include "PRF_profile.hh"

#include "SEQ_effects.hh"
#include "SEQ_proxy.hh"
#include "SEQ_render.hh"
#include "SEQ_utils.hh"

#include "effects.hh"
#include "pixels.hh"

namespace blender::seq {

static std::recursive_mutex text_runtime_mutex;

std::recursive_mutex &text_runtime_mutex_get()
{
  return text_runtime_mutex;
}

/* -------------------------------------------------------------------- */
/* Sequencer font access.
 *
 * Text strips can access and use fonts from a background thread
 * (when depsgraph evaluation copies the scene, or when prefetch renders
 * frames with text strips in a background thread). For this reason fonts
 * are only used through the stateless BLF API, see #text_font_style.
 *
 * Fonts loaded by multiple strips are shared through BLF reference counting.
 */

/* -------------------------------------------------------------------- */
/** \name Text Effect
 * \{ */

bool effects_can_render_text(const Strip *strip)
{
  /* `data->text[0] == 0` is ignored on purpose in order to make it possible to edit. */

  TextVars *data = static_cast<TextVars *>(strip->effectdata);
  if (data->text_size < 1.0f ||
      ((data->color[3] == 0.0f) &&
       (data->shadow_color[3] == 0.0f || (data->flag & SEQ_TEXT_SHADOW) == 0) &&
       (data->outline_color[3] == 0.0f || data->outline_width <= 0.0f ||
        (data->flag & SEQ_TEXT_OUTLINE) == 0)))
  {
    return false;
  }
  return true;
}

static void init_text_effect(Strip *strip)
{
  TextVars *data = MEM_new<TextVars>("textvars");
  strip->effectdata = data;

  data->text_ptr = BLI_strdup("Text");
  data->text_len_bytes = strlen(data->text_ptr);
  data->cursor_offset = data->text_len_bytes;
}

static void text_font_unload(TextVars *data, const bool do_id_user)
{
  if (data == nullptr) {
    return;
  }

  /* Unlink the VFont */
  if (do_id_user && data->text_font != nullptr) {
    id_us_min(&data->text_font->id);
    data->text_font = nullptr;
  }

  /* Unload the font. */
  if (data->text_blf_id >= 0) {
    BLF_unload(data->text_blf_id);
    data->text_blf_id = -1;
  }
}

void effect_text_font_set(Strip *strip, VFont *font)
{
  if (strip == nullptr || strip->type != STRIP_TYPE_TEXT) {
    return;
  }
  TextVars *data = static_cast<TextVars *>(strip->effectdata);
  text_font_unload(data, true);

  id_us_plus(&font->id);
  data->text_blf_id = STRIP_FONT_NOT_LOADED;
  data->text_font = font;
}

static void text_font_load(TextVars *data, const bool do_id_user)
{
  VFont *vfont = data->text_font;
  if (vfont == nullptr) {
    return;
  }

  if (do_id_user) {
    id_us_plus(&vfont->id);
  }

  if (vfont->packedfile != nullptr) {
    PackedFile *pf = vfont->packedfile;
    /* Strips using the same packed font share it, as fonts are identified by memory pointer. */
    char name[MAX_ID_FULL_NAME];
    BKE_id_full_name_get(name, &vfont->id, 0);

    data->text_blf_id = BLF_load_mem(name, static_cast<const uchar *>(pf->data), pf->size);
  }
  else {
    char filepath[FILE_MAX];
    STRNCPY(filepath, vfont->filepath);

    BLI_path_abs(filepath, ID_BLEND_PATH_FROM_GLOBAL(&vfont->id));
    data->text_blf_id = BLF_load(filepath);
  }
}

static void free_text_effect(Strip *strip, const bool do_id_user)
{
  TextVars *data = static_cast<TextVars *>(strip->effectdata);
  text_font_unload(data, do_id_user);

  if (data) {
    MEM_SAFE_DELETE(data->text_ptr);
    MEM_delete(data->runtime);
    MEM_delete(data);
    strip->effectdata = nullptr;
  }
}

static void copy_text_effect(Strip *dst, const Strip *src, const int flag)
{
  TextVars *data = MEM_dupalloc(static_cast<TextVars *>(src->effectdata));
  data->text_ptr = BLI_strdup_null(data->text_ptr);

  data->runtime = nullptr;
  data->text_blf_id = -1;
  text_font_load(data, (flag & LIB_ID_CREATE_NO_USER_REFCOUNT) == 0);

  dst->effectdata = data;
}

static StripEarlyOut early_out_text(const Strip *strip, float /*fac*/)
{
  if (!effects_can_render_text(strip)) {
    return StripEarlyOut::UseInput1;
  }
  return StripEarlyOut::NoInput;
}

static blender_seq_text_Rect blood_rect(const rcti &rect)
{
  return {rect.xmin, rect.xmax, rect.ymin, rect.ymax};
}

/* Premultiplied. */
static BloodF4 blood_color(const float color[4])
{
  return {color[0] * color[3], color[1] * color[3], color[2] * color[3], color[3]};
}

static void clamp_rect(int width, int height, rcti &r_rect)
{
  r_rect.xmin = math::clamp(r_rect.xmin, 0, width - 1);
  r_rect.xmax = math::clamp(r_rect.xmax, 0, width - 1);
  r_rect.ymin = math::clamp(r_rect.ymin, 0, height - 1);
  r_rect.ymax = math::clamp(r_rect.ymax, 0, height - 1);
}

static void draw_text_shadow(
    const RenderData *context, const TextVars *data, int line_height, const rcti &rect, ImBuf *out)
{
  const int width = context->rectx;
  const int height = context->recty;
  /* Blur value of 1.0 applies blur kernel that is half of text line height. */
  const float blur_amount = line_height * 0.5f * data->shadow_blur;
  bool do_blur = blur_amount >= 1.0f;

  Array<uchar> shadow_mask(size_t(width) * height, 0);

  const int2 offset = int2(cosf(data->shadow_angle) * line_height * data->shadow_offset,
                           sinf(data->shadow_angle) * line_height * data->shadow_offset);

  rcti shadow_rect = rect;
  BLI_rcti_translate(&shadow_rect, offset.x, -offset.y);
  BLI_rcti_pad(&shadow_rect, 1, 1);
  clamp_rect(width, height, shadow_rect);

  /* Initialize shadow by copying existing text/outline alpha. */
  const BloodB4 *image = blood_pixels(out->byte_data());
  const size_t pixel_count = size_t(width) * height;
  {
    const blender_seq_text_Rect area = blood_rect(shadow_rect);
    const IndexRange y_range(shadow_rect.ymin, shadow_rect.ymax - shadow_rect.ymin + 1);
    threading::parallel_for(y_range, 8, [&](const IndexRange range) {
      bld_effect_text_start_shadow(image,
                                   pixel_count,
                                   width,
                                   offset.x,
                                   offset.y,
                                   &area,
                                   range.start(),
                                   shadow_mask.data() + range.start() * width,
                                   range.size() * width);
    });
  }

  if (do_blur) {
    /* Create blur kernel weights. */
    const int half_size = int(blur_amount + 0.5f);
    Array<float> gaussian = make_gaussian_blur_kernel(blur_amount, half_size);

    BLI_rcti_pad(&shadow_rect, half_size + 1, half_size + 1);
    clamp_rect(width, height, shadow_rect);

    const blender_seq_text_Rect area = blood_rect(shadow_rect);
    const IndexRange y_range(shadow_rect.ymin, shadow_rect.ymax - shadow_rect.ymin + 1);
    Array<uchar> blur_buffer(pixel_count, NoInitialization());

    /* Horizontal blur: blur shadow_mask into blur_buffer. */
    threading::parallel_for(y_range, 8, [&](const IndexRange range) {
      Array<float> sums(width);
      Array<float> totals(width);
      const int64_t start = range.start() * width;
      const int64_t size = range.size() * width;
      bld_effect_text_blur_x(gaussian.data(),
                             gaussian.size(),
                             shadow_mask.data() + start,
                             size,
                             &area,
                             sums.data(),
                             width,
                             totals.data(),
                             width,
                             blur_buffer.data() + start,
                             size);
    });

    /* Vertical blur: blur blur_buffer into shadow_mask. */
    threading::parallel_for(y_range, 8, [&](const IndexRange range) {
      Array<float> sums(width);
      bld_effect_text_blur_y(gaussian.data(),
                             gaussian.size(),
                             blur_buffer.data(),
                             pixel_count,
                             &area,
                             range.start(),
                             sums.data(),
                             width,
                             shadow_mask.data() + range.start() * width,
                             range.size() * width);
    });
  }

  /* Composite shadow under regular output. */
  const BloodF4 color = blood_color(data->shadow_color);
  const blender_seq_text_Rect area = blood_rect(shadow_rect);
  BloodB4 *output = blood_pixels(out->byte_data_for_write());
  const IndexRange y_range(shadow_rect.ymin, shadow_rect.ymax - shadow_rect.ymin + 1);
  threading::parallel_for(y_range, 8, [&](const IndexRange range) {
    const int64_t start = range.start() * width;
    const int64_t size = range.size() * width;
    bld_effect_text_composite_shadow(
        &color, shadow_mask.data() + start, size, width, &area, output + start, size);
  });
}

using JFACoord = blender_seq_text_Coord;

static void jump_flooding_pass(const Span<JFACoord> input,
                               MutableSpan<JFACoord> output,
                               const int width,
                               const blender_seq_text_Rect &rect,
                               const int step_size)
{
  const IndexRange y_range(rect.ymin, rect.ymax - rect.ymin + 1);
  threading::parallel_for(y_range, 8, [&](const IndexRange range) {
    bld_effect_text_flood(input.data(),
                          input.size(),
                          width,
                          &rect,
                          step_size,
                          range.start(),
                          output.data() + range.start() * width,
                          range.size() * width);
  });
}

static BLFStyle text_font_style(const TextVars &text, const int font, const float font_size)
{
  BLFStyle style;
  style.fontid = font;
  style.size = font_size;
  if (text.flag & SEQ_TEXT_BOLD) {
    style.flags |= BLF_BOLD;
  }
  if (text.flag & SEQ_TEXT_ITALIC) {
    style.flags |= BLF_ITALIC;
  }
  /* Only fall back to other fonts for the built-in font, so a specific font gives consistent
   * results when the UI fonts change. */
  if (text.text_blf_id >= 0 || font != BLF_builtin_mono_font()) {
    style.flags |= BLF_NO_FALLBACK;
  }
  return style;
}

static BLFStyle text_font_style(const TextVars &text)
{
  return text_font_style(text, text.runtime->font, text.runtime->font_size);
}

static void text_draw(const TextVars &text, const BLFBuffer &buffer, const float4 &color)
{
  const BLFStyle style = text_font_style(text);
  BLFDrawParams params;
  params.color = color;

  for (const LineInfo &line : text.runtime->lines) {
    for (const CharInfo &character : line.characters) {
      params.position = float3(character.position, 0.0f);
      BLF_draw_buffer(style,
                      params,
                      buffer,
                      StringRef(text.text_ptr + character.offset, character.byte_length));
    }
  }
}

static rcti draw_text_outline(const RenderData *context, const TextVars *data, ImBuf *out)
{
  /* Outline width of 1.0 maps to half of text line height. */
  const int outline_width = int(data->runtime->line_height * 0.5f * data->outline_width);
  if (outline_width < 1 || data->outline_color[3] <= 0.0f ||
      ((data->flag & SEQ_TEXT_OUTLINE) == 0))
  {
    return data->runtime->text_boundbox;
  }

  const int2 size = int2(context->rectx, context->recty);

  /* Draw white text into temporary buffer. */
  const size_t pixel_count = size_t(size.x) * size.y;
  Array<uchar4> tmp_buf(pixel_count, uchar4(0));
  BLFBuffer tmp_buffer;
  tmp_buffer.byte_data = reinterpret_cast<uchar *>(tmp_buf.data());
  tmp_buffer.size = size;
  tmp_buffer.colorspace = out->byte_buffer.colorspace;

  text_draw(*data, tmp_buffer, float4(1.0f));

  rcti outline_rect = data->runtime->text_boundbox;
  BLI_rcti_pad(&outline_rect, outline_width + 1, outline_width + 1);
  outline_rect.xmin = clamp_i(outline_rect.xmin, 0, size.x - 1);
  outline_rect.xmax = clamp_i(outline_rect.xmax, 0, size.x - 1);
  outline_rect.ymin = clamp_i(outline_rect.ymin, 0, size.y - 1);
  outline_rect.ymax = clamp_i(outline_rect.ymax, 0, size.y - 1);
  const blender_seq_text_Rect area = blood_rect(outline_rect);
  const BloodB4 *text_pixels = blood_pixels(reinterpret_cast<const uchar *>(tmp_buf.data()));

  /* Initialize JFA: invalid values for empty regions, pixel coordinates
   * for opaque regions. */
  Array<JFACoord> boundary(pixel_count, NoInitialization());
  threading::parallel_for(IndexRange(size.y), 16, [&](const IndexRange range) {
    const int64_t start = range.start() * size.x;
    const int64_t num = range.size() * size.x;
    bld_effect_text_start_outline(
        text_pixels + start, num, size.x, range.start(), boundary.data() + start, num);
  });

  /* Do jump flooding calculations. */
  const JFACoord invalid_coord = {0xFFFF, 0xFFFF};
  Array<JFACoord> initial_flooded_result(pixel_count, invalid_coord);
  jump_flooding_pass(boundary, initial_flooded_result, size.x, area, 1);

  Array<JFACoord> *result_to_flood = &initial_flooded_result;
  Array<JFACoord> intermediate_result(pixel_count, invalid_coord);
  Array<JFACoord> *result_after_flooding = &intermediate_result;

  int step_size = power_of_2_max_i(outline_width) / 2;

  while (step_size != 0) {
    jump_flooding_pass(*result_to_flood, *result_after_flooding, size.x, area, step_size);
    std::swap(result_to_flood, result_after_flooding);
    step_size /= 2;
  }

  /* We have distances to the closest opaque parts of the image now. Composite the
   * outline into the output image. */
  const BloodF4 color = blood_color(data->outline_color);
  BloodB4 *output = blood_pixels(out->byte_data_for_write());
  const IndexRange y_range(outline_rect.ymin, outline_rect.ymax - outline_rect.ymin + 1);
  threading::parallel_for(y_range, 8, [&](const IndexRange range) {
    const int64_t start = range.start() * size.x;
    const int64_t num = range.size() * size.x;
    bld_effect_text_composite_outline(&color,
                                      data->color[3],
                                      outline_width,
                                      result_to_flood->data() + start,
                                      num,
                                      text_pixels + start,
                                      num,
                                      size.x,
                                      &area,
                                      range.start(),
                                      output + start,
                                      num);
  });

  return outline_rect;
}

/* Similar to #IMB_rectfill_area but blends the given color under the
 * existing image. Also can do rounded corners. Only works on byte buffers. */
static void fill_rect_alpha_under(
    ImBuf *ibuf, const float col[4], int x1, int y1, int x2, int y2, float corner_radius)
{
  const int width = ibuf->x;
  const int height = ibuf->y;
  x1 = math::clamp(x1, 0, width);
  x2 = math::clamp(x2, 0, width);
  y1 = math::clamp(y1, 0, height);
  y2 = math::clamp(y2, 0, height);
  if (x1 > x2) {
    std::swap(x1, x2);
  }
  if (y1 > y2) {
    std::swap(y1, y2);
  }
  if (x1 == x2 || y1 == y2) {
    return;
  }

  corner_radius = math::clamp(corner_radius, 0.0f, math::min(x2 - x1, y2 - y1) / 2.0f);

  const BloodF4 color = blood_color(col);
  const blender_seq_text_Rect area = {x1, x2, y1, y2};
  BloodB4 *output = blood_pixels(ibuf->byte_data_for_write());
  threading::parallel_for(IndexRange::from_begin_end(y1, y2), 16, [&](const IndexRange range) {
    bld_effect_text_fill_under(&color,
                               &area,
                               corner_radius,
                               width,
                               int(range.start()),
                               output + range.start() * width,
                               range.size() * width);
  });
}

static int text_effect_line_size_get(const RenderData *context, const TextVars &text)
{
  /* Used to calculate boundbox. Render scale compensation is not needed there. */
  if (context == nullptr) {
    return text.text_size;
  }

  /* Compensate for preview render size. */
  const float size_scale = seq::get_render_scale_factor(*context);
  return size_scale * text.text_size;
}

int text_effect_font_get(TextVars &text)
{
  int font = -1;
  if (text.text_blf_id == STRIP_FONT_NOT_LOADED) {
    text.text_blf_id = -1;
    text_font_load(&text, false);
  }

  if (text.text_blf_id >= 0) {
    font = text.text_blf_id;
  }

  if (font < 0) {
    /* Fallback to the default Blender monospaced font. */
    font = BLF_builtin_mono_font();
  }
  return font;
}

static Vector<CharInfo> build_character_info(const TextVars *data, const BLFStyle &style)
{
  Vector<CharInfo> characters;
  characters.reserve(data->text_len_bytes / 2);

  BLF_info_foreach_glyph(style,
                         StringRef(data->text_ptr, data->text_len_bytes),
                         [&](int index, size_t byte_offset, int byte_len, int advance_x) {
                           CharInfo info;
                           info.index = index;
                           info.offset = byte_offset;
                           info.byte_length = byte_len;
                           info.advance_x = advance_x;
                           characters.append(info);
                         });

  return characters;
}

static int wrap_width_get(const TextVars *data, const int2 image_size)
{
  if (data->wrap_width == 0.0f) {
    return std::numeric_limits<int>::max();
  }
  return data->wrap_width * image_size.x;
}

static float line_spacing_get(const TextVars *data, const TextVarsRuntime *runtime)
{
  return (data->flag & SEQ_TEXT_USE_ABSOLUTE_LINE_SPACING) ?
             data->abs_space_line :
             runtime->line_height * data->space_line;
}

/* Lines must contain CharInfo for newlines and \0, as UI must know where they begin. */
static void apply_word_wrapping(const TextVars *data,
                                TextVarsRuntime *runtime,
                                const int2 image_size,
                                Vector<CharInfo> &characters)
{
  runtime->lines.clear();

  const int wrap_width = wrap_width_get(data, image_size);

  static_assert(sizeof(CharInfo) == sizeof(blender_seq_text_Char));
  /* Characters can point to the null terminator. */
  bld_effect_text_wrap(reinterpret_cast<const uint8_t *>(data->text_ptr),
                       data->text_len_bytes + 1,
                       wrap_width,
                       line_spacing_get(data, runtime),
                       reinterpret_cast<blender_seq_text_Char *>(characters.data()),
                       characters.size());

  runtime->lines.append(LineInfo());
  for (const CharInfo &character : characters) {
    LineInfo &line = runtime->lines.last();
    line.characters.append(character);

    /* If line is ending, calculate final line width. */
    const bool line_end = data->text_ptr[character.offset] == '\0' || character.do_wrap;
    if (line_end) {
      /* Subtract one to ignore \0 or \n character. */
      const int num_visible_chars = line.characters.size() - 1;
      if (num_visible_chars <= 0) {
        line.width = 0;
      }
      else {
        const CharInfo last_char = line.characters[num_visible_chars - 1];
        /* Note that we cannot only rely on `advance_x`, since e.g. italic fonts can extend further
         * than this, so calculate the last glyph width to get a correct result. See !145692. */
        const int glyph_width = math::ceil(
            BLF_width(text_font_style(*data),
                      StringRef(&data->text_ptr[last_char.offset], last_char.byte_length)));
        line.width = last_char.position.x + glyph_width;
      }
    }

    if (character.do_wrap) {
      runtime->lines.append(LineInfo());
    }
  }
}

static int text_box_width_get(const Vector<LineInfo> &lines)
{
  int width_max = 0;

  for (const LineInfo &line : lines) {
    width_max = std::max(width_max, line.width);
  }
  return width_max;
}

static blender_seq_text_Box text_box_get(const TextVars *data,
                                         const int2 image_size,
                                         const int width,
                                         const int height)
{
  blender_seq_text_Box box = {};
  box.align = data->align;
  box.anchor_x = data->anchor_x;
  box.anchor_y = data->anchor_y;
  box.center[0] = data->loc[0] * image_size.x;
  box.center[1] = data->loc[1] * image_size.y;
  box.width = width;
  box.height = height;
  return box;
}

static void calc_boundbox(const TextVars *data, TextVarsRuntime *runtime, const int2 image_size)
{
  /* Font bounds are used, because some fonts have glyphs overlapping with lines above. */
  const rctf glyph_bounds_max = BLF_metrics(text_font_style(*data)).bounds;
  const float line_spacing = line_spacing_get(data, runtime);
  const int text_height = (runtime->lines.size() - 1) * line_spacing +
                          math::ceil(BLI_rctf_size_y(&glyph_bounds_max));

  int width_max = text_box_width_get(runtime->lines);

  /* Add width to empty text, so there is something to draw or select. */
  if (width_max == 0) {
    width_max = text_height * 2;
  }

  const blender_seq_text_Box box = text_box_get(data, image_size, width_max, text_height);
  blender_seq_text_Rect rect = {};
  bld_effect_text_bounds(&box, &rect);
  BLI_rcti_init(&runtime->text_boundbox, rect.xmin, rect.xmax, rect.ymin, rect.ymax);
}

static void apply_text_alignment(const TextVars *data,
                                 TextVarsRuntime *runtime,
                                 const int2 image_size)
{
  const int box_width = text_box_width_get(runtime->lines);
  const float line_spacing = line_spacing_get(data, runtime);
  const int box_height = runtime->line_height + (runtime->lines.size() - 1) * line_spacing;

  const blender_seq_text_Box box = text_box_get(data, image_size, box_width, box_height);
  const float drop = float(-runtime->line_height - runtime->font_descender);

  for (LineInfo &line : runtime->lines) {
    float2 offset(0.0f);
    bld_effect_text_line_offset(&box, drop, line.width, &offset.x, 2);

    for (CharInfo &character : line.characters) {
      character.position += offset;
    }
  }
}

void text_effect_update_runtime(const RenderData *context, TextVars &text, const int2 image_size)
{
  if (text.runtime == nullptr) {
    text.runtime = MEM_new<TextVarsRuntime>(__func__);
  }
  TextVarsRuntime &runtime = *text.runtime;

  runtime.font = text_effect_font_get(text);
  runtime.font_size = text_effect_line_size_get(context, text);
  const BLFStyle style = text_font_style(text);

  runtime.image_size = image_size;
  const BLFMetrics metrics = BLF_metrics(style);
  runtime.line_height = metrics.line_height;
  runtime.font_descender = metrics.descender;
  runtime.character_count = BLI_strlen_utf8(text.text_ptr);

  Vector<CharInfo> characters_temp = build_character_info(&text, style);
  apply_word_wrapping(&text, &runtime, image_size, characters_temp);
  apply_text_alignment(&text, &runtime, image_size);
  calc_boundbox(&text, &runtime, image_size);
}

void text_effect_adjust_relative(TextVars &text, const int2 old_size, const int2 new_size)
{
  /* Word wrap is relative to image width. Adjust to avoid text reflow at the new size. */
  text.wrap_width *= float(old_size.x) / float(new_size.x);

  /* Location is relative to image size. Shift so it sits at the origin, filling the new size. */
  std::scoped_lock runtime_lock(text_runtime_mutex_get());
  text_effect_update_runtime(nullptr, text, new_size);
  text.loc[0] -= float(text.runtime->text_boundbox.xmin) / new_size.x;
  text.loc[1] -= float(text.runtime->text_boundbox.ymin) / new_size.y;
}

static SeqResult do_text_effect(const RenderData *context,
                                SeqRenderState * /*state*/,
                                Strip *strip,
                                float /*timeline_frame*/,
                                float /*fac*/,
                                const SeqResult & /*ibuf1*/,
                                const SeqResult & /*ibuf2*/)
{
  PRF_scope_with_name("SeqFxText", ProfileCategory::Draw);
  /* NOTE: text rasterization only fills in part of output image,
   * need to clear it. */
  SeqResult out = prepare_effect_imbufs(context, {}, {}, false);
  /* Text colors are stored as sRGB in DNA, so image buffer is as well. */
  IMB_colormanagement_assign_byte_colorspace(out.image,
                                             IMB_colormanagement_srgb_colorspace_name_get());
  TextVars *data = static_cast<TextVars *>(strip->effectdata);

  /* Guard against parallel updates of the runtime data and font loading. */
  std::lock_guard text_runtime_lock(text_runtime_mutex);

  text_effect_update_runtime(context, *data, {out.image->x, out.image->y});

  rcti outline_rect = draw_text_outline(context, data, out.image);

  BLFBuffer buffer;
  buffer.byte_data = out.image->byte_data_for_write();
  buffer.size = int2(out.image->x, out.image->y);
  buffer.colorspace = out.image->byte_buffer.colorspace;
  text_draw(*data, buffer, float4(data->color));

  /* Draw shadow. */
  if (data->flag & SEQ_TEXT_SHADOW) {
    draw_text_shadow(context, data, data->runtime->line_height, outline_rect, out.image);
  }

  /* Draw box under text. */
  if (data->flag & SEQ_TEXT_BOX) {
    if (out.image->byte_data()) {
      const int margin = data->box_margin * out.image->x;
      const int minx = data->runtime->text_boundbox.xmin - margin;
      const int maxx = data->runtime->text_boundbox.xmax + margin;
      const int miny = data->runtime->text_boundbox.ymin - margin;
      const int maxy = data->runtime->text_boundbox.ymax + margin;
      float corner_radius = data->box_roundness * (maxy - miny) / 2.0f;
      fill_rect_alpha_under(out.image, data->box_color, minx, miny, maxx, maxy, corner_radius);
    }
  }

  return out;
}

void text_effect_get_handle(EffectHandle &rval)
{
  rval.init = init_text_effect;
  rval.free = free_text_effect;
  rval.copy = copy_text_effect;
  rval.early_out = early_out_text;
  rval.execute = do_text_effect;
}

/** \} */

}  // namespace blender::seq
