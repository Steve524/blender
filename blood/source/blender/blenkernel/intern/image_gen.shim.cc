/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `image_gen.blood`: threading, drawing text, and creating the images. */

#include "BLI_math_base_c.hh"
#include "BLI_math_color_c.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_path_utils.hh"
#include "BLI_string.hh"
#include "BLI_task.hh"
#include "BLI_task_c.hh"

#include "DNA_image_types.h"
#include "DNA_scene_types.h"

#include "BKE_image.hh"
#include "BKE_image_tiles.hh"
#include "BKE_main.hh"

#include "IMB_colormanagement.hh"
#include "IMB_imbuf.hh"
#include "IMB_imbuf_types.hh"

#include "BLF_api.hh"

#include "image_intern.hh"

#include "blender_blood.h"

namespace blender {

/** The rows of an image. Empty when there is no image. */
template<typename T>
static MutableSpan<T> rows_of(T *pixels, const int width, const IndexRange rows)
{
  if (pixels == nullptr) {
    return {};
  }
  const int64_t row_size = int64_t(width) * 4;
  return {pixels + rows.start() * row_size, rows.size() * row_size};
}

static void hook_srgb_to_scene_linear(float (*colors)[3], const size_t len)
{
  for (size_t i = 0; i < len; i++) {
    const float3 srgb(colors[i]);
    IMB_colormanagement_srgb_to_scene_linear_v3(colors[i], srgb);
  }
}

static void hook_rec709_to_scene_linear(float (*colors)[3], const size_t len)
{
  for (size_t i = 0; i < len; i++) {
    const float3 rec709(colors[i]);
    IMB_colormanagement_rec709_to_scene_linear(colors[i], rec709);
  }
}

void BKE_image_buf_fill_color(
    uchar *rect_byte, float *rect_float, int width, int height, const float color[4])
{
  threading::parallel_for(
      IndexRange(int64_t(width) * height), 64 * 1024, [&](const IndexRange range) {
        if (rect_float != nullptr) {
          bld_image_gen_fill_floats(color[0],
                                    color[1],
                                    color[2],
                                    color[3],
                                    rect_float + range.start() * 4,
                                    range.size() * 4);
        }
        if (rect_byte != nullptr) {
          bld_image_gen_fill_bytes(color[0],
                                   color[1],
                                   color[2],
                                   color[3],
                                   rect_byte + range.start() * 4,
                                   range.size() * 4);
        }
      });
}

void BKE_image_buf_fill_checker(uchar *rect, float *rect_float, int width, int height)
{
  if (width <= 0 || (rect == nullptr && rect_float == nullptr)) {
    return;
  }
  threading::parallel_for(IndexRange(height), 64, [&](const IndexRange y_range) {
    MutableSpan<uchar> bytes = rows_of(rect, width, y_range);
    MutableSpan<float> floats = rows_of(rect_float, width, y_range);
    bld_image_gen_checker(width,
                          y_range.start(),
                          srgb_to_linearrgb(0.25f),
                          srgb_to_linearrgb(0.58f),
                          uint64_t(hook_srgb_to_scene_linear),
                          bytes.data(),
                          bytes.size(),
                          floats.data(),
                          floats.size());
  });
}

static void checker_board_text(
    uchar *rect, float *rect_float, int width, int height, int step, int outline)
{
  int x, y;
  int pen_x, pen_y;
  char text[3] = {'A', '1', '\0'};

  BLFStyle style;
  style.fontid = BLF_builtin_mono_font();
  style.size = 54.0f; /* hard coded size! */

  /* Using nullptr will assume the byte buffer has sRGB color-space, which currently
   * matches the default color-space of new images. */
  BLFBuffer buffer;
  buffer.float_data = rect_float;
  buffer.byte_data = rect;
  buffer.size = int2(width, height);

  const float4 text_color = {0.0, 0.0, 0.0, 1.0};
  const float4 text_outline = {1.0, 1.0, 1.0, 1.0};

  const auto draw_text = [&](const int text_x, const int text_y, const float4 &color) {
    BLFDrawParams params;
    params.position = float3(text_x, text_y, 0.0f);
    params.color = color;
    BLF_draw_buffer(style, params, buffer, StringRef(text, 2));
  };

  const char char_array[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
  /* Subtract one because of null termination. */
  const int char_num = sizeof(char_array) - 1;

  int first_char_index = 0;
  for (y = 0; y < height; y += step) {
    text[0] = char_array[first_char_index];

    int second_char_index = 27;
    for (x = 0; x < width; x += step) {
      text[1] = char_array[second_char_index];

      /* hard coded offset */
      pen_x = x + 33;
      pen_y = y + 44;

      /* terribly crappy outline font! */
      draw_text(pen_x - outline, pen_y, text_outline);
      draw_text(pen_x + outline, pen_y, text_outline);
      draw_text(pen_x, pen_y - outline, text_outline);
      draw_text(pen_x, pen_y + outline, text_outline);

      draw_text(pen_x - outline, pen_y - outline, text_outline);
      draw_text(pen_x + outline, pen_y + outline, text_outline);
      draw_text(pen_x - outline, pen_y + outline, text_outline);
      draw_text(pen_x + outline, pen_y - outline, text_outline);

      draw_text(pen_x, pen_y, text_color);

      second_char_index = (second_char_index + 1) % char_num;
    }
    first_char_index = (first_char_index + 1) % char_num;
  }
}

void BKE_image_buf_fill_checker_color(uchar *rect, float *rect_float, int width, int height)
{
  if (width > 0 && (rect != nullptr || rect_float != nullptr)) {
    threading::parallel_for(IndexRange(height), 64, [&](const IndexRange y_range) {
      MutableSpan<uchar> bytes = rows_of(rect, width, y_range);
      MutableSpan<float> floats = rows_of(rect_float, width, y_range);
      bld_image_gen_color_grid(width,
                               y_range.start(),
                               height,
                               uint64_t(hook_rec709_to_scene_linear),
                               bytes.data(),
                               bytes.size(),
                               floats.data(),
                               floats.size());
    });
  }

  checker_board_text(rect, rect_float, width, height, 128, 2);

  if (rect_float != nullptr) {
    /* It is easier to fill the buffer in sRGB and linearize it afterwards.
     * Maybe this could be optimized with some smart trickery around blending factors. */
    IMB_buffer_float_rgba_srgb_to_linear(rect_float, width, height);
  }
}

/* -------------------------------------------------------------------- */
/** \name Generated Images
 * \{ */

struct ImageFillData {
  short gen_type;
  uint width;
  uint height;
  uchar *rect;
  float *rect_float;
  float fill_color[4];
};

static void image_buf_fill_isolated(void *usersata_v)
{
  ImageFillData *usersata = static_cast<ImageFillData *>(usersata_v);

  const short gen_type = usersata->gen_type;
  const uint width = usersata->width;
  const uint height = usersata->height;

  uchar *rect = usersata->rect;
  float *rect_float = usersata->rect_float;

  switch (gen_type) {
    case IMA_GENTYPE_GRID:
      BKE_image_buf_fill_checker(rect, rect_float, width, height);
      break;
    case IMA_GENTYPE_GRID_COLOR:
      BKE_image_buf_fill_checker_color(rect, rect_float, width, height);
      break;
    default:
      BKE_image_buf_fill_color(rect, rect_float, width, height, usersata->fill_color);
      break;
  }
}

ImBuf *image_generated_ibuf_create(Image *ima, ImageTile *tile)
{
  ImBuf *ibuf;
  uchar *rect = nullptr;
  float *rect_float = nullptr;
  float fill_color[4];

  ImColorMode color_mode = ImColorMode(tile->gen_depth);
  const bool floatbuf = (tile->gen_flag & IMA_GEN_FLOAT) != 0;
  if (floatbuf) {
    ibuf = IMB_allocImBuf(tile->gen_x, tile->gen_y, ImBufFlags::FloatData);

    if (ima->colorspace_settings.name[0] == '\0') {
      const char *colorspace = IMB_colormanagement_role_colorspace_name_get(
          COLOR_ROLE_SCENE_LINEAR);

      IMB_colormanagement_colorspace_settings_set(&ima->colorspace_settings, colorspace);
    }

    if (ibuf != nullptr) {
      ibuf->color_mode = color_mode;
      rect_float = ibuf->float_data_for_write();
      IMB_colormanagement_assign_float_colorspace(ibuf, ima->colorspace_settings.name);
    }

    if (IMB_colormanagement_space_name_is_data(ima->colorspace_settings.name)) {
      copy_v4_v4(fill_color, tile->gen_color);
    }
    else {
      /* The input color here should ideally be linear already, but for now
       * we just convert and postpone breaking the API for later. */
      srgb_to_linearrgb_v4(fill_color, tile->gen_color);
    }
  }
  else {
    ibuf = IMB_allocImBuf(tile->gen_x, tile->gen_y, ImBufFlags::ByteData);

    if (ima->colorspace_settings.name[0] == '\0') {
      const char *colorspace = IMB_colormanagement_role_colorspace_name_get(
          COLOR_ROLE_DEFAULT_BYTE);

      IMB_colormanagement_colorspace_settings_set(&ima->colorspace_settings, colorspace);
    }

    if (ibuf != nullptr) {
      ibuf->color_mode = color_mode;
      rect = ibuf->byte_data_for_write();
      IMB_colormanagement_assign_byte_colorspace(ibuf, ima->colorspace_settings.name);
    }

    copy_v4_v4(fill_color, tile->gen_color);
  }

  if (!ibuf) {
    return nullptr;
  }

  char filepath[FILE_MAX];
  STRNCPY(filepath, ima->filepath);
  BLI_path_abs(filepath, ID_BLEND_PATH_FROM_GLOBAL(&ima->id));
  ibuf->filepath = filepath;

  /* Mark the tile itself as having been generated. */
  tile->gen_flag |= IMA_GEN_TILE;

  ImageFillData data = {};

  data.gen_type = tile->gen_type;
  data.width = tile->gen_x;
  data.height = tile->gen_y;
  data.rect = rect;
  data.rect_float = rect_float;
  copy_v4_v4(data.fill_color, fill_color);

  BLI_task_isolate(image_buf_fill_isolated, &data);

  return ibuf;
}

bool BKE_image_tile_fill(Image *ima, ImageTile *tile)
{
  if (ima == nullptr || tile == nullptr || ima->source != IMA_SRC_TILED) {
    return false;
  }

  image_tile_free(ima, tile);

  ImBuf *tile_ibuf = image_generated_ibuf_create(ima, tile);

  if (tile_ibuf != nullptr) {
    const ImageCacheKey key{.pass = image_has_layers(ima) ? image_user_find_pass(ima, nullptr) :
                                                            nullptr,
                            .tile_number = tile->tile_number,
                            .view = BKE_image_is_multiview(ima) ? 0 : IMA_NO_VIEW};
    image_cache_put(ima, key, tile_ibuf);
    BKE_image_release_ibuf(ima, tile_ibuf, nullptr);
    return true;
  }
  return false;
}

Image *BKE_image_add_generated(Main *bmain,
                               uint width,
                               uint height,
                               const char *name,
                               int depth,
                               int floatbuf,
                               short gen_type,
                               const float color[4],
                               const bool stereo3d,
                               const bool is_data,
                               const bool tiled)
{
  /* Saving the image changes it's #Image.source to #IMA_SRC_FILE (leave as generated here). */
  Image *ima;
  if (tiled) {
    ima = image_alloc(bmain, std::nullopt, name, IMA_SRC_TILED, IMA_TYPE_IMAGE);
  }
  else {
    ima = image_alloc(bmain, std::nullopt, name, IMA_SRC_GENERATED, IMA_TYPE_UV_TEST);
  }
  if (ima == nullptr) {
    return nullptr;
  }

  int view_id;
  const char *names[2] = {STEREO_LEFT_NAME, STEREO_RIGHT_NAME};

  /* NOTE: leave `ima->filepath` unset,
   * setting it to a dummy value may write to an invalid file-path. */

  /* The generation info is always stored in the tiles. The first tile
   * will be used for non-tiled images. */
  ImageTile *tile = ima->tiles.first();
  tile->gen_x = width;
  tile->gen_y = height;
  tile->gen_type = eImageGenType(gen_type);
  tile->gen_flag |= eImage_GenFlag(floatbuf ? IMA_GEN_FLOAT : 0);
  tile->gen_depth = depth;
  copy_v4_v4(tile->gen_color, color);

  if (is_data) {
    IMB_colormanagement_colorspace_settings_set(
        &ima->colorspace_settings, IMB_colormanagement_role_colorspace_name_get(COLOR_ROLE_DATA));
  }

  for (view_id = 0; view_id < 2; view_id++) {
    ImBuf *ibuf;
    ibuf = image_generated_ibuf_create(ima, tile);
    const int tile_number = tiled ? 1001 : 0;
    const int view = stereo3d ? view_id : IMA_NO_VIEW;
    image_cache_put(ima, ImageCacheKey{.tile_number = tile_number, .view = view}, ibuf);

    /* #image_cache_put puts buffer to the cache, which increments user counter. */
    IMB_freeImBuf(ibuf);
    if (!stereo3d) {
      break;
    }

    image_view_add(ima, names[view_id], "");
  }

  return ima;
}

/** \} */

}  // namespace blender
