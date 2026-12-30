/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `filter.blood`. */

#include <algorithm>

#include "MEM_guardedalloc.h"

#include "BLI_utildefines.hh"

#include "IMB_filter.hh"
#include "IMB_imbuf.hh"
#include "IMB_imbuf_types.hh"

#include "blender_blood.h"

namespace blender {

static size_t pixel_count(const int w, const int h)
{
  return (w > 0 && h > 0) ? size_t(w) * size_t(h) : 0;
}

void IMB_filtery(ImBuf *ibuf)
{
  uchar *point = ibuf->byte_data_for_write();
  float *pointf = ibuf->float_data_for_write();
  const size_t len = pixel_count(ibuf->x, ibuf->y) * 4;
  const bool with_first = ELEM(ibuf->color_mode, ImColorMode::RGBA, ImColorMode::BW_A);

  if (len == 0) {
    return;
  }
  if (point) {
    bld_filter_y_byte(point, len, ibuf->x, ibuf->y, with_first);
  }
  if (pointf) {
    bld_filter_y_float(pointf, len, ibuf->x, ibuf->y, with_first);
  }
}

void IMB_mask_filter_extend(char *mask, int width, int height)
{
  const size_t len = pixel_count(width, height);
  if (len == 0) {
    return;
  }
  /* Make a copy, to prevent flooding. */
  char *source = MEM_dupalloc(mask);
  bld_filter_mask_extend(reinterpret_cast<uint8_t *>(mask),
                         len,
                         reinterpret_cast<const uint8_t *>(source),
                         len,
                         width,
                         height);
  MEM_delete(source);
}

void IMB_mask_clear(ImBuf *ibuf, const char *mask, int val)
{
  const size_t len = pixel_count(ibuf->x, ibuf->y);
  const uint8_t *mask_bytes = reinterpret_cast<const uint8_t *>(mask);
  if (float *float_data = ibuf->float_data_for_write()) {
    bld_filter_mask_clear_float(float_data, len * 4, mask_bytes, len, val);
  }
  else if (len != 0) {
    bld_filter_mask_clear_byte(
        ibuf->byte_data_for_write(), len * 4, mask_bytes, len, ibuf->x, val);
  }
}

void IMB_filter_extend(ImBuf *ibuf, char *mask, int filter)
{
  const size_t mask_len = mask ? pixel_count(ibuf->x, ibuf->y) : 0;
  const size_t len = pixel_count(ibuf->x, ibuf->y) * 4;
  if (len == 0) {
    return;
  }
  uint8_t *src_mask = reinterpret_cast<uint8_t *>(mask);
  uint8_t *dst_mask = mask ? MEM_dupalloc(src_mask) : nullptr;

  if (ibuf->float_data()) {
    float *dst = MEM_dupalloc(ibuf->float_data());
    bld_filter_extend_float(ibuf->float_data_for_write(),
                            len,
                            dst,
                            len,
                            src_mask,
                            mask_len,
                            dst_mask,
                            mask_len,
                            ibuf->x,
                            ibuf->y,
                            filter);
    MEM_delete(dst);
  }
  else {
    uint8_t *dst = MEM_dupalloc(ibuf->byte_data());
    bld_filter_extend_byte(ibuf->byte_data_for_write(),
                           len,
                           dst,
                           len,
                           src_mask,
                           mask_len,
                           dst_mask,
                           mask_len,
                           ibuf->x,
                           ibuf->y,
                           filter);
    MEM_delete(dst);
  }

  if (dst_mask) {
    MEM_delete(dst_mask);
  }
}

void IMB_premultiply_rect(uint8_t *rect, ImColorMode color_mode, int w, int h)
{
  const size_t len = pixel_count(w, h) * 4;
  if (color_mode == ImColorMode::RGB) {
    bld_filter_set_opaque(rect, len);
  }
  else {
    bld_filter_premultiply_byte(rect, len);
  }
}

void IMB_premultiply_rect_float(float *rect_float, int channels, int w, int h)
{
  if (channels == 4) {
    bld_filter_premultiply_float(rect_float, pixel_count(w, h) * 4);
  }
}

void IMB_premultiply_alpha(ImBuf *ibuf)
{
  if (ibuf == nullptr) {
    return;
  }

  if (uchar *byte_data = ibuf->byte_data_for_write()) {
    IMB_premultiply_rect(byte_data, ibuf->color_mode, ibuf->x, ibuf->y);
  }

  if (float *float_data = ibuf->float_data_for_write()) {
    IMB_premultiply_rect_float(float_data, ibuf->channels, ibuf->x, ibuf->y);
  }
}

void IMB_unpremultiply_rect(uint8_t *rect, ImColorMode color_mode, int w, int h)
{
  const size_t len = pixel_count(w, h) * 4;
  if (color_mode == ImColorMode::RGB) {
    bld_filter_set_opaque(rect, len);
  }
  else {
    bld_filter_unpremultiply_byte(rect, len);
  }
}

void IMB_unpremultiply_rect_float(float *rect_float, int channels, int w, int h)
{
  if (channels == 4) {
    bld_filter_unpremultiply_float(rect_float, pixel_count(w, h) * 4);
  }
}

void IMB_unpremultiply_alpha(ImBuf *ibuf)
{
  if (ibuf == nullptr) {
    return;
  }

  if (uchar *byte_data = ibuf->byte_data_for_write()) {
    IMB_unpremultiply_rect(byte_data, ibuf->color_mode, ibuf->x, ibuf->y);
  }

  if (float *float_data = ibuf->float_data_for_write()) {
    IMB_unpremultiply_rect_float(float_data, ibuf->channels, ibuf->x, ibuf->y);
  }
}

}  // namespace blender
