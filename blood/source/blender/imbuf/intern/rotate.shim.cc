/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `rotate.blood`. */

#include <algorithm>

#include "BLI_task.hh"
#include "BLI_utildefines.hh"

#include "IMB_imbuf.hh"
#include "IMB_imbuf_types.hh"

#include "blender_blood.h"

namespace blender {

/* Threads split the destination rows, so each one writes its own slice. */
template<typename T>
static void rotate_pixels(const int degrees,
                          const int size_x,
                          const int size_y,
                          const T *src_pixels,
                          T *dst_pixels,
                          const int channels)
{
  const size_t words = channels * sizeof(T) / sizeof(uint32_t);
  const size_t pixels_num = size_t(size_x) * size_y;
  const int dst_x = degrees == 180 ? size_x : size_y;
  const int dst_y = degrees == 180 ? size_y : size_x;
  const uint32_t *src = reinterpret_cast<const uint32_t *>(src_pixels);
  uint32_t *dst = reinterpret_cast<uint32_t *>(dst_pixels);
  threading::parallel_for(IndexRange(dst_y), 256, [&](const IndexRange rows) {
    const size_t row_len = size_t(dst_x) * words;
    bld_rotate_rows(degrees,
                    size_x,
                    size_y,
                    src,
                    pixels_num * words,
                    dst + rows.first() * row_len,
                    rows.size() * row_len,
                    rows.first(),
                    words);
  });
}

bool IMB_rotate_orthogonal(ImBuf *ibuf, int degrees)
{
  if (!ELEM(degrees, 90, 180, 270)) {
    return false;
  }

  const int size_x = ibuf->x;
  const int size_y = ibuf->y;

  if (ELEM(degrees, 90, 270)) {
    std::swap(ibuf->x, ibuf->y);
  }
  if (ibuf->float_data()) {
    const int channels = ibuf->channels;
    const ImBufFloatBuffer source = ibuf->float_buffer;
    IMB_alloc_float_pixels(ibuf, channels, false);
    rotate_pixels<float>(
        degrees, size_x, size_y, source.data, ibuf->float_data_for_write(), channels);
    if (ibuf->byte_data()) {
      IMB_byte_from_float(ibuf);
    }
  }
  else if (ibuf->byte_data()) {
    const ImBufByteBuffer source = ibuf->byte_buffer;
    IMB_alloc_byte_pixels(ibuf, false);
    rotate_pixels<uchar>(degrees, size_x, size_y, source.data, ibuf->byte_data_for_write(), 4);
  }

  return true;
}

void IMB_flipy(ImBuf *ibuf)
{
  if (ibuf == nullptr) {
    return;
  }

  const size_t pixels_num = size_t(ibuf->x) * ibuf->y;
  if (ibuf->byte_data()) {
    bld_rotate_flip_y(
        reinterpret_cast<uint32_t *>(ibuf->byte_data_for_write()), pixels_num, ibuf->x);
  }
  if (ibuf->float_data()) {
    bld_rotate_flip_y(reinterpret_cast<uint32_t *>(ibuf->float_data_for_write()),
                      pixels_num * 4,
                      size_t(ibuf->x) * 4);
  }
}

void IMB_flipx(ImBuf *ibuf)
{
  if (ibuf == nullptr) {
    return;
  }

  const size_t pixels_num = size_t(ibuf->x) * ibuf->y;
  if (ibuf->byte_data()) {
    bld_rotate_flip_x(
        reinterpret_cast<uint32_t *>(ibuf->byte_data_for_write()), pixels_num, ibuf->x, 1);
  }
  if (ibuf->float_data()) {
    bld_rotate_flip_x(reinterpret_cast<uint32_t *>(ibuf->float_data_for_write()),
                      pixels_num * 4,
                      ibuf->x,
                      4);
  }
}

}  // namespace blender
