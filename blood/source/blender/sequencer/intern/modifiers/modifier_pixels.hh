/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Images and masks for the Blood modifiers in this folder. See `modifier_pixels.blood`. */

#pragma once

#include "BLI_array.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_matrix_types.hh"
#include "BLI_task.hh"

#include "IMB_imbuf_types.hh"

#include "../effects/pixels.hh"

namespace blender::seq {

/** Everything a Blood modifier gets for a range of rows. Images have either bytes or floats. */
struct BloodRows {
  blender_seq_modifier_View view = {};
  const BloodB4 *mask_bytes = nullptr;
  size_t mask_bytes_num = 0;
  const BloodF4 *mask_floats = nullptr;
  size_t mask_floats_num = 0;
  BloodB4 *bytes = nullptr;
  size_t bytes_num = 0;
  BloodF4 *floats = nullptr;
  size_t floats_num = 0;
  /** The same rows as a range of pixels. */
  IndexRange pixels;
};

/** Does what #apply_modifier_op does, with a function that handles whole rows. */
template<typename Function>
void apply_blood_modifier(ImBuf *ibuf,
                          const ImBuf *mask,
                          const float3x3 &mask_transform,
                          const Function &function)
{
  if (ibuf == nullptr || ibuf->x <= 0 || ibuf->y <= 0) {
    return;
  }
  BLI_assert(ibuf->channels == 0 || ibuf->channels == 4);
  BLI_assert(mask == nullptr || mask->channels == 0 || mask->channels == 4);
  uchar *image_byte = ibuf->byte_data_for_write();
  float *image_float = image_byte ? nullptr : ibuf->float_data_for_write();
  if (image_byte == nullptr && image_float == nullptr) {
    return;
  }

  BloodRows all;
  all.view.width = ibuf->x;
  Array<uchar> mask_byte_copy;
  Array<float> mask_float_copy;
  if (mask && (mask->byte_data() || mask->float_data())) {
    const bool is_direct = mask->x == ibuf->x && mask->y == ibuf->y &&
                           math::is_identity(mask_transform);
    all.view.mask_kind = is_direct ? 1 : 2;
    all.view.mask_width = mask->x;
    all.view.mask_height = mask->y;
    for (int i = 0; i < 2; i++) {
      all.view.start[i] = mask_transform.location()[i];
      all.view.add_x[i] = mask_transform.x_axis()[i];
      all.view.add_y[i] = mask_transform.y_axis()[i];
    }
    const int64_t mask_num = int64_t(mask->x) * mask->y;
    if (const uchar *mask_byte = mask->byte_data()) {
      if (mask_byte == image_byte) {
        /* Blood doesn't allow that an image is its own mask. */
        mask_byte_copy = Span<uchar>(mask_byte, mask_num * 4);
        mask_byte = mask_byte_copy.data();
      }
      all.mask_bytes = blood_pixels(mask_byte);
      all.mask_bytes_num = mask_num;
    }
    else {
      const float *mask_float = mask->float_data();
      if (mask_float == image_float) {
        mask_float_copy = Span<float>(mask_float, mask_num * 4);
        mask_float = mask_float_copy.data();
      }
      all.mask_floats = blood_pixels(mask_float);
      all.mask_floats_num = mask_num;
    }
  }

  threading::parallel_for(IndexRange(ibuf->y), 16, [&](const IndexRange y_range) {
    BloodRows rows = all;
    rows.view.first_row = y_range.first();
    rows.pixels = IndexRange(y_range.first() * ibuf->x, y_range.size() * ibuf->x);
    if (image_byte) {
      rows.bytes = blood_pixels(image_byte + rows.pixels.first() * 4);
      rows.bytes_num = rows.pixels.size();
    }
    else {
      rows.floats = blood_pixels(image_float + rows.pixels.first() * 4);
      rows.floats_num = rows.pixels.size();
    }
    function(rows);
  });
}

/** The arguments that every modifier function in Blood ends with. */
#define BLOOD_ROWS_ARGS(rows) \
  &rows.view, rows.mask_bytes, rows.mask_bytes_num, rows.mask_floats, rows.mask_floats_num, \
      rows.bytes, rows.bytes_num, rows.floats, rows.floats_num

}  // namespace blender::seq
