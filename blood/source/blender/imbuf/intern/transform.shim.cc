/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `transform.blood`. */

#include "BLI_math_matrix.hh"
#include "BLI_math_matrix_types.hh"
#include "BLI_task.hh"

#include "DNA_vec_types.h"

#include "IMB_imbuf.hh"
#include "IMB_imbuf_types.hh"

#include "blender_blood.h"

namespace blender {

void IMB_transform(const ImBuf *src,
                   ImBuf *dst,
                   const eIMBTransformMode mode,
                   const eIMBInterpolationFilterMode filter,
                   const float3x3 &transform_matrix,
                   const rctf *src_crop)
{
  BLI_assert_msg(mode != IMB_TRANSFORM_MODE_CROP_SRC || src_crop != nullptr,
                 "No source crop rect given, but crop source is requested. Or source crop rect "
                 "was given, but crop source was not requested.");
  BLI_assert_msg(dst->channels == 4, "Destination image must have 4 channels.");

  const bool crop = mode == IMB_TRANSFORM_MODE_CROP_SRC;
  blender_imbuf_transform_Transform t = {};
  t.start_u = transform_matrix[2][0];
  t.start_v = transform_matrix[2][1];
  t.add_x_u = transform_matrix[0][0];
  t.add_x_v = transform_matrix[0][1];
  t.add_y_u = transform_matrix[1][0];
  t.add_y_v = transform_matrix[1][1];
  t.src_width = src->x;
  t.src_height = src->y;
  t.dst_width = dst->x;
  t.dst_height = dst->y;
  t.count_x = dst->x;
  t.count_y = dst->y;
  t.mode = mode;
  t.filter = filter;
  if (crop) {
    bool is_invertible;
    const float3x3 inverse = math::invert(transform_matrix, is_invertible);
    if (!is_invertible) {
      /* A non-invertible transform (e.g. zero scale) covers no pixels. Continuing would use the
       * zero matrix from the failed inversion and draw a block at the origin. */
      return;
    }
    t.crop_xmin = src_crop->xmin;
    t.crop_xmax = src_crop->xmax;
    t.crop_ymin = src_crop->ymin;
    t.crop_ymax = src_crop->ymax;
    const float axes[6] = {inverse[0][0],
                           inverse[0][1],
                           inverse[1][0],
                           inverse[1][1],
                           inverse[2][0],
                           inverse[2][1]};
    bld_transform_fit_to_crop(&t, axes, 6);
  }

  const size_t src_pixels = size_t(src->x) * src->y;
  const size_t dst_pixels = size_t(dst->x) * dst->y;
  const size_t row_len = size_t(dst->x) * 4;
  float *dst_float = dst->float_data_for_write();
  uchar *dst_byte = dst->byte_data_for_write();
  const float *src_float = src->float_data();
  const uchar *src_byte = src->byte_data();

  threading::parallel_for(IndexRange(t.first_y, t.count_y), 8, [&](const IndexRange rows) {
    if (dst_float && src_float) {
      bld_transform_fill_float_rows(&t,
                                    src_float,
                                    src_pixels * src->channels,
                                    dst_float + rows.first() * row_len,
                                    rows.size() * row_len,
                                    rows.first(),
                                    src->channels);
    }
    if (dst_byte && src_byte && src->channels == 4) {
      bld_transform_fill_byte_rows(&t,
                                   src_byte,
                                   src_pixels * 4,
                                   dst_byte + rows.first() * row_len,
                                   rows.size() * row_len,
                                   rows.first());
    }
  });

  if (crop && filter != IMB_FILTER_NEAREST) {
    if (dst_float) {
      bld_transform_smooth_float_edges(&t, dst_float, dst_pixels * 4);
    }
    if (dst_byte) {
      bld_transform_smooth_byte_edges(&t, dst_byte, dst_pixels * 4);
    }
  }
}

}  // namespace blender
