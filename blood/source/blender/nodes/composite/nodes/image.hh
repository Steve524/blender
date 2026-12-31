/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Images for the Blood nodes in this folder. See `image.blood`. */

#pragma once

#include "BLI_math_matrix_types.hh"

#include "../../../compositor/algorithms/intern/pixels.hh"

namespace blender::compositor {

using BloodSize = blender_nodes_composite_Size;

inline BloodSize blood_size(const int2 size)
{
  return {size.x, size.y};
}

/** The size of an image. A single value counts as one pixel. */
inline BloodSize blood_size(const Result &image)
{
  return image.is_single_value() ? BloodSize{1, 1} : blood_size(image.domain().data_size);
}

inline blender_nodes_composite_sample_Mode blood_sample_mode(const Interpolation interpolation,
                                                             const Extension extension_x,
                                                             const Extension extension_y)
{
  static_assert(int(Interpolation::Nearest) == 0 && int(Interpolation::Bilinear) == 1 &&
                int(Interpolation::Bicubic) == 2 && int(Interpolation::Anisotropic) == 3);
  static_assert(int(Extension::Extend) == 0 && int(Extension::Repeat) == 1 &&
                int(Extension::Clip) == 2);
  return {int(interpolation), int(extension_x), int(extension_y)};
}

inline blender_nodes_composite_sample_Homography blood_homography(const float3x3 &matrix)
{
  blender_nodes_composite_sample_Homography homography = {};
  for (int column = 0; column < 3; column++) {
    for (int row = 0; row < 3; row++) {
      homography.values[column * 3 + row] = matrix[column][row];
    }
  }
  return homography;
}

/** Some rows of an image with values of any type. */
template<typename T>
inline MutableSpan<T> blood_rows(Result &image, const IndexRange rows, const int channels = 1)
{
  const int64_t row_size = int64_t(image.domain().data_size.x) * channels;
  return MutableSpan<T>(static_cast<T *>(image.cpu_data_for_write().data()),
                        image.domain().data_size.y * row_size)
      .slice(rows.start() * row_size, rows.size() * row_size);
}

/** An image of positions, as pairs of integers. */
inline Span<int> blood_positions(const Result &image)
{
  return Span<int>(static_cast<const int *>(image.cpu_data().data()), image.cpu_data().size() * 2);
}

}  // namespace blender::compositor
