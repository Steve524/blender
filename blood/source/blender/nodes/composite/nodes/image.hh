/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Images for the Blood nodes in this folder. See `image.blood`. */

#pragma once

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

}  // namespace blender::compositor
