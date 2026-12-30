/* SPDX-FileCopyrightText: 2001-2002 NaN Holding BV. All rights reserved.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `lasso_2d.blood`. */

#include "DNA_vec_types.h"

#include "BLI_lasso_2d.hh"

#include "blender_blood.h"

namespace blender {

static_assert(sizeof(rcti) == sizeof(blender_lasso_2d_LassoRect));
static_assert(offsetof(rcti, xmax) == offsetof(blender_lasso_2d_LassoRect, xmax));
static_assert(offsetof(rcti, ymin) == offsetof(blender_lasso_2d_LassoRect, ymin));
static_assert(sizeof(int2) == sizeof(blender_lasso_2d_LassoInt2));

static const blender_lasso_2d_LassoInt2 *coords_ptr(const Span<int2> mcoords)
{
  return reinterpret_cast<const blender_lasso_2d_LassoInt2 *>(mcoords.data());
}

void BLI_lasso_boundbox(rcti *rect, const Span<int2> mcoords)
{
  bld_lasso_2d_boundbox(reinterpret_cast<blender_lasso_2d_LassoRect *>(rect),
                        coords_ptr(mcoords),
                        size_t(mcoords.size()));
}

bool BLI_lasso_is_point_inside(const Span<int2> mcoords,
                               const int sx,
                               const int sy,
                               const int error_value)
{
  return bld_lasso_2d_is_point_inside(
      coords_ptr(mcoords), size_t(mcoords.size()), sx, sy, error_value);
}

bool BLI_lasso_is_edge_inside(
    const Span<int2> mcoords, int x0, int y0, int x1, int y1, const int error_value)
{
  return bld_lasso_2d_is_edge_inside(
      coords_ptr(mcoords), size_t(mcoords.size()), x0, y0, x1, y1, error_value);
}

}  // namespace blender
