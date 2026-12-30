/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `convexhull_2d.blood`. */

#include <algorithm>
#include <cmath>

#include "BLI_array.hh"
#include "BLI_convexhull_2d.hh"

#include "blender_blood.h"

namespace blender {

static_assert(sizeof(float2) == sizeof(blender_convexhull_2d_HullPoint));

static const blender_convexhull_2d_HullPoint *points_ptr(const float2 *points)
{
  return reinterpret_cast<const blender_convexhull_2d_HullPoint *>(points);
}

int BLI_convexhull_2d(Span<float2> points, int r_points[])
{
  const int points_num = int(points.size());
  if (points_num < 2) {
    if (points_num == 1) {
      r_points[0] = 0;
    }
    return points_num;
  }

  /* The sort stays here: `std::sort` decides which one of several equal points ends up in the
   * hull, so any other sort could return other indices than upstream does. */
  Array<int, 64> points_map(points_num, NoInitialization());
  for (int i = 0; i < points_num; i++) {
    points_map[i] = i;
  }
  std::sort(
      points_map.begin(), points_map.end(), [points](const int &a_index, const int &b_index) {
        const float2 &a = points[a_index];
        const float2 &b = points[b_index];
        if (a.y > b.y) {
          return false;
        }
        if (a.y < b.y) {
          return true;
        }
        return a.x < b.x;
      });
  Array<float2, 32> points_sort(points_num, NoInitialization());
  for (int i = 0; i < points_num; i++) {
    points_sort[i] = points[points_map[i]];
  }

  Array<int, 64> stack(int64_t(points_num) * 2 + 1, NoInitialization());

  const blender_convexhull_2d_HullRange range = bld_convexhull_2d_hull(
      points_ptr(points_sort.data()),
      size_t(points_num),
      points_map.data(),
      size_t(points_num),
      stack.data(),
      size_t(stack.size()),
      r_points,
      size_t(points_num));
  return (range.top - range.bot) + 1;
}

float2 BLI_convexhull_aabb_fit_points_2d_as_sincos(Span<float2> points)
{
  Array<int, 64> index_map(points.size(), NoInitialization());
  const int points_hull_num = BLI_convexhull_2d(points, index_map.data());
  if (points_hull_num < 2) {
    return {0.0f, 1.0f};
  }
  Array<float2, 32> points_hull(points_hull_num, NoInitialization());
  for (int i = 0; i < points_hull_num; i++) {
    points_hull[i] = points[index_map[i]];
  }
  const blender_convexhull_2d_HullPoint sincos = bld_convexhull_2d_aabb_fit(
      points_ptr(points_hull.data()), size_t(points_hull_num));
  return {sincos.x, sincos.y};
}

float BLI_convexhull_aabb_fit_points_2d(Span<float2> points)
{
  const float2 sincos = BLI_convexhull_aabb_fit_points_2d_as_sincos(points);
  return atan2(sincos[0], sincos[1]);
}

}  // namespace blender
