/* SPDX-FileCopyrightText: 2001-2002 NaN Holding BV. All rights reserved.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `bitmap_draw_2d.blood`.
 *
 * Blood fills a buffer with points or spans, which are passed to the callbacks here. */

#include <algorithm>

#include "BLI_array.hh"
#include "BLI_bitmap_draw_2d.hh"

#include "blender_blood.h"

namespace blender {

using Point = blender_bitmap_draw_2d_DrawPoint;
using DrawSpan = blender_bitmap_draw_2d_DrawSpan;

static_assert(sizeof(Point) == sizeof(int2));

/** Points or rows to calculate at a time. */
static constexpr int64_t BUFFER_SIZE = 256;

static const Point *point_ptr(const int *p)
{
  return reinterpret_cast<const Point *>(p);
}

void BLI_bitmap_draw_2d_line_v2v2i(const int p1[2],
                                   const int p2[2],
                                   bool (*callback)(int, int, void *),
                                   void *user_data)
{
  blender_bitmap_draw_2d_DrawLine line = {};
  Point points[BUFFER_SIZE];
  size_t num;
  bool first = true;
  do {
    num = bld_bitmap_draw_2d_line_step(
        point_ptr(p1), point_ptr(p2), first, &line, points, BUFFER_SIZE);
    first = false;
    for (size_t i = 0; i < num; i++) {
      if (!callback(points[i].x, points[i].y, user_data)) {
        return;
      }
    }
  } while (num == BUFFER_SIZE);
}

void BLI_bitmap_draw_2d_tri_v2i(const int p1[2],
                                const int p2[2],
                                const int p3[2],
                                void (*callback)(int x, int x_end, int y, void *),
                                void *user_data)
{
  blender_bitmap_draw_2d_DrawTri tri = {};
  DrawSpan spans[BUFFER_SIZE];
  size_t num;
  bool first = true;
  do {
    num = bld_bitmap_draw_2d_tri_step(
        point_ptr(p1), point_ptr(p2), point_ptr(p3), first, &tri, spans, BUFFER_SIZE);
    first = false;
    for (size_t i = 0; i < num; i++) {
      callback(spans[i].x, spans[i].x_end, spans[i].y, user_data);
    }
  } while (num == BUFFER_SIZE);
}

void BLI_bitmap_draw_2d_poly_v2i_n(const int xmin,
                                   const int ymin,
                                   const int xmax,
                                   const int ymax,
                                   const Span<int2> verts,
                                   void (*callback)(int x, int x_end, int y, void *),
                                   void *user_data)
{
  if (verts.is_empty()) {
    return;
  }
  const Point *verts_ptr = reinterpret_cast<const Point *>(verts.data());
  const size_t verts_num = size_t(verts.size());

  Array<blender_bitmap_draw_2d_DrawEdge, 32> edges(verts.size() + 1, NoInitialization());
  Array<blender_bitmap_draw_2d_DrawNode, 32> nodes(verts.size() + 1, NoInitialization());
  /* Has to fit at least a whole row. */
  Array<DrawSpan, BUFFER_SIZE> spans(std::max(BUFFER_SIZE, verts.size() / 2 + 1),
                                     NoInitialization());

  blender_bitmap_draw_2d_DrawPoly poly = {xmin, ymin, xmax, ymax};
  bool first = true;
  do {
    const size_t num = bld_bitmap_draw_2d_poly_step(first,
                                                    &poly,
                                                    verts_ptr,
                                                    verts_num,
                                                    edges.data(),
                                                    verts_num + 1,
                                                    nodes.data(),
                                                    verts_num + 1,
                                                    spans.data(),
                                                    size_t(spans.size()));
    first = false;
    for (size_t i = 0; i < num; i++) {
      callback(spans[i].x, spans[i].x_end, spans[i].y, user_data);
    }
  } while (poly.y < ymax);
}

}  // namespace blender
