/* SPDX-FileCopyrightText: 2011 Ole Kniemeyer, MAXON, www.maxon.net
 *
 * SPDX-License-Identifier: Zlib */

/* C++ side of `btConvexHullComputer.blood`. */

#include <cstdint>
#include <cstring>

#include "btConvexHullComputer.h"

#include "blender_blood.h"

static_assert(sizeof(btScalar) == 8 && sizeof(btVector3) == 32);
static_assert(sizeof(btConvexHullComputer::Edge) == 3 * sizeof(int32_t));

/* `Out.hull` in `btConvexHullComputer.blood`. `userdata` is a `btConvexHullComputer`. */
static void write_hull(const uint64_t userdata,
                       const double (*vertices)[4],
                       const size_t vertices_num,
                       const int32_t *original,
                       const size_t original_num,
                       const int32_t (*edges)[3],
                       const size_t edges_num,
                       const int32_t *faces,
                       const size_t faces_num)
{
  btConvexHullComputer &hull = *reinterpret_cast<btConvexHullComputer *>(userdata);
  hull.vertices.resizeNoInitialize(int(vertices_num));
  memcpy(static_cast<void *>(&hull.vertices[0]), vertices, vertices_num * sizeof(*vertices));
  hull.original_vertex_index.resizeNoInitialize(int(original_num));
  memcpy(&hull.original_vertex_index[0], original, original_num * sizeof(*original));
  hull.edges.resizeNoInitialize(int(edges_num));
  if (edges_num) {
    memcpy(static_cast<void *>(&hull.edges[0]), edges, edges_num * sizeof(*edges));
  }
  hull.faces.resizeNoInitialize(int(faces_num));
  if (faces_num) {
    memcpy(&hull.faces[0], faces, faces_num * sizeof(*faces));
  }
}

btScalar btConvexHullComputer::compute(const void *coords,
                                       bool doubleCoords,
                                       int stride,
                                       int count,
                                       btScalar shrink,
                                       btScalar shrinkClamp)
{
  if (count <= 0) {
    vertices.clear();
    edges.clear();
    faces.clear();
    return 0;
  }

  const auto run = [&](auto fn, const auto *points) {
    const size_t step = size_t(stride) / sizeof(*points);
    return fn(points,
              size_t(count - 1) * step + 3,
              step,
              size_t(count),
              shrink,
              shrinkClamp,
              uint64_t(write_hull),
              uint64_t(this));
  };
  /* The vertices are in vectors or packed, so the distance is a number of values. */
  btAssert(stride % (doubleCoords ? sizeof(double) : sizeof(float)) == 0);
  const btScalar shift = doubleCoords ?
                             run(bld_btConvexHullComputer_f64, static_cast<const double *>(coords)) :
                             run(bld_btConvexHullComputer_f32, static_cast<const float *>(coords));
  if (shift < 0) {
    vertices.clear();
    edges.clear();
    faces.clear();
  }
  return shift;
}
