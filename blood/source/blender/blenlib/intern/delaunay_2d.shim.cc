/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `delaunay_2d.blood`. */

#include "BLI_delaunay_2d.hh"
#include "BLI_math_boolean.hh"

#include "PRF_profile.hh"

#include "blender_blood.h"

namespace blender::meshintersect {

using BloodPoint = blender_delaunay_CdtPoint;
static_assert(sizeof(BloodPoint) == sizeof(double2));

static int32_t orient_exact(const double *p, size_t /*num*/)
{
  return orient2d(double2(p[0], p[1]), double2(p[2], p[3]), double2(p[4], p[5]));
}

static int32_t incircle_exact(const double *p, size_t /*num*/)
{
  return incircle(
      double2(p[0], p[1]), double2(p[2], p[3]), double2(p[4], p[5]), double2(p[6], p[7]));
}

/* Called by Blood with the result. `userdata` is a `CDT_result<double> *`. */
static void store_geometry(uint64_t userdata,
                           const BloodPoint *verts,
                           size_t verts_num,
                           const int32_t (*edges)[2],
                           size_t edges_num,
                           const int32_t *face_offsets,
                           size_t face_offsets_num,
                           const int32_t *face_verts,
                           size_t /*face_verts_num*/,
                           const uint32_t (*intersected_edges)[2],
                           size_t intersected_edges_num)
{
  CDT_result<double> &result = *reinterpret_cast<CDT_result<double> *>(userdata);
  result.vert = Span(reinterpret_cast<const double2 *>(verts), int64_t(verts_num));
  result.edge = Span(reinterpret_cast<const int2 *>(edges), int64_t(edges_num));
  result.intersected_edges_orig = Span(reinterpret_cast<const int2 *>(intersected_edges),
                                       int64_t(intersected_edges_num));
  result.face = Array<Vector<int>>(int64_t(face_offsets_num) - 1);
  for (const int64_t i : result.face.index_range()) {
    result.face[i].extend(
        Span(face_verts + face_offsets[i], int64_t(face_offsets[i + 1] - face_offsets[i])));
  }
}

/* Called by Blood with the original ids of all vertices, edges or faces. */
static void store_orig(uint64_t userdata,
                       int32_t kind,
                       const int32_t *offsets,
                       size_t offsets_num,
                       const uint32_t *ids,
                       size_t /*ids_num*/)
{
  CDT_result<double> &result = *reinterpret_cast<CDT_result<double> *>(userdata);
  Array<Vector<uint32_t>> &lists = kind == 0 ? result.vert_orig :
                                   kind == 1 ? result.edge_orig :
                                               result.face_orig;
  lists = Array<Vector<uint32_t>>(int64_t(offsets_num) - 1);
  for (const int64_t i : lists.index_range()) {
    lists[i].extend(Span(ids + offsets[i], int64_t(offsets[i + 1] - offsets[i])));
  }
}

template<>
CDT_result<double> delaunay_2d_calc(const CDT_input<double> &input, CDT_output_type output_type)
{
  PRF_scope(ProfileCategory::Core);
  const Span<int> face_offsets = input.face_offsets.data();
  CDT_result<double> result;
  result.face_edge_offset = bld_delaunay_2d_calc(
      reinterpret_cast<const BloodPoint *>(input.vert.data()),
      size_t(input.vert.size()),
      reinterpret_cast<const int32_t(*)[2]>(input.edge.data()),
      size_t(input.edge.size()),
      face_offsets.data(),
      size_t(face_offsets.size()),
      input.face_vert_indices.data(),
      size_t(input.face_vert_indices.size()),
      input.epsilon,
      int32_t(input.needed_ids),
      int32_t(output_type),
      uint64_t(orient_exact),
      uint64_t(incircle_exact),
      uint64_t(&result),
      uint64_t(store_geometry),
      uint64_t(store_orig));
  return result;
}

}  // namespace blender::meshintersect

#ifdef WITH_GMP
/* The exact version is still in C++. This file also has a version for `double`, but the one above
 * already took its place. */
#  include "delaunay_2d.cc"
#endif
