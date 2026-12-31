/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `mesh_fair.blood`. Runs the linear solver. */

#include "BLI_array.hh"
#include "BLI_math_vector_types.hh"

#include "DNA_mesh_types.h"

#include "BKE_mesh.hh"
#include "BKE_mesh_fair.hh"

#include "eigen_capi.h"

#include "blender_blood.h"

namespace blender {

/* Called from Blood. */
static void matrix_add_fn(uint64_t context, int32_t row, int32_t column, double value)
{
  EIG_linear_solver_matrix_add(reinterpret_cast<LinearSolver *>(context), row, column, value);
}

/* Called from Blood. */
static void side_add_fn(uint64_t context, int32_t axis, int32_t row, double value)
{
  EIG_linear_solver_right_hand_side_add(
      reinterpret_cast<LinearSolver *>(context), axis, row, value);
}

void BKE_mesh_prefair_and_fair_verts(Mesh *mesh,
                                     MutableSpan<float3> deform_vert_positions,
                                     const bool affected_verts[],
                                     const eMeshFairingDepth depth)
{
  MutableSpan<float3> positions = mesh->vert_positions_for_write();
  if (!deform_vert_positions.is_empty()) {
    positions = deform_vert_positions;
  }

  /* The column of each vertex in the matrix. */
  Array<int> columns(mesh->verts_num, -1);
  int columns_num = 0;
  for (const int i : columns.index_range()) {
    if (affected_verts[i]) {
      columns[i] = columns_num++;
    }
  }
  /* Early return, nothing to do. */
  if (columns_num == 0 || columns_num == mesh->verts_num) {
    return;
  }

  const Span<int2> edges = mesh->edges();
  const Span<int> face_offsets = mesh->face_offsets();
  const Span<int> corner_verts = mesh->corner_verts();
  const Span<int> corner_edges = mesh->corner_edges();
  const GroupedSpan<int> vert_to_corner = mesh->vert_to_corner_map();
  const Span<int> map_offsets = vert_to_corner.offsets.data();

  /* Pre-fair with uniform weights first. */
  for (const bool use_area : {false, true}) {
    LinearSolver *context = EIG_linear_solver_new(columns_num, columns_num, 3);
    const blender_mesh_fair_Solver solver = {uint64_t(matrix_add_fn),
                                             uint64_t(side_add_fn),
                                             uint64_t(context),
                                             int(depth),
                                             use_area};
    bld_mesh_fair_matrix(&solver,
                         reinterpret_cast<const blender_vec3_V3 *>(positions.data()),
                         positions.size(),
                         reinterpret_cast<const int32_t (*)[2]>(edges.data()),
                         edges.size(),
                         face_offsets.data(),
                         face_offsets.size(),
                         corner_verts.data(),
                         corner_verts.size(),
                         corner_edges.data(),
                         corner_edges.size(),
                         map_offsets.data(),
                         map_offsets.data() ? map_offsets.size() : 0,
                         vert_to_corner.data.data(),
                         vert_to_corner.data.size(),
                         columns.data(),
                         columns.size());
    EIG_linear_solver_solve(context);
    for (const int i : columns.index_range()) {
      if (columns[i] != -1) {
        for (int axis = 0; axis < 3; axis++) {
          positions[i][axis] = EIG_linear_solver_variable_get(context, axis, columns[i]);
        }
      }
    }
    EIG_linear_solver_delete(context);
  }
}

}  // namespace blender
