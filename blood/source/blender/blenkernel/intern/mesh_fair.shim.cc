/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `mesh_fair.blood`: the mesh and the linear solver. */

#include "BKE_mesh.hh"
#include "BKE_mesh_fair.hh"

#include "DNA_mesh_types.h"

#include "eigen_capi.h"

#include "blender_blood.h"

namespace blender {

/* Same as `Entry` in Blood. */
struct BloodEntry {
  int32_t row;
  int32_t column;
  double value;
};

/* Called by Blood with the system. Replaces the right side with the solution. */
static void solve(const uint64_t /*userdata*/,
                  const BloodEntry *entries,
                  const size_t entries_num,
                  double (*rows)[3],
                  const size_t rows_num)
{
  LinearSolver *solver = EIG_linear_solver_new(int(rows_num), int(rows_num), 3);
  for (size_t i = 0; i < entries_num; i++) {
    EIG_linear_solver_matrix_add(solver, entries[i].row, entries[i].column, entries[i].value);
  }
  for (size_t i = 0; i < rows_num; i++) {
    for (int j = 0; j < 3; j++) {
      EIG_linear_solver_right_hand_side_add(solver, j, int(i), rows[i][j]);
    }
  }
  EIG_linear_solver_solve(solver);
  for (size_t i = 0; i < rows_num; i++) {
    for (int j = 0; j < 3; j++) {
      rows[i][j] = EIG_linear_solver_variable_get(solver, j, int(i));
    }
  }
  EIG_linear_solver_delete(solver);
}

/* These expand to a pointer and a size. */
#define BLOOD_SPAN(span) (span).data(), size_t((span).size())
#define BLOOD_CAST(type, span) reinterpret_cast<const type *>((span).data()), size_t((span).size())

void BKE_mesh_prefair_and_fair_verts(Mesh *mesh,
                                     MutableSpan<float3> deform_vert_positions,
                                     const bool affected_verts[],
                                     const eMeshFairingDepth depth)
{
  if (mesh->verts_num == 0) {
    return;
  }
  /* Even when only the deformed positions change, this makes sure that the mesh isn't shared. */
  MutableSpan<float3> positions = mesh->vert_positions_for_write();
  if (!deform_vert_positions.is_empty()) {
    positions = deform_vert_positions;
  }
  /* Without faces, the offsets have no pointer but a size of 1, which Blood doesn't allow. */
  const Span<int> faces = mesh->faces_num == 0 ? Span<int>() : mesh->face_offsets();
  const GroupedSpan<int> vert_corners = mesh->vert_to_corner_map();
  bld_mesh_fair_verts(reinterpret_cast<const uint8_t *>(affected_verts),
                      size_t(mesh->verts_num),
                      int(depth),
                      BLOOD_CAST(blender_mesh_fair_Edge, mesh->edges()),
                      BLOOD_SPAN(faces),
                      BLOOD_SPAN(mesh->corner_verts()),
                      BLOOD_SPAN(mesh->corner_edges()),
                      BLOOD_SPAN(vert_corners.offsets.data()),
                      BLOOD_SPAN(vert_corners.data),
                      uint64_t(solve),
                      0,
                      reinterpret_cast<blender_vec3_V3 *>(positions.data()),
                      size_t(positions.size()));
}

}  // namespace blender
