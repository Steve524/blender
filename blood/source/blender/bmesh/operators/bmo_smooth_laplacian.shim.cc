/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `bmo_smooth_laplacian.blood`. Copies the mesh to arrays and runs the linear solver. */

#include "BLI_array.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_vector.hh"

#include "eigen_capi.h"

#include "bmesh.hh"

#include "intern/bmesh_operators_private.hh" /* own include */

#include "blender_blood.h"

namespace blender {

using BloodVec = blender_vec3_V3;
using BloodEdge = blender_bmo_smooth_laplacian_Edge;

static BloodVec *ptr(MutableSpan<float3> v)
{
  return reinterpret_cast<BloodVec *>(v.data());
}

/* Called from Blood. */
static void matrix_add_fn(uint64_t context, int32_t row, int32_t column, double value)
{
  EIG_linear_solver_matrix_add(reinterpret_cast<LinearSolver *>(context), row, column, value);
}

void bmo_smooth_laplacian_vert_exec(BMesh *bm, BMOperator *op)
{
  if (bm->totface == 0) {
    return;
  }
  BM_mesh_elem_index_ensure(bm, BM_VERT);
  const bool use_x = BMO_slot_bool_get(op->slots_in, "use_x");
  const bool use_y = BMO_slot_bool_get(op->slots_in, "use_y");
  const bool use_z = BMO_slot_bool_get(op->slots_in, "use_z");
  const bool preserve_volume = BMO_slot_bool_get(op->slots_in, "preserve_volume");

  BMIter iter;
  BMVert *v;
  BMEdge *e;
  BMFace *f;
  int i;

  Array<float3> coords(bm->totvert);
  BM_ITER_MESH_INDEX (v, &iter, bm, BM_VERTS_OF_MESH, i) {
    copy_v3_v3(coords[i], v->co);
  }
  Array<BloodEdge> edges(bm->totedge);
  BM_ITER_MESH_INDEX (e, &iter, bm, BM_EDGES_OF_MESH, i) {
    edges[i] = {BM_elem_index_get(e->v1),
                BM_elem_index_get(e->v2),
                BM_edge_is_boundary(e),
                BM_elem_flag_test(e, BM_ELEM_SELECT) != 0};
  }
  Array<int> offsets(bm->totface + 1);
  Array<uint8_t> selected(bm->totface);
  Array<int> corner_verts(bm->totloop);
  int corner = 0;
  BM_ITER_MESH_INDEX (f, &iter, bm, BM_FACES_OF_MESH, i) {
    offsets[i] = corner;
    selected[i] = BM_elem_flag_test(f, BM_ELEM_SELECT) != 0;
    const BMLoop *l_first = BM_FACE_FIRST_LOOP(f);
    const BMLoop *l_iter = l_first;
    do {
      corner_verts[corner++] = BM_elem_index_get(l_iter->v);
    } while ((l_iter = l_iter->next) != l_first);
  }
  offsets.last() = corner;

  Vector<int> verts;
  BMOIter siter;
  LinearSolver *context = EIG_linear_least_squares_solver_new(bm->totvert, bm->totvert, 3);
  for (const int vert : coords.index_range()) {
    EIG_linear_solver_variable_lock(context, vert);
  }
  BMO_ITER (v, &siter, op->slots_in, "verts", BM_VERT) {
    const int vert = BM_elem_index_get(v);
    verts.append(vert);
    EIG_linear_solver_variable_unlock(context, vert);
    for (int axis = 0; axis < 3; axis++) {
      EIG_linear_solver_variable_set(context, axis, vert, v->co[axis]);
    }
  }
  for (const int vert : verts) {
    for (int axis = 0; axis < 3; axis++) {
      EIG_linear_solver_right_hand_side_add(context, axis, vert, coords[vert][axis]);
    }
  }

  /* Vertices with a zero area or length. */
  Array<uint8_t> zero(bm->totvert, 0);
  const blender_bmo_smooth_laplacian_Solver solver = {
      uint64_t(matrix_add_fn),
      uint64_t(context),
      BMO_slot_float_get(op->slots_in, "lambda_factor"),
      BMO_slot_float_get(op->slots_in, "lambda_border")};
  bld_bmo_smooth_laplacian_matrix(&solver,
                                  ptr(coords),
                                  coords.size(),
                                  verts.data(),
                                  verts.size(),
                                  edges.data(),
                                  edges.size(),
                                  offsets.data(),
                                  offsets.size(),
                                  selected.data(),
                                  selected.size(),
                                  corner_verts.data(),
                                  corner_verts.size(),
                                  zero.data(),
                                  zero.size());

  if (EIG_linear_solver_solve(context)) {
    Array<float3> solution(coords.size());
    for (const int vert : solution.index_range()) {
      for (int axis = 0; axis < 3; axis++) {
        solution[vert][axis] = EIG_linear_solver_variable_get(context, axis, vert);
      }
    }
    const auto copy_to_mesh = [&]() {
      BMO_ITER (v, &siter, op->slots_in, "verts", BM_VERT) {
        copy_v3_v3(v->co, coords[BM_elem_index_get(v)]);
      }
    };
    const float volume_old = preserve_volume ? BM_mesh_calc_volume(bm, false) : 0.0f;
    bld_bmo_smooth_laplacian_apply(ptr(solution),
                                   solution.size(),
                                   verts.data(),
                                   verts.size(),
                                   edges.data(),
                                   edges.size(),
                                   use_x,
                                   use_y,
                                   use_z,
                                   zero.data(),
                                   zero.size(),
                                   ptr(coords),
                                   coords.size());
    copy_to_mesh();
    if (preserve_volume) {
      bld_bmo_smooth_laplacian_restore_volume(volume_old,
                                              BM_mesh_calc_volume(bm, false),
                                              verts.data(),
                                              verts.size(),
                                              use_x,
                                              use_y,
                                              use_z,
                                              ptr(coords),
                                              coords.size());
      copy_to_mesh();
    }
  }
  EIG_linear_solver_delete(context);
}

}  // namespace blender
