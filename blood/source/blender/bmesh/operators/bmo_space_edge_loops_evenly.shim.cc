/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `bmo_space_edge_loops_evenly.blood`: finds the chains of vertices, and moves them.
 */

#include "BLI_array.hh"
#include "BLI_length_parameterize.hh"
#include "BLI_listbase.hh"
#include "BLI_math_solvers.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_vector.hh"

#include "bmesh.hh"
#include "intern/bmesh_operators_private.hh" /* own include */

#include "blender_blood.h"

namespace blender {

using BloodVec = blender_vec3_V3;

/** Used as a threshold to decide if all vertices are at the same position. */
constexpr float DUPLICATE_POSITION_THRESHOLD = 1e-6f;

/**
 * A chain of vertices collected from a walk along connected edges.
 */
struct SpaceChainData {
  /** Ordered vertices from one end of the chain to the other. */
  Vector<BMVert *> verts;
  /** True if the path forms a closed ring. */
  bool is_closed = false;
};

/**
 * Build vertex chains from selected edges.
 */
static void get_space_input_chains(BMesh *bm, Vector<SpaceChainData> &r_chains)
{
  ListBaseT<BMEdgeLoopStore> eloops = {nullptr};
  const BMEdgeLoopFind_Params params = {
      .use_vert_junction = true,
  };
  BM_mesh_edgeloops_find(
      bm, &eloops, [](BMEdge *e) { return BM_elem_flag_test(e, BM_ELEM_TAG); }, &params);

  for (BMEdgeLoopStore &el_store : eloops) {
    SpaceChainData chain;
    chain.is_closed = BM_edgeloop_is_closed(&el_store);
    for (LinkData &node : *BM_edgeloop_verts_get(&el_store)) {
      chain.verts.append(static_cast<BMVert *>(node.data));
    }

    /* Skip chains where all vertices are at the same location. */
    bool all_duplicate = true;
    for (const int i : chain.verts.index_range().drop_back(1)) {
      if (math::distance_squared(float3(chain.verts[i]->co), float3(chain.verts[i + 1]->co)) >
          math::square(DUPLICATE_POSITION_THRESHOLD))
      {
        all_duplicate = false;
        break;
      }
    }

    if (!all_duplicate) {
      r_chains.append(std::move(chain));
    }
  }

  BM_mesh_edgeloops_free(&eloops);
}

/** Evaluates a natural cubic spline through the points. */
static void sample_cubic(const Span<float3> points,
                         const Span<float> knots,
                         const Span<int> segments,
                         const Span<float> factors,
                         MutableSpan<float3> result)
{
  const int num = points.size();
  const bool is_closed = knots.size() > num;
  const int count = is_closed ? num : num - 2;
  Array<float> lower(count), diagonal(count), upper(count), rhs(count * 3);
  bld_space_edge_loops_equations(reinterpret_cast<const BloodVec *>(points.data()),
                                 num,
                                 knots.data(),
                                 knots.size(),
                                 lower.data(),
                                 count,
                                 diagonal.data(),
                                 count,
                                 upper.data(),
                                 count,
                                 rhs.data(),
                                 rhs.size());
  Array<float> second(num * 3, 0.0f);
  for (int axis = 0; axis < 3; axis++) {
    const float *d = rhs.data() + axis * count;
    float *x = second.data() + axis * num;
    if (is_closed) {
      BLI_tridiagonal_solve_cyclic(lower.data(), diagonal.data(), upper.data(), d, x, count);
    }
    else {
      BLI_tridiagonal_solve(lower.data(), diagonal.data(), upper.data(), d, x + 1, count);
    }
  }
  bld_space_edge_loops_cubic(reinterpret_cast<const BloodVec *>(points.data()),
                             num,
                             knots.data(),
                             knots.size(),
                             second.data(),
                             second.size(),
                             segments.data(),
                             num,
                             factors.data(),
                             num,
                             reinterpret_cast<BloodVec *>(result.data()),
                             num);
}

void bmo_space_edge_loops_evenly_exec(BMesh *bm, BMOperator *op)
{
  const float factor = BMO_slot_float_get(op->slots_in, "factor");
  const SpaceInterpolationMethod interpolation = static_cast<SpaceInterpolationMethod>(
      BMO_slot_int_get(op->slots_in, "interpolation"));
  const int lock[3] = {BMO_slot_bool_get(op->slots_in, "lock_x"),
                       BMO_slot_bool_get(op->slots_in, "lock_y"),
                       BMO_slot_bool_get(op->slots_in, "lock_z")};

  BM_mesh_elem_hflag_disable_all(bm, BM_EDGE, BM_ELEM_TAG, false);
  BMO_slot_buffer_hflag_enable(bm, op->slots_in, "geom", BM_EDGE, BM_ELEM_TAG, false);

  Vector<SpaceChainData> chains;
  get_space_input_chains(bm, chains);

  for (const SpaceChainData &chain : chains) {
    const int num = chain.verts.size();
    Array<float3> points(num);
    for (const int i : points.index_range()) {
      points[i] = float3(chain.verts[i]->co);
    }
    BloodVec *points_ptr = reinterpret_cast<BloodVec *>(points.data());

    Array<float> knots(num + (chain.is_closed ? 1 : 0));
    Array<int> segments(num);
    Array<float> factors(num);
    bld_space_edge_loops_measure(points_ptr, num, knots.data(), knots.size());
    length_parameterize::sample_uniform(
        knots.as_span().drop_front(1), !chain.is_closed, segments, factors);

    Array<float3> result(num);
    BloodVec *result_ptr = reinterpret_cast<BloodVec *>(result.data());
    if (interpolation == SPACE_EDGE_LOOPS_EVENLY_INTERP_LINEAR) {
      bld_space_edge_loops_linear(
          points_ptr, num, segments.data(), num, factors.data(), num, result_ptr, num);
    }
    else {
      sample_cubic(points, knots, segments, factors, result);
    }
    bld_space_edge_loops_blend(result_ptr, num, chain.is_closed, lock, 3, factor, points_ptr, num);
    for (const int i : points.index_range()) {
      copy_v3_v3(chain.verts[i]->co, points[i]);
    }
  }
}

}  // namespace blender
