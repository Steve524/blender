/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `bmo_relax_edge_loops.blood`: finding the edge loops. */

#include "BLI_math_vector.hh"
#include "BLI_math_vector_c.hh"

#include "BLI_listbase.hh"
#include "BLI_vector.hh"
#include <array>

#include "../../../../../source/blender/bmesh/intern/bmesh_operators_private.hh" /* own include */
#include "bmesh.hh"

#include "blender_blood.h"
#include "edge_loop_spline.hh"

namespace blender {

/**
 * A chain of vertices collected from a walk along connected edges.
 */
struct RelaxChainData {
  /** Ordered vertices along the chain path. */
  Vector<BMVert *> verts;
  /** True if the path forms a closed chain. */
  bool is_closed = false;
};

static void get_relax_input_chains(BMesh *bm, Vector<RelaxChainData> &r_chains)
{
  ListBaseT<BMEdgeLoopStore> eloops = {nullptr};
  const BMEdgeLoopFind_Params params = {
      .use_vert_junction = true,
  };
  BM_mesh_edgeloops_find(
      bm, &eloops, [](BMEdge *e) { return BM_elem_flag_test(e, BM_ELEM_TAG); }, &params);

  for (BMEdgeLoopStore &el_store : eloops) {
    RelaxChainData chain;
    chain.is_closed = BM_edgeloop_is_closed(&el_store);
    for (LinkData &node : *BM_edgeloop_verts_get(&el_store)) {
      chain.verts.append(static_cast<BMVert *>(node.data));
    }
    if (chain.verts.size() >= 3) {
      r_chains.append(std::move(chain));
    }
  }

  BM_mesh_edgeloops_free(&eloops);
}

void bmo_relax_edge_loops_exec(BMesh *bm, BMOperator *op)
{
  const int iterations = BMO_slot_int_get(op->slots_in, "iterations");
  const int interpolation = BMO_slot_int_get(op->slots_in, "interpolation");
  const bool even_spacing = BMO_slot_bool_get(op->slots_in, "even_spacing");

  BM_mesh_elem_hflag_disable_all(bm, BM_EDGE, BM_ELEM_TAG, false);
  BMO_slot_buffer_hflag_enable(bm, op->slots_in, "geom", BM_EDGE, BM_ELEM_TAG, false);

  Vector<RelaxChainData> chains;
  get_relax_input_chains(bm, chains);

  for (const RelaxChainData &chain : chains) {
    Array<float3> positions(chain.verts.size());
    for (const int i : positions.index_range()) {
      positions[i] = float3(chain.verts[i]->co);
    }
    bld_bmo_relax_edge_loops(iterations,
                             chain.is_closed,
                             interpolation == RELAX_EDGE_LOOPS_INTERP_LINEAR,
                             even_spacing,
                             uint64_t(blood::sample_at_lengths),
                             reinterpret_cast<blender_vec3_V3 *>(positions.data()),
                             size_t(positions.size()));
    for (const int i : positions.index_range()) {
      copy_v3_v3(chain.verts[i]->co, positions[i]);
    }
  }
}

}  // namespace blender
