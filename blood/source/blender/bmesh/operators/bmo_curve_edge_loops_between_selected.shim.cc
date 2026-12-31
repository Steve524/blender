/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `bmo_curve_edge_loops_between_selected.blood`: finding the edge loops. */

#include "BLI_math_vector.hh"
#include "BLI_math_vector_c.hh"

#include "BLI_set.hh"
#include "BLI_vector.hh"

#include "../../../../../source/blender/bmesh/intern/bmesh_operators_private.hh" /* own include */
#include "bmesh.hh"

#include "blender_blood.h"
#include "edge_loop_spline.hh"

namespace blender {

constexpr float CURVE_EPSILON = 1e-8f;

/**
 * A chain of vertices collected from a walk along connected edges.
 */
struct CurveChainData {
  /** Ordered vertices along the chain path. */
  Vector<BMVert *> verts;
  /** True if the path forms a closed chain. */
  bool is_closed = false;
};

/**
 * Starts at a specific edge and walks continuously in one direction along quad or wire edges
 * until it loops back into itself in a circle or hits the end of the edge loop.
 */
static void traverse_edge_loop(BMVert *v_start,
                               BMEdge *e_start,
                               Set<BMEdge *> &visited_edges,
                               Vector<BMVert *> &r_loop,
                               bool &r_circular)
{
  BMVert *v_curr = v_start;
  BMEdge *e_curr = e_start;

  visited_edges.add(e_curr);

  while (true) {
    BMVert *v_next = BM_edge_other_vert(e_curr, v_curr);
    r_loop.append(v_next);

    if (v_next == v_start) {
      r_circular = true;
      r_loop.pop_last();
      break;
    }

    /* Never step between wire & face edges. */
    const bool is_wire = BM_edge_is_wire(e_curr);
    int edge_count = 0;
    BMIter iter;
    BMEdge *e;
    BMEdge *e_next = nullptr;

    BM_ITER_ELEM (e, &iter, v_next, BM_EDGES_OF_VERT) {
      if (BM_edge_is_wire(e) != is_wire) {
        continue;
      }
      if (!BM_elem_flag_test(e, BM_ELEM_HIDDEN)) {
        edge_count++;
      }
    }

    if (is_wire) {
      /* Stop at the end of a wire chain or where it branches. */
      if (edge_count != 2) {
        break;
      }
    }
    else {
      /* Stop at poles & corners, where the loop has no single continuation. */
      if (edge_count < 3 || edge_count > 4) {
        break;
      }
    }
    BM_ITER_ELEM (e, &iter, v_next, BM_EDGES_OF_VERT) {
      if (BM_edge_is_wire(e) != is_wire) {
        continue;
      }
      if (e == e_curr || BM_elem_flag_test(e, BM_ELEM_HIDDEN) || visited_edges.contains(e)) {
        continue;
      }

      if (!BM_edge_share_quad_check(e_curr, e)) {
        e_next = e;
        break;
      }
    }

    if (!e_next) {
      break;
    }
    e_curr = e_next;
    v_curr = v_next;
    visited_edges.add(e_curr);
  }
}

/**
 * Runs `traverse_edge_loop` in both forward and backward direction from a specific
 * edge and combines them into CurveChainData.
 */
static CurveChainData build_curve_chain_from_edge(BMEdge *e_start, Set<BMEdge *> &visited_edges)
{
  CurveChainData chain;
  chain.is_closed = false;

  Vector<BMVert *> forward_trace;
  bool is_forward_circular = false;
  traverse_edge_loop(e_start->v1, e_start, visited_edges, forward_trace, is_forward_circular);

  if (is_forward_circular) {
    chain.is_closed = true;
    chain.verts.append(e_start->v1);
    chain.verts.extend(forward_trace);
  }
  else {
    Vector<BMVert *> backward_trace;
    bool is_backward_circular = false;
    traverse_edge_loop(e_start->v2, e_start, visited_edges, backward_trace, is_backward_circular);

    std::ranges::reverse(backward_trace);
    chain.verts.extend(backward_trace);
    chain.verts.extend(forward_trace);
  }

  return chain;
}

static void get_perpendicular_chains(const CurveChainData &chain,
                                     Vector<CurveChainData> &r_chains,
                                     Set<BMEdge *> &visited_edges)
{
  for (BMVert *vert : chain.verts) {
    BMIter iter;
    BMEdge *e;
    BM_ITER_ELEM (e, &iter, vert, BM_EDGES_OF_VERT) {
      if (BM_elem_flag_test(e, BM_ELEM_HIDDEN) || visited_edges.contains(e)) {
        continue;
      }
      CurveChainData perp_chain = build_curve_chain_from_edge(e, visited_edges);
      r_chains.append(std::move(perp_chain));
    }
  }
}

static void calc_curve_input_chains_from_bm(BMesh *bm, Vector<CurveChainData> &r_chains)
{
  Vector<BMVert *> tag_verts;
  BMIter iter;
  BMVert *v;
  BM_ITER_MESH (v, &iter, bm, BM_VERTS_OF_MESH) {
    if (BM_elem_flag_test(v, BM_ELEM_TAG)) {
      tag_verts.append(v);
    }
  }

  Set<BMEdge *> visited_edges;

  for (BMVert *v_start : tag_verts) {
    BMIter v_edge_iter;
    BMEdge *e_start;
    BM_ITER_ELEM (e_start, &v_edge_iter, v_start, BM_EDGES_OF_VERT) {
      if (BM_elem_flag_test(e_start, BM_ELEM_HIDDEN)) {
        continue;
      }
      if (visited_edges.contains(e_start)) {
        continue;
      }

      CurveChainData chain = build_curve_chain_from_edge(e_start, visited_edges);

      if (chain.verts.size() < 3) {
        continue;
      }

      int tag_count = 0;
      for (BMVert *v_chain : chain.verts) {
        if (BM_elem_flag_test(v_chain, BM_ELEM_TAG)) {
          tag_count++;
        }
      }

      /* If a whole edge loop is tagged, all edge loops perpendicular to it are operated on,
       * with the tagged edge loop being used as control points.  */
      if (tag_count == chain.verts.size()) {
        get_perpendicular_chains(chain, r_chains, visited_edges);
      }
      else if (tag_count >= 1) {
        r_chains.append(std::move(chain));
      }
    }
  }
}

static Array<uint8_t> find_selected(const Span<BMVert *> verts)
{
  Array<uint8_t> is_selected(verts.size());
  for (const int i : verts.index_range()) {
    is_selected[i] = BM_elem_flag_test(verts[i], BM_ELEM_TAG) ? 1 : 0;
  }
  return is_selected;
}

/**
 * Trims the chains to the range between their selected vertices.
 */
static void trim_chains_to_boundaries(Vector<CurveChainData> &chains)
{
  for (CurveChainData &chain : chains) {
    const Array<uint8_t> is_selected = find_selected(chain.verts);
    blender_curve_edge_loops_Part part = {};
    bld_bmo_curve_edge_loops_trim(
        is_selected.data(), size_t(is_selected.size()), chain.is_closed, &part);
    Vector<BMVert *> trimmed(part.size);
    for (const int i : trimmed.index_range()) {
      trimmed[i] = chain.verts[(part.first + i) % chain.verts.size()];
    }
    chain.verts = std::move(trimmed);
    chain.is_closed = false;
    BLI_assert(!chain.verts.is_empty());
  }
}

static void execute_curve_chain(const CurveChainData &chain,
                                const blender_curve_edge_loops_Settings &settings)
{
  const Span<BMVert *> verts = chain.verts;
  const Array<uint8_t> is_selected = find_selected(verts);
  Array<uint8_t> is_wire(verts.size(), uint8_t(0));
  Array<float3> normals(verts.size());
  Array<float3> positions(verts.size());
  for (const int i : verts.index_range()) {
    positions[i] = float3(verts[i]->co);
    normals[i] = float3(verts[i]->no);
    if (settings.clamp != 0) {
      is_wire[i] = BM_vert_is_wire(verts[i]) ? 1 : 0;
    }
  }
  const size_t num = size_t(verts.size());
  bld_bmo_curve_edge_loops_curve(is_selected.data(),
                                 num,
                                 is_wire.data(),
                                 num,
                                 reinterpret_cast<const blender_vec3_V3 *>(normals.data()),
                                 num,
                                 chain.is_closed,
                                 &settings,
                                 uint64_t(blood::sample_at_lengths),
                                 reinterpret_cast<blender_vec3_V3 *>(positions.data()),
                                 num);
  for (const int i : verts.index_range()) {
    copy_v3_v3(verts[i]->co, positions[i]);
  }
}

void bmo_curve_edge_loops_between_selected_exec(BMesh *bm, BMOperator *op)
{
  const float factor = BMO_slot_float_get(op->slots_in, "factor");
  const CurveClampElevation clamp_elevation = static_cast<CurveClampElevation>(
      BMO_slot_int_get(op->slots_in, "clamp_elevation"));
  const bool extend_loop = BMO_slot_bool_get(op->slots_in, "extend_loop");
  const bool regular = BMO_slot_bool_get(op->slots_in, "regular");
  const bool lock_x = BMO_slot_bool_get(op->slots_in, "lock_x");
  const bool lock_y = BMO_slot_bool_get(op->slots_in, "lock_y");
  const bool lock_z = BMO_slot_bool_get(op->slots_in, "lock_z");
  const CurveInterpolation interpolation = static_cast<CurveInterpolation>(
      BMO_slot_int_get(op->slots_in, "interpolation"));

  BMO_slot_buffer_hflag_enable(bm, op->slots_in, "geom", BM_VERT, BM_ELEM_TAG, false);

  Vector<CurveChainData> chains;
  calc_curve_input_chains_from_bm(bm, chains);

  if (!extend_loop) {
    trim_chains_to_boundaries(chains);
  }

  blender_curve_edge_loops_Settings settings = {};
  settings.factor = factor;
  settings.clamp = clamp_elevation == CURVE_CLAMP_ELEVATION_RAISE ? 1 :
                   clamp_elevation == CURVE_CLAMP_ELEVATION_LOWER ? -1 :
                                                                    0;
  settings.is_linear = interpolation == CURVE_INTERP_LINEAR ? 1 : 0;
  settings.is_regular = regular ? 1 : 0;
  settings.lock[0] = lock_x ? 1 : 0;
  settings.lock[1] = lock_y ? 1 : 0;
  settings.lock[2] = lock_z ? 1 : 0;
  for (const CurveChainData &chain : chains) {
    execute_curve_chain(chain, settings);
  }
}

}  // namespace blender
