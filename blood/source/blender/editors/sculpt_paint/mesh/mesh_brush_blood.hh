/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `mesh_brush_common.blood`, for the shims of the brushes.
 *
 * This finds the nodes, runs them in parallel, and gets the data of their vertices out of the
 * three types of geometry. Blood gets plain arrays with the vertices of one node. */

#pragma once

#include "DNA_brush_types.h"
#include "DNA_mesh_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"

#include "BKE_brush.hh"
#include "BKE_kelvinlet.h"
#include "BKE_mesh.hh"
#include "BKE_object_types.hh"
#include "BKE_paint.hh"
#include "BKE_paint_bvh.hh"
#include "BKE_paint_types.hh"
#include "BKE_subdiv_ccg.hh"

#include "BLI_enumerable_thread_specific.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"

#include "editors/sculpt_paint/mesh/mesh_brush_common.hh"
#include "editors/sculpt_paint/mesh/sculpt_automask.hh"
#include "editors/sculpt_paint/mesh/sculpt_intern.hh"

#include "bmesh.hh"

#include "blender_blood.h"

namespace blender::ed::sculpt_paint::blood {

inline const blender_geom_V3 *to_blood(const Span<float3> span)
{
  return reinterpret_cast<const blender_geom_V3 *>(span.data());
}
inline blender_geom_V3 *to_blood(const MutableSpan<float3> span)
{
  return reinterpret_cast<blender_geom_V3 *>(span.data());
}
inline blender_geom_V3 *to_blood(Vector<float3> &vector)
{
  return to_blood(vector.as_mutable_span());
}
inline const uint32_t *to_blood(const Span<int> span)
{
  return reinterpret_cast<const uint32_t *>(span.data());
}
inline blender_geom_V3 to_blood(const float3 &v)
{
  return {v.x, v.y, v.z};
}
inline blender_sculpt_M4 to_blood(const float4x4 &mat)
{
  blender_sculpt_M4 result = {};
  static_assert(sizeof(result) == sizeof(mat));
  memcpy(&result, &mat, sizeof(result));
  return result;
}

inline blender_sculpt_Falloff falloff_get(const StrokeCache &cache,
                                          const Brush &brush,
                                          const float4x4 &tip_mat)
{
  blender_sculpt_Falloff result = {};
  result.location = to_blood(cache.location_symm);
  result.view_normal = to_blood(cache.view_normal_symm);
  result.tip_mat = to_blood(tip_mat);
  result.radius = cache.radius;
  result.hardness = cache.hardness;
  result.roundness = brush.tip_roundness;
  result.curve = brush.curve_distance_falloff_preset;
  result.use_square_tip = BKE_brush_has_cube_tip(&brush, PaintMode::Sculpt);
  result.use_tube = brush.falloff_shape == PAINT_FALLOFF_SHAPE_TUBE;
  result.use_front_face = (brush.flag & BRUSH_FRONTFACE) != 0;
  return result;
}

inline blender_sculpt_Limits limits_get(const Sculpt &sd, const StrokeCache &cache)
{
  blender_sculpt_Limits result = {};
  result.mirror = to_blood(cache.mirror_modifier_clip.mat);
  result.mirror_inverse = to_blood(cache.mirror_modifier_clip.mat_inv);
  result.tolerance = to_blood(cache.mirror_modifier_clip.tolerance);
  for (const int axis : IndexRange(3)) {
    if (sd.flags & (SCULPT_LOCK_X << axis)) {
      result.lock |= 1u << axis;
    }
    /* `StrokeFlags::ClipX`, which is private to `sculpt.cc`. */
    if (cache.mirror_modifier_clip.flag & (1 << axis)) {
      result.clip |= 1u << axis;
    }
  }
  return result;
}

inline blender_kelvinlet_Params to_blood(const KelvinletParams &params)
{
  return {params.a,
          params.b,
          params.c,
          params.f,
          params.radius_scaled[0],
          params.radius_scaled[1],
          params.radius_scaled[2]};
}

struct LocalData {
  Vector<float3> positions;
  Vector<float3> normals;
  Vector<float3> orig_positions;
  Vector<float3> orig_normals;
  Vector<float3> local_positions;
  Vector<float> factors;
  Vector<float> distances;
  Vector<float> masks;
  Vector<float> displacement;
  Vector<int> neighbor_offsets;
  Vector<int> neighbor_data;
  Vector<float3> translations;
};

struct NodeNormals {
  Span<float3> normals;
  /** Index into the normals for each vertex. Empty if there is one for each vertex. */
  Span<int> verts;
};

/* Fill in the positions, and factors from hide status and mask. */

inline void gather_mesh(const MeshAttributeData &attribute_data,
                        const Span<float3> vert_positions,
                        const Span<int> verts,
                        LocalData &tls)
{
  tls.positions.resize(verts.size());
  tls.factors.resize(verts.size());
  const Span<bool> hide_vert = attribute_data.hide_vert;
  const Span<float> mask = attribute_data.mask;
  bld_mesh_brush_common_gather(reinterpret_cast<const uint8_t *>(hide_vert.data()),
                               hide_vert.size(),
                               mask.data(),
                               mask.size(),
                               to_blood(vert_positions),
                               vert_positions.size(),
                               to_blood(verts),
                               verts.size(),
                               to_blood(tls.positions),
                               verts.size(),
                               tls.factors.data(),
                               verts.size());
}

inline void gather_grids(const SubdivCCG &subdiv_ccg, const Span<int> grids, LocalData &tls)
{
  gather_grids_positions(subdiv_ccg, grids, tls.positions);
  tls.factors.resize(tls.positions.size());
  fill_factor_from_hide_and_mask(subdiv_ccg, grids, tls.factors);
  tls.normals.resize(tls.positions.size());
  gather_grids_normals(subdiv_ccg, grids, tls.normals);
}

inline void gather_bmesh(const BMesh &bm, const Set<BMVert *, 0> &verts, LocalData &tls)
{
  gather_bmesh_positions(verts, tls.positions);
  tls.factors.resize(verts.size());
  fill_factor_from_hide_and_mask(bm, verts, tls.factors);
  tls.normals.resize(verts.size());
  gather_bmesh_normals(verts, tls.normals);
}

/** `gather_mesh` and the other two, for a node. */
inline void gather_node(const Object &object, const bke::pbvh::GridsNode &node, LocalData &tls)
{
  gather_grids(*object.runtime->sculpt_session->subdiv_ccg, node.grids(), tls);
}
inline void gather_node(const Object &object, bke::pbvh::BMeshNode &node, LocalData &tls)
{
  gather_bmesh(*object.runtime->sculpt_session->bm, BKE_pbvh_bmesh_node_unique_verts(&node), tls);
}

inline void apply_node(const Object &object, const bke::pbvh::GridsNode &node, LocalData &tls)
{
  apply_translations(tls.translations, node.grids(), *object.runtime->sculpt_session->subdiv_ccg);
}
inline void apply_node(const Object & /*object*/, bke::pbvh::BMeshNode &node, LocalData &tls)
{
  apply_translations(tls.translations, BKE_pbvh_bmesh_node_unique_verts(&node));
}

/* Part of the factors that brushes with their own falloff need too. */

inline void apply_custom_curve(const Brush &brush,
                               const float radius,
                               const Span<float> distances,
                               const MutableSpan<float> factors)
{
  if (eBrushCurvePreset(brush.curve_distance_falloff_preset) == BRUSH_CURVE_CUSTOM) {
    BKE_brush_calc_curve_factors(
        BRUSH_CURVE_CUSTOM, brush.curve_distance_falloff, distances, radius, factors);
  }
}

inline void automask_node(const Depsgraph &depsgraph,
                          const Object &object,
                          const bke::pbvh::MeshNode &node,
                          const MutableSpan<float> factors)
{
  auto_mask::calc_vert_factors(depsgraph,
                               object,
                               object.runtime->sculpt_session->cache->automasking.get(),
                               node,
                               node.verts(),
                               factors);
}
inline void automask_node(const Depsgraph &depsgraph,
                          const Object &object,
                          const bke::pbvh::GridsNode &node,
                          const MutableSpan<float> factors)
{
  auto_mask::calc_grids_factors(depsgraph,
                                object,
                                object.runtime->sculpt_session->cache->automasking.get(),
                                node,
                                node.grids(),
                                factors);
}
inline void automask_node(const Depsgraph &depsgraph,
                          const Object &object,
                          bke::pbvh::BMeshNode &node,
                          const MutableSpan<float> factors)
{
  auto_mask::calc_vert_factors(depsgraph,
                               object,
                               object.runtime->sculpt_session->cache->automasking.get(),
                               node,
                               BKE_pbvh_bmesh_node_unique_verts(&node),
                               factors);
}

/** Like `calc_factors_common_mesh` and all of its variants. */
template<typename NodeT>
inline void calc_factors(const Depsgraph &depsgraph,
                         const Object &object,
                         const Brush &brush,
                         const blender_sculpt_Falloff &falloff,
                         const Span<float3> falloff_positions,
                         const Span<float3> positions,
                         const NodeNormals &normals,
                         NodeT &node,
                         LocalData &tls)
{
  const SculptSession &ss = *object.runtime->sculpt_session;
  const MutableSpan<float> factors = tls.factors;
  tls.distances.resize(factors.size());
  filter_region_clip_factors(ss, positions, factors);
  bld_mesh_brush_common_factors(&falloff,
                                to_blood(falloff_positions),
                                falloff_positions.size(),
                                to_blood(normals.normals),
                                normals.normals.size(),
                                to_blood(normals.verts),
                                normals.verts.size(),
                                factors.data(),
                                factors.size(),
                                tls.distances.data(),
                                tls.distances.size());
  apply_custom_curve(
      brush, falloff.use_square_tip ? 1.0f : falloff.radius, tls.distances, factors);
  automask_node(depsgraph, object, node, factors);
  calc_brush_texture_factors(PaintMode::Sculpt, ss, brush, positions, factors);
}

/** Runs `fn(node_index, tls)` for all nodes, and updates their bounds. */
template<typename MeshFn, typename GridsFn, typename BMeshFn>
inline void foreach_node(const Depsgraph &depsgraph,
                         Object &object,
                         const IndexMask &node_mask,
                         const MeshFn &mesh_fn,
                         const GridsFn &grids_fn,
                         const BMeshFn &bmesh_fn)
{
  bke::pbvh::Tree &pbvh = *bke::object::pbvh_get(object);
  threading::EnumerableThreadSpecific<LocalData> all_tls;
  switch (pbvh.type()) {
    case bke::pbvh::Type::Mesh: {
      const Mesh &mesh = *id_cast<Mesh *>(object.data);
      const MeshAttributeData attribute_data(mesh);
      const PositionDeformData position_data(depsgraph, object);
      const Span<float3> vert_normals = bke::pbvh::vert_normals_eval(depsgraph, object);
      MutableSpan<bke::pbvh::MeshNode> nodes = pbvh.nodes<bke::pbvh::MeshNode>();
      node_mask.foreach_index(
          [&](const int i) {
            LocalData &tls = all_tls.local();
            gather_mesh(attribute_data, position_data.eval, nodes[i].verts(), tls);
            tls.translations.resize(tls.positions.size());
            mesh_fn(nodes[i], NodeNormals{vert_normals, nodes[i].verts()}, attribute_data, tls);
            position_data.deform(tls.translations, nodes[i].verts());
            bke::pbvh::update_node_bounds_mesh(position_data.eval, nodes[i]);
          },
          exec_mode::grain_size(1));
      break;
    }
    case bke::pbvh::Type::Grids: {
      SubdivCCG &subdiv_ccg = *object.runtime->sculpt_session->subdiv_ccg;
      const MutableSpan<float3> positions = subdiv_ccg.positions;
      MutableSpan<bke::pbvh::GridsNode> nodes = pbvh.nodes<bke::pbvh::GridsNode>();
      node_mask.foreach_index(
          [&](const int i) {
            LocalData &tls = all_tls.local();
            gather_node(object, nodes[i], tls);
            tls.translations.resize(tls.positions.size());
            grids_fn(nodes[i], NodeNormals{tls.normals, {}}, tls);
            apply_node(object, nodes[i], tls);
            bke::pbvh::update_node_bounds_grids(subdiv_ccg.grid_area, positions, nodes[i]);
          },
          exec_mode::grain_size(1));
      break;
    }
    case bke::pbvh::Type::BMesh: {
      MutableSpan<bke::pbvh::BMeshNode> nodes = pbvh.nodes<bke::pbvh::BMeshNode>();
      node_mask.foreach_index(
          [&](const int i) {
            LocalData &tls = all_tls.local();
            gather_node(object, nodes[i], tls);
            tls.translations.resize(tls.positions.size());
            bmesh_fn(nodes[i], NodeNormals{tls.normals, {}}, tls);
            apply_node(object, nodes[i], tls);
            bke::pbvh::update_node_bounds_bmesh(nodes[i]);
          },
          exec_mode::grain_size(1));
      break;
    }
  }
  pbvh.tag_positions_changed(node_mask);
  pbvh.flush_bounds_to_parents();
}

/** For brushes where only the translations differ. Those come from `fn(normals, tls)`. */
template<typename Fn>
inline void deform_nodes(const Depsgraph &depsgraph,
                         const Brush &brush,
                         const float4x4 &tip_mat,
                         Object &object,
                         const IndexMask &node_mask,
                         const Fn &fn)
{
  const blender_sculpt_Falloff falloff = falloff_get(
      *object.runtime->sculpt_session->cache, brush, tip_mat);
  const auto calc_node = [&](auto &node, const NodeNormals &normals, LocalData &tls) {
    calc_factors(
        depsgraph, object, brush, falloff, tls.positions, tls.positions, normals, node, tls);
    fn(normals, tls);
  };
  foreach_node(
      depsgraph,
      object,
      node_mask,
      [&](bke::pbvh::MeshNode &node,
          const NodeNormals &normals,
          const MeshAttributeData & /*attribute_data*/,
          LocalData &tls) { calc_node(node, normals, tls); },
      calc_node,
      calc_node);
}

/**
 * For brushes that use where the vertices were at the start of the stroke. Runs
 * `fn(node, positions, orig_positions, orig_normals, tls)`, with the positions for limits.
 */
template<typename Fn>
inline void foreach_node_with_original(const Depsgraph &depsgraph,
                                       Object &object,
                                       const IndexMask &node_mask,
                                       const Fn &fn)
{
  foreach_node(
      depsgraph,
      object,
      node_mask,
      [&](bke::pbvh::MeshNode &node,
          const NodeNormals & /*normals*/,
          const MeshAttributeData & /*attribute_data*/,
          LocalData &tls) {
        const OrigPositionData orig_data = orig_position_data_get_mesh(object, node);
        fn(node, tls.positions.as_span(), orig_data.positions, orig_data.normals, tls);
      },
      /* Only meshes use the current positions for limits. */
      [&](bke::pbvh::GridsNode &node, const NodeNormals & /*normals*/, LocalData &tls) {
        const OrigPositionData orig_data = orig_position_data_get_grids(object, node);
        fn(node, orig_data.positions, orig_data.positions, orig_data.normals, tls);
      },
      [&](bke::pbvh::BMeshNode &node, const NodeNormals & /*normals*/, LocalData &tls) {
        const Set<BMVert *, 0> &verts = BKE_pbvh_bmesh_node_unique_verts(&node);
        tls.orig_positions.resize(verts.size());
        tls.orig_normals.resize(verts.size());
        orig_position_data_gather_bmesh(
            *object.runtime->sculpt_session->bm_log, verts, tls.orig_positions, tls.orig_normals);
        fn(node,
           tls.orig_positions.as_span(),
           tls.orig_positions.as_span(),
           tls.orig_normals.as_span(),
           tls);
      });
}

/**
 * For brushes where the falloff is relative to where the stroke started. The translations come
 * from `fn(positions, orig_positions, orig_normals, tls)`, with the positions for limits.
 */
template<typename Fn>
inline void deform_nodes_from_original(const Depsgraph &depsgraph,
                                       const Brush &brush,
                                       const blender_sculpt_Falloff &falloff,
                                       Object &object,
                                       const IndexMask &node_mask,
                                       const Fn &fn)
{
  foreach_node_with_original(depsgraph,
                             object,
                             node_mask,
                             [&](auto &node,
                                 const Span<float3> positions,
                                 const Span<float3> orig_positions,
                                 const Span<float3> orig_normals,
                                 LocalData &tls) {
                               calc_factors(depsgraph,
                                            object,
                                            brush,
                                            falloff,
                                            orig_positions,
                                            orig_positions,
                                            {orig_normals, {}},
                                            node,
                                            tls);
                               fn(positions, orig_positions, orig_normals, tls);
                             });
}

/** Like the above, for brushes that only use the current positions. Runs `fn(node, normals, tls)`.
 */
template<typename Fn>
inline void foreach_node_current(const Depsgraph &depsgraph,
                                 Object &object,
                                 const IndexMask &node_mask,
                                 const Fn &fn)
{
  foreach_node(
      depsgraph,
      object,
      node_mask,
      [&](bke::pbvh::MeshNode &node,
          const NodeNormals &normals,
          const MeshAttributeData & /*attribute_data*/,
          LocalData &tls) { fn(node, normals, tls); },
      fn,
      fn);
}

}  // namespace blender::ed::sculpt_paint::blood
