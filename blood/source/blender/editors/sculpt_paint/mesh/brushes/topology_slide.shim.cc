/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `topology_slide.blood`. */

#include "editors/sculpt_paint/mesh/brushes/brushes.hh"

#include "../mesh_brush_blood.hh"

namespace blender::ed::sculpt_paint::brushes {

void do_topology_slide_brush(const Depsgraph &depsgraph,
                             const Sculpt &sd,
                             Object &object,
                             const IndexMask &node_mask)
{
  PRF_scope(ProfileCategory::Editor);
  const SculptSession &ss = *object.runtime->sculpt_session;
  const Brush &brush = *BKE_paint_brush_for_read(&sd.paint);

  if (stroke_is_first_brush_step_of_symmetry_pass(*ss.cache)) {
    return;
  }

  const StrokeCache &cache = *ss.cache;
  const float4x4 mat = cube_tip_init(object, brush);
  const blender_sculpt_Falloff falloff = blood::falloff_get(cache, brush, mat);
  const blender_sculpt_Limits limits = blood::limits_get(sd, cache);
  const blender_geom_V3 location = blood::to_blood(cache.location_symm);
  const blender_geom_V3 last_location = blood::to_blood(cache.last_location_symm);

  const auto calc_node = [&](auto &node,
                             const Span<float3> limit_positions,
                             const OrigPositionData &orig_data,
                             const Span<float3> neighbor_positions,
                             const auto &calc_neighbors,
                             blood::LocalData &tls) {
    blood::calc_factors(depsgraph,
                        object,
                        brush,
                        falloff,
                        orig_data.positions,
                        orig_data.positions,
                        {orig_data.normals, {}},
                        node,
                        tls);
    const GroupedSpan<int> neighbors = calc_neighbors();
    bld_topology_slide_translations(brush.slide_deform_type,
                                    &location,
                                    &last_location,
                                    cache.bstrength,
                                    &limits,
                                    blood::to_blood(limit_positions),
                                    limit_positions.size(),
                                    blood::to_blood(tls.positions),
                                    tls.positions.size(),
                                    blood::to_blood(neighbor_positions),
                                    neighbor_positions.size(),
                                    blood::to_blood(neighbors.offsets.data()),
                                    neighbors.offsets.data().size(),
                                    blood::to_blood(neighbors.data),
                                    neighbors.data.size(),
                                    tls.factors.data(),
                                    tls.factors.size(),
                                    blood::to_blood(tls.translations),
                                    tls.translations.size());
  };

  const Mesh &mesh = *id_cast<const Mesh *>(object.data);
  const bool is_mesh = bke::object::pbvh_get(object)->type() == bke::pbvh::Type::Mesh;
  const Span<float3> positions_eval = is_mesh ? bke::pbvh::vert_positions_eval(depsgraph, object) :
                                                Span<float3>();
  const GroupedSpan<int> vert_to_face_map = is_mesh ? mesh.vert_to_face_map() : GroupedSpan<int>();
  blood::foreach_node(
      depsgraph,
      object,
      node_mask,
      [&](bke::pbvh::MeshNode &node,
          const blood::NodeNormals & /*normals*/,
          const MeshAttributeData &attribute_data,
          blood::LocalData &tls) {
        calc_node(
            node,
            tls.positions,
            orig_position_data_get_mesh(object, node),
            positions_eval,
            [&]() {
              return calc_vert_neighbors(mesh.faces(),
                                         mesh.corner_verts(),
                                         vert_to_face_map,
                                         attribute_data.hide_poly,
                                         node.verts(),
                                         tls.neighbor_offsets,
                                         tls.neighbor_data);
            },
            tls);
      },
      [&](bke::pbvh::GridsNode &node,
          const blood::NodeNormals & /*normals*/,
          blood::LocalData &tls) {
        const OrigPositionData orig_data = orig_position_data_get_grids(object, node);
        calc_node(
            node,
            orig_data.positions,
            orig_data,
            ss.subdiv_ccg->positions,
            [&]() {
              return calc_vert_neighbors(
                  *ss.subdiv_ccg, node.grids(), tls.neighbor_offsets, tls.neighbor_data);
            },
            tls);
      },
      [&](bke::pbvh::BMeshNode &node,
          const blood::NodeNormals & /*normals*/,
          blood::LocalData &tls) {
        const Set<BMVert *, 0> &verts = BKE_pbvh_bmesh_node_unique_verts(&node);
        tls.orig_positions.resize(verts.size());
        tls.orig_normals.resize(verts.size());
        orig_position_data_gather_bmesh(*ss.bm_log, verts, tls.orig_positions, tls.orig_normals);
        /* Neighbors are not in an array yet. */
        BMeshNeighborVerts neighbors;
        tls.neighbor_offsets.clear();
        tls.neighbor_data.clear();
        tls.local_positions.clear();
        for (BMVert *vert : verts) {
          tls.neighbor_offsets.append(tls.neighbor_data.size());
          for (const BMVert *neighbor : vert_neighbors_get_bmesh(*vert, neighbors)) {
            tls.neighbor_data.append(tls.neighbor_data.size());
            tls.local_positions.append(neighbor->co);
          }
        }
        tls.neighbor_offsets.append(tls.neighbor_data.size());
        calc_node(
            node,
            tls.orig_positions,
            OrigPositionData{tls.orig_positions, tls.orig_normals},
            tls.local_positions,
            [&]() {
              return GroupedSpan<int>(OffsetIndices<int>(tls.neighbor_offsets), tls.neighbor_data);
            },
            tls);
      });
}

}  // namespace blender::ed::sculpt_paint::brushes
