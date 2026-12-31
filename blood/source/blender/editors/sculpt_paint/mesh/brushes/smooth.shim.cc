/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `smooth.blood`. Finding the neighbors stays here. */

#include "editors/sculpt_paint/mesh/brushes/brushes.hh"

#include "BLI_array.hh"

#include "editors/sculpt_paint/mesh/sculpt_boundary.hh"
#include "editors/sculpt_paint/mesh/sculpt_smooth.hh"

#include "../mesh_brush_blood.hh"

namespace blender::ed::sculpt_paint::brushes {

inline namespace smooth_cc {

/** Everything that is the same for all nodes. */
struct Settings {
  const Depsgraph &depsgraph;
  const Brush &brush;
  Object &object;
  blender_sculpt_Falloff falloff;
  blender_sculpt_Limits limits;
};

template<typename NodeT>
static void calc_node_factors(const Settings &s,
                              const float strength,
                              const blood::NodeNormals &normals,
                              NodeT &node,
                              blood::LocalData &tls)
{
  blood::calc_factors(
      s.depsgraph, s.object, s.brush, s.falloff, tls.positions, tls.positions, normals, node, tls);
  scale_factors(tls.factors, strength);
}

static void calc_translations(const Settings &s,
                              const Span<float3> positions,
                              const Span<float3> averages,
                              const Span<float> factors,
                              const MutableSpan<float3> translations)
{
  bld_smooth_translations(&s.limits,
                          blood::to_blood(positions),
                          positions.size(),
                          blood::to_blood(averages),
                          averages.size(),
                          factors.data(),
                          factors.size(),
                          blood::to_blood(translations),
                          translations.size());
}

static void smooth_mesh(const Settings &s,
                        const Span<float> strengths,
                        bke::pbvh::Tree &pbvh,
                        const IndexMask &node_mask)
{
  const SculptSession &ss = *s.object.runtime->sculpt_session;
  MutableSpan<bke::pbvh::MeshNode> nodes = pbvh.nodes<bke::pbvh::MeshNode>();
  Mesh &mesh = *id_cast<Mesh *>(s.object.data);
  const OffsetIndices faces = mesh.faces();
  const Span<int> corner_verts = mesh.corner_verts();
  const GroupedSpan<int> vert_to_face_map = mesh.vert_to_face_map();
  const MeshAttributeData attribute_data(mesh);
  const PositionDeformData position_data(s.depsgraph, s.object);
  const Span<float3> vert_normals = bke::pbvh::vert_normals_eval(s.depsgraph, s.object);

  Array<int> node_offset_data;
  const OffsetIndices<int> node_vert_offsets = create_node_vert_offsets(
      nodes, node_mask, node_offset_data);
  Array<float3> all_translations(node_vert_offsets.total_size());

  threading::EnumerableThreadSpecific<blood::LocalData> all_tls;

  /* Nodes only move after all of them are calculated, because they read the positions of vertices
   * in other nodes. */
  for (const float strength : strengths) {
    node_mask.foreach_index(
        [&](const int i, const int pos) {
          blood::LocalData &tls = all_tls.local();
          const Span<int> verts = nodes[i].verts();
          blood::gather_mesh(attribute_data, position_data.eval, verts, tls);
          calc_node_factors(s, strength, {vert_normals, verts}, nodes[i], tls);
          const GroupedSpan<int> neighbors = calc_vert_neighbors_interior(
              faces,
              corner_verts,
              vert_to_face_map,
              ss.boundary_info_cache->verts,
              ss.boundary_info_cache->edges,
              attribute_data.hide_poly,
              verts,
              tls.factors,
              tls.neighbor_offsets,
              tls.neighbor_data);
          tls.local_positions.resize(verts.size());
          bld_smooth_average(blood::to_blood(position_data.eval),
                             position_data.eval.size(),
                             blood::to_blood(tls.positions),
                             tls.positions.size(),
                             blood::to_blood(neighbors.offsets.data()),
                             neighbors.offsets.data().size(),
                             blood::to_blood(neighbors.data),
                             neighbors.data.size(),
                             blood::to_blood(tls.local_positions),
                             tls.local_positions.size());
          calc_translations(s,
                            tls.positions,
                            tls.local_positions,
                            tls.factors,
                            all_translations.as_mutable_span().slice(node_vert_offsets[pos]));
        },
        exec_mode::grain_size(1));

    node_mask.foreach_index(
        [&](const int i, const int pos) {
          position_data.deform(all_translations.as_mutable_span().slice(node_vert_offsets[pos]),
                               nodes[i].verts());
        },
        exec_mode::grain_size(1));
  }
}

template<typename NodeT, typename Fn>
static void smooth_nodes(const Settings &s,
                         const Span<float> strengths,
                         bke::pbvh::Tree &pbvh,
                         const IndexMask &node_mask,
                         const Fn &calc_averages)
{
  MutableSpan<NodeT> nodes = pbvh.nodes<NodeT>();
  threading::EnumerableThreadSpecific<blood::LocalData> all_tls;
  for (const float strength : strengths) {
    node_mask.foreach_index(
        [&](const int i) {
          blood::LocalData &tls = all_tls.local();
          blood::gather_node(s.object, nodes[i], tls);
          calc_node_factors(s, strength, {tls.normals, {}}, nodes[i], tls);
          tls.local_positions.resize(tls.positions.size());
          calc_averages(nodes[i], tls.factors, tls.local_positions);
          tls.translations.resize(tls.positions.size());
          calc_translations(s, tls.positions, tls.local_positions, tls.factors, tls.translations);
          blood::apply_node(s.object, nodes[i], tls);
        },
        exec_mode::grain_size(1));
  }
}

}  // namespace smooth_cc

void do_smooth_brush(const Depsgraph &depsgraph,
                     const Sculpt &sd,
                     Object &object,
                     const IndexMask &node_mask,
                     const float brush_strength)
{
  PRF_scope(ProfileCategory::Editor);
  SculptSession &ss = *object.runtime->sculpt_session;
  bke::pbvh::Tree &pbvh = *bke::object::pbvh_get(object);
  const Brush &brush = *BKE_paint_brush_for_read(&sd.paint);
  const Settings settings{depsgraph,
                          brush,
                          object,
                          blood::falloff_get(*ss.cache, brush, cube_tip_init(object, brush)),
                          blood::limits_get(sd, *ss.cache)};

  boundary::ensure_boundary_info(object);

  BLI_assert_msg(brush_strength >= 0.0f,
                 "The smooth brush expects a non-negative strength to behave properly");
  std::array<float, 5> strengths_buffer;
  const uint64_t strengths_num = bld_smooth_strengths(
      brush_strength, strengths_buffer.data(), strengths_buffer.size());
  const Span<float> strengths = Span<float>(strengths_buffer).take_front(strengths_num);

  switch (pbvh.type()) {
    case bke::pbvh::Type::Mesh:
      smooth_mesh(settings, strengths, pbvh, node_mask);
      break;
    case bke::pbvh::Type::Grids: {
      const Mesh &base_mesh = *id_cast<const Mesh *>(object.data);
      const OffsetIndices faces = base_mesh.faces();
      const Span<int> corner_verts = base_mesh.corner_verts();
      smooth_nodes<bke::pbvh::GridsNode>(settings,
                                         strengths,
                                         pbvh,
                                         node_mask,
                                         [&](const bke::pbvh::GridsNode &node,
                                             const Span<float> factors,
                                             const MutableSpan<float3> averages) {
                                           smooth::neighbor_position_average_interior_grids(
                                               faces,
                                               corner_verts,
                                               ss.boundary_info_cache->verts,
                                               ss.boundary_info_cache->edges,
                                               *ss.subdiv_ccg,
                                               node.grids(),
                                               factors,
                                               averages);
                                         });
      break;
    }
    case bke::pbvh::Type::BMesh:
      vert_random_access_ensure(object);
      smooth_nodes<bke::pbvh::BMeshNode>(
          settings,
          strengths,
          pbvh,
          node_mask,
          [&](bke::pbvh::BMeshNode &node,
              const Span<float> factors,
              const MutableSpan<float3> averages) {
            smooth::neighbor_position_average_interior_bmesh(
                BKE_pbvh_bmesh_node_unique_verts(&node), factors, averages);
          });
      break;
  }
  pbvh.tag_positions_changed(node_mask);
  pbvh.update_bounds(depsgraph, object);
}

}  // namespace blender::ed::sculpt_paint::brushes
