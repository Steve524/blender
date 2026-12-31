/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `mask.blood`. */

#include "editors/sculpt_paint/mesh/brushes/brushes.hh"

#include "BKE_attribute.hh"

#include "editors/sculpt_paint/mesh/paint_mask.hh"

#include "../mesh_brush_blood.hh"

namespace blender::ed::sculpt_paint::brushes {

void do_mask_brush(const Depsgraph &depsgraph,
                   const Sculpt &sd,
                   Object &object,
                   const IndexMask &node_mask)
{
  PRF_scope(ProfileCategory::Editor);
  SculptSession &ss = *object.runtime->sculpt_session;
  bke::pbvh::Tree &pbvh = *bke::object::pbvh_get(object);
  const Brush &brush = *BKE_paint_brush_for_read(&sd.paint);
  const float bstrength = ss.cache->bstrength;

  /* This brush never has a square tip. */
  blender_sculpt_Falloff falloff = blood::falloff_get(*ss.cache, brush, float4x4::identity());
  falloff.use_square_tip = false;
  const auto calc_node =
      [&](auto &node, const blood::NodeNormals &normals, blood::LocalData &tls) {
        blood::calc_factors(
            depsgraph, object, brush, falloff, tls.positions, tls.positions, normals, node, tls);
      };
  const auto apply = [&](blood::LocalData &tls) {
    bld_mask_brush_apply(
        bstrength, tls.factors.data(), tls.factors.size(), tls.masks.data(), tls.masks.size());
  };

  threading::EnumerableThreadSpecific<blood::LocalData> all_tls;
  switch (pbvh.type()) {
    case bke::pbvh::Type::Mesh: {
      MutableSpan<bke::pbvh::MeshNode> nodes = pbvh.nodes<bke::pbvh::MeshNode>();
      Mesh &mesh = *id_cast<Mesh *>(object.data);
      const Span<float3> positions = bke::pbvh::vert_positions_eval(depsgraph, object);
      const Span<float3> vert_normals = bke::pbvh::vert_normals_eval(depsgraph, object);

      bke::MutableAttributeAccessor attributes = mesh.attributes_for_write();

      bke::SpanAttributeWriter<float> mask = attributes.ensure_for_write_span<float>(
          ".sculpt_mask", bke::AttrDomain::Point);
      /* The current mask doesn't change the factors. */
      MeshAttributeData no_mask(mesh);
      no_mask.mask = {};

      node_mask.foreach_index(
          [&](const int i) {
            blood::LocalData &tls = all_tls.local();
            const Span<int> verts = nodes[i].verts();
            blood::gather_mesh(no_mask, positions, verts, tls);
            calc_node(nodes[i], {vert_normals, verts}, tls);
            gather_data_mesh<float>(mask.span.as_span(), verts, tls.masks);
            apply(tls);
            scatter_data_mesh(tls.masks.as_span(), verts, mask.span);
            bke::pbvh::node_update_mask_mesh(mask.span, nodes[i]);
          },
          exec_mode::grain_size(1));
      mask.finish();
      break;
    }
    case bke::pbvh::Type::Grids: {
      SubdivCCG &subdiv_ccg = *ss.subdiv_ccg;
      const CCGKey key = BKE_subdiv_ccg_key_top_level(subdiv_ccg);
      MutableSpan<float> masks = subdiv_ccg.masks;
      MutableSpan<bke::pbvh::GridsNode> nodes = pbvh.nodes<bke::pbvh::GridsNode>();
      node_mask.foreach_index(
          [&](const int i) {
            blood::LocalData &tls = all_tls.local();
            const Span<int> grids = nodes[i].grids();
            blood::gather_node(object, nodes[i], tls);
            fill_factor_from_hide(subdiv_ccg, grids, tls.factors);
            calc_node(nodes[i], {tls.normals, {}}, tls);
            tls.masks.resize(tls.positions.size());
            mask::gather_mask_grids(subdiv_ccg, grids, tls.masks);
            apply(tls);
            mask::scatter_mask_grids(tls.masks.as_span(), subdiv_ccg, grids);
            bke::pbvh::node_update_mask_grids(key, masks, nodes[i]);
          },
          exec_mode::grain_size(1));
      break;
    }
    case bke::pbvh::Type::BMesh: {
      const int mask_offset = CustomData_get_offset_named(
          &ss.bm->vdata, CD_PROP_FLOAT, ".sculpt_mask");
      MutableSpan<bke::pbvh::BMeshNode> nodes = pbvh.nodes<bke::pbvh::BMeshNode>();
      node_mask.foreach_index(
          [&](const int i) {
            blood::LocalData &tls = all_tls.local();
            const Set<BMVert *, 0> &verts = BKE_pbvh_bmesh_node_unique_verts(&nodes[i]);
            blood::gather_node(object, nodes[i], tls);
            fill_factor_from_hide(verts, tls.factors);
            calc_node(nodes[i], {tls.normals, {}}, tls);
            tls.masks.resize(tls.positions.size());
            mask::gather_mask_bmesh(*ss.bm, verts, tls.masks);
            apply(tls);
            mask::scatter_mask_bmesh(tls.masks.as_span(), *ss.bm, verts);
            bke::pbvh::node_update_mask_bmesh(mask_offset, nodes[i]);
          },
          exec_mode::grain_size(1));
      break;
    }
  }
  pbvh.tag_masks_changed(node_mask);
}

}  // namespace blender::ed::sculpt_paint::brushes
