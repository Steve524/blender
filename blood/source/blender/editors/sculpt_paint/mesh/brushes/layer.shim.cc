/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `layer.blood`. */

#include "editors/sculpt_paint/mesh/brushes/brushes.hh"

#include "BKE_attribute.hh"

#include "editors/sculpt_paint/mesh/paint_mask.hh"

#include "../mesh_brush_blood.hh"

namespace blender::ed::sculpt_paint::brushes {

void do_layer_brush(const Depsgraph &depsgraph,
                    const Sculpt &sd,
                    Object &object,
                    const IndexMask &node_mask)
{
  PRF_scope(ProfileCategory::Editor);
  SculptSession &ss = *object.runtime->sculpt_session;
  const bke::pbvh::Tree &pbvh = *bke::object::pbvh_get(object);
  const Brush &brush = *BKE_paint_brush_for_read(&sd.paint);
  const blender_sculpt_Falloff falloff = blood::falloff_get(
      *ss.cache, brush, cube_tip_init(object, brush));
  const blender_sculpt_Limits limits = blood::limits_get(sd, *ss.cache);

  /* How much of the height each vertex has, for the whole geometry. */
  MutableSpan<float> displacement;
  bool use_persistent_base = false;
  Span<float3> persistent_position;
  Span<float3> persistent_normal;

  bke::SpanAttributeWriter<float> persistent_disp_attr;
  VArraySpan<float3> persistent_position_attr;
  VArraySpan<float3> persistent_normal_attr;
  if (brush.flag & BRUSH_PERSISTENT) {
    if (pbvh.type() == bke::pbvh::Type::Mesh) {
      Mesh &mesh = *id_cast<Mesh *>(object.data);
      bke::MutableAttributeAccessor attributes = mesh.attributes_for_write();
      persistent_position_attr = *attributes.lookup<float3>(".sculpt_persistent_co",
                                                            bke::AttrDomain::Point);
      persistent_normal_attr = *attributes.lookup<float3>(".sculpt_persistent_no",
                                                          bke::AttrDomain::Point);
      if (!persistent_position_attr.is_empty() && !persistent_normal_attr.is_empty()) {
        persistent_disp_attr = attributes.ensure_for_write_span<float>(".sculpt_persistent_disp",
                                                                       bke::AttrDomain::Point);
        use_persistent_base = true;
        persistent_position = persistent_position_attr;
        persistent_normal = persistent_normal_attr;
        displacement = persistent_disp_attr.span;
      }
    }
    else if (pbvh.type() == bke::pbvh::Type::Grids) {
      if (const std::optional<PersistentMultiresData> data = ss.persistent_multires_data()) {
        use_persistent_base = true;
        persistent_position = data->positions;
        persistent_normal = data->normals;
        displacement = data->displacements;
      }
    }
  }
  if (displacement.is_empty()) {
    if (ss.cache->layer_displacement_factor.is_empty()) {
      const int64_t verts_num = pbvh.type() == bke::pbvh::Type::Grids ?
                                    ss.subdiv_ccg->positions.size() :
                                    vertex_count_get(object);
      ss.cache->layer_displacement_factor = Array<float>(verts_num, 0.0f);
    }
    displacement = ss.cache->layer_displacement_factor;
  }

  blender_sculpt_layer_Settings settings = {};
  settings.strength = ss.cache->bstrength;
  settings.height = brush.height;
  settings.reset = use_persistent_base && ss.cache->toggle_settings.invert;

  /* The falloff is relative to where the stroke started. */
  const auto calc_node_factors = [&](auto &node,
                                     const Span<float3> orig_positions,
                                     const blood::NodeNormals &normals,
                                     blood::LocalData &tls) {
    blood::calc_factors(
        depsgraph, object, brush, falloff, orig_positions, tls.positions, normals, node, tls);
  };
  const auto calc_translations = [&](const Span<float3> base_positions,
                                     const Span<float3> base_normals,
                                     blood::LocalData &tls) {
    bld_layer_translations(&settings,
                           &limits,
                           blood::to_blood(base_positions),
                           base_positions.size(),
                           blood::to_blood(base_normals),
                           base_normals.size(),
                           blood::to_blood(tls.positions),
                           tls.positions.size(),
                           tls.masks.data(),
                           tls.masks.size(),
                           tls.factors.data(),
                           tls.factors.size(),
                           tls.displacement.data(),
                           tls.displacement.size(),
                           blood::to_blood(tls.translations),
                           tls.translations.size());
  };

  blood::foreach_node(
      depsgraph,
      object,
      node_mask,
      [&](bke::pbvh::MeshNode &node,
          const blood::NodeNormals &normals,
          const MeshAttributeData &attribute_data,
          blood::LocalData &tls) {
        const Span<int> verts = node.verts();
        const OrigPositionData orig_data = orig_position_data_get_mesh(object, node);
        calc_node_factors(node, orig_data.positions, normals, tls);
        tls.masks.clear();
        if (!attribute_data.mask.is_empty()) {
          gather_data_mesh<float>(attribute_data.mask, verts, tls.masks);
        }
        gather_data_mesh<float>(displacement, verts, tls.displacement);
        if (use_persistent_base) {
          gather_data_mesh<float3>(persistent_position, verts, tls.orig_positions);
          gather_data_mesh<float3>(persistent_normal, verts, tls.orig_normals);
          calc_translations(tls.orig_positions, tls.orig_normals, tls);
        }
        else {
          calc_translations(orig_data.positions, orig_data.normals, tls);
        }
        scatter_data_mesh(tls.displacement.as_span(), verts, displacement);
      },
      [&](bke::pbvh::GridsNode &node, const blood::NodeNormals &normals, blood::LocalData &tls) {
        const SubdivCCG &subdiv_ccg = *ss.subdiv_ccg;
        const Span<int> grids = node.grids();
        const OrigPositionData orig_data = orig_position_data_get_grids(object, node);
        calc_node_factors(node, orig_data.positions, normals, tls);
        tls.masks.clear();
        if (!subdiv_ccg.masks.is_empty()) {
          gather_data_grids<float>(subdiv_ccg, subdiv_ccg.masks, grids, tls.masks);
        }
        gather_data_grids<float>(subdiv_ccg, displacement, grids, tls.displacement);
        if (use_persistent_base) {
          gather_data_grids<float3>(subdiv_ccg, persistent_position, grids, tls.orig_positions);
          gather_data_grids<float3>(subdiv_ccg, persistent_normal, grids, tls.orig_normals);
          calc_translations(tls.orig_positions, tls.orig_normals, tls);
        }
        else {
          calc_translations(orig_data.positions, orig_data.normals, tls);
        }
        scatter_data_grids<float>(subdiv_ccg, tls.displacement, grids, displacement);
      },
      [&](bke::pbvh::BMeshNode &node, const blood::NodeNormals &normals, blood::LocalData &tls) {
        const Set<BMVert *, 0> &verts = BKE_pbvh_bmesh_node_unique_verts(&node);
        tls.orig_positions.resize(verts.size());
        tls.orig_normals.resize(verts.size());
        orig_position_data_gather_bmesh(*ss.bm_log, verts, tls.orig_positions, tls.orig_normals);
        calc_node_factors(node, tls.orig_positions, normals, tls);
        tls.masks.resize(verts.size());
        mask::gather_mask_bmesh(*ss.bm, verts, tls.masks);
        gather_data_bmesh<float>(displacement, verts, tls.displacement);
        calc_translations(tls.orig_positions, tls.orig_normals, tls);
        scatter_data_bmesh<float>(tls.displacement, verts, displacement);
      });
  persistent_disp_attr.finish();
}

}  // namespace blender::ed::sculpt_paint::brushes
