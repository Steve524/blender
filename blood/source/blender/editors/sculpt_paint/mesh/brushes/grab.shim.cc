/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `grab.blood`. */

#include "editors/sculpt_paint/mesh/brushes/brushes.hh"

#include "../mesh_brush_blood.hh"
#include <queue>

#include "BKE_attribute.hh"
#include "BKE_paint.hh"

namespace blender {

namespace ed::sculpt_paint::brushes {

void do_grab_brush(const Depsgraph &depsgraph,
                   const Sculpt &sd,
                   Object &object,
                   const IndexMask &node_mask)
{
  PRF_scope(ProfileCategory::Editor);
  const SculptSession &ss = *object.runtime->sculpt_session;
  const StrokeCache &cache = *ss.cache;
  const Brush &brush = *BKE_paint_brush_for_read(&sd.paint);

  const float3 grab_delta = grab_delta_get(brush, cache) * cache.bstrength;
  const blender_geom_V3 offset = blood::to_blood(grab_delta);
  const blender_geom_V3 silhouette = blood::to_blood(
      math::normalize(grab_delta) *
      math::sign(math::dot(cache.initial_normal_symm, cache.grab_delta_symm)));
  const blender_sculpt_Falloff falloff = blood::falloff_get(
      cache, brush, cube_tip_init(object, brush));
  const blender_sculpt_Limits limits = blood::limits_get(sd, cache);

  const bool use_silhouette = (brush.flag2 & BRUSH_GRAB_SILHOUETTE) != 0;
  blood::deform_nodes_from_original(depsgraph,
                                    brush,
                                    falloff,
                                    object,
                                    node_mask,
                                    [&](const Span<float3> positions,
                                        const Span<float3> /*orig_positions*/,
                                        const Span<float3> orig_normals,
                                        blood::LocalData &tls) {
                                      bld_grab_translations(&offset,
                                                            &silhouette,
                                                            &limits,
                                                            blood::to_blood(positions),
                                                            positions.size(),
                                                            blood::to_blood(orig_normals),
                                                            use_silhouette ? orig_normals.size() :
                                                                             0,
                                                            tls.factors.data(),
                                                            tls.factors.size(),
                                                            blood::to_blood(tls.translations),
                                                            tls.translations.size());
                                    });
}

}  // namespace ed::sculpt_paint::brushes

namespace ed::sculpt_paint {

void geometry_preview_lines_update(Depsgraph &depsgraph,
                                   Object &object,
                                   SculptSession &ss,
                                   float radius)
{
  ss.preview_verts = {};

  /* This function is called from the cursor drawing code, so the tree may not be built yet. */
  const bke::pbvh::Tree *pbvh = bke::object::pbvh_get(object);
  if (!pbvh) {
    return;
  }

  if (!ss.deform_modifiers_active) {
    return;
  }

  if (pbvh->type() != bke::pbvh::Type::Mesh) {
    return;
  }

  BKE_sculptsession_update_for_edit(&depsgraph, &object, false);

  const Mesh &mesh = *id_cast<const Mesh *>(object.data);
  /* Always grab active shape key if the sculpt happens on shapekey. */
  const Span<float3> positions = ss.shapekey_active ?
                                     bke::pbvh::vert_positions_eval(depsgraph, object) :
                                     mesh.vert_positions();
  const OffsetIndices faces = mesh.faces();
  const Span<int> corner_verts = mesh.corner_verts();
  const GroupedSpan<int> vert_to_face_map = mesh.vert_to_face_map();
  const bke::AttributeAccessor attributes = mesh.attributes();
  const VArraySpan<bool> hide_poly = *attributes.lookup<bool>(".hide_poly", bke::AttrDomain::Face);

  const int active_vert = std::get<int>(ss.active_vert());
  const float3 brush_co = positions[active_vert];
  const float radius_sq = radius * radius;

  Vector<int> preview_verts;
  Vector<int> neighbors;
  BitVector<> visited_verts(positions.size());
  std::queue<int> queue;
  queue.push(active_vert);
  while (!queue.empty()) {
    const int from_vert = queue.front();
    queue.pop();

    neighbors.clear();
    for (const int neighbor : vert_neighbors_get_mesh(
             faces, corner_verts, vert_to_face_map, hide_poly, from_vert, neighbors))
    {
      preview_verts.append(from_vert);
      preview_verts.append(neighbor);
      if (visited_verts[neighbor]) {
        continue;
      }
      visited_verts[neighbor].set();
      if (math::distance_squared(brush_co, positions[neighbor]) < radius_sq) {
        queue.push(neighbor);
      }
    }
  }

  ss.preview_verts = preview_verts.as_span();
}

}  // namespace ed::sculpt_paint

}  // namespace blender
