/* SPDX-FileCopyrightText: 2005 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `MOD_screw.blood`. */

/* Screw modifier: revolves the edges about an axis */
#include <algorithm>
#include <climits>

#include "BLI_utildefines.hh"

#include "BLI_array_utils.hh"
#include "BLI_bit_vector.hh"
#include "BLI_math_geom_c.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_math_rotation_c.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_span.hh"

#include "BLT_translation.hh"

#include "DNA_mesh_types.h"
#include "DNA_object_types.h"
#include "DNA_screen_types.h"

#include "BKE_attribute.hh"
#include "BKE_attribute_legacy_convert.hh"
#include "BKE_customdata.hh"
#include "BKE_lib_id.hh"
#include "BKE_lib_query.hh"
#include "BKE_mesh.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "DEG_depsgraph_build.hh"

#include "MEM_guardedalloc.h"

#include "MOD_modifiertypes.hh"
#include "MOD_ui_common.hh"

#include "GEO_mesh_merge_verts.hh"

#include "mod_math.hh"

namespace blender {

static ModifierData *new_data()
{
  return &MEM_new<ScrewModifierData>(__func__)->modifier;
}

#define BLOOD_V2(span) \
  reinterpret_cast<blender_mod_math_V2 *>((span).data()), size_t((span).size())

static Mesh *modify_mesh(ModifierData *md, const ModifierEvalContext *ctx, Mesh *mesh)
{
  const ScrewModifierData *ltmd = reinterpret_cast<ScrewModifierData *>(md);
  const bool use_render_params = (ctx->flag & MOD_APPLY_RENDER) != 0;
  const int verts_num = mesh->verts_num;
  const int edges_num = mesh->edges_num;

  /* don't do anything? */
  if (!verts_num) {
    return BKE_mesh_new_nomain_from_template(mesh, 0, 0, 0, 0);
  }

  blender_screw_Settings settings = {};
  settings.verts_num = uint(verts_num);
  settings.edges_num = uint(edges_num);
  settings.steps = use_render_params ? ltmd->render_steps : ltmd->steps;
  settings.iter = ltmd->iter;
  settings.axis = ltmd->axis;
  settings.angle = ltmd->angle;
  settings.screw_ofs = ltmd->screw_ofs;
  settings.object_offset = (ltmd->flag & MOD_SCREW_OBJECT_OFFSET) != 0;
  settings.flip = (ltmd->flag & MOD_SCREW_NORMAL_FLIP) != 0;
  settings.stretch_u = (ltmd->flag & MOD_SCREW_UV_STRETCH_U) != 0;
  settings.stretch_v = (ltmd->flag & MOD_SCREW_UV_STRETCH_V) != 0;
  if (const Object *ob_axis = ltmd->ob_axis) {
    /* Calculate the matrix relative to the axis object. */
    float object_inv[4][4], mat[4][4];
    invert_m4_m4(object_inv, ctx->object->object_to_world().ptr());
    mul_m4_m4m4(mat, object_inv, ob_axis->object_to_world().ptr());
    settings.has_object = true;
    copy_v3_v3(&settings.object_mat.x.x, mat[0]);
    copy_v3_v3(&settings.object_mat.y.x, mat[1]);
    copy_v3_v3(&settings.object_mat.z.x, mat[2]);
    copy_v3_v3(&settings.object_mat.loc.x, mat[3]);
  }

  blender_screw_Plan plan = {};
  bld_screw_plan(&settings, &plan);
  const int strip = int(plan.strip);

  Mesh *result = BKE_mesh_new_nomain_from_template(mesh,
                                                   int(plan.verts_num),
                                                   int(plan.edges_num),
                                                   int(plan.faces_num),
                                                   int(plan.faces_num) * 4);
  /* The modifier doesn't support original index mapping on the edge or face domains. Remove
   * original index layers, since otherwise edges aren't displayed at all in wireframe view. */
  CustomData_free_layers(&result->edge_data, CD_ORIGINDEX);
  CustomData_free_layers(&result->face_data, CD_ORIGINDEX);

  const Span<float3> positions_orig = mesh->vert_positions();
  const Span<int2> edges_orig = mesh->edges();

  MutableSpan<float3> positions = result->vert_positions_for_write();
  MutableSpan<int2> edges = result->edges_for_write();
  MutableSpan<int> face_offsets = result->face_offsets_for_write();
  MutableSpan<int> corner_verts = result->corner_verts_for_write();
  MutableSpan<int> corner_edges = result->corner_edges_for_write();
  bke::MutableAttributeAccessor attributes = result->attributes_for_write();
  bke::SpanAttributeWriter<bool> sharp_faces = attributes.ensure_for_write_span<bool>(
      "sharp_face", bke::AttrDomain::Face);

  if (!CustomData_has_layer(&result->face_data, CD_ORIGINDEX)) {
    CustomData_add_layer(
        &result->face_data, CD_ORIGINDEX, CD_SET_DEFAULT, int(plan.faces_num));
  }
  int *origindex = static_cast<int *>(
      CustomData_get_layer_for_write(&result->face_data, CD_ORIGINDEX, result->faces_num));

  bke::LegacyMeshInterpolator vert_interp(*mesh, *result, bke::AttrDomain::Point);
  bke::LegacyMeshInterpolator face_interp(*mesh, *result, bke::AttrDomain::Face);
  bke::LegacyMeshInterpolator corner_interp(*mesh, *result, bke::AttrDomain::Corner);
  for (const int step : IndexRange(int(plan.steps))) {
    vert_interp.copy(0, step * verts_num, verts_num);
  }
  positions.take_front(verts_num).copy_from(positions_orig);

  for (const StringRef name : {"skin_modifier_root", "skin_modifier_loose"}) {
    bke::SpanAttributeWriter<bool> attr = attributes.lookup_for_write_span<bool>(name);
    if (attr && attr.domain == bke::AttrDomain::Point) {
      attr.span.drop_front(verts_num).fill(false);
      attr.finish();
    }
  }

  /* The first slice, with edges ordered so that the faces point the right way. */
  MutableSpan<int2> edges_first = edges.take_front(edges_num);
  edges_first.copy_from(edges_orig);
  Array<uint> edge_faces(mesh->faces_num ? edges_num : 0);
  Array<uint> vert_corners(mesh->faces_num ? verts_num : 0);
  if (mesh->faces_num) {
    bld_screw_link_faces(BLOOD_SPAN(mesh->face_offsets()),
                         BLOOD_SPAN(mesh->corner_verts()),
                         BLOOD_SPAN(mesh->corner_edges()),
                         BLOOD_EDGES(edges_first),
                         BLOOD_SPAN(edge_faces),
                         BLOOD_SPAN(vert_corners));
  }
  if ((ltmd->flag & MOD_SCREW_NORMAL_CALC) && edges_num) {
    bld_screw_order_edges(
        &settings, plan.angle, BLOOD_V3(positions_orig), BLOOD_EDGES(edges_first));
  }

  MutableSpan<int2> edges_between = edges.slice(edges_num, verts_num * strip);
  bld_screw_spin(&settings, &plan, BLOOD_V3(positions), BLOOD_EDGES(edges_between));

  bke::SpanAttributeWriter dst_material_index = attributes.ensure_for_write_span<int>(
      "material_index", bke::AttrDomain::Face);

  /* Copy from the original face at each edge, if there is one. */
  const bool use_flat_shading = (ltmd->flag & MOD_SCREW_SMOOTH_SHADING) == 0;
  for (const int i : edges_first.index_range()) {
    const IndexRange faces(int64_t(i) * strip, strip);
    if (edge_faces.is_empty() || edge_faces[i] == UINT_MAX) {
      MutableSpan<int>(origindex, plan.faces_num).slice(faces).fill(ORIGINDEX_NONE);
      dst_material_index.span.slice(faces).fill(0);
      sharp_faces.span.slice(faces).fill(use_flat_shading);
      continue;
    }
    const int corner_a = int(vert_corners[edges_first[i][0]]);
    const int corner_b = int(vert_corners[edges_first[i][1]]);
    for (const int face : faces) {
      face_interp.copy(int(edge_faces[i]), face, 1);
      origindex[face] = int(edge_faces[i]);
      corner_interp.copy(corner_a, face * 4 + 0, 1);
      corner_interp.copy(corner_b, face * 4 + 1, 1);
      corner_interp.copy(corner_b, face * 4 + 2, 1);
      corner_interp.copy(corner_a, face * 4 + 3, 1);
    }
  }

  for (const StringRef name : mesh->uv_map_names()) {
    bke::SpanAttributeWriter uv_map = attributes.lookup_for_write_span<float2>(name);
    if (uv_map) {
      bld_screw_build_uvs(&settings,
                          &plan,
                          BLOOD_V3(positions_orig),
                          BLOOD_EDGES(edges_first.as_span()),
                          BLOOD_SPAN(edge_faces),
                          BLOOD_V2(uv_map.span));
      uv_map.finish();
    }
  }

  bld_screw_build_faces(&settings,
                        &plan,
                        BLOOD_EDGES(edges),
                        BLOOD_SPAN(face_offsets),
                        BLOOD_SPAN(corner_verts),
                        BLOOD_SPAN(corner_edges));

  sharp_faces.finish();
  dst_material_index.finish();

  if ((ltmd->flag & MOD_SCREW_MERGE) && (plan.screw_ofs == 0.0f)) {
    Array<int> merge_map(result->verts_num);
    const int on_axis_num = int(bld_screw_merge_on_axis(
        &settings, &plan, ltmd->merge_dist, BLOOD_V3(positions), BLOOD_SPAN(merge_map)));
    if (on_axis_num) {
      /* TODO(mano-wii): Polygons with all vertices merged are the ones that form duplicates.
       * Therefore the duplicate face test can be skipped. */
      Mesh *merged = geometry::mesh_merge_verts(
          *result, merge_map, on_axis_num * (int(plan.steps) - 1), false);
      BKE_id_free(nullptr, result);
      result = merged;
    }
  }

  return result;
}

static void update_depsgraph(ModifierData *md, const ModifierUpdateDepsgraphContext *ctx)
{
  ScrewModifierData *ltmd = reinterpret_cast<ScrewModifierData *>(md);
  if (ltmd->ob_axis != nullptr) {
    DEG_add_object_relation(ctx->node, ltmd->ob_axis, DEG_OB_COMP_TRANSFORM, "Screw Modifier");
    DEG_add_depends_on_transform_relation(ctx->node, "Screw Modifier");
  }
}

static void foreach_ID_link(ModifierData *md, Object *ob, IDWalkFunc walk, void *user_data)
{
  ScrewModifierData *ltmd = reinterpret_cast<ScrewModifierData *>(md);

  walk(user_data, ob, reinterpret_cast<ID **>(&ltmd->ob_axis), IDWALK_CB_NOP);
}

static void panel_draw(const bContext * /*C*/, Panel *panel)
{
  ui::Layout *sub, *row, *col;
  ui::Layout &layout = *panel->layout;
  const ui::eUI_Item_Flag toggles_flag = ui::ITEM_R_TOGGLE | ui::ITEM_R_FORCE_BLANK_DECORATE;

  PointerRNA *ptr = modifier_panel_get_property_pointers(panel, nullptr);

  PointerRNA screw_obj_ptr = RNA_pointer_get(ptr, "object");

  layout.use_property_split_set(true);

  col = &layout.column(false);
  col->prop(ptr, "angle", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  row = &col->row(false);
  row->active_set(!screw_obj_ptr || !RNA_boolean_get(ptr, "use_object_screw_offset"));
  row->prop(ptr, "screw_offset", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  col->prop(ptr, "iterations", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  layout.separator();
  col = &layout.column(false);
  row = &col->row(false);
  row->prop(ptr, "axis", ui::ITEM_R_EXPAND, std::nullopt, ICON_NONE);
  col->prop(ptr, "object", UI_ITEM_NONE, IFACE_("Axis Object"), ICON_NONE);
  sub = &col->column(false);
  sub->active_set(screw_obj_ptr);
  sub->prop(ptr, "use_object_screw_offset", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  layout.separator();

  col = &layout.column(true);
  col->prop(ptr, "steps", UI_ITEM_NONE, IFACE_("Steps Viewport"), ICON_NONE);
  col->prop(ptr, "render_steps", UI_ITEM_NONE, IFACE_("Render"), ICON_NONE);

  layout.separator();

  row = &layout.row(true, IFACE_("Merge"));
  row->prop(ptr, "use_merge_vertices", UI_ITEM_NONE, "", ICON_NONE);
  sub = &row->row(true);
  sub->active_set(RNA_boolean_get(ptr, "use_merge_vertices"));
  sub->prop(ptr, "merge_threshold", UI_ITEM_NONE, "", ICON_NONE);

  layout.separator();

  row = &layout.row(true, IFACE_("Stretch UVs"));
  row->prop(ptr, "use_stretch_u", toggles_flag, IFACE_("U"), ICON_NONE);
  row->prop(ptr, "use_stretch_v", toggles_flag, IFACE_("V"), ICON_NONE);

  modifier_error_message_draw(layout, ptr);
}

static void normals_panel_draw(const bContext * /*C*/, Panel *panel)
{
  ui::Layout &layout = *panel->layout;

  PointerRNA *ptr = modifier_panel_get_property_pointers(panel, nullptr);

  layout.use_property_split_set(true);

  ui::Layout &col = layout.column(false);
  col.prop(ptr, "use_smooth_shade", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  col.prop(ptr, "use_normal_calculate", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  col.prop(ptr, "use_normal_flip", UI_ITEM_NONE, std::nullopt, ICON_NONE);
}

static void panel_register(ARegionType *region_type)
{
  PanelType *panel_type = modifier_panel_register(region_type, eModifierType_Screw, panel_draw);
  modifier_subpanel_register(
      region_type, "normals", "Normals", nullptr, normals_panel_draw, panel_type);
}

ModifierTypeInfo modifierType_Screw = {
    /*idname*/ "Screw",
    /*name*/ N_("Screw"),
    /*struct_name*/ "ScrewModifierData",
    /*struct_size*/ sizeof(ScrewModifierData),
    /*srna*/ &RNA_ScrewModifier,
    /*type*/ ModifierTypeType::Constructive,

    /*flags*/ eModifierTypeFlag_AcceptsMesh | eModifierTypeFlag_AcceptsCVs |
        eModifierTypeFlag_SupportsEditmode | eModifierTypeFlag_EnableInEditmode,
    /*icon*/ ICON_MOD_SCREW,

    /*new_data*/ new_data,
    /*copy_data*/ BKE_modifier_copy_data_default<ScrewModifierData>,
    /*free_data*/ BKE_modifier_free_data_default<ScrewModifierData>,

    /*deform_verts*/ nullptr,
    /*deform_matrices*/ nullptr,
    /*deform_verts_EM*/ nullptr,
    /*deform_matrices_EM*/ nullptr,
    /*modify_mesh*/ modify_mesh,
    /*modify_geometry_set*/ nullptr,

    /*required_data_mask*/ nullptr,
    /*is_disabled*/ nullptr,
    /*update_depsgraph*/ update_depsgraph,
    /*depends_on_time*/ nullptr,
    /*depends_on_normals*/ nullptr,
    /*foreach_ID_link*/ foreach_ID_link,
    /*foreach_tex_link*/ nullptr,
    /*free_runtime_data*/ nullptr,
    /*panel_register*/ panel_register,
    /*blend_write*/ nullptr,
    /*blend_read*/ nullptr,
    /*foreach_cache*/ nullptr,
    /*foreach_working_space_color*/ nullptr,
};

}  // namespace blender
