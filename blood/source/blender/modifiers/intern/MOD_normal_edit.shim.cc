/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `MOD_normal_edit.blood`. */

#include <cstring>

#include "MEM_guardedalloc.h"

#include "BLI_utildefines.hh"

#include "BLI_bit_vector.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_c.hh"

#include "BLT_translation.hh"

#include "DNA_mesh_types.h"
#include "DNA_object_types.h"
#include "DNA_screen_types.h"

#include "BKE_attribute.hh"
#include "BKE_deform.hh"
#include "BKE_lib_id.hh"
#include "BKE_lib_query.hh"
#include "BKE_mesh.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "MOD_ui_common.hh"
#include "MOD_util.hh"

#include "mod_shim.hh"

namespace blender {

/** The center of `target` in the space of `ob`. */
static float3 target_center(const Object *ob, const Object *target)
{
  float inv_obmat[4][4];
  float3 center;
  invert_m4_m4(inv_obmat, ob->object_to_world().ptr());
  mul_v3_m4v3(center, inv_obmat, target->object_to_world().location());
  return center;
}

static void radial_normals(const NormalEditModifierData *enmd,
                           const Object *ob,
                           const Span<float3> positions,
                           const Span<int> corner_verts,
                           MutableSpan<float3> nos)
{
  float3 offset(0.0f);
  float3 size(0.0f);
  if (const Object *ob_target = enmd->target) {
    /* Using 'scale' as 'size' here. The input object is typically an empty
     * who's scale is used to define an ellipsoid instead of a simple sphere. */

    /* Not we are not interested in signs here - they are even troublesome actually,
     * due to security clamping! */
    size = math::abs(float3(ob_target->scale));
    /* No need to take into account the target's space here, see #44027. */
    offset = -target_center(ob, ob_target);
  }
  else if (!is_zero_v3(enmd->offset)) {
    offset = -float3(enmd->offset);
  }
  bld_normal_edit_radial(BLOOD_V3(positions),
                         BLOOD_SPAN(corner_verts),
                         blood_v3(&offset),
                         blood_v3(&size),
                         enmd->target != nullptr,
                         BLOOD_V3(nos));
}

static void directional_normals(const NormalEditModifierData *enmd,
                                const Object *ob,
                                const Span<float3> positions,
                                const Span<int> corner_verts,
                                MutableSpan<float3> nos)
{
  /* Get target's center coordinates in ob local coordinates. */
  float mat[4][4];
  float3 target_co;
  invert_m4_m4(mat, ob->object_to_world().ptr());
  mul_m4_m4m4(mat, mat, enmd->target->object_to_world().ptr());
  copy_v3_v3(target_co, mat[3]);

  if (enmd->flag & MOD_NORMALEDIT_USE_DIRECTION_PARALLEL) {
    float3 no;
    sub_v3_v3v3(no, target_co, enmd->offset);
    normalize_v3(no);
    nos.fill(no);
    return;
  }
  const float3 offset = -target_center(ob, enmd->target);
  bld_normal_edit_directional(BLOOD_V3(positions),
                              BLOOD_SPAN(corner_verts),
                              blood_v3(&offset),
                              blood_v3(&target_co),
                              BLOOD_V3(nos));
}

/* Check face normals and new loop normals are compatible, otherwise flip faces
 * (and invert matching face normals). */
static void faces_check_flip(Mesh &mesh, MutableSpan<float3> nos, const Span<float3> face_normals)
{
  Array<uint8_t> flipped(mesh.faces_num);
  bld_normal_edit_find_flipped(BLOOD_SPAN(mesh.face_offsets()),
                               BLOOD_V3(face_normals),
                               BLOOD_V3(nos),
                               BLOOD_SPAN(flipped));
  IndexMaskMemory memory;
  const IndexMask faces_to_flip = IndexMask::from_predicate(
      flipped.index_range(), memory, [&](const int i) { return flipped[i] != 0; });
  bke::mesh_flip_faces(mesh, faces_to_flip);
}

static bool is_valid_target(NormalEditModifierData *enmd)
{
  if (enmd->mode == MOD_NORMALEDIT_MODE_RADIAL) {
    return true;
  }
  if ((enmd->mode == MOD_NORMALEDIT_MODE_DIRECTIONAL) && enmd->target) {
    return true;
  }
  return false;
}

static bool is_valid_target_with_error(const Object *ob, NormalEditModifierData *enmd)
{
  if (is_valid_target(enmd)) {
    return true;
  }
  BKE_modifier_set_error(ob, reinterpret_cast<ModifierData *>(enmd), "Invalid target settings");
  return false;
}

static Mesh *normalEditModifier_do(NormalEditModifierData *enmd,
                                   const ModifierEvalContext *ctx,
                                   Object *ob,
                                   Mesh *mesh)
{
  const bool use_invert_vgroup = ((enmd->flag & MOD_NORMALEDIT_INVERT_VGROUP) != 0);
  const bool use_current_clnors = !((enmd->mix_mode == MOD_NORMALEDIT_MIX_COPY) &&
                                    (enmd->mix_factor == 1.0f) && (enmd->defgrp_name[0] == '\0') &&
                                    (enmd->mix_limit == float(M_PI)));

  /* Do not run that modifier at all if auto-smooth is disabled! */
  if (!is_valid_target_with_error(ctx->object, enmd) || mesh->corners_num == 0) {
    return mesh;
  }

  Mesh *result;
  if (mesh->edges().data() == (id_cast<Mesh *>(ob->data))->edges().data()) {
    /* We need to duplicate data here, otherwise setting custom normals
     * (which may also affect sharp edges) could
     * modify original mesh, see #43671. */
    result = id_cast<Mesh *>(BKE_id_copy_ex(nullptr, &mesh->id, nullptr, LIB_ID_COPY_LOCALIZE));
  }
  else {
    result = mesh;
  }

  const Span<float3> positions = result->vert_positions();
  const OffsetIndices faces = result->faces();
  MutableSpan<int> corner_verts = result->corner_verts_for_write();
  MutableSpan<int> corner_edges = result->corner_edges_for_write();

  int defgrp_index;
  const MDeformVert *dvert;

  Array<float3> corner_normals;

  bke::MutableAttributeAccessor attributes = result->attributes_for_write();
  bke::SpanAttributeWriter<bool> sharp_edges = attributes.ensure_for_write_span<bool>(
      "sharp_edge", bke::AttrDomain::Edge);
  bke::mesh_custom_normals_to_tangent_space(*result);
  bke::SpanAttributeWriter custom_nors_dst = attributes.ensure_for_write_span<short2>(
      "custom_normal", bke::AttrDomain::Corner);

  if (use_current_clnors) {
    corner_normals.reinitialize(corner_verts.size());
    const VArraySpan sharp_faces = *attributes.lookup<bool>("sharp_face", bke::AttrDomain::Face);
    bke::mesh::normals_calc_corners(positions,
                                    faces,
                                    corner_verts,
                                    corner_edges,
                                    result->vert_to_face_map(),
                                    result->face_normals_true(),
                                    sharp_edges.span,
                                    sharp_faces,
                                    custom_nors_dst.span,
                                    nullptr,
                                    corner_normals);
  }

  MOD_get_vgroup(ob, result, enmd->defgrp_name, &dvert, &defgrp_index);

  Array<float3> nos(corner_verts.size());
  if (enmd->mode == MOD_NORMALEDIT_MODE_RADIAL) {
    radial_normals(enmd, ob, positions, corner_verts, nos);
  }
  else {
    directional_normals(enmd, ob, positions, corner_verts, nos);
  }

  if (!corner_normals.is_empty()) {
    Array<float> weights = vgroup_weights(dvert, defgrp_index, positions.index_range());
    if (use_invert_vgroup) {
      for (float &weight : weights) {
        weight = 1.0f - weight;
      }
    }
    bld_normal_edit_mix(enmd->mix_mode,
                        enmd->mix_factor,
                        enmd->mix_limit,
                        BLOOD_SPAN(weights),
                        BLOOD_SPAN(corner_verts),
                        BLOOD_V3(corner_normals),
                        BLOOD_V3(nos));
  }

  if ((enmd->flag & MOD_NORMALEDIT_NO_POLYNORS_FIX) == 0) {
    faces_check_flip(*result, nos, result->face_normals_true());
  }
  const VArraySpan sharp_faces = *result->attributes().lookup<bool>("sharp_face",
                                                                    bke::AttrDomain::Face);
  bke::mesh::normals_corner_custom_set(positions,
                                       faces,
                                       corner_verts,
                                       corner_edges,
                                       result->vert_to_face_map(),
                                       result->vert_normals_true(),
                                       result->face_normals_true(),
                                       sharp_faces,
                                       sharp_edges.span,
                                       nos,
                                       custom_nors_dst.span);

  result->runtime->is_original_bmesh = false;

  custom_nors_dst.finish();
  sharp_edges.finish();

  return result;
}

static ModifierData *new_data()
{
  return &MEM_new<NormalEditModifierData>(__func__)->modifier;
}

static void required_data_mask(ModifierData *md, CustomData_MeshMasks *r_cddata_masks)
{
  NormalEditModifierData *enmd = reinterpret_cast<NormalEditModifierData *>(md);

  /* Ask for vertex-groups if we need them. */
  if (enmd->defgrp_name[0] != '\0') {
    r_cddata_masks->vmask |= CD_MASK_MDEFORMVERT;
  }
}

static void foreach_ID_link(ModifierData *md, Object *ob, IDWalkFunc walk, void *user_data)
{
  NormalEditModifierData *enmd = reinterpret_cast<NormalEditModifierData *>(md);

  walk(user_data, ob, reinterpret_cast<ID **>(&enmd->target), IDWALK_CB_NOP);
}

static bool is_disabled(const Scene * /*scene*/, ModifierData *md, bool /*use_render_params*/)
{
  NormalEditModifierData *enmd = reinterpret_cast<NormalEditModifierData *>(md);

  return !is_valid_target(enmd);
}

static void update_depsgraph(ModifierData *md, const ModifierUpdateDepsgraphContext *ctx)
{
  NormalEditModifierData *enmd = reinterpret_cast<NormalEditModifierData *>(md);
  if (enmd->target) {
    DEG_add_object_relation(ctx->node, enmd->target, DEG_OB_COMP_TRANSFORM, "NormalEdit Modifier");
    DEG_add_depends_on_transform_relation(ctx->node, "NormalEdit Modifier");
  }
}

static Mesh *modify_mesh(ModifierData *md, const ModifierEvalContext *ctx, Mesh *mesh)
{
  return normalEditModifier_do(
      reinterpret_cast<NormalEditModifierData *>(md), ctx, ctx->object, mesh);
}

static void panel_draw(const bContext * /*C*/, Panel *panel)
{
  ui::Layout &layout = *panel->layout;

  PointerRNA ob_ptr;
  PointerRNA *ptr = modifier_panel_get_property_pointers(panel, &ob_ptr);

  int mode = RNA_enum_get(ptr, "mode");

  layout.prop(ptr, "mode", ui::ITEM_R_EXPAND, std::nullopt, ICON_NONE);

  layout.use_property_split_set(true);

  layout.prop(ptr, "target", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  ui::Layout &col = layout.column(false);
  col.active_set(mode == MOD_NORMALEDIT_MODE_DIRECTIONAL);
  col.prop(ptr, "use_direction_parallel", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  modifier_error_message_draw(layout, ptr);
}

/* This panel could be open by default, but it isn't currently. */
static void mix_mode_panel_draw(const bContext * /*C*/, Panel *panel)
{
  ui::Layout &layout = *panel->layout;

  PointerRNA ob_ptr;
  PointerRNA *ptr = modifier_panel_get_property_pointers(panel, &ob_ptr);

  layout.use_property_split_set(true);

  layout.prop(ptr, "mix_mode", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  layout.prop(ptr, "mix_factor", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  modifier_vgroup_ui(layout, ptr, &ob_ptr, "vertex_group", "invert_vertex_group", std::nullopt);

  ui::Layout &row = layout.row(true);
  row.prop(ptr, "mix_limit", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  row.prop(ptr,
           "no_polynors_fix",
           UI_ITEM_NONE,
           "",
           (RNA_boolean_get(ptr, "no_polynors_fix") ? ICON_LOCKED : ICON_UNLOCKED));
}

static void offset_panel_draw(const bContext * /*C*/, Panel *panel)
{
  ui::Layout &layout = *panel->layout;

  PointerRNA *ptr = modifier_panel_get_property_pointers(panel, nullptr);

  int mode = RNA_enum_get(ptr, "mode");
  PointerRNA target_ptr = RNA_pointer_get(ptr, "target");
  bool needs_object_offset = (mode == MOD_NORMALEDIT_MODE_RADIAL && !target_ptr) ||
                             (mode == MOD_NORMALEDIT_MODE_DIRECTIONAL &&
                              RNA_boolean_get(ptr, "use_direction_parallel"));

  layout.use_property_split_set(true);

  layout.active_set(needs_object_offset);
  layout.prop(ptr, "offset", UI_ITEM_NONE, std::nullopt, ICON_NONE);
}

static void panel_register(ARegionType *region_type)
{
  PanelType *panel_type = modifier_panel_register(
      region_type, eModifierType_NormalEdit, panel_draw);
  modifier_subpanel_register(region_type, "mix", "Mix", nullptr, mix_mode_panel_draw, panel_type);
  modifier_subpanel_register(
      region_type, "offset", "Offset", nullptr, offset_panel_draw, panel_type);
}

ModifierTypeInfo modifierType_NormalEdit = {
    /*idname*/ "NormalEdit",
    /*name*/ N_("NormalEdit"),
    /*struct_name*/ "NormalEditModifierData",
    /*struct_size*/ sizeof(NormalEditModifierData),
    /*srna*/ &RNA_NormalEditModifier,
    /*type*/ ModifierTypeType::Constructive,
    /*flags*/ eModifierTypeFlag_AcceptsMesh | eModifierTypeFlag_SupportsMapping |
        eModifierTypeFlag_SupportsEditmode | eModifierTypeFlag_EnableInEditmode,
    /*icon*/ ICON_MOD_NORMALEDIT,

    /*new_data*/ new_data,
    /*copy_data*/ BKE_modifier_copy_data_default<NormalEditModifierData>,
    /*free_data*/ BKE_modifier_free_data_default<NormalEditModifierData>,

    /*deform_verts*/ nullptr,
    /*deform_matrices*/ nullptr,
    /*deform_verts_EM*/ nullptr,
    /*deform_matrices_EM*/ nullptr,
    /*modify_mesh*/ modify_mesh,
    /*modify_geometry_set*/ nullptr,

    /*required_data_mask*/ required_data_mask,
    /*is_disabled*/ is_disabled,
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
