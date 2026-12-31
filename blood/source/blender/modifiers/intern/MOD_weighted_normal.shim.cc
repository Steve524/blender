/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `MOD_weighted_normal.blood`. */

#include "MEM_guardedalloc.h"

#include "BLI_array_utils.hh"
#include "BLI_math_vector_c.hh"

#include "BLT_translation.hh"

#include "DNA_mesh_types.h"
#include "DNA_meshdata_types.h"
#include "DNA_screen_types.h"

#include "BKE_attribute.hh"
#include "BKE_context.hh"
#include "BKE_deform.hh"
#include "BKE_lib_id.hh"
#include "BKE_mesh.hh"
#include "BKE_screen.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "MOD_modifiertypes.hh"
#include "MOD_ui_common.hh"
#include "MOD_util.hh"

#include "bmesh.hh"

#include "mod_shim.hh"

namespace blender {

/** Blood does not export the types that only callbacks use. Keep this the same as over there. */
struct ModePair {
  float val;     /* Contains mode based value (face area / corner angle). */
  int32_t index; /* Index value per face or per loop. */
};

static_assert(MOD_WEIGHTEDNORMAL_MODE_FACE == 0 && MOD_WEIGHTEDNORMAL_MODE_ANGLE == 1);

/* Sorting function used in modifier, sorts in decreasing order. */
static int modepair_cmp_by_val_inverse(const void *p1, const void *p2)
{
  ModePair *r1 = static_cast<ModePair *>(const_cast<void *>(p1));
  ModePair *r2 = static_cast<ModePair *>(const_cast<void *>(p2));

  return (r1->val < r2->val) ? 1 : ((r1->val > r2->val) ? -1 : 0);
}

static void sort_values(ModePair *values, const size_t values_num)
{
  qsort(values, values_num, sizeof(*values), modepair_cmp_by_val_inverse);
}

struct WeightedNormalData {
  Span<float3> vert_positions;
  Span<float3> vert_normals;
  MutableSpan<bool> sharp_edges;

  Span<int> face_offsets;
  Span<int> corner_verts;
  Span<int> corner_edges;
  GroupedSpan<int> vert_to_face_map;
  MutableSpan<short2> clnors;

  OffsetIndices<int> faces;
  Span<float3> face_normals;
  VArraySpan<bool> sharp_faces;
  VArraySpan<int> face_strength;

  /** Vertices that are used, or empty for all. */
  Array<uint8_t> used_verts;

  blender_weighted_normal_Settings settings;
};

/** Gets one normal for each item, a vertex or smooth fan. */
static void weigh_faces(const WeightedNormalData &wn_data,
                        const Span<int> corner_items,
                        MutableSpan<float3> r_item_normals)
{
  bld_weighted_normal_weigh_faces(&wn_data.settings,
                                  BLOOD_V3(wn_data.vert_positions),
                                  BLOOD_SPAN(wn_data.face_offsets),
                                  BLOOD_SPAN(wn_data.corner_verts),
                                  BLOOD_V3(wn_data.face_normals),
                                  BLOOD_SPAN(corner_items),
                                  BLOOD_SPAN(wn_data.used_verts),
                                  BLOOD_SPAN(wn_data.face_strength),
                                  uint64_t(sort_values),
                                  BLOOD_V3(r_item_normals));
}

static void apply_weights_vertex_normal(const WeightedNormalModifierData *wnmd,
                                        WeightedNormalData &wn_data)
{
  const bool keep_sharp = (wnmd->flag & MOD_WEIGHTEDNORMAL_KEEP_SHARP) != 0;
  if (!keep_sharp && wn_data.used_verts.is_empty()) {
    /* TODO: Ideally, we could add an option to `BKE_mesh_normals_loop_custom_[from_verts_]set()`
     * to keep current clnors instead of resetting them to default auto-computed ones,
     * when given new custom normal is zero-vec.
     * But this is not exactly trivial change, better to keep this optimization for later...
     */
    Array<float3> vert_normals(wn_data.vert_positions.size());
    weigh_faces(wn_data, wn_data.corner_verts, vert_normals);
    bke::mesh::normals_corner_custom_set_from_verts(wn_data.vert_positions,
                                                    wn_data.faces,
                                                    wn_data.corner_verts,
                                                    wn_data.corner_edges,
                                                    wn_data.vert_to_face_map,
                                                    wn_data.vert_normals,
                                                    wn_data.face_normals,
                                                    wn_data.sharp_faces,
                                                    wn_data.sharp_edges,
                                                    vert_normals,
                                                    wn_data.clnors);
    return;
  }

  /* The current normals, and the smooth fans if those are needed. */
  bke::mesh::CornerNormalSpaceArray lnors_spacearr;
  Array<float3> corner_normals(wn_data.corner_verts.size());
  bke::mesh::normals_calc_corners(wn_data.vert_positions,
                                  wn_data.faces,
                                  wn_data.corner_verts,
                                  wn_data.corner_edges,
                                  wn_data.vert_to_face_map,
                                  wn_data.face_normals,
                                  wn_data.sharp_edges,
                                  wn_data.sharp_faces,
                                  wn_data.clnors,
                                  keep_sharp ? &lnors_spacearr : nullptr,
                                  corner_normals);

  const Span<int> corner_items = keep_sharp ? lnors_spacearr.corner_space_indices.as_span() :
                                              wn_data.corner_verts;
  Array<float3> item_normals(keep_sharp ? lnors_spacearr.spaces.size() :
                                          wn_data.vert_positions.size());
  weigh_faces(wn_data, corner_items, item_normals);
  bld_weighted_normal_set_corner_normals(
      BLOOD_V3(item_normals), BLOOD_SPAN(corner_items), BLOOD_V3(corner_normals));

  bke::mesh::normals_corner_custom_set(wn_data.vert_positions,
                                       wn_data.faces,
                                       wn_data.corner_verts,
                                       wn_data.corner_edges,
                                       wn_data.vert_to_face_map,
                                       wn_data.vert_normals,
                                       wn_data.face_normals,
                                       wn_data.sharp_faces,
                                       wn_data.sharp_edges,
                                       corner_normals,
                                       wn_data.clnors);
}

static Mesh *modify_mesh(ModifierData *md, const ModifierEvalContext *ctx, Mesh *mesh)
{
  WeightedNormalModifierData *wnmd = reinterpret_cast<WeightedNormalModifierData *>(md);

  Mesh *result;
  result = id_cast<Mesh *>(BKE_id_copy_ex(nullptr, &mesh->id, nullptr, LIB_ID_COPY_LOCALIZE));

  const Span<float3> positions = mesh->vert_positions();
  const OffsetIndices faces = result->faces();
  const Span<int> corner_verts = mesh->corner_verts();
  const Span<int> corner_edges = mesh->corner_edges();

  /* Right now:
   * If weight = 50 then all faces are given equal weight.
   * If weight > 50 then more weight given to faces with larger values (face area / corner angle).
   * If weight < 50 then more weight given to faces with lesser values. However current calculation
   * does not converge to min/max.
   */
  float weight = float(wnmd->weight) / 50.0f;
  if (wnmd->weight == 100) {
    weight = float(SHRT_MAX);
  }
  else if (wnmd->weight == 1) {
    weight = 1 / float(SHRT_MAX);
  }
  else if ((weight - 1) * 25 > 1) {
    weight = (weight - 1) * 25;
  }

  const MDeformVert *dvert;
  int defgrp_index;
  MOD_get_vgroup(ctx->object, mesh, wnmd->defgrp_name, &dvert, &defgrp_index);

  bke::MutableAttributeAccessor attributes = result->attributes_for_write();
  bke::SpanAttributeWriter<bool> sharp_edges = attributes.ensure_for_write_span<bool>(
      "sharp_edge", bke::AttrDomain::Edge);
  bke::mesh_custom_normals_to_tangent_space(*result);
  bke::SpanAttributeWriter clnors = attributes.ensure_for_write_span<short2>(
      "custom_normal", bke::AttrDomain::Corner);

  WeightedNormalData wn_data{};
  wn_data.vert_positions = positions;
  wn_data.vert_normals = result->vert_normals();
  wn_data.sharp_edges = sharp_edges.span;

  wn_data.corner_verts = corner_verts;
  wn_data.corner_edges = corner_edges;
  wn_data.vert_to_face_map = result->vert_to_face_map();
  wn_data.clnors = clnors.span;

  wn_data.faces = faces;
  wn_data.face_offsets = result->face_offsets();
  wn_data.face_normals = mesh->face_normals_true();
  wn_data.sharp_faces = *attributes.lookup<bool>("sharp_face", bke::AttrDomain::Face);
  if (wnmd->flag & MOD_WEIGHTEDNORMAL_FACE_INFLUENCE) {
    wn_data.face_strength = *attributes.lookup<int>(MOD_WEIGHTEDNORMALS_FACEWEIGHT_CDLAYER_ID,
                                                    bke::AttrDomain::Face);
  }

  if (dvert != nullptr) {
    const bool use_invert_vgroup = (wnmd->flag & MOD_WEIGHTEDNORMAL_INVERT_VGROUP) != 0;
    wn_data.used_verts.reinitialize(positions.size());
    for (const int i : positions.index_range()) {
      const bool in_group = BKE_defvert_find_index(&dvert[i], defgrp_index) != nullptr;
      wn_data.used_verts[i] = in_group != use_invert_vgroup;
    }
  }

  wn_data.settings = {};
  wn_data.settings.weight = weight;
  wn_data.settings.threshold = wnmd->thresh;
  wn_data.settings.mode = wnmd->mode;
  wn_data.settings.weakest_strength = FACE_STRENGTH_WEAK;

  apply_weights_vertex_normal(wnmd, wn_data);

  result->runtime->is_original_bmesh = false;

  sharp_edges.finish();
  clnors.finish();

  return result;
}

static ModifierData *new_data()
{
  return &MEM_new<WeightedNormalModifierData>(__func__)->modifier;
}

static void required_data_mask(ModifierData *md, CustomData_MeshMasks *r_cddata_masks)
{
  WeightedNormalModifierData *wnmd = reinterpret_cast<WeightedNormalModifierData *>(md);

  if (wnmd->defgrp_name[0] != '\0') {
    r_cddata_masks->vmask |= CD_MASK_MDEFORMVERT;
  }

  if (wnmd->flag & MOD_WEIGHTEDNORMAL_FACE_INFLUENCE) {
    r_cddata_masks->pmask |= CD_MASK_PROP_INT32;
  }
}

static void panel_draw(const bContext * /*C*/, Panel *panel)
{
  ui::Layout &layout = *panel->layout;

  PointerRNA ob_ptr;
  PointerRNA *ptr = modifier_panel_get_property_pointers(panel, &ob_ptr);

  layout.use_property_split_set(true);

  layout.prop(ptr, "mode", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  layout.prop(ptr, "weight", UI_ITEM_NONE, IFACE_("Weight"), ICON_NONE);
  layout.prop(ptr, "thresh", UI_ITEM_NONE, IFACE_("Threshold"), ICON_NONE);

  ui::Layout &col = layout.column(false);
  col.prop(ptr, "keep_sharp", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  col.prop(ptr, "use_face_influence", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  modifier_vgroup_ui(layout, ptr, &ob_ptr, "vertex_group", "invert_vertex_group", std::nullopt);

  modifier_error_message_draw(layout, ptr);
}

static void panel_register(ARegionType *region_type)
{
  modifier_panel_register(region_type, eModifierType_WeightedNormal, panel_draw);
}

ModifierTypeInfo modifierType_WeightedNormal = {
    /*idname*/ "WeightedNormal",
    /*name*/ N_("WeightedNormal"),
    /*struct_name*/ "WeightedNormalModifierData",
    /*struct_size*/ sizeof(WeightedNormalModifierData),
    /*srna*/ &RNA_WeightedNormalModifier,
    /*type*/ ModifierTypeType::Constructive,
    /*flags*/ eModifierTypeFlag_AcceptsMesh | eModifierTypeFlag_SupportsMapping |
        eModifierTypeFlag_SupportsEditmode | eModifierTypeFlag_EnableInEditmode,
    /*icon*/ ICON_MOD_NORMALEDIT,

    /*new_data*/ new_data,
    /*copy_data*/ BKE_modifier_copy_data_default<WeightedNormalModifierData>,
    /*free_data*/ BKE_modifier_free_data_default<WeightedNormalModifierData>,

    /*deform_verts*/ nullptr,
    /*deform_matrices*/ nullptr,
    /*deform_verts_EM*/ nullptr,
    /*deform_matrices_EM*/ nullptr,
    /*modify_mesh*/ modify_mesh,
    /*modify_geometry_set*/ nullptr,

    /*required_data_mask*/ required_data_mask,
    /*is_disabled*/ nullptr,
    /*update_depsgraph*/ nullptr,
    /*depends_on_time*/ nullptr,
    /*depends_on_normals*/ nullptr,
    /*foreach_ID_link*/ nullptr,
    /*foreach_tex_link*/ nullptr,
    /*free_runtime_data*/ nullptr,
    /*panel_register*/ panel_register,
    /*blend_write*/ nullptr,
    /*blend_read*/ nullptr,
    /*foreach_cache*/ nullptr,
    /*foreach_working_space_color*/ nullptr,
};

}  // namespace blender
