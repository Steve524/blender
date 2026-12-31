/* SPDX-FileCopyrightText: 2005 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `MOD_mask.blood`. */

#include "BLI_utildefines.hh"

#include "BLI_array_utils.hh"
#include "BLI_listbase.hh"

#include "BLT_translation.hh"

#include "DNA_armature_types.h"
#include "DNA_mesh_types.h"
#include "DNA_meshdata_types.h"
#include "DNA_modifier_types.h"
#include "DNA_object_types.h"
#include "DNA_screen_types.h"

#include "BKE_action.hh" /* BKE_pose_channel_find_name */
#include "BKE_attribute_legacy_convert.hh"
#include "BKE_customdata.hh"
#include "BKE_deform.hh"
#include "BKE_lib_query.hh"
#include "BKE_mesh.hh"
#include "BKE_modifier.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "DEG_depsgraph_build.hh"

#include "MOD_ui_common.hh"

#include "BLI_array.hh"
#include "BLI_listbase_wrapper.hh"
#include "BLI_vector.hh"

#include "mod_shim.hh"

namespace blender {

static ModifierData *new_data()
{
  return &MEM_new<MaskModifierData>(__func__)->modifier;
}

static void required_data_mask(ModifierData * /*md*/, CustomData_MeshMasks *r_cddata_masks)
{
  r_cddata_masks->vmask |= CD_MASK_MDEFORMVERT;
}

static void foreach_ID_link(ModifierData *md, Object *ob, IDWalkFunc walk, void *user_data)
{
  MaskModifierData *mmd = reinterpret_cast<MaskModifierData *>(md);
  walk(user_data, ob, reinterpret_cast<ID **>(&mmd->ob_arm), IDWALK_CB_NOP);
}

static void update_depsgraph(ModifierData *md, const ModifierUpdateDepsgraphContext *ctx)
{
  MaskModifierData *mmd = reinterpret_cast<MaskModifierData *>(md);
  if (mmd->ob_arm) {
    bArmature *arm = id_cast<bArmature *>(mmd->ob_arm->data);
    /* Tag relationship in depsgraph, but also on the armature. */
    /* TODO(sergey): Is it a proper relation here? */
    DEG_add_object_relation(ctx->node, mmd->ob_arm, DEG_OB_COMP_TRANSFORM, "Mask Modifier");
    arm->flag |= ARM_HAS_VIZ_DEPS;
    DEG_add_depends_on_transform_relation(ctx->node, "Mask Modifier");
  }
}

/* A vertex will be in the mask if a selected bone influences it more than a certain threshold. */
static void compute_vertex_mask__armature_mode(const MDeformVert *dvert,
                                               Mesh *mesh,
                                               Object *armature_ob,
                                               float threshold,
                                               MutableSpan<bool> r_vertex_mask)
{
  /* Element i is true if there is a selected bone that uses vertex group i. */
  Vector<bool> selected_bone_uses_group;

  for (bDeformGroup &def : mesh->vertex_group_names) {
    bPoseChannel *pchan = BKE_pose_channel_find_name(armature_ob->pose, def.name);
    const bool bone_for_group_exists = pchan && pchan->bone_get(*armature_ob) &&
                                       (pchan->flag & POSE_SELECTED);
    selected_bone_uses_group.append(bone_for_group_exists);
  }
  const int64_t total_size = selected_bone_uses_group.size();

  for (int i : r_vertex_mask.index_range()) {
    Span<MDeformWeight> weights(dvert[i].dw, dvert[i].totweight);
    r_vertex_mask[i] = false;

    /* check the groups that vertex is assigned to, and see if it was any use */
    for (const MDeformWeight &dw : weights) {
      if (dw.def_nr >= total_size) {
        continue;
      }
      if (selected_bone_uses_group[dw.def_nr]) {
        if (dw.weight > threshold) {
          r_vertex_mask[i] = true;
          break;
        }
      }
    }
  }
}

/* A vertex will be in the mask if the vertex group influences it more than a certain threshold. */
static void compute_vertex_mask__vertex_group_mode(const MDeformVert *dvert,
                                                   int defgrp_index,
                                                   float threshold,
                                                   MutableSpan<bool> r_vertex_mask)
{
  for (int i : r_vertex_mask.index_range()) {
    const bool found = BKE_defvert_find_weight(&dvert[i], defgrp_index) > threshold;
    r_vertex_mask[i] = found;
  }
}

/** Blood does not export the types that only callbacks use. Keep this the same as over there. */
struct MaskSource {
  int32_t a;
  int32_t b;
  float fac;
};

struct MaskData {
  const Mesh *mesh;
  Mesh *result;
};

static void copy_or_mix(const Mesh &src,
                        Mesh &dst,
                        const bke::AttrDomain domain,
                        const Span<MaskSource> sources)
{
  const bke::LegacyMeshInterpolator interp(src, dst, domain);
  for (int64_t i = 0; i < sources.size();) {
    const MaskSource &source = sources[i];
    if (source.b != -1) {
      interp.mix({source.a, source.b}, Span{1.0f - source.fac, source.fac}, int(i));
      i++;
      continue;
    }
    /* Copy elements that are next to each other together. */
    int num = 1;
    while (i + num < sources.size() && sources[i + num].b == -1 &&
           sources[i + num].a == source.a + num)
    {
      num++;
    }
    interp.copy(source.a, int(i), num);
    i += num;
  }
}

static void copy_elements(const Mesh &src,
                          Mesh &dst,
                          const bke::AttrDomain domain,
                          const Span<int> sources)
{
  const bke::LegacyMeshInterpolator interp(src, dst, domain);
  for (int64_t i = 0; i < sources.size();) {
    int num = 1;
    if (sources[i] != -1) {
      while (i + num < sources.size() && sources[i + num] == sources[i] + num) {
        num++;
      }
      interp.copy(sources[i], int(i), num);
    }
    i += num;
  }
}

static void create_masked_mesh(const uint64_t userdata,
                               const MaskSource *vert_sources,
                               const size_t verts_num,
                               const blender_mod_math_Edge *edges,
                               const size_t edges_num,
                               const int32_t *edge_sources,
                               size_t /*edge_sources_num*/,
                               const int32_t *face_offsets,
                               const size_t faces_num,
                               const int32_t *face_sources,
                               size_t /*face_sources_num*/,
                               const int32_t *corner_verts,
                               const size_t corners_num,
                               const int32_t *corner_edges,
                               size_t /*corner_edges_num*/,
                               const MaskSource *corner_sources,
                               size_t /*corner_sources_num*/)
{
  MaskData &data = *reinterpret_cast<MaskData *>(userdata);
  const Mesh &mesh = *data.mesh;
  Mesh *result = BKE_mesh_new_nomain_from_template(
      &mesh, int(verts_num), int(edges_num), int(faces_num), int(corners_num));
  data.result = result;

  copy_or_mix(mesh, *result, bke::AttrDomain::Point, Span(vert_sources, verts_num));
  copy_elements(mesh, *result, bke::AttrDomain::Edge, Span(edge_sources, edges_num));
  copy_elements(mesh, *result, bke::AttrDomain::Face, Span(face_sources, faces_num));
  copy_or_mix(mesh, *result, bke::AttrDomain::Corner, Span(corner_sources, corners_num));

  result->edges_for_write().copy_from(Span(reinterpret_cast<const int2 *>(edges), edges_num));
  if (faces_num) {
    result->face_offsets_for_write().drop_back(1).copy_from(Span(face_offsets, faces_num));
  }
  result->corner_verts_for_write().copy_from(Span(corner_verts, corners_num));
  result->corner_edges_for_write().copy_from(Span(corner_edges, corners_num));
}

/* Components of the algorithm:
 * 1. Figure out which vertices should be present in the output mesh.
 * 2. Find edges and faces only using those vertices (in Blood).
 * 3. Create a new mesh that only uses the found vertices, edges and faces.
 */
static Mesh *modify_mesh(ModifierData *md, const ModifierEvalContext * /*ctx*/, Mesh *mesh)
{
  MaskModifierData *mmd = reinterpret_cast<MaskModifierData *>(md);
  const bool invert_mask = mmd->flag & MOD_MASK_INV;
  const bool use_interpolation = mmd->mode == MOD_MASK_MODE_VGROUP &&
                                 (mmd->flag & MOD_MASK_SMOOTH);

  /* Return empty or input mesh when there are no vertex groups. */
  const Span<MDeformVert> dverts = mesh->deform_verts();
  if (dverts.is_empty()) {
    return invert_mask ? mesh : BKE_mesh_new_nomain_from_template(mesh, 0, 0, 0, 0);
  }

  /* Quick test to see if we can return early. */
  if (!ELEM(mmd->mode, MOD_MASK_MODE_ARM, MOD_MASK_MODE_VGROUP) || (mesh->verts_num == 0) ||
      mesh->vertex_group_names.is_empty())
  {
    return mesh;
  }

  int defgrp_index = -1;

  Array<bool> vertex_mask;
  if (mmd->mode == MOD_MASK_MODE_ARM) {
    Object *armature_ob = mmd->ob_arm;

    /* Return input mesh if there is no armature with bones. */
    if (ELEM(nullptr, armature_ob, armature_ob->pose)) {
      return mesh;
    }

    vertex_mask = Array<bool>(mesh->verts_num);
    compute_vertex_mask__armature_mode(
        dverts.data(), mesh, armature_ob, mmd->threshold, vertex_mask);
  }
  else {
    BLI_assert(mmd->mode == MOD_MASK_MODE_VGROUP);
    defgrp_index = BKE_id_defgroup_name_index(&mesh->id, mmd->vgroup);

    /* Return input mesh if the vertex group does not exist. */
    if (defgrp_index == -1) {
      return mesh;
    }

    vertex_mask = Array<bool>(mesh->verts_num);
    compute_vertex_mask__vertex_group_mode(
        dverts.data(), defgrp_index, mmd->threshold, vertex_mask);
  }

  if (invert_mask) {
    array_utils::invert_booleans(vertex_mask);
  }

  const Array<uint8_t> mask{vertex_mask.as_span()};
  const Array<float> weights = vgroup_weights(
      use_interpolation ? dverts.data() : nullptr, defgrp_index, dverts.index_range());
  MaskData data = {mesh, nullptr};
  bld_mod_mask_build(BLOOD_SPAN(mask),
                     BLOOD_EDGES(mesh->edges()),
                     BLOOD_SPAN(mesh->face_offsets()),
                     BLOOD_SPAN(mesh->corner_verts()),
                     BLOOD_SPAN(mesh->corner_edges()),
                     BLOOD_SPAN(weights),
                     mmd->threshold,
                     use_interpolation,
                     uint64_t(create_masked_mesh),
                     uint64_t(&data));
  /* Without a result, the topology is broken in a way that C++ would crash on. */
  return data.result ? data.result : mesh;
}

static bool is_disabled(const Scene * /*scene*/, ModifierData *md, bool /*use_render_params*/)
{
  MaskModifierData *mmd = reinterpret_cast<MaskModifierData *>(md);

  /* The object type check is only needed here in case we have a placeholder
   * object assigned (because the library containing the armature is missing).
   *
   * In other cases it should be impossible to have a type mismatch.
   */
  return mmd->ob_arm && mmd->ob_arm->type != OB_ARMATURE;
}

static void panel_draw(const bContext * /*C*/, Panel *panel)
{
  ui::Layout &layout = *panel->layout;

  PointerRNA ob_ptr;
  PointerRNA *ptr = modifier_panel_get_property_pointers(panel, &ob_ptr);

  int mode = RNA_enum_get(ptr, "mode");

  layout.prop(ptr, "mode", ui::ITEM_R_EXPAND, std::nullopt, ICON_NONE);

  layout.use_property_split_set(true);

  if (mode == MOD_MASK_MODE_ARM) {
    ui::Layout &row = layout.row(true);
    row.prop(ptr, "armature", UI_ITEM_NONE, std::nullopt, ICON_NONE);
    ui::Layout &sub = row.row(true);
    sub.use_property_decorate_set(false);
    sub.prop(ptr, "invert_vertex_group", UI_ITEM_NONE, "", ICON_ARROW_LEFTRIGHT);
  }
  else if (mode == MOD_MASK_MODE_VGROUP) {
    modifier_vgroup_ui(layout, ptr, &ob_ptr, "vertex_group", "invert_vertex_group", std::nullopt);
    layout.prop(ptr, "use_smooth", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  }

  layout.prop(ptr, "threshold", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  modifier_error_message_draw(layout, ptr);
}

static void panel_register(ARegionType *region_type)
{
  modifier_panel_register(region_type, eModifierType_Mask, panel_draw);
}

ModifierTypeInfo modifierType_Mask = {
    /*idname*/ "Mask",
    /*name*/ N_("Mask"),
    /*struct_name*/ "MaskModifierData",
    /*struct_size*/ sizeof(MaskModifierData),
    /*srna*/ &RNA_MaskModifier,
    /*type*/ ModifierTypeType::Nonconstructive,
    /*flags*/
    (eModifierTypeFlag_AcceptsMesh | eModifierTypeFlag_SupportsMapping |
     eModifierTypeFlag_SupportsEditmode),
    /*icon*/ ICON_MOD_MASK,

    /*new_data*/ new_data,
    /*copy_data*/ BKE_modifier_copy_data_default<MaskModifierData>,
    /*free_data*/ BKE_modifier_free_data_default<MaskModifierData>,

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
