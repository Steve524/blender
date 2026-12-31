/* SPDX-FileCopyrightText: 2005 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `MOD_meshdeform.blood`. */

#include "BLI_utildefines.hh"

#include "BLI_array.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_simd.hh"
#include "BLI_task.hh"

#include "BLT_translation.hh"

#include "DNA_meshdata_types.h"
#include "DNA_object_types.h"
#include "DNA_screen_types.h"

#include "BKE_deform.hh"
#include "BKE_lib_query.hh"
#include "BKE_mesh_wrapper.hh"
#include "BKE_modifier.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "BLO_read_write.hh"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "MEM_guardedalloc.h"

#include "DEG_depsgraph.hh"

#include "MOD_ui_common.hh"
#include "MOD_util.hh"

#include "mod_shim.hh"

namespace blender {

static ModifierData *new_data()
{
  return &MEM_new<MeshDeformModifierData>(__func__)->modifier;
}

static void free_data(ModifierData *md)
{
  MeshDeformModifierData *mmd = reinterpret_cast<MeshDeformModifierData *>(md);

  implicit_sharing::free_shared_data(&mmd->bindinfluences, &mmd->bindinfluences_sharing_info);
  implicit_sharing::free_shared_data(&mmd->bindoffsets, &mmd->bindoffsets_sharing_info);
  implicit_sharing::free_shared_data(&mmd->bindcagecos, &mmd->bindcagecos_sharing_info);
  implicit_sharing::free_shared_data(&mmd->dyngrid, &mmd->dyngrid_sharing_info);
  implicit_sharing::free_shared_data(&mmd->dyninfluences, &mmd->dyninfluences_sharing_info);
  implicit_sharing::free_shared_data(&mmd->dynverts, &mmd->dynverts_sharing_info);
  if (mmd->bindweights) {
    MEM_delete(mmd->bindweights); /* deprecated */
  }
  if (mmd->bindcos) {
    MEM_delete(mmd->bindcos); /* deprecated */
  }
  MEM_delete(mmd);
}

static ModifierData *copy_data(const ModifierData *md, const int /*flag*/)
{
  const MeshDeformModifierData *mmd = reinterpret_cast<const MeshDeformModifierData *>(md);
  MeshDeformModifierData *tmmd = MEM_new<MeshDeformModifierData>(__func__, *mmd);

  implicit_sharing::copy_shared_pointer(mmd->bindinfluences,
                                        mmd->bindinfluences_sharing_info,
                                        &tmmd->bindinfluences,
                                        &tmmd->bindinfluences_sharing_info);
  implicit_sharing::copy_shared_pointer(mmd->bindoffsets,
                                        mmd->bindoffsets_sharing_info,
                                        &tmmd->bindoffsets,
                                        &tmmd->bindoffsets_sharing_info);
  implicit_sharing::copy_shared_pointer(mmd->bindcagecos,
                                        mmd->bindcagecos_sharing_info,
                                        &tmmd->bindcagecos,
                                        &tmmd->bindcagecos_sharing_info);
  implicit_sharing::copy_shared_pointer(
      mmd->dyngrid, mmd->dyngrid_sharing_info, &tmmd->dyngrid, &tmmd->dyngrid_sharing_info);
  implicit_sharing::copy_shared_pointer(mmd->dyninfluences,
                                        mmd->dyninfluences_sharing_info,
                                        &tmmd->dyninfluences,
                                        &tmmd->dyninfluences_sharing_info);
  implicit_sharing::copy_shared_pointer(
      mmd->dynverts, mmd->dynverts_sharing_info, &tmmd->dynverts, &tmmd->dynverts_sharing_info);
  if (mmd->bindweights) {
    tmmd->bindweights = MEM_dupalloc(mmd->bindweights); /* deprecated */
  }
  if (mmd->bindcos) {
    tmmd->bindcos = MEM_dupalloc(mmd->bindcos); /* deprecated */
  }
  return &tmmd->modifier;
}

static void required_data_mask(ModifierData *md, CustomData_MeshMasks *r_cddata_masks)
{
  MeshDeformModifierData *mmd = reinterpret_cast<MeshDeformModifierData *>(md);

  /* Ask for vertex-groups if we need them. */
  if (mmd->defgrp_name[0] != '\0') {
    r_cddata_masks->vmask |= CD_MASK_MDEFORMVERT;
  }
}

static bool is_disabled(const Scene * /*scene*/, ModifierData *md, bool /*use_render_params*/)
{
  MeshDeformModifierData *mmd = reinterpret_cast<MeshDeformModifierData *>(md);

  /* The object type check is only needed here in case we have a placeholder
   * object assigned (because the library containing the mesh is missing).
   *
   * In other cases it should be impossible to have a type mismatch.
   */
  return !mmd->object || mmd->object->type != OB_MESH;
}

static void foreach_ID_link(ModifierData *md, Object *ob, IDWalkFunc walk, void *user_data)
{
  MeshDeformModifierData *mmd = reinterpret_cast<MeshDeformModifierData *>(md);

  walk(user_data, ob, reinterpret_cast<ID **>(&mmd->object), IDWALK_CB_NOP);
}

static void update_depsgraph(ModifierData *md, const ModifierUpdateDepsgraphContext *ctx)
{
  MeshDeformModifierData *mmd = reinterpret_cast<MeshDeformModifierData *>(md);
  if (mmd->object != nullptr) {
    DEG_add_object_relation(ctx->node, mmd->object, DEG_OB_COMP_TRANSFORM, "Mesh Deform Modifier");
    DEG_add_object_relation(ctx->node, mmd->object, DEG_OB_COMP_GEOMETRY, "Mesh Deform Modifier");
  }
  /* We need our own transformation as well. */
  DEG_add_depends_on_transform_relation(ctx->node, "Mesh Deform Modifier");
}

static_assert(sizeof(MDefInfluence) == sizeof(blender_mesh_deform_Influence));
static_assert(offsetof(MDefInfluence, weight) == offsetof(blender_mesh_deform_Influence, weight));
static_assert(sizeof(MDefCell) == sizeof(blender_mesh_deform_Cell));
static_assert(offsetof(MDefCell, influences_num) == offsetof(blender_mesh_deform_Cell, num));

/** The number of influences in the grid for dynamic binding. */
static int dynamic_influences_num(const MeshDeformModifierData *mmd)
{
  int num = 0;
  const int size = mmd->dyngridsize;
  for (const MDefCell &cell : Span(mmd->dyngrid, int64_t(size) * size * size)) {
    num = std::max(num, cell.offset + cell.influences_num);
  }
  return num;
}

static void meshdeformModifier_do(ModifierData *md,
                                  const ModifierEvalContext *ctx,
                                  Mesh *mesh,
                                  float (*vertexCos)[3],
                                  const int verts_num)
{
  MeshDeformModifierData *mmd = reinterpret_cast<MeshDeformModifierData *>(md);
  Object *ob = ctx->object;

  Mesh *cagemesh;
  const MDeformVert *dvert = nullptr;
  float imat[4][4], cagemat[4][4], iobmat[4][4], icagemat[3][3], cmat[4][4];
  int cage_verts_num, defgrp_index;

  static int recursive_bind_sentinel = 0;

  if (mmd->object == nullptr || (mmd->bindcagecos == nullptr && mmd->bindfunc == nullptr)) {
    return;
  }

  /* Get cage mesh.
   *
   * Only do this is the target object is in edit mode by itself, meaning
   * we don't allow linked edit meshes here.
   * This is because editbmesh_get_mesh_cage_and_final() might easily
   * conflict with the thread which evaluates object which is in the edit
   * mode for this mesh.
   *
   * We'll support this case once granular dependency graph is landed.
   */
  Object *ob_target = mmd->object;
  cagemesh = BKE_modifier_get_evaluated_mesh_from_evaluated_object(ob_target);
  if (cagemesh == nullptr) {
    BKE_modifier_set_error(ctx->object, md, "Cannot get mesh from cage object");
    return;
  }

  /* compute matrices to go in and out of cage object space */
  invert_m4_m4(imat, ob_target->object_to_world().ptr());
  mul_m4_m4m4(cagemat, imat, ob->object_to_world().ptr());
  mul_m4_m4m4(cmat, mmd->bindmat, cagemat);
  invert_m4_m4(iobmat, cmat);
  copy_m3_m4(icagemat, iobmat);

  /* bind weights if needed */
  if (!mmd->bindcagecos) {
    /* progress bar redraw can make this recursive. */
    if (!DEG_is_active(ctx->depsgraph)) {
      BKE_modifier_set_error(ob, md, "Attempt to bind from inactive dependency graph");
      return;
    }
    if (!recursive_bind_sentinel) {
      recursive_bind_sentinel = 1;
      mmd->bindfunc(ob, mmd, cagemesh, reinterpret_cast<float *>(vertexCos), verts_num, cagemat);
      recursive_bind_sentinel = 0;
    }

    return;
  }

  /* verify we have compatible weights */
  cage_verts_num = BKE_mesh_wrapper_vert_len(cagemesh);

  if (mmd->verts_num != verts_num) {
    BKE_modifier_set_error(ob, md, "Vertices changed from %d to %d", mmd->verts_num, verts_num);
    return;
  }
  if (mmd->cage_verts_num != cage_verts_num) {
    BKE_modifier_set_error(
        ob, md, "Cage vertices changed from %d to %d", mmd->cage_verts_num, cage_verts_num);
    return;
  }
  if (mmd->bindcagecos == nullptr) {
    BKE_modifier_set_error(ob, md, "Bind data missing");
    return;
  }

  /* setup deformation data */
  Array<float3> dco(cage_verts_num);
  BKE_mesh_wrapper_vert_coords_copy(cagemesh, dco.as_mutable_span());
  const blender_mod_math_M4 bindmat = blood_m4(mmd->bindmat);
  bld_mesh_deform_cage_offsets(
      &bindmat,
      reinterpret_cast<const blender_mod_math_V3 *>(mmd->bindcagecos),
      size_t(cage_verts_num),
      BLOOD_V3(dco));

  MOD_get_vgroup(ob, mesh, mmd->defgrp_name, &dvert, &defgrp_index);

  blender_mesh_deform_Settings settings = {};
  settings.to_cage = blood_m4(cagemat);
  settings.from_cage = blood_m3(icagemat);
  settings.grid_min = blood_vec(mmd->dyncellmin);
  settings.cell_width = mmd->dyncellwidth;
  settings.grid_size = mmd->dyngridsize;
  settings.defgrp_invert = (mmd->flag & MOD_MDEF_INVERT_VGROUP) != 0;

  const bool is_dynamic = (mmd->flag & MOD_MDEF_DYNAMIC_BIND) != 0;
  const int64_t cells_num = int64_t(mmd->dyngridsize) * mmd->dyngridsize * mmd->dyngridsize;
  const Span<MDefInfluence> influences =
      is_dynamic ? Span(mmd->dyninfluences, dynamic_influences_num(mmd)) :
                   Span(mmd->bindinfluences, mmd->bindoffsets ? mmd->bindoffsets[verts_num] : 0);
  const auto *blood_influences = reinterpret_cast<const blender_mesh_deform_Influence *>(
      influences.data());

  /* Do deformation. */
  threading::parallel_for(IndexRange(verts_num), 256, [&](const IndexRange range) {
    const Array<float> weights = vgroup_weights(dvert, defgrp_index, range);
    if (is_dynamic) {
      bld_mesh_deform_deform_dynamic(
          &settings,
          mmd->dynverts + range.start(),
          size_t(range.size()),
          reinterpret_cast<const blender_mesh_deform_Cell *>(mmd->dyngrid),
          size_t(cells_num),
          blood_influences,
          size_t(influences.size()),
          BLOOD_V3(dco.as_span()),
          BLOOD_SPAN(weights),
          BLOOD_COORDS(vertexCos + range.start(), range.size()));
    }
    else {
      bld_mesh_deform_deform(&settings,
                             uint64_t(range.start()),
                             mmd->bindoffsets,
                             size_t(verts_num) + 1,
                             blood_influences,
                             size_t(influences.size()),
                             BLOOD_V3(dco.as_span()),
                             BLOOD_SPAN(weights),
                             BLOOD_COORDS(vertexCos + range.start(), range.size()));
    }
  });
}

static void deform_verts(ModifierData *md,
                         const ModifierEvalContext *ctx,
                         Mesh *mesh,
                         MutableSpan<float3> positions)
{
  /* if next modifier needs original vertices */
  MOD_previous_vcos_store(md, reinterpret_cast<float (*)[3]>(positions.data()));
  meshdeformModifier_do(
      md, ctx, mesh, reinterpret_cast<float (*)[3]>(positions.data()), positions.size());
}

void BKE_modifier_mdef_compact_influences(ModifierData *md)
{
  MeshDeformModifierData *mmd = reinterpret_cast<MeshDeformModifierData *>(md);

  const float *weights = mmd->bindweights;
  if (!weights) {
    return;
  }

  const int verts_num = mmd->verts_num;
  const int cage_verts_num = mmd->cage_verts_num;

  if (verts_num == 0) {
    MEM_delete(mmd->bindweights);
    mmd->bindweights = nullptr;
    return;
  }

  const size_t weights_num = size_t(verts_num) * size_t(cage_verts_num);
  mmd->influences_num += bld_mesh_deform_count_influences(weights, weights_num);

  /* allocate bind influences */
  mmd->bindinfluences = MEM_new_array<MDefInfluence>(mmd->influences_num, __func__);
  mmd->bindinfluences_sharing_info = implicit_sharing::info_for_mem_free(mmd->bindinfluences);
  mmd->bindoffsets = MEM_new_array_zeroed<int>(size_t(verts_num) + 1, __func__);
  mmd->bindoffsets_sharing_info = implicit_sharing::info_for_mem_free(mmd->bindoffsets);

  bld_mesh_deform_compact_influences(
      weights,
      weights_num,
      uint64_t(cage_verts_num),
      mmd->bindoffsets,
      size_t(verts_num) + 1,
      reinterpret_cast<blender_mesh_deform_Influence *>(mmd->bindinfluences),
      size_t(mmd->influences_num));

  /* free */
  MEM_delete(mmd->bindweights);
  mmd->bindweights = nullptr;
}

static void panel_draw(const bContext * /*C*/, Panel *panel)
{
  ui::Layout &layout = *panel->layout;

  PointerRNA ob_ptr;
  PointerRNA *ptr = modifier_panel_get_property_pointers(panel, &ob_ptr);

  bool is_bound = RNA_boolean_get(ptr, "is_bound");

  layout.use_property_split_set(true);

  ui::Layout *col = &layout.column(true);
  col->enabled_set(!is_bound);
  col->prop(ptr, "object", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  modifier_vgroup_ui(layout, ptr, &ob_ptr, "vertex_group", "invert_vertex_group", std::nullopt);

  col = &layout.column(false);
  col->enabled_set(!is_bound);
  col->prop(ptr, "precision", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  col->prop(ptr, "use_dynamic_bind", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  layout.op("OBJECT_OT_meshdeform_bind", is_bound ? IFACE_("Unbind") : IFACE_("Bind"), ICON_NONE);

  modifier_error_message_draw(layout, ptr);
}

static void panel_register(ARegionType *region_type)
{
  modifier_panel_register(region_type, eModifierType_MeshDeform, panel_draw);
}

static void blend_write(BlendWriter *writer, const ID *id_owner, const ModifierData *md)
{
  const MeshDeformModifierData *mmd = reinterpret_cast<const MeshDeformModifierData *>(md);
  const bool is_undo = writer->is_undo();
  const bool without_bind_data = ID_IS_OVERRIDE_LIBRARY(id_owner) && !is_undo &&
                                 (md->flag & eModifierFlag_OverrideLibrary_Local) == 0;
  if (without_bind_data) {
    /* Modifier coming from linked data cannot be bound from an override, so we can remove all
     * binding data, can save a significant amount of memory. */
    BLI_assert(!ID_IS_LINKED(id_owner));
    writer->write_struct(mmd, [](BlendStructWriter<MeshDeformModifierData> &struct_writer) {
      auto &shallow_mmd = struct_writer.shallow_data;
      shallow_mmd.influences_num = 0;
      shallow_mmd.bindinfluences = nullptr;
      shallow_mmd.bindinfluences_sharing_info = nullptr;
      shallow_mmd.verts_num = 0;
      shallow_mmd.bindoffsets = nullptr;
      shallow_mmd.bindoffsets_sharing_info = nullptr;
      shallow_mmd.cage_verts_num = 0;
      shallow_mmd.bindcagecos = nullptr;
      shallow_mmd.bindcagecos_sharing_info = nullptr;
      shallow_mmd.dyngridsize = 0;
      shallow_mmd.dyngrid = nullptr;
      shallow_mmd.dyngrid_sharing_info = nullptr;
      shallow_mmd.influences_num = 0;
      shallow_mmd.dyninfluences = nullptr;
      shallow_mmd.dyninfluences_sharing_info = nullptr;
      shallow_mmd.dynverts = nullptr;
      shallow_mmd.dynverts_sharing_info = nullptr;
    });
    return;
  }

  const int size = mmd->dyngridsize;

  writer->write_shared(
      mmd->bindinfluences,
      sizeof(MDefInfluence) * mmd->influences_num,
      mmd->bindinfluences_sharing_info,
      [&]() { writer->write_struct_array(mmd->influences_num, mmd->bindinfluences); });

  /* NOTE: `bindoffset` is abusing `verts_num + 1` as its size, this becomes an incorrect value in
   * case `verts_num == 0`, since `bindoffset` is then nullptr, not a size 1 allocated array. */
  if (mmd->verts_num > 0) {
    writer->write_shared(
        mmd->bindoffsets,
        sizeof(int) * (mmd->verts_num + 1),
        mmd->bindoffsets_sharing_info,
        [&]() { writer->write_int32_array(mmd->verts_num + 1, mmd->bindoffsets); });
  }
  else {
    BLI_assert(mmd->bindoffsets == nullptr);
  }

  writer->write_shared(
      mmd->bindcagecos,
      sizeof(float[3]) * mmd->cage_verts_num,
      mmd->bindcagecos_sharing_info,
      [&]() { writer->write_float3_array(mmd->cage_verts_num, mmd->bindcagecos); });
  writer->write_shared(mmd->dyngrid,
                       sizeof(MDefCell) * size * size * size,
                       mmd->dyngrid_sharing_info,
                       [&]() { writer->write_struct_array(size * size * size, mmd->dyngrid); });
  writer->write_shared(
      mmd->dyninfluences,
      sizeof(MDefInfluence) * mmd->influences_num,
      mmd->dyninfluences_sharing_info,
      [&]() { writer->write_struct_array(mmd->influences_num, mmd->dyninfluences); });
  writer->write_shared(mmd->dynverts,
                       sizeof(MDefInfluence) * mmd->verts_num,
                       mmd->dynverts_sharing_info,
                       [&]() { writer->write_int32_array(mmd->verts_num, mmd->dynverts); });

  writer->write_struct(mmd);
}

static void blend_read(BlendDataReader *reader, ModifierData *md)
{
  MeshDeformModifierData *mmd = reinterpret_cast<MeshDeformModifierData *>(md);
  const int size = mmd->dyngridsize;

  if (mmd->bindinfluences) {
    mmd->bindinfluences_sharing_info = BLO_read_shared(reader, &mmd->bindinfluences, [&]() {
      BLO_read_array_and_validate_size(reader, &mmd->bindinfluences, &mmd->influences_num);
      return mmd->bindinfluences ? implicit_sharing::info_for_mem_free(mmd->bindinfluences) :
                                   nullptr;
    });
  }

  /* NOTE: `bindoffset` is abusing `verts_num + 1` as its size, this becomes an incorrect value in
   * case `verts_num == 0`, since `bindoffset` is then nullptr, not a size 1 allocated array. */
  if (mmd->verts_num > 0) {
    if (mmd->bindoffsets) {
      mmd->bindoffsets_sharing_info = BLO_read_shared(reader, &mmd->bindoffsets, [&]() {
        (void)BLO_read_array(reader, &mmd->bindoffsets, int64_t(mmd->verts_num) + 1);
        return mmd->bindoffsets ? implicit_sharing::info_for_mem_free(mmd->bindoffsets) : nullptr;
      });
    }
  }

  if (mmd->bindcagecos) {
    mmd->bindcagecos_sharing_info = BLO_read_shared(reader, &mmd->bindcagecos, [&]() {
      BLO_read_array_and_validate_size(reader, &mmd->bindcagecos, &mmd->cage_verts_num, 3);
      return mmd->bindcagecos ? implicit_sharing::info_for_mem_free(mmd->bindcagecos) : nullptr;
    });
  }
  if (mmd->dyngrid) {
    mmd->dyngrid_sharing_info = BLO_read_shared(reader, &mmd->dyngrid, [&]() {
      (void)BLO_read_array(reader, &mmd->dyngrid, int64_t(size) * size * size);
      return mmd->dyngrid ? implicit_sharing::info_for_mem_free(mmd->dyngrid) : nullptr;
    });
  }
  if (mmd->dyninfluences) {
    mmd->dyninfluences_sharing_info = BLO_read_shared(reader, &mmd->dyninfluences, [&]() {
      BLO_read_array_and_validate_size(reader, &mmd->dyninfluences, &mmd->influences_num);
      return mmd->dyninfluences ? implicit_sharing::info_for_mem_free(mmd->dyninfluences) :
                                  nullptr;
    });
  }
  if (mmd->dynverts) {
    mmd->dynverts_sharing_info = BLO_read_shared(reader, &mmd->dynverts, [&]() {
      BLO_read_array_and_validate_size(reader, &mmd->dynverts, &mmd->verts_num);
      return mmd->dynverts ? implicit_sharing::info_for_mem_free(mmd->dynverts) : nullptr;
    });
  }

  /* Deprecated storage. */
  if (mmd->bindweights) {
    BLO_read_array_and_validate_size(reader, &mmd->bindweights, &mmd->verts_num);
  }
  if (mmd->bindcos) {
    BLO_read_array_and_validate_size(reader, &mmd->bindcos, &mmd->cage_verts_num, 3);
  }
}

ModifierTypeInfo modifierType_MeshDeform = {
    /*idname*/ "MeshDeform",
    /*name*/ N_("MeshDeform"),
    /*struct_name*/ "MeshDeformModifierData",
    /*struct_size*/ sizeof(MeshDeformModifierData),
    /*srna*/ &RNA_MeshDeformModifier,
    /*type*/ ModifierTypeType::OnlyDeform,
    /*flags*/ eModifierTypeFlag_AcceptsCVs | eModifierTypeFlag_AcceptsVertexCosOnly |
        eModifierTypeFlag_SupportsEditmode,
    /*icon*/ ICON_MOD_MESHDEFORM,

    /*new_data*/ new_data,
    /*copy_data*/ copy_data,
    /*free_data*/ free_data,

    /*deform_verts*/ deform_verts,
    /*deform_matrices*/ nullptr,
    /*deform_verts_EM*/ nullptr,
    /*deform_matrices_EM*/ nullptr,
    /*modify_mesh*/ nullptr,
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
    /*blend_write*/ blend_write,
    /*blend_read*/ blend_read,
    /*foreach_cache*/ nullptr,
    /*foreach_working_space_color*/ nullptr,
};

}  // namespace blender
