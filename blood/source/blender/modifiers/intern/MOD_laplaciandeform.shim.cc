/* SPDX-FileCopyrightText: 2013 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `MOD_laplaciandeform.blood`. */

#include "BLI_utildefines.hh"

#include "BLI_math_geom_c.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_string.hh"

#include "MEM_guardedalloc.h"

#include "BLT_translation.hh"

#include "DNA_mesh_types.h"
#include "DNA_meshdata_types.h"
#include "DNA_screen_types.h"

#include "BKE_deform.hh"
#include "BKE_mesh_mapping.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "BLO_read_write.hh"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "MOD_ui_common.hh"
#include "MOD_util.hh"

#include "eigen_capi.h"

#include "mod_shim.hh"

namespace blender {

enum {
  LAPDEFORM_SYSTEM_NOT_CHANGE = 0,
  LAPDEFORM_SYSTEM_IS_DIFFERENT,
  LAPDEFORM_SYSTEM_ONLY_CHANGE_ANCHORS,
  LAPDEFORM_SYSTEM_ONLY_CHANGE_GROUP,
  LAPDEFORM_SYSTEM_ONLY_CHANGE_MESH,
  LAPDEFORM_SYSTEM_CHANGE_VERTEXES,
  LAPDEFORM_SYSTEM_CHANGE_EDGES,
  LAPDEFORM_SYSTEM_CHANGE_NOT_VALID_GROUP,
};

namespace {

struct LaplacianDeformSystem {
  bool is_matrix_computed;
  bool has_solution;
  int verts_num;
  int edges_num;
  int tris_num;
  int anchors_num;
  int repeat;
  /** Vertex Group name */
  char anchor_grp_name[/*MAX_VGROUP_NAME*/ 64];
  /** Original vertex coordinates. */
  float (*co)[3];
  /** Original vertex normal. */
  float (*no)[3];
  /** Differential Coordinates. */
  float (*delta)[3];
  /**
   * An array of triangles, each triangle represents 3 vertex indices.
   *
   * \note This is derived from the Mesh::corner_tris() array.
   */
  uint (*tris)[3];
  /** Static vertex index list. */
  int *index_anchors;
  /** Vertex at the edge of each vertex that is used for its rotation. */
  int *unit_verts;
  /** System for solve general implicit rotations. */
  LinearSolver *context;
};

};  // namespace

static LaplacianDeformSystem *newLaplacianSystem()
{
  LaplacianDeformSystem *sys = MEM_new_zeroed<LaplacianDeformSystem>(__func__);

  sys->is_matrix_computed = false;
  sys->has_solution = false;
  sys->verts_num = 0;
  sys->edges_num = 0;
  sys->anchors_num = 0;
  sys->tris_num = 0;
  sys->repeat = 1;
  sys->anchor_grp_name[0] = '\0';

  return sys;
}

static LaplacianDeformSystem *initLaplacianSystem(int verts_num,
                                            int edges_num,
                                            int tris_num,
                                            int anchors_num,
                                            const char defgrpName[64],
                                            int iterations)
{
  LaplacianDeformSystem *sys = newLaplacianSystem();

  sys->is_matrix_computed = false;
  sys->has_solution = false;
  sys->verts_num = verts_num;
  sys->edges_num = edges_num;
  sys->tris_num = tris_num;
  sys->anchors_num = anchors_num;
  sys->repeat = iterations;
  STRNCPY(sys->anchor_grp_name, defgrpName);
  sys->co = MEM_new_array_uninitialized<float[3]>(size_t(verts_num), __func__);
  sys->no = MEM_new_array_zeroed<float[3]>(verts_num, __func__);
  sys->delta = MEM_new_array_zeroed<float[3]>(verts_num, __func__);
  sys->tris = MEM_new_array_uninitialized<uint[3]>(size_t(tris_num), __func__);
  sys->index_anchors = MEM_new_array_uninitialized<int>(size_t(anchors_num), __func__);
  sys->unit_verts = MEM_new_array_zeroed<int>(verts_num, __func__);
  return sys;
}

static void deleteLaplacianSystem(LaplacianDeformSystem *sys)
{
  MEM_SAFE_DELETE(sys->co);
  MEM_SAFE_DELETE(sys->no);
  MEM_SAFE_DELETE(sys->delta);
  MEM_SAFE_DELETE(sys->tris);
  MEM_SAFE_DELETE(sys->index_anchors);
  MEM_SAFE_DELETE(sys->unit_verts);

  if (sys->context) {
    EIG_linear_solver_delete(sys->context);
  }
  MEM_SAFE_DELETE(sys);
}

/** The original mesh, sorted out by Blood. Only when the matrix is made. */
static void init_matrix(LaplacianDeformSystem *sys, const Span<int2> edges)
{
  const size_t verts_num = size_t(sys->verts_num);
  Array<blender_laplacian_deform_Entry> entries(int64_t(sys->tris_num) * 9,
                                                blender_laplacian_deform_Entry{});
  bld_laplacian_deform_init(BLOOD_EDGES(edges),
                            reinterpret_cast<const blender_laplacian_deform_Tri *>(sys->tris),
                            size_t(sys->tris_num),
                            BLOOD_COORDS(sys->co, verts_num),
                            BLOOD_COORDS(sys->no, verts_num),
                            BLOOD_COORDS(sys->delta, verts_num),
                            sys->unit_verts,
                            verts_num,
                            BLOOD_SPAN(entries));
  for (const blender_laplacian_deform_Entry &entry : entries) {
    EIG_linear_solver_matrix_add(sys->context, entry.row, entry.col, entry.value);
  }
}

static void set_right_hand_side(LaplacianDeformSystem *sys, const float (*deltas)[3])
{
  for (const int i : IndexRange(sys->verts_num)) {
    EIG_linear_solver_right_hand_side_add(sys->context, 0, i, deltas[i][0]);
    EIG_linear_solver_right_hand_side_add(sys->context, 1, i, deltas[i][1]);
    EIG_linear_solver_right_hand_side_add(sys->context, 2, i, deltas[i][2]);
  }
}

static void set_anchors(LaplacianDeformSystem *sys,
                        const float (*vertexCos)[3],
                        const bool add_matrix)
{
  const int n = sys->verts_num;
  for (const int i : IndexRange(sys->anchors_num)) {
    const int vid = sys->index_anchors[i];
    EIG_linear_solver_right_hand_side_add(sys->context, 0, n + i, vertexCos[vid][0]);
    EIG_linear_solver_right_hand_side_add(sys->context, 1, n + i, vertexCos[vid][1]);
    EIG_linear_solver_right_hand_side_add(sys->context, 2, n + i, vertexCos[vid][2]);
    if (add_matrix) {
      EIG_linear_solver_matrix_add(sys->context, n + i, vid, 1.0f);
    }
  }
}

static void get_solution(LaplacianDeformSystem *sys, float (*r_positions)[3])
{
  for (const int i : IndexRange(sys->verts_num)) {
    r_positions[i][0] = EIG_linear_solver_variable_get(sys->context, 0, i);
    r_positions[i][1] = EIG_linear_solver_variable_get(sys->context, 1, i);
    r_positions[i][2] = EIG_linear_solver_variable_get(sys->context, 2, i);
  }
}

static void rotate_differential_coordinates(LaplacianDeformSystem *sys)
{
  const int64_t verts_num = sys->verts_num;
  Array<float3> solution(verts_num);
  Array<float3> deltas(verts_num);
  get_solution(sys, reinterpret_cast<float (*)[3]>(solution.data()));
  bld_laplacian_deform_rotate_deltas(
      reinterpret_cast<const blender_laplacian_deform_Tri *>(sys->tris),
      size_t(sys->tris_num),
      BLOOD_COORDS(sys->co, verts_num),
      BLOOD_COORDS(sys->no, verts_num),
      BLOOD_COORDS(sys->delta, verts_num),
      sys->unit_verts,
      size_t(verts_num),
      BLOOD_V3(solution.as_span()),
      BLOOD_V3(deltas));
  set_right_hand_side(sys, reinterpret_cast<const float (*)[3]>(deltas.data()));
}

static void laplacianDeformPreview(LaplacianDeformSystem *sys,
                                   const Span<int2> edges,
                                   float (*vertexCos)[3])
{
  if (!sys->is_matrix_computed) {
    const int n = sys->verts_num;
    sys->context = EIG_linear_least_squares_solver_new(n + sys->anchors_num, n, 3);

    for (const int i : IndexRange(n)) {
      EIG_linear_solver_variable_set(sys->context, 0, i, sys->co[i][0]);
      EIG_linear_solver_variable_set(sys->context, 1, i, sys->co[i][1]);
      EIG_linear_solver_variable_set(sys->context, 2, i, sys->co[i][2]);
    }
    for (const int i : IndexRange(sys->anchors_num)) {
      const int vid = sys->index_anchors[i];
      EIG_linear_solver_variable_set(sys->context, 0, vid, vertexCos[vid][0]);
      EIG_linear_solver_variable_set(sys->context, 1, vid, vertexCos[vid][1]);
      EIG_linear_solver_variable_set(sys->context, 2, vid, vertexCos[vid][2]);
    }
    init_matrix(sys, edges);
  }
  else if (!sys->has_solution) {
    return;
  }

  set_right_hand_side(sys, sys->delta);
  set_anchors(sys, vertexCos, true);
  sys->has_solution = EIG_linear_solver_solve(sys->context);
  for (int i = 0; i < sys->repeat && sys->has_solution; i++) {
    rotate_differential_coordinates(sys);
    set_anchors(sys, vertexCos, false);
    sys->has_solution = EIG_linear_solver_solve(sys->context);
  }
  if (sys->has_solution) {
    get_solution(sys, vertexCos);
  }
  sys->is_matrix_computed = true;
}

static bool isValidVertexGroup(LaplacianDeformModifierData *lmd, Object *ob, Mesh *mesh)
{
  int defgrp_index;
  const MDeformVert *dvert = nullptr;

  MOD_get_vgroup(ob, mesh, lmd->anchor_grp_name, &dvert, &defgrp_index);

  return (dvert != nullptr);
}

static void initSystem(
    LaplacianDeformModifierData *lmd, Object *ob, Mesh *mesh, float (*vertexCos)[3], int verts_num)
{
  int i;
  int defgrp_index;
  int anchors_num;
  const MDeformVert *dvert = nullptr;
  LaplacianDeformSystem *sys;
  const bool invert_vgroup = (lmd->flag & MOD_LAPLACIANDEFORM_INVERT_VGROUP) != 0;

  if (isValidVertexGroup(lmd, ob, mesh)) {
    MOD_get_vgroup(ob, mesh, lmd->anchor_grp_name, &dvert, &defgrp_index);
    BLI_assert(dvert != nullptr);
    const Array<float> weights = vgroup_weights(dvert, defgrp_index, IndexRange(verts_num));
    Array<int> index_anchors(verts_num); /* Over-allocate. */
    anchors_num = bld_laplacian_deform_find_anchors(
        BLOOD_SPAN(weights), invert_vgroup, BLOOD_SPAN(index_anchors));

    const Span<int2> edges = mesh->edges();
    const Span<int> corner_verts = mesh->corner_verts();
    const Span<int3> corner_tris = mesh->corner_tris();

    lmd->cache_system = initLaplacianSystem(verts_num,
                                            edges.size(),
                                            corner_tris.size(),
                                            anchors_num,
                                            lmd->anchor_grp_name,
                                            lmd->repeat);
    sys = static_cast<LaplacianDeformSystem *>(lmd->cache_system);
    memcpy(sys->index_anchors, index_anchors.data(), sizeof(int) * anchors_num);
    memcpy(sys->co, vertexCos, sizeof(float[3]) * verts_num);
    lmd->vertexco = MEM_new_array_uninitialized<float>(3 * size_t(verts_num), __func__);
    lmd->vertexco_sharing_info = implicit_sharing::info_for_mem_free(lmd->vertexco);
    memcpy(lmd->vertexco, vertexCos, sizeof(float[3]) * verts_num);
    lmd->verts_num = verts_num;

    for (i = 0; i < sys->tris_num; i++) {
      sys->tris[i][0] = corner_verts[corner_tris[i][0]];
      sys->tris[i][1] = corner_verts[corner_tris[i][1]];
      sys->tris[i][2] = corner_verts[corner_tris[i][2]];
    }
  }
}

static int isSystemDifferent(LaplacianDeformModifierData *lmd,
                             Object *ob,
                             Mesh *mesh,
                             int verts_num)
{
  int defgrp_index;
  const MDeformVert *dvert = nullptr;
  LaplacianDeformSystem *sys = static_cast<LaplacianDeformSystem *>(lmd->cache_system);
  const bool invert_vgroup = (lmd->flag & MOD_LAPLACIANDEFORM_INVERT_VGROUP) != 0;

  if (sys->verts_num != verts_num) {
    return LAPDEFORM_SYSTEM_CHANGE_VERTEXES;
  }
  if (sys->edges_num != mesh->edges_num) {
    return LAPDEFORM_SYSTEM_CHANGE_EDGES;
  }
  if (!STREQ(lmd->anchor_grp_name, sys->anchor_grp_name)) {
    return LAPDEFORM_SYSTEM_ONLY_CHANGE_GROUP;
  }
  MOD_get_vgroup(ob, mesh, lmd->anchor_grp_name, &dvert, &defgrp_index);
  if (!dvert) {
    return LAPDEFORM_SYSTEM_CHANGE_NOT_VALID_GROUP;
  }
  const Array<float> weights = vgroup_weights(dvert, defgrp_index, IndexRange(verts_num));
  const int anchors_num = bld_laplacian_deform_find_anchors(
      BLOOD_SPAN(weights), invert_vgroup, nullptr, 0);
  if (sys->anchors_num != anchors_num) {
    return LAPDEFORM_SYSTEM_ONLY_CHANGE_ANCHORS;
  }

  return LAPDEFORM_SYSTEM_NOT_CHANGE;
}

static void LaplacianDeformModifier_do(
    LaplacianDeformModifierData *lmd, Object *ob, Mesh *mesh, float (*vertexCos)[3], int verts_num)
{
  float (*filevertexCos)[3];
  int sysdif;
  LaplacianDeformSystem *sys = nullptr;
  filevertexCos = nullptr;
  if (!(lmd->flag & MOD_LAPLACIANDEFORM_BIND)) {
    if (lmd->cache_system) {
      sys = static_cast<LaplacianDeformSystem *>(lmd->cache_system);
      deleteLaplacianSystem(sys);
      lmd->cache_system = nullptr;
    }
    lmd->verts_num = 0;
    implicit_sharing::free_shared_data(&lmd->vertexco, &lmd->vertexco_sharing_info);
    return;
  }
  if (lmd->cache_system) {
    sysdif = isSystemDifferent(lmd, ob, mesh, verts_num);
    sys = static_cast<LaplacianDeformSystem *>(lmd->cache_system);
    if (sysdif) {
      if (ELEM(sysdif, LAPDEFORM_SYSTEM_ONLY_CHANGE_ANCHORS, LAPDEFORM_SYSTEM_ONLY_CHANGE_GROUP)) {
        filevertexCos = MEM_new_array_uninitialized<float[3]>(size_t(verts_num), __func__);
        memcpy(filevertexCos, lmd->vertexco, sizeof(float[3]) * verts_num);
        implicit_sharing::free_shared_data(&lmd->vertexco, &lmd->vertexco_sharing_info);
        lmd->verts_num = 0;
        deleteLaplacianSystem(sys);
        lmd->cache_system = nullptr;
        initSystem(lmd, ob, mesh, filevertexCos, verts_num);
        sys = static_cast<LaplacianDeformSystem *>(lmd->cache_system);
        /* may have been reallocated */
        MEM_SAFE_DELETE(filevertexCos);
        if (sys) {
          laplacianDeformPreview(sys, mesh->edges(), vertexCos);
        }
      }
      else {
        if (sysdif == LAPDEFORM_SYSTEM_CHANGE_VERTEXES) {
          BKE_modifier_set_error(
              ob, &lmd->modifier, "Vertices changed from %d to %d", lmd->verts_num, verts_num);
        }
        else if (sysdif == LAPDEFORM_SYSTEM_CHANGE_EDGES) {
          BKE_modifier_set_error(
              ob, &lmd->modifier, "Edges changed from %d to %d", sys->edges_num, mesh->edges_num);
        }
        else if (sysdif == LAPDEFORM_SYSTEM_CHANGE_NOT_VALID_GROUP) {
          BKE_modifier_set_error(ob,
                                 &lmd->modifier,
                                 "Vertex group '%s' is not valid, or maybe empty",
                                 sys->anchor_grp_name);
        }
      }
    }
    else {
      sys->repeat = lmd->repeat;
      laplacianDeformPreview(sys, mesh->edges(), vertexCos);
    }
  }
  else {
    if (!isValidVertexGroup(lmd, ob, mesh)) {
      BKE_modifier_set_error(ob,
                             &lmd->modifier,
                             "Vertex group '%s' is not valid, or maybe empty",
                             lmd->anchor_grp_name);
      lmd->flag &= ~MOD_LAPLACIANDEFORM_BIND;
    }
    else if (lmd->verts_num > 0 && lmd->verts_num == verts_num) {
      filevertexCos = MEM_new_array_uninitialized<float[3]>(size_t(verts_num),
                                                            "TempDeformCoordinates");
      memcpy(filevertexCos, lmd->vertexco, sizeof(float[3]) * verts_num);
      implicit_sharing::free_shared_data(&lmd->vertexco, &lmd->vertexco_sharing_info);
      lmd->verts_num = 0;
      initSystem(lmd, ob, mesh, filevertexCos, verts_num);
      sys = static_cast<LaplacianDeformSystem *>(lmd->cache_system);
      MEM_SAFE_DELETE(filevertexCos);
      laplacianDeformPreview(sys, mesh->edges(), vertexCos);
    }
    else {
      initSystem(lmd, ob, mesh, vertexCos, verts_num);
      sys = static_cast<LaplacianDeformSystem *>(lmd->cache_system);
      laplacianDeformPreview(sys, mesh->edges(), vertexCos);
    }
  }
  if (sys && sys->is_matrix_computed && !sys->has_solution) {
    BKE_modifier_set_error(ob, &lmd->modifier, "The system did not find a solution");
  }
}

static ModifierData *new_data()
{
  return &MEM_new<LaplacianDeformModifierData>(__func__)->modifier;
}

static ModifierData *copy_data(const ModifierData *md, const int /*flag*/)
{
  const LaplacianDeformModifierData *lmd = reinterpret_cast<const LaplacianDeformModifierData *>(
      md);
  LaplacianDeformModifierData *tlmd = MEM_new<LaplacianDeformModifierData>(__func__, *lmd);

  implicit_sharing::copy_shared_pointer(
      lmd->vertexco, lmd->vertexco_sharing_info, &tlmd->vertexco, &tlmd->vertexco_sharing_info);
  tlmd->cache_system = nullptr;
  return &tlmd->modifier;
}

static bool is_disabled(const Scene * /*scene*/, ModifierData *md, bool /*use_render_params*/)
{
  LaplacianDeformModifierData *lmd = reinterpret_cast<LaplacianDeformModifierData *>(md);
  if (lmd->anchor_grp_name[0]) {
    return false;
  }
  return true;
}

static void required_data_mask(ModifierData *md, CustomData_MeshMasks *r_cddata_masks)
{
  LaplacianDeformModifierData *lmd = reinterpret_cast<LaplacianDeformModifierData *>(md);

  if (lmd->anchor_grp_name[0] != '\0') {
    r_cddata_masks->vmask |= CD_MASK_MDEFORMVERT;
  }
}

static void deform_verts(ModifierData *md,
                         const ModifierEvalContext *ctx,
                         Mesh *mesh,
                         MutableSpan<float3> positions)
{
  LaplacianDeformModifier_do(reinterpret_cast<LaplacianDeformModifierData *>(md),
                             ctx->object,
                             mesh,
                             reinterpret_cast<float (*)[3]>(positions.data()),
                             positions.size());
}

static void free_data(ModifierData *md)
{
  LaplacianDeformModifierData *lmd = reinterpret_cast<LaplacianDeformModifierData *>(md);
  LaplacianDeformSystem *sys = static_cast<LaplacianDeformSystem *>(lmd->cache_system);
  if (sys) {
    deleteLaplacianSystem(sys);
  }
  implicit_sharing::free_shared_data(&lmd->vertexco, &lmd->vertexco_sharing_info);
  lmd->verts_num = 0;
  MEM_delete(lmd);
}

static void panel_draw(const bContext * /*C*/, Panel *panel)
{
  ui::Layout &layout = *panel->layout;

  PointerRNA ob_ptr;
  PointerRNA *ptr = modifier_panel_get_property_pointers(panel, &ob_ptr);

  bool is_bind = RNA_boolean_get(ptr, "is_bind");
  bool has_vertex_group = RNA_string_length(ptr, "vertex_group") != 0;

  layout.use_property_split_set(true);

  layout.prop(ptr, "iterations", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  modifier_vgroup_ui(layout, ptr, &ob_ptr, "vertex_group", "invert_vertex_group", std::nullopt);

  layout.separator();

  ui::Layout &row = layout.row(true);
  row.enabled_set(has_vertex_group);
  row.op("OBJECT_OT_laplaciandeform_bind", is_bind ? IFACE_("Unbind") : IFACE_("Bind"), ICON_NONE);

  modifier_error_message_draw(layout, ptr);
}

static void panel_register(ARegionType *region_type)
{
  modifier_panel_register(region_type, eModifierType_LaplacianDeform, panel_draw);
}

static void blend_write(BlendWriter *writer, const ID *id_owner, const ModifierData *md)
{
  const LaplacianDeformModifierData *lmd = reinterpret_cast<const LaplacianDeformModifierData *>(
      md);
  const bool is_undo = writer->is_undo();
  const bool without_bind_data = ID_IS_OVERRIDE_LIBRARY(id_owner) && !is_undo &&
                                 (md->flag & eModifierFlag_OverrideLibrary_Local) == 0;
  if (without_bind_data) {
    /* Modifier coming from linked data cannot be bound from an override, so we can remove all
     * binding data, can save a significant amount of memory. */
    BLI_assert(!ID_IS_LINKED(id_owner));
    writer->write_struct(lmd, [](BlendStructWriter<LaplacianDeformModifierData> &struct_writer) {
      struct_writer.shallow_data.verts_num = 0;
      struct_writer.shallow_data.vertexco = nullptr;
      struct_writer.shallow_data.vertexco_sharing_info = nullptr;
    });
    return;
  }

  if (lmd->vertexco != nullptr) {
    writer->write_shared(lmd->vertexco,
                         sizeof(float[3]) * lmd->verts_num,
                         lmd->vertexco_sharing_info,
                         [&]() { writer->write_float3_array(lmd->verts_num, lmd->vertexco); });
  }

  writer->write_struct(lmd);
}

static void blend_read(BlendDataReader *reader, ModifierData *md)
{
  LaplacianDeformModifierData *lmd = reinterpret_cast<LaplacianDeformModifierData *>(md);

  if (lmd->vertexco) {
    lmd->vertexco_sharing_info = BLO_read_shared(reader, &lmd->vertexco, [&]() {
      BLO_read_array_and_validate_size(reader, &lmd->vertexco, &lmd->verts_num, 3);
      return lmd->vertexco ? implicit_sharing::info_for_mem_free(lmd->vertexco) : nullptr;
    });
  }
  lmd->cache_system = nullptr;
}

ModifierTypeInfo modifierType_LaplacianDeform = {
    /*idname*/ "LaplacianDeform",
    /*name*/ N_("LaplacianDeform"),
    /*struct_name*/ "LaplacianDeformModifierData",
    /*struct_size*/ sizeof(LaplacianDeformModifierData),
    /*srna*/ &RNA_LaplacianDeformModifier,
    /*type*/ ModifierTypeType::OnlyDeform,
    /*flags*/ eModifierTypeFlag_AcceptsMesh | eModifierTypeFlag_SupportsEditmode,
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
    /*update_depsgraph*/ nullptr,
    /*depends_on_time*/ nullptr,
    /*depends_on_normals*/ nullptr,
    /*foreach_ID_link*/ nullptr,
    /*foreach_tex_link*/ nullptr,
    /*free_runtime_data*/ nullptr,
    /*panel_register*/ panel_register,
    /*blend_write*/ blend_write,
    /*blend_read*/ blend_read,
    /*foreach_cache*/ nullptr,
    /*foreach_working_space_color*/ nullptr,
};

}  // namespace blender
