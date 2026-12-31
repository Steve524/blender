/* SPDX-FileCopyrightText: 2005 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `MOD_explode.blood`. */

#define DNA_DEPRECATED_ALLOW /* For #ME_FACE_SEL. */

#include "BLI_utildefines.hh"

#include "BLI_array.hh"
#include "BLI_kdtree_new.hh"
#include "BLI_map.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_math_rotation_c.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_rand_c.hh"

#include "BLT_translation.hh"

#include "DNA_mesh_types.h"
#include "DNA_meshdata_types.h"
#include "DNA_object_types.h"
#include "DNA_screen_types.h"

#include "BKE_attribute_legacy_convert.hh"
#include "BKE_customdata.hh"
#include "BKE_deform.hh"
#include "BKE_lib_id.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_legacy_convert.hh"
#include "BKE_modifier.hh"
#include "BKE_particle.h"
#include "BKE_scene.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "DEG_depsgraph_query.hh"

#include "MEM_guardedalloc.h"

#include "MOD_ui_common.hh"

#include "mod_math.hh"

namespace blender {

static Array<int, 0> *facepa_array(ExplodeModifierData *emd)
{
  return static_cast<Array<int, 0> *>(emd->facepa);
}

static ModifierData *new_data()
{
  return &MEM_new<ExplodeModifierData>(__func__)->modifier;
}
static void free_data(ModifierData *md)
{
  ExplodeModifierData *emd = reinterpret_cast<ExplodeModifierData *>(md);

  if (emd->facepa) {
    MEM_delete(facepa_array(emd));
    emd->facepa = nullptr;
  }
  MEM_delete(emd);
}
static ModifierData *copy_data(const ModifierData *md, const int /*flag*/)
{
  ExplodeModifierData *temd = MEM_new<ExplodeModifierData>(
      __func__, *reinterpret_cast<const ExplodeModifierData *>(md));

  temd->facepa = nullptr;
  return &temd->modifier;
}
static bool depends_on_time(Scene * /*scene*/, ModifierData * /*md*/)
{
  return true;
}
static void required_data_mask(ModifierData *md, CustomData_MeshMasks *r_cddata_masks)
{
  ExplodeModifierData *emd = reinterpret_cast<ExplodeModifierData *>(md);

  if (emd->vgroup) {
    r_cddata_masks->vmask |= CD_MASK_MDEFORMVERT;
  }
}

using BloodFace = blender_explode_Face;

static_assert(sizeof(BloodFace) == sizeof(MFace));
static_assert(offsetof(BloodFace, v4) == offsetof(MFace, v4));
static_assert(offsetof(BloodFace, mat_nr) == offsetof(MFace, mat_nr));
static_assert(offsetof(BloodFace, edcode) == offsetof(MFace, edcode));
static_assert(offsetof(BloodFace, flag) == offsetof(MFace, flag));
static_assert(sizeof(blender_explode_FaceUv) == sizeof(MTFace));
static_assert(PARS_DEAD == 1 && PARS_UNBORN == 2 && PARS_ALIVE == 3);

static MutableSpan<MFace> mfaces_for_write(Mesh &mesh)
{
  return {static_cast<MFace *>(CustomData_get_layer_for_write(
              &mesh.fdata_legacy, CD_MFACE, mesh.totface_legacy)),
          mesh.totface_legacy};
}

static Span<BloodFace> blood_faces(const Span<MFace> faces)
{
  return faces.cast<BloodFace>();
}

static void createFacepa(ExplodeModifierData *emd, ParticleSystemModifierData *psmd, Mesh *mesh)
{
  ParticleSystem *psys = psmd->psys;
  const bool invert_vgroup = (emd->flag & eExplodeFlag_INVERT_VGROUP) != 0;
  const int totpart = psys->totpart;

  RNG *rng = BLI_rng_new_srandom(psys->seed);

  if (emd->facepa) {
    MEM_delete(facepa_array(emd));
  }
  /* Initialize all faces & verts to no particle. */
  auto *facepa = MEM_new<Array<int, 0>>(__func__, mesh->totface_legacy, totpart);
  emd->facepa = facepa;
  Array<int> vertpa(mesh->verts_num, totpart);

  /* set protected verts */
  if (emd->vgroup) {
    const MDeformVert *dvert = mesh->deform_verts().data();
    if (dvert) {
      const int defgrp_index = emd->vgroup - 1;
      for (int i = 0; i < mesh->verts_num; i++, dvert++) {
        float val = BLI_rng_get_float(rng);
        val = (1.0f - emd->protect) * val + emd->protect * 0.5f;
        const float weight = invert_vgroup ? 1.0f - BKE_defvert_find_weight(dvert, defgrp_index) :
                                             BKE_defvert_find_weight(dvert, defgrp_index);
        if (val < weight) {
          vertpa[i] = -1;
        }
      }
    }
  }

  /* make tree of emitter locations */
  Array<float3> emitter_positions(totpart);
  for (int p = 0; p < totpart; p++) {
    ParticleData *pa = &psys->particles[p];
    psys_particle_on_emitter(psmd,
                             psys->part->from,
                             pa->num,
                             pa->num_dmcache,
                             pa->fuv,
                             pa->foffset,
                             emitter_positions[p],
                             nullptr,
                             nullptr,
                             nullptr,
                             nullptr);
  }
  const KDTree<float3> tree(emitter_positions);

  /* set face-particle-indexes to nearest particle to face center */
  const Span<float3> positions = mesh->vert_positions();
  const Span<BloodFace> faces = blood_faces(mfaces_for_write(*mesh));
  Array<float3> centers(faces.size());
  bld_explode_face_centers(BLOOD_V3(positions), BLOOD_SPAN(faces), BLOOD_V3(centers));
  Array<int> nearest(faces.size());
  for (const int64_t i : faces.index_range()) {
    nearest[i] = tree.find_nearest(centers[i]);
  }
  bld_explode_assign_faces(
      BLOOD_SPAN(faces), BLOOD_SPAN(nearest), BLOOD_SPAN(vertpa), BLOOD_SPAN(*facepa));

  BLI_rng_free(rng);
}

struct ExplodeCutData {
  ExplodeModifierData *emd;
  Mesh *mesh;
  Mesh *result;
};

static void create_cut_mesh(const uint64_t userdata,
                            const uint32_t *edges_a,
                            const size_t edges_num,
                            const uint32_t *edges_b,
                            size_t /*edges_b_num*/,
                            const blender_explode_CutFace *faces,
                            const size_t faces_num)
{
  ExplodeCutData &data = *reinterpret_cast<ExplodeCutData *>(userdata);
  Mesh *mesh = data.mesh;
  const int totvert = mesh->verts_num;
  const int totface = mesh->totface_legacy;

  Mesh *split_m = BKE_mesh_new_nomain_from_template_ex(
      mesh, totvert + int(edges_num), 0, int(faces_num), 0, 0, CD_MASK_EVERYTHING);
  data.result = split_m;

  /* copy new faces & verts (is it really this painful with custom data??) */
  bke::LegacyMeshInterpolator vert_interp(*mesh, *split_m, bke::AttrDomain::Point);
  vert_interp.copy(0, 0, totvert);
  for (const int i : IndexRange(int(edges_num))) {
    vert_interp.copy(int(edges_b[i]), totvert + i, 1);
  }
  MutableSpan<float3> positions = split_m->vert_positions_for_write();
  bld_explode_place_cuts(edges_a, edges_num, edges_b, edges_num, BLOOD_V3(positions));

  /* override original facepa (original pointer is saved in caller function) */

  /* TODO(@ideasman42): `(totfsplit * 2)` over allocation is used since the quads are
   * later interpreted as triangles, for this to work right I think we probably
   * have to stop using tessface. */
  auto *facepa = MEM_new<Array<int, 0>>(
      __func__, size_t(totface) + (faces_num - size_t(totface)) * 2, 0);
  data.emd->facepa = facepa;

  MutableSpan<MFace> mfaces = mfaces_for_write(*split_m);
  for (const int i : IndexRange(int(faces_num))) {
    CustomData_copy_data(&mesh->fdata_legacy, &split_m->fdata_legacy, faces[i].source, i, 1);
    mfaces[i] = reinterpret_cast<const MFace &>(faces[i].face);
    if (faces[i].quad) {
      mfaces[i].flag |= ME_FACE_SEL;
    }
    else {
      mfaces[i].flag &= ~ME_FACE_SEL;
    }
    (*facepa)[i] = faces[i].particle;
  }

  const int layers_num = CustomData_number_of_layers(&split_m->fdata_legacy, CD_MTFACE);
  for (const int layer : IndexRange(layers_num)) {
    const MTFace *src = static_cast<const MTFace *>(CustomData_get_layer_n_for_write(
        &mesh->fdata_legacy, CD_MTFACE, layer, mesh->totface_legacy));
    MTFace *dst = static_cast<MTFace *>(CustomData_get_layer_n_for_write(
        &split_m->fdata_legacy, CD_MTFACE, layer, split_m->totface_legacy));
    bld_explode_cut_uvs(faces,
                        faces_num,
                        reinterpret_cast<const blender_explode_FaceUv *>(src),
                        size_t(totface),
                        reinterpret_cast<blender_explode_FaceUv *>(dst),
                        faces_num);
  }

  for (const int i : mfaces.index_range()) {
    MFace *mf = &mfaces[i];
    BKE_mesh_mface_index_validate(
        mf, &split_m->fdata_legacy, i, ((mf->flag & ME_FACE_SEL) ? 4 : 3));
  }
}

static Mesh *cutEdges(ExplodeModifierData *emd, Mesh *mesh)
{
  ExplodeCutData data = {emd, mesh, nullptr};
  const Span<BloodFace> faces = blood_faces(mfaces_for_write(*mesh));
  bld_explode_cut_edges(BLOOD_SPAN(faces),
                        facepa_array(emd)->data(),
                        size_t(faces.size()),
                        uint(mesh->verts_num),
                        uint64_t(create_cut_mesh),
                        uint64_t(&data));
  BKE_mesh_calc_edges_tessface(data.result);
  BKE_mesh_convert_mfaces_to_mpolys(data.result);
  return data.result;
}

struct ExplodeData {
  ExplodeModifierData *emd;
  const ModifierEvalContext *ctx;
  ParticleSimulationData *sim;
  float ctime;
  Mesh *mesh;
  Mesh *result;
};

static void create_exploded_mesh(const uint64_t userdata,
                                 const uint32_t *verts,
                                 const size_t verts_num,
                                 const uint32_t *particles,
                                 size_t /*particles_num*/,
                                 const BloodFace *faces,
                                 const size_t faces_num,
                                 const int32_t *sources,
                                 size_t /*sources_num*/,
                                 const float *ages,
                                 size_t /*ages_num*/)
{
  ExplodeData &data = *reinterpret_cast<ExplodeData *>(userdata);
  Mesh *mesh = data.mesh;
  ParticleSimulationData *sim = data.sim;
  const int totpart = sim->psys->totpart;

  /* the final duplicated vertices */
  Mesh *explode = BKE_mesh_new_nomain_from_template_ex(
      mesh, int(verts_num), 0, int(faces_num), 0, 0, CD_MASK_EVERYTHING);
  data.result = explode;

  MTFace *mtface = static_cast<MTFace *>(CustomData_get_layer_named_for_write(
      &explode->fdata_legacy, CD_MTFACE, data.emd->uvname, explode->totface_legacy));

  psys_sim_data_init(sim);

  bke::LegacyMeshInterpolator vert_interp(*mesh, *explode, bke::AttrDomain::Point);
  Array<blender_explode_Motion> motions(int64_t(verts_num), blender_explode_Motion{});
  ParticleKey state, birth;
  for (const int i : motions.index_range()) {
    vert_interp.copy(int(verts[i]), i, 1);
    if (particles[i] == uint(totpart)) {
      continue;
    }
    ParticleData *pa = &sim->psys->particles[particles[i]];
    psys_get_birth_coords(sim, pa, &birth, 0, 0);
    state.time = data.ctime;
    psys_get_particle_state(sim, int(particles[i]), &state, true);
    copy_v3_v3(&motions[i].birth_co.x, birth.co);
    copy_v4_v4(&motions[i].birth_rot.w, birth.rot);
    copy_v3_v3(&motions[i].co.x, state.co);
    copy_v4_v4(&motions[i].rot.w, state.rot);
    motions[i].size = pa->size;
  }

  /* Move to world space with the particle, and back to object space. */
  const float4x4 &object_mat = data.ctx->object->object_to_world();
  float4x4 object_inv;
  invert_m4_m4(object_inv.ptr(), object_mat.ptr());
  blender_mod_math_M4 mat = {};
  blender_mod_math_M4 inv = {};
  for (const int i : IndexRange(4)) {
    copy_v3_v3(&(&mat.x)[i].x, object_mat.ptr()[i]);
    copy_v3_v3(&(&inv.x)[i].x, object_inv.ptr()[i]);
  }
  MutableSpan<float3> positions = explode->vert_positions_for_write();
  bld_explode_move_verts(particles,
                         verts_num,
                         uint(totpart),
                         BLOOD_SPAN(motions),
                         (data.emd->flag & eExplodeFlag_PaSize) != 0,
                         &mat,
                         &inv,
                         BLOOD_V3(positions));

  /* Map new vertices to faces. */
  MutableSpan<MFace> mfaces = mfaces_for_write(*explode);
  const Span<MFace> orig_mfaces = mfaces_for_write(*mesh);
  for (const int i : mfaces.index_range()) {
    CustomData_copy_data(&mesh->fdata_legacy, &explode->fdata_legacy, sources[i], i, 1);
    mfaces[i] = reinterpret_cast<const MFace &>(faces[i]);

    /* override uv channel for particle age */
    if (mtface) {
      for (float *uv : mtface[i].uv) {
        uv[0] = ages[i];
        uv[1] = 0.5f;
      }
    }

    BKE_mesh_mface_index_validate(
        &mfaces[i], &explode->fdata_legacy, i, (orig_mfaces[sources[i]].v4 ? 4 : 3));
  }

  /* finalization */
  BKE_mesh_calc_edges_tessface(explode);
  BKE_mesh_convert_mfaces_to_mpolys(explode);

  psys_sim_data_free(sim);
}

static Mesh *explodeMesh(ExplodeModifierData *emd,
                         ParticleSystemModifierData *psmd,
                         const ModifierEvalContext *ctx,
                         Scene *scene,
                         Mesh *mesh)
{
  ParticleSystem *psys = psmd->psys;
  ParticleSimulationData sim = {nullptr};
  sim.depsgraph = ctx->depsgraph;
  sim.scene = scene;
  sim.ob = ctx->object;
  sim.psys = psys;
  sim.psmd = psmd;

  ExplodeData data = {emd, ctx, &sim, BKE_scene_ctime_get(scene), mesh, nullptr};

  blender_explode_Settings settings = {};
  settings.verts_num = uint(mesh->verts_num);
  settings.particles_num = uint(psys->totpart);
  settings.time = data.ctime;
  settings.show_unborn = (emd->flag & eExplodeFlag_Unborn) != 0;
  settings.show_alive = (emd->flag & eExplodeFlag_Alive) != 0;
  settings.show_dead = (emd->flag & eExplodeFlag_Dead) != 0;

  Array<blender_explode_Particle> particles(psys->totpart, blender_explode_Particle{});
  for (const int i : particles.index_range()) {
    const ParticleData &pa = psys->particles[i];
    particles[i] = {pa.alive, pa.time, pa.lifetime, pa.size};
  }

  const Span<BloodFace> faces = blood_faces(mfaces_for_write(*mesh));
  bld_explode_explode(&settings,
                      BLOOD_SPAN(faces),
                      facepa_array(emd)->data(),
                      size_t(faces.size()),
                      BLOOD_SPAN(particles),
                      uint64_t(create_exploded_mesh),
                      uint64_t(&data));
  return data.result;
}

static ParticleSystemModifierData *findPrecedingParticlesystem(Object *ob, ModifierData *emd)
{
  ModifierData *md;
  ParticleSystemModifierData *psmd = nullptr;

  for (md = ob->modifiers.first(); emd != md; md = md->next) {
    if (md->type == eModifierType_ParticleSystem) {
      psmd = reinterpret_cast<ParticleSystemModifierData *>(md);
    }
  }
  return psmd;
}
static Mesh *modify_mesh(ModifierData *md, const ModifierEvalContext *ctx, Mesh *mesh)
{
  ExplodeModifierData *emd = reinterpret_cast<ExplodeModifierData *>(md);
  ParticleSystemModifierData *psmd = findPrecedingParticlesystem(ctx->object, md);

  if (psmd) {
    ParticleSystem *psys = psmd->psys;

    if (psys == nullptr || psys->totpart == 0) {
      return mesh;
    }
    if (psys->part == nullptr || psys->particles == nullptr) {
      return mesh;
    }
    if (psmd->mesh_final == nullptr) {
      return mesh;
    }

    BKE_mesh_tessface_ensure(mesh); /* BMESH - UNTIL MODIFIER IS UPDATED FOR POLYGONS */

    /* 1. find faces to be exploded if needed */
    if (emd->facepa == nullptr || psmd->flag & eParticleSystemFlag_Pars ||
        emd->flag & eExplodeFlag_CalcFaces || facepa_array(emd)->size() != mesh->totface_legacy)
    {
      if (psmd->flag & eParticleSystemFlag_Pars) {
        psmd->flag &= ~eParticleSystemFlag_Pars;
      }
      if (emd->flag & eExplodeFlag_CalcFaces) {
        emd->flag &= ~eExplodeFlag_CalcFaces;
      }
      createFacepa(emd, psmd, mesh);
    }
    /* 2. create new mesh */
    Scene *scene = DEG_get_evaluated_scene(ctx->depsgraph);
    if (emd->flag & eExplodeFlag_EdgeCut) {
      void *facepa = emd->facepa;
      Mesh *split_m = cutEdges(emd, mesh);
      Mesh *explode = explodeMesh(emd, psmd, ctx, scene, split_m);

      MEM_delete(facepa_array(emd));
      emd->facepa = facepa;
      BKE_id_free(nullptr, split_m);
      return explode;
    }

    return explodeMesh(emd, psmd, ctx, scene, mesh);
  }
  return mesh;
}

static void panel_draw(const bContext * /*C*/, Panel *panel)
{
  ui::Layout &layout = *panel->layout;
  const ui::eUI_Item_Flag toggles_flag = ui::ITEM_R_TOGGLE | ui::ITEM_R_FORCE_BLANK_DECORATE;

  PointerRNA ob_ptr;
  PointerRNA *ptr = modifier_panel_get_property_pointers(panel, &ob_ptr);

  PointerRNA obj_data_ptr = RNA_pointer_get(&ob_ptr, "data");
  bool has_vertex_group = RNA_string_length(ptr, "vertex_group") != 0;

  layout.use_property_split_set(true);

  layout.prop_search(ptr, "particle_uv", &obj_data_ptr, "uv_layers", std::nullopt, ICON_GROUP_UVS);

  ui::Layout *row = &layout.row(true, IFACE_("Show"));
  row->prop(ptr, "show_alive", toggles_flag, std::nullopt, ICON_NONE);
  row->prop(ptr, "show_dead", toggles_flag, std::nullopt, ICON_NONE);
  row->prop(ptr, "show_unborn", toggles_flag, std::nullopt, ICON_NONE);

  layout.use_property_split_set(true);

  ui::Layout &col = layout.column(false);
  col.prop(ptr, "use_edge_cut", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  col.prop(ptr, "use_size", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  modifier_vgroup_ui(layout, ptr, &ob_ptr, "vertex_group", "invert_vertex_group", std::nullopt);

  row = &layout.row(false);
  row->active_set(has_vertex_group);
  row->prop(ptr, "protect", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  layout.op("OBJECT_OT_explode_refresh", IFACE_("Refresh"), ICON_NONE);

  modifier_error_message_draw(layout, ptr);
}

static void panel_register(ARegionType *region_type)
{
  modifier_panel_register(region_type, eModifierType_Explode, panel_draw);
}

static void blend_read(BlendDataReader * /*reader*/, ModifierData *md)
{
  ExplodeModifierData *psmd = reinterpret_cast<ExplodeModifierData *>(md);

  psmd->facepa = nullptr;
}

ModifierTypeInfo modifierType_Explode = {
    /*idname*/ "Explode",
    /*name*/ N_("Explode"),
    /*struct_name*/ "ExplodeModifierData",
    /*struct_size*/ sizeof(ExplodeModifierData),
    /*srna*/ &RNA_ExplodeModifier,
    /*type*/ ModifierTypeType::Constructive,
    /*flags*/ eModifierTypeFlag_AcceptsMesh,
    /*icon*/ ICON_MOD_EXPLODE,
    /*new_data*/ new_data,
    /*copy_data*/ copy_data,
    /*free_data*/ free_data,

    /*deform_verts*/ nullptr,
    /*deform_matrices*/ nullptr,
    /*deform_verts_EM*/ nullptr,
    /*deform_matrices_EM*/ nullptr,
    /*modify_mesh*/ modify_mesh,
    /*modify_geometry_set*/ nullptr,

    /*required_data_mask*/ required_data_mask,
    /*is_disabled*/ nullptr,
    /*update_depsgraph*/ nullptr,
    /*depends_on_time*/ depends_on_time,
    /*depends_on_normals*/ nullptr,
    /*foreach_ID_link*/ nullptr,
    /*foreach_tex_link*/ nullptr,
    /*free_runtime_data*/ nullptr,
    /*panel_register*/ panel_register,
    /*blend_write*/ nullptr,
    /*blend_read*/ blend_read,
    /*foreach_cache*/ nullptr,
    /*foreach_working_space_color*/ nullptr,
};

}  // namespace blender
