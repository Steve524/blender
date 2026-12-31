/* SPDX-FileCopyrightText: 2001-2002 NaN Holding BV. All rights reserved.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `lattice_deform.blood`. Finds the control points and vertex groups. */

#include "MEM_guardedalloc.h"

#include "DNA_curve_types.h"
#include "DNA_lattice_types.h"
#include "DNA_mesh_types.h"
#include "DNA_meshdata_types.h"
#include "DNA_object_types.h"

#include "BLI_math_matrix_c.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_task.hh"
#include "BLI_task_c.hh"
#include "BLI_utildefines.hh"

#include "BKE_curve.hh"
#include "BKE_deform.hh"
#include "BKE_displist.h"
#include "BKE_editmesh.hh"
#include "BKE_key.hh"
#include "BKE_lattice.hh"
#include "BKE_modifier.hh"
#include "BKE_object.hh"
#include "BKE_object_types.hh"

#include "blender_blood.h"

namespace blender {

using BloodVec = blender_vec3_V3;
using BloodMat = blender_vec3_M4;
using BloodVert = blender_deform_weights_Vert;

static_assert(sizeof(MDeformVert) == sizeof(BloodVert));
static_assert(KEY_LINEAR == 0 && KEY_CARDINAL == 1 && KEY_BSPLINE == 2 && KEY_CATMULL_ROM == 3);

struct LatticeDeformData {
  blender_lattice_deform_Lattice lattice;
  /* Preprocessed lattice points (converted to deform space), with one more float at the end. */
  float *latticedata;
  /* Prefetched DeformWeights of the lattice. */
  float *lattice_weights;
  int points_num;
};

LatticeDeformData *BKE_lattice_deform_data_create(const Object *oblatt, const Object *ob)
{
  /* we make an array with all differences */
  Lattice *lt = BKE_object_get_lattice(oblatt);
  DispList *dl = oblatt->runtime->curve_cache ?
                     BKE_displist_find(&oblatt->runtime->curve_cache->disp, DL_VERTS) :
                     nullptr;
  float imat[4][4], latmat[4][4];
  const int32_t num_points = lt->pntsu * lt->pntsv * lt->pntsw;

  /* for example with a particle system: (ob == nullptr) */
  if (ob == nullptr) {
    /* In deform-space, calc matrix. */
    invert_m4_m4(latmat, oblatt->object_to_world().ptr());

    /* back: put in deform array */
    invert_m4_m4(imat, latmat);
  }
  else {
    /* In deform-space, calc matrix. */
    invert_m4_m4(imat, oblatt->object_to_world().ptr());
    mul_m4_m4m4(latmat, imat, ob->object_to_world().ptr());

    /* back: put in deform array. */
    invert_m4_m4(imat, latmat);
  }

  float *lattice_weights = nullptr;
  /* Prefetch lattice deform group weights. */
  int defgrp_index = -1;
  const MDeformVert *dvert = BKE_lattice_deform_verts_get(oblatt);
  if (lt->vgroup[0] && dvert) {
    defgrp_index = BKE_id_defgroup_name_index(&lt->id, lt->vgroup);

    if (defgrp_index != -1) {
      lattice_weights = MEM_new_array_uninitialized<float>(size_t(num_points), "lattice_weights");
      for (int index = 0; index < num_points; index++) {
        lattice_weights[index] = BKE_defvert_find_weight(dvert + index, defgrp_index);
      }
    }
  }

  LatticeDeformData *data = MEM_new_zeroed<LatticeDeformData>("Lattice Deform Data");
  data->latticedata = MEM_new_array_uninitialized<float>(3 * size_t(num_points) + 1,
                                                         "latticedata");
  data->lattice_weights = lattice_weights;
  data->points_num = num_points;
  data->lattice = {*reinterpret_cast<const BloodMat *>(latmat),
                   {lt->fu, lt->fv, lt->fw},
                   {lt->du, lt->dv, lt->dw},
                   {lt->pntsu, lt->pntsv, lt->pntsw},
                   {lt->typeu, lt->typev, lt->typew}};
  bld_lattice_deform_prepare(&data->lattice,
                             reinterpret_cast<const BloodMat *>(imat),
                             reinterpret_cast<const blender_softbody_LatticePoint *>(lt->def),
                             lt->def ? num_points : 0,
                             dl ? reinterpret_cast<const BloodVec *>(dl->verts) : nullptr,
                             dl ? num_points : 0,
                             data->latticedata,
                             3 * size_t(num_points) + 1);
  return data;
}

/* `dverts` is null without a vertex group. */
static void deform_points(const LatticeDeformData *data,
                          const MDeformVert *dverts,
                          const int defgrp_index,
                          const bool invert_vgroup,
                          const float fac,
                          float (*coords)[3],
                          const int num)
{
  bld_lattice_deform_points(&data->lattice,
                            data->latticedata,
                            3 * size_t(data->points_num) + 1,
                            data->lattice_weights,
                            data->lattice_weights ? data->points_num : 0,
                            reinterpret_cast<const BloodVert *>(dverts),
                            dverts ? num : 0,
                            defgrp_index,
                            invert_vgroup,
                            fac,
                            reinterpret_cast<BloodVec *>(coords),
                            num);
}

void BKE_lattice_deform_data_eval_co(LatticeDeformData *lattice_deform_data,
                                     float co[3],
                                     float weight)
{
  deform_points(
      lattice_deform_data, nullptr, -1, false, weight, reinterpret_cast<float (*)[3]>(co), 1);
}

void BKE_lattice_deform_data_destroy(LatticeDeformData *lattice_deform_data)
{
  MEM_SAFE_DELETE(lattice_deform_data->latticedata);
  MEM_SAFE_DELETE(lattice_deform_data->lattice_weights);
  MEM_delete(lattice_deform_data);
}

struct LatticeDeformUserdata {
  const LatticeDeformData *lattice_deform_data;
  float (*vert_coords)[3];
  int defgrp_index;
  float fac;
  bool invert_vgroup;
  int cd_dvert_offset;
};

static void lattice_vert_task_editmesh(void *__restrict userdata,
                                       MempoolIterData *iter,
                                       const TaskParallelTLS *__restrict /*tls*/)
{
  const LatticeDeformUserdata *data = static_cast<const LatticeDeformUserdata *>(userdata);
  BMVert *v = reinterpret_cast<BMVert *>(iter);
  const MDeformVert *dvert = data->cd_dvert_offset == -1 ?
                                 nullptr :
                                 static_cast<const MDeformVert *>(
                                     BM_ELEM_CD_GET_VOID_P(v, data->cd_dvert_offset));
  deform_points(data->lattice_deform_data,
                dvert,
                data->defgrp_index,
                data->invert_vgroup,
                data->fac,
                data->vert_coords + BM_elem_index_get(v),
                1);
}

static void lattice_deform_coords_impl(const Object *ob_lattice,
                                       const Object *ob_target,
                                       float (*vert_coords)[3],
                                       const int vert_coords_len,
                                       const short flag,
                                       const char *defgrp_name,
                                       const float fac,
                                       const Mesh *me_target,
                                       const BMesh *bm_target)
{
  LatticeDeformData *lattice_deform_data;
  const MDeformVert *dvert = nullptr;
  int defgrp_index = -1;
  int cd_dvert_offset = -1;
  BMesh *bm = const_cast<BMesh *>(bm_target);

  if (ob_lattice->type != OB_LATTICE) {
    return;
  }

  lattice_deform_data = BKE_lattice_deform_data_create(ob_lattice, ob_target);

  /* Check whether to use vertex groups (only possible if ob_target is a Mesh or Lattice).
   * We want either a Mesh/Lattice with no derived data, or derived data with deformverts.
   */
  if (defgrp_name && defgrp_name[0] && ob_target && ELEM(ob_target->type, OB_MESH, OB_LATTICE)) {
    defgrp_index = BKE_id_defgroup_name_index(me_target ? &me_target->id : ob_target->data,
                                              defgrp_name);

    if (defgrp_index != -1) {
      /* if there's derived data without deformverts, don't use vgroups */
      if (bm) {
        cd_dvert_offset = CustomData_get_offset(&bm->vdata, CD_MDEFORMVERT);
      }
      else if (me_target) {
        dvert = me_target->deform_verts().data();
      }
      else if (ob_target->type == OB_LATTICE) {
        dvert = (id_cast<Lattice *>(ob_target->data))->dvert;
      }
      else {
        dvert = (id_cast<Mesh *>(ob_target->data))->deform_verts().data();
      }
    }
  }
  const bool invert_vgroup = (flag & MOD_LATTICE_INVERT_VGROUP) != 0;

  if (bm != nullptr) {
    /* While this could cause an extra loop over mesh data, in most cases this will
     * have already been properly set. */
    BM_mesh_elem_index_ensure(bm, BM_VERT);

    LatticeDeformUserdata data = {
        lattice_deform_data, vert_coords, defgrp_index, fac, invert_vgroup, cd_dvert_offset};
    TaskParallelSettings settings;
    BLI_parallel_mempool_settings_defaults(&settings);
    BLI_task_parallel_mempool(bm->vpool, &data, lattice_vert_task_editmesh, &settings);
  }
  else {
    threading::parallel_for(IndexRange(vert_coords_len), 32, [&](const IndexRange range) {
      deform_points(lattice_deform_data,
                    dvert ? dvert + range.start() : nullptr,
                    defgrp_index,
                    invert_vgroup,
                    fac,
                    vert_coords + range.start(),
                    range.size());
    });
  }

  BKE_lattice_deform_data_destroy(lattice_deform_data);
}

void BKE_lattice_deform_coords(const Object *ob_lattice,
                               const Object *ob_target,
                               float (*vert_coords)[3],
                               const int vert_coords_len,
                               const short flag,
                               const char *defgrp_name,
                               float fac)
{
  lattice_deform_coords_impl(ob_lattice,
                             ob_target,
                             vert_coords,
                             vert_coords_len,
                             flag,
                             defgrp_name,
                             fac,
                             nullptr,
                             nullptr);
}

void BKE_lattice_deform_coords_with_mesh(const Object *ob_lattice,
                                         const Object *ob_target,
                                         float (*vert_coords)[3],
                                         const int vert_coords_len,
                                         const short flag,
                                         const char *defgrp_name,
                                         const float fac,
                                         const Mesh *me_target)
{
  lattice_deform_coords_impl(ob_lattice,
                             ob_target,
                             vert_coords,
                             vert_coords_len,
                             flag,
                             defgrp_name,
                             fac,
                             me_target,
                             nullptr);
}

void BKE_lattice_deform_coords_with_editmesh(const Object *ob_lattice,
                                             const Object *ob_target,
                                             float (*vert_coords)[3],
                                             const int vert_coords_len,
                                             const short flag,
                                             const char *defgrp_name,
                                             const float fac,
                                             const BMesh &bm_target)
{
  lattice_deform_coords_impl(ob_lattice,
                             ob_target,
                             vert_coords,
                             vert_coords_len,
                             flag,
                             defgrp_name,
                             fac,
                             nullptr,
                             &bm_target);
}

}  // namespace blender
