/* SPDX-FileCopyrightText: 2001-2002 NaN Holding BV. All rights reserved.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `curve_deform.blood`: reads the objects, and finds the points on the curve.
 * `BKE_curve_deform_co` is not here, because nothing uses it. */

#include <algorithm>
#include <cstddef>

#include "BLI_array.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_utildefines.hh"

#include "DNA_curve_types.h"
#include "DNA_meshdata_types.h"
#include "DNA_modifier_types.h"
#include "DNA_object_types.h"

#include "BKE_anim_path.h"
#include "BKE_curve.hh"
#include "BKE_editmesh.hh"
#include "BKE_object_types.hh"

#include "blender_blood.h"

namespace blender {

using BloodDeform = blender_curve_deform_Deform;
using BloodPathPoint = blender_curve_deform_PathPoint;
using BloodMat = blender_vec3_M4;
using BloodVec = blender_vec3_V3;
using BloodVert = blender_deform_weights_Vert;

static_assert(sizeof(BloodVert) == sizeof(MDeformVert));

static void curve_deform_coords_impl(const Object *ob_curve,
                                     const Object *ob_target,
                                     float (*vert_coords)[3],
                                     const int vert_coords_len,
                                     const MDeformVert *dvert,
                                     const int defgrp_index,
                                     const short flag,
                                     const short defaxis,
                                     const BMesh *bm_target)
{
  BLI_assert(ushort(defaxis) < 6);
  if (ob_curve->type != OB_CURVES_LEGACY) {
    return;
  }
  const Curve *cu = id_cast<const Curve *>(ob_curve->data);

  Array<MDeformVert> bm_dverts;
  if (bm_target) {
    dvert = nullptr;
    BMesh *bm = const_cast<BMesh *>(bm_target);
    const int cd_dvert_offset = CustomData_get_offset(&bm->vdata, CD_MDEFORMVERT);
    if (cd_dvert_offset != -1) {
      bm_dverts.reinitialize(bm->totvert);
      BMIter iter;
      BMVert *v;
      int i;
      BM_ITER_MESH_INDEX (v, &iter, bm, BM_VERTS_OF_MESH, i) {
        bm_dverts[i] = *static_cast<const MDeformVert *>(
            BM_ELEM_CD_GET_VOID_P(v, cd_dvert_offset));
      }
      dvert = bm_dverts.data();
    }
  }
  const int num = bm_dverts.is_empty() ? vert_coords_len : int(bm_dverts.size());
  if (num == 0) {
    return;
  }

  BloodDeform deform = {};
  float imat[4][4], curve_space[4][4], object_space[4][4];
  invert_m4_m4(imat, ob_target->object_to_world().ptr());
  mul_m4_m4m4(object_space, imat, ob_curve->object_to_world().ptr());
  invert_m4_m4(curve_space, object_space);
  deform.curve_space = *reinterpret_cast<const BloodMat *>(curve_space);
  deform.object_space = *reinterpret_cast<const BloodMat *>(object_space);
  deform.axis = defaxis;
  deform.use_stretch = (cu->flag & CU_STRETCH) != 0;
  deform.use_radius = (cu->flag & CU_PATH_RADIUS) != 0;
  deform.vertex_group = defgrp_index;
  deform.invert_vertex_group = (flag & MOD_CURVE_INVERT_VGROUP) != 0;

  /* Can be missing with cyclic dependencies, on append, and with empty curves. */
  const CurveCache *cache = ob_curve->runtime->curve_cache;
  const bool has_path = cache && cache->anim_path_accum_length;
  deform.path_length = has_path ? BKE_anim_path_get_length(cache) : 0.0f;

  const bool use_bounds = (cu->flag & CU_DEFORM_BOUNDS_OFF) == 0;
  if (use_bounds) {
    deform.min = {1e30f, 1e30f, 1e30f};
    deform.max = {-1e30f, -1e30f, -1e30f};
  }
  else if (defaxis > 2) {
    /* Negative, these bounds give a good rest position. */
    deform.min = {-1.0f, -1.0f, -1.0f};
  }
  else {
    deform.max = {1.0f, 1.0f, 1.0f};
  }

  Array<float> weights;
  if (dvert) {
    weights.reinitialize(num);
    bld_curve_deform_weights(
        &deform, reinterpret_cast<const BloodVert *>(dvert), num, weights.data(), num);
  }

  BloodVec *points = reinterpret_cast<BloodVec *>(vert_coords);
  bld_curve_deform_to_curve_space(
      &deform, use_bounds, weights.data(), weights.size(), points, num);

  constexpr int block_size = 256;
  float factors[block_size];
  BloodPathPoint path[block_size] = {};
  uint8_t valid[block_size] = {};
  for (int start = 0; start < num; start += block_size) {
    const int block_num = std::min(num - start, block_size);
    const float *block_weights = dvert ? &weights[start] : nullptr;
    if (has_path) {
      bld_curve_deform_factors(&deform, points + start, block_num, factors, block_num);
      for (int i = 0; i < block_num; i++) {
        if (block_weights && !(block_weights[i] > 0.0f)) {
          continue;
        }
        float location[4] = {};
        valid[i] = BKE_where_on_path(ob_curve,
                                     factors[i],
                                     location,
                                     nullptr,
                                     &path[i].rotation.w,
                                     &path[i].radius,
                                     nullptr);
        path[i].location = {location[0], location[1], location[2]};
      }
    }
    bld_curve_deform_apply(&deform,
                           path,
                           block_num,
                           valid,
                           block_num,
                           block_weights,
                           block_weights ? block_num : 0,
                           points + start,
                           block_num);
  }
}

void BKE_curve_deform_coords(const Object *ob_curve,
                             const Object *ob_target,
                             float (*vert_coords)[3],
                             const int vert_coords_len,
                             const MDeformVert *dvert,
                             const int defgrp_index,
                             const short flag,
                             const short defaxis)
{
  curve_deform_coords_impl(ob_curve,
                           ob_target,
                           vert_coords,
                           vert_coords_len,
                           dvert,
                           defgrp_index,
                           flag,
                           defaxis,
                           nullptr);
}

void BKE_curve_deform_coords_with_editmesh(const Object *ob_curve,
                                           const Object *ob_target,
                                           float (*vert_coords)[3],
                                           const int vert_coords_len,
                                           const int defgrp_index,
                                           const short flag,
                                           const short defaxis,
                                           const BMesh &bm_target)
{
  curve_deform_coords_impl(ob_curve,
                           ob_target,
                           vert_coords,
                           vert_coords_len,
                           nullptr,
                           defgrp_index,
                           flag,
                           defaxis,
                           &bm_target);
}

}  // namespace blender
