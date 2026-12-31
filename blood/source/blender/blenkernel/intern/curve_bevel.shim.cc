/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `curve_bevel.blood`. Picks the shape and allocates it. */

#include <cstring>

#include "BLI_array.hh"
#include "BLI_listbase.hh"

#include "MEM_guardedalloc.h"

#include "DNA_curve_types.h"
#include "DNA_curveprofile_types.h"
#include "DNA_object_types.h"

#include "BKE_curve.hh"
#include "BKE_displist.h"
#include "BKE_object_types.hh"

#include "blender_blood.h"

using BloodVec = blender_vec3_V3;

namespace blender {

enum CurveBevelFillType {
  BACK = 0,
  FRONT,
  HALF,
  FULL,
};

static CurveBevelFillType curve_bevel_get_fill_type(const Curve *curve)
{
  if (!(curve->flag & (CU_FRONT | CU_BACK))) {
    return FULL;
  }
  if ((curve->flag & CU_FRONT) && (curve->flag & CU_BACK)) {
    return HALF;
  }

  return (curve->flag & CU_FRONT) ? FRONT : BACK;
}

/* Adds a shape with `nr` vertices, Blood sets those. */
static MutableSpan<BloodVec> add_shape(ListBaseT<DispList> *disp,
                                       const int nr,
                                       const int type,
                                       const int flag)
{
  DispList *dl = MEM_new_zeroed<DispList>(__func__);
  dl->verts = MEM_new_array_uninitialized<float>(3 * size_t(nr), __func__);
  dl->type = type;
  dl->flag = flag;
  dl->parts = 1;
  dl->nr = nr;
  BLI_addtail(disp, dl);
  return {reinterpret_cast<BloodVec *>(dl->verts), nr};
}

static blender_curve_bevel_Settings get_settings(const Curve *cu, const int fill_type)
{
  return {cu->bevresol, fill_type, cu->bevel_radius, cu->extrude};
}

static void curve_bevel_make_extrude_and_fill(const Curve *cu,
                                              ListBaseT<DispList> *disp,
                                              const CurveBevelFillType fill_type)
{
  /* Samples of the custom shape. */
  Array<blender_curve_bevel_Vec2> profile;
  if (cu->bevel_mode != CU_BEV_MODE_ROUND) {
    /* The curve profile evaluation should be done when the resolution is set. */
    BLI_assert(cu->bevel_profile->segments != nullptr);
    BLI_assert(cu->bevel_profile->segments_len == cu->bevresol + 1);
    profile.reinitialize(cu->bevresol + 1);
    for (const int i : profile.index_range()) {
      profile[i] = {cu->bevel_profile->segments[i].x, cu->bevel_profile->segments[i].y};
    }
  }
  const blender_curve_bevel_Settings settings = get_settings(cu, fill_type);
  /* Use a different type depending on whether the loop is complete or not. */
  MutableSpan<BloodVec> verts = add_shape(disp,
                                          bld_curve_bevel_size(&settings),
                                          (fill_type == FULL) ? DL_POLY : DL_SEGM,
                                          (fill_type == BACK)  ? DL_BACK_CURVE :
                                          (fill_type == FRONT) ? DL_FRONT_CURVE :
                                                                 DL_FRONT_CURVE | DL_BACK_CURVE);
  bld_curve_bevel_extrude_and_fill(
      &settings, profile.data(), profile.size(), verts.data(), verts.size());
}

static void curve_bevel_make_full_circle(const Curve *cu, ListBaseT<DispList> *disp)
{
  const blender_curve_bevel_Settings settings = get_settings(cu, FULL);
  MutableSpan<BloodVec> verts = add_shape(disp, 4 + 2 * cu->bevresol, DL_POLY, DL_BACK_CURVE);
  bld_curve_bevel_full_circle(&settings, verts.data(), verts.size());
}

static void curve_bevel_make_only_extrude(const Curve *cu, ListBaseT<DispList> *disp)
{
  MutableSpan<BloodVec> verts = add_shape(disp, 2, DL_SEGM, DL_FRONT_CURVE | DL_BACK_CURVE);
  verts[0] = {0.0f, 0.0f, -cu->extrude};
  verts[1] = {0.0f, 0.0f, cu->extrude};
}

static void curve_bevel_make_from_object(const Curve *cu, ListBaseT<DispList> *disp)
{
  if (cu->bevobj == nullptr) {
    return;
  }
  if (cu->bevobj->type != OB_CURVES_LEGACY) {
    return;
  }

  Curve *bevcu = id_cast<Curve *>(cu->bevobj->data);
  if (bevcu->extrude != 0.0f || bevcu->bevel_radius != 0.0f) {
    return;
  }
  if (!cu->bevobj->runtime->curve_cache) {
    BLI_assert(cu->bevobj->runtime->curve_cache != nullptr);
    return;
  }
  for (const DispList &dl : cu->bevobj->runtime->curve_cache->disp) {
    if (!ELEM(dl.type, DL_POLY, DL_SEGM)) {
      continue;
    }
    const size_t verts_num = size_t(dl.parts) * size_t(dl.nr);
    DispList *dlnew = MEM_new_uninitialized<DispList>(__func__);
    *dlnew = dl;
    dlnew->verts = MEM_new_array_uninitialized<float>(3 * verts_num, __func__);
    memcpy(dlnew->verts, dl.verts, sizeof(float[3]) * verts_num);
    if (dlnew->type == DL_SEGM) {
      dlnew->flag |= (DL_FRONT_CURVE | DL_BACK_CURVE);
    }
    BLI_addtail(disp, dlnew);
    bld_curve_bevel_from_outline(cu->bevobj->scale[0],
                                 cu->bevobj->scale[1],
                                 reinterpret_cast<BloodVec *>(dlnew->verts),
                                 verts_num);
  }
}

ListBaseT<DispList> BKE_curve_bevel_make(const Curve *curve)
{
  ListBaseT<DispList> bevel_shape = {nullptr, nullptr};

  if (curve->bevel_mode == CU_BEV_MODE_OBJECT) {
    if (curve->bevobj != nullptr) {
      curve_bevel_make_from_object(curve, &bevel_shape);
    }
  }
  else {
    const bool use_extrude = curve->extrude != 0.0f;
    const bool use_bevel = curve->bevel_radius != 0.0f;
    /* Pass. */
    if (use_extrude && !use_bevel) {
      curve_bevel_make_only_extrude(curve, &bevel_shape);
    }
    else if (use_extrude || use_bevel) {
      CurveBevelFillType fill_type = curve_bevel_get_fill_type(curve);

      if (!use_extrude && fill_type == FULL && curve->bevel_mode == CU_BEV_MODE_ROUND) {
        curve_bevel_make_full_circle(curve, &bevel_shape);
      }
      else {
        /* The general case for nonzero extrusion or an incomplete loop. */
        curve_bevel_make_extrude_and_fill(curve, &bevel_shape, fill_type);
      }
    }
  }

  return bevel_shape;
}

}  // namespace blender
