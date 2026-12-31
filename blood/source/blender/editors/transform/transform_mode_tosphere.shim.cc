/* SPDX-FileCopyrightText: 2001-2002 NaN Holding BV. All rights reserved.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup edtransform
 *
 * C++ side of `transform_mode_tosphere.blood`: input, texts and threading.
 */

#include <cstdlib>

#include "BLI_math_matrix_c.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_string_utf8.hh"
#include "BLI_task.hh"

#include "MEM_guardedalloc.h"

#include "BKE_unit.hh"

#include "ED_screen.hh"

#include "BLT_translation.hh"

#include "UI_interface_types.hh"

#include "../transform/transform.hh"
#include "../transform/transform_convert.hh"
#include "../transform/transform_snap.hh"

#include "../transform/transform_mode.hh"

#include "blender_blood.h"

namespace blender::ed::transform {

/** The elements, for Blood. */
static const blender_trans_data_Elem *blood_elems(const TransData *data)
{
  static_assert(sizeof(blender_trans_data_Elem) == sizeof(TransData));
  static_assert(offsetof(blender_trans_data_Elem, loc) == offsetof(TransDataBasic, loc));
  static_assert(offsetof(blender_trans_data_Elem, center) == offsetof(TransDataBasic, center));
  static_assert(offsetof(blender_trans_data_Elem, flag) == offsetof(TransDataBasic, flag));
  static_assert(offsetof(blender_trans_data_Elem, dist) == sizeof(TransDataBasic));
  return reinterpret_cast<const blender_trans_data_Elem *>(data);
}

/* -------------------------------------------------------------------- */
/** \name To Sphere Utilities
 * \{ */

struct ToSphereInfo {
  float prop_size_prev;
  float radius;
};

/** What is the same for all elements, without the radius and the center. */
static blender_transform_tosphere_Sphere to_sphere_settings(const TransInfo *t)
{
  blender_transform_tosphere_Sphere sphere = {};
  sphere.local_centers = transdata_check_local_center(t, t->around);
  sphere.has_space = (t->options & CTX_POSE_BONE) != 0;
  return sphere;
}

/** Calculate average radius. */
static void to_sphere_radius_update(TransInfo *t)
{
  ToSphereInfo *data = static_cast<ToSphereInfo *>(t->custom.mode.data);
  blender_transform_tosphere_Sphere sphere = to_sphere_settings(t);
  blender_transform_tosphere_Distances total = {};
  const bool use_factors = (t->flag & T_PROP_EDIT_ALL) != 0;

  FOREACH_TRANS_DATA_CONTAINER (t, tc) {
    copy_v3_v3(&sphere.center.x, tc->center_local);
    bld_transform_mode_tosphere_add_distances(
        blood_elems(tc->data), tc->data_len, &sphere, use_factors, &total);
  }

  float radius = total.sum;
  if (!use_factors) {
    radius /= float(t->data_len_all);
  }
  else if (total.factors != 0) {
    radius /= total.factors;
  }

  data->prop_size_prev = t->prop_size;
  data->radius = radius;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Transform (ToSphere)
 * \{ */

static void applyToSphere(TransInfo *t)
{
  float ratio;
  char str[UI_MAX_DRAW_STR];

  ratio = t->values[0] + t->values_modal_offset[0];

  transform_snap_increment(t, &ratio);

  applyNumInput(&t->num, &ratio);

  CLAMP(ratio, 0.0f, 1.0f);

  t->values_final[0] = ratio;

  /* Header print for NumInput. */
  if (hasNumInput(&t->num)) {
    char c[NUM_STR_REP_LEN];

    outputNumInput(&(t->num), c, t->scene->unit);

    SNPRINTF_UTF8(str, IFACE_("To Sphere: %s %s"), c, t->proptext);
  }
  else {
    /* Default header print. */
    SNPRINTF_UTF8(str, IFACE_("To Sphere: %.4f %s"), ratio, t->proptext);
  }

  const ToSphereInfo *to_sphere_info = static_cast<const ToSphereInfo *>(t->custom.mode.data);
  if (to_sphere_info->prop_size_prev != t->prop_size) {
    to_sphere_radius_update(t);
  }

  blender_transform_tosphere_Sphere sphere = to_sphere_settings(t);
  sphere.radius = to_sphere_info->radius;
  sphere.ratio = ratio;

  FOREACH_TRANS_DATA_CONTAINER (t, tc) {
    copy_v3_v3(&sphere.center.x, tc->center_local);
    threading::parallel_for(IndexRange(tc->data_len), 1024, [&](const IndexRange range) {
      bld_transform_mode_tosphere_apply(
          blood_elems(tc->data) + range.start(), range.size(), &sphere);
    });
  }

  recalc_data(t);

  ED_area_status_text(t->area, str);
}

static void initToSphere(TransInfo *t, wmOperator * /*op*/)
{
  t->mode = TFM_TOSPHERE;

  initMouseInputMode(t, &t->mouse, INPUT_HORIZONTAL_RATIO);

  t->idx_max = 0;
  t->num.idx_max = 0;
  t->increment[0] = 0.1f;
  t->increment_precision = 0.1f;

  copy_v3_fl(t->num.val_inc, t->increment[0]);
  t->num.unit_sys = t->scene->unit.system;
  t->num.unit_type[0] = B_UNIT_NONE;

  t->num.val_flag[0] |= NUM_NULL_ONE | NUM_NO_NEGATIVE;

  ToSphereInfo *data = MEM_new_zeroed<ToSphereInfo>(__func__);
  t->custom.mode.data = data;
  t->custom.mode.use_free = true;

  to_sphere_radius_update(t);
}

/** \} */

TransModeInfo TransMode_tosphere = {
    /*flags*/ T_NO_CONSTRAINT,
    /*init_fn*/ initToSphere,
    /*transform_fn*/ applyToSphere,
    /*transform_matrix_fn*/ nullptr,
    /*handle_event_fn*/ nullptr,
    /*snap_distance_fn*/ nullptr,
    /*snap_apply_fn*/ nullptr,
    /*draw_fn*/ nullptr,
    /*status_fn*/ nullptr,
};

}  // namespace blender::ed::transform
