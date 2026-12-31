/* SPDX-FileCopyrightText: 2013 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `object_warp.blood`. */

#include "DNA_object_types.h"
#include "DNA_scene_types.h"
#include "DNA_view3d_types.h"

#include "BKE_context.hh"

#include "BLI_math_matrix_c.hh"
#include "BLI_math_rotation_c.hh"
#include "BLI_math_vector_c.hh"

#include "DEG_depsgraph_query.hh"

#include "RNA_access.hh"
#include "RNA_builder.hh"
#include "RNA_define.hh"

#include "WM_api.hh"
#include "WM_types.hh"

#include "ED_object.hh"
#include "ED_transverts.hh"

#include "object_intern.hh"

#include "../../modifiers/intern/mod_shim.hh"

namespace blender::ed::object {

static void object_warp_calc_view_matrix(float r_mat_view[4][4],
                                         float r_center_view[3],
                                         Object *obedit,
                                         const float viewmat[4][4],
                                         const float center[3],
                                         const float offset_angle)
{
  float mat_offset[4][4];
  float viewmat_roll[4][4];

  /* apply the rotation offset by rolling the view */
  axis_angle_to_mat4_single(mat_offset, 'Z', offset_angle);
  mul_m4_m4m4(viewmat_roll, mat_offset, viewmat);

  /* apply the view and the object matrix */
  mul_m4_m4m4(r_mat_view, viewmat_roll, obedit->object_to_world().ptr());

  /* get the view-space cursor */
  mul_v3_m4v3(r_center_view, viewmat_roll, center);
}

static_assert(sizeof(TransVert) == sizeof(blender_object_warp_TransVert));
static_assert(offsetof(TransVert, loc) == offsetof(blender_object_warp_TransVert, loc));

static const blender_object_warp_TransVert *blood_transverts(const TransVertStore *tvs)
{
  return reinterpret_cast<const blender_object_warp_TransVert *>(tvs->transverts);
}

static void object_warp_transverts_minmax_x(TransVertStore *tvs,
                                            const float mat_view[4][4],
                                            const float center_view[3],
                                            float *r_min,
                                            float *r_max)
{
  const blender_mod_math_M4 mat = blood_m4(mat_view);
  const blender_object_warp_Range range = bld_object_warp_range_x(
      &mat, center_view[0], blood_transverts(tvs), size_t(tvs->transverts_tot));
  *r_min = range.min;
  *r_max = range.max;
}

static void object_warp_transverts(TransVertStore *tvs,
                                   const float mat_view[4][4],
                                   const float center_view[3],
                                   const float angle,
                                   const float min,
                                   const float max)
{
  float imat_view[4][4];
  invert_m4_m4(imat_view, mat_view);

  blender_object_warp_Settings settings = {};
  settings.to_view = blood_m4(mat_view);
  settings.from_view = blood_m4(imat_view);
  settings.center = {center_view[0], center_view[1]};
  settings.angle = angle;
  settings.min = min;
  settings.max = max;
  bld_object_warp(&settings, blood_transverts(tvs), size_t(tvs->transverts_tot));
}

static wmOperatorStatus object_warp_verts_exec(bContext *C, wmOperator *op)
{
  const float warp_angle = RNA_float_get(op->ptr, "warp_angle");
  const float offset_angle = RNA_float_get(op->ptr, "offset_angle");

  TransVertStore tvs = {nullptr};
  Depsgraph *depsgraph = CTX_data_ensure_evaluated_depsgraph(C);
  Object *obedit = CTX_data_edit_object(C);

  /* typically from 'rv3d' and 3d cursor */
  float viewmat[4][4];
  float center[3];

  /* 'viewmat' relative vars */
  float mat_view[4][4];
  float center_view[3];

  float min, max;

  if (shape_key_report_if_locked(obedit, op->reports)) {
    return OPERATOR_CANCELLED;
  }

  if (ED_transverts_check_obedit(obedit)) {
    const Object *obedit_eval = DEG_get_evaluated(depsgraph, obedit);
    ED_transverts_create_from_obedit(&tvs, obedit_eval, TM_ALL_JOINTS | TM_SKIP_HANDLES);
  }
  if (tvs.transverts == nullptr) {
    return OPERATOR_CANCELLED;
  }

  /* Get view-matrix. */
  {
    PropertyRNA *prop_viewmat = RNA_struct_find_property(op->ptr, "viewmat");
    if (RNA_property_is_set(op->ptr, prop_viewmat)) {
      RNA_property_float_get_array(op->ptr, prop_viewmat, reinterpret_cast<float *>(viewmat));
    }
    else {
      RegionView3D *rv3d = CTX_wm_region_view3d(C);

      if (rv3d) {
        copy_m4_m4(viewmat, rv3d->viewmat);
      }
      else {
        unit_m4(viewmat);
      }

      RNA_property_float_set_array(op->ptr, prop_viewmat, reinterpret_cast<float *>(viewmat));
    }
  }

  /* get center */
  {
    PropertyRNA *prop_center = RNA_struct_find_property(op->ptr, "center");
    if (RNA_property_is_set(op->ptr, prop_center)) {
      RNA_property_float_get_array(op->ptr, prop_center, center);
    }
    else {
      const Scene *scene = CTX_data_scene(C);
      copy_v3_v3(center, scene->cursor.location);

      RNA_property_float_set_array(op->ptr, prop_center, center);
    }
  }

  object_warp_calc_view_matrix(mat_view, center_view, obedit, viewmat, center, offset_angle);

  /* get minmax */
  {
    PropertyRNA *prop_min = RNA_struct_find_property(op->ptr, "min");
    PropertyRNA *prop_max = RNA_struct_find_property(op->ptr, "max");

    if (RNA_property_is_set(op->ptr, prop_min) || RNA_property_is_set(op->ptr, prop_max)) {
      min = RNA_property_float_get(op->ptr, prop_min);
      max = RNA_property_float_get(op->ptr, prop_max);
    }
    else {
      /* handy to set the bounds of the mesh */
      object_warp_transverts_minmax_x(&tvs, mat_view, center_view, &min, &max);

      RNA_property_float_set(op->ptr, prop_min, min);
      RNA_property_float_set(op->ptr, prop_max, max);
    }

    if (min > max) {
      std::swap(min, max);
    }
  }

  if (min != max) {
    object_warp_transverts(&tvs, mat_view, center_view, warp_angle, min, max);
  }

  ED_transverts_update_obedit(&tvs, obedit);
  ED_transverts_free(&tvs);

  WM_event_add_notifier(C, NC_OBJECT | ND_DRAW, obedit);

  return OPERATOR_FINISHED;
}

void TRANSFORM_OT_vertex_warp(wmOperatorType *ot)
{
  /* identifiers */
  ot->name = "Warp";
  ot->description = "Warp vertices around the cursor";
  ot->idname = "TRANSFORM_OT_vertex_warp";

  /* API callbacks. */
  ot->exec = object_warp_verts_exec;
  ot->poll = ED_transverts_poll;

  /* flags */
  ot->flag = OPTYPE_REGISTER | OPTYPE_UNDO;

  /* props */
  rna::StructBuilder srna = ot->srna;
  srna.add_float("warp_angle")
      .label("Warp Angle")
      .description("Amount to warp about the cursor")
      .default_value(DEG2RADF(360.0f))
      .range(-FLT_MAX, FLT_MAX)
      .soft_range(DEG2RADF(-360.0f), DEG2RADF(360.0f))
      .step(1)
      .subtype(PROP_ANGLE);

  srna.add_float("offset_angle")
      .label("Offset Angle")
      .description("Angle to use as the basis for warping")
      .default_value(DEG2RADF(0.0f))
      .range(-FLT_MAX, FLT_MAX)
      .soft_range(DEG2RADF(-360.0f), DEG2RADF(360.0f))
      .step(1)
      .subtype(PROP_ANGLE);

  srna.add_float("min")
      .label("Min")
      .default_value(-1.0f)
      .range(-FLT_MAX, FLT_MAX)
      .soft_range(-100.0, 100.0)
      .step(1);
  srna.add_float("max")
      .label("Max")
      .default_value(1.0f)
      .range(-FLT_MAX, FLT_MAX)
      .soft_range(-100.0, 100.0)
      .step(1);

  /* hidden props */
  srna.add_float_array("viewmat", {4, 4}, PROP_MATRIX)
      .label("Matrix")
      .soft_range(0.0f, 0.0f)
      .step(1)
      .hidden()
      .skip_save();

  srna.add_float_array("center", 3, PROP_XYZ_LENGTH)
      .label("Center")
      .range(-FLT_MAX, FLT_MAX)
      .step(1)
      .hidden()
      .skip_save();
}

}  // namespace blender::ed::object
