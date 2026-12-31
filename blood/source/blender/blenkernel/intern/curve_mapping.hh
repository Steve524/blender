/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* A #CurveMapping for Blood. See `curve_mapping.blood`. */

#pragma once

#include "BLI_array.hh"
#include "BLI_math_vector_c.hh"

#include "DNA_color_types.h"

#include "blender_blood.h"

namespace blender {

struct BloodCurveMapping {
  blender_curve_mapping_Mapping mapping = {};
  Array<float> tables;

  /** The tables must exist already, see #BKE_curvemapping_init. */
  explicit BloodCurveMapping(const CurveMapping &src) : tables(CM_TOT * (CM_TABLE + 1), 0.0f)
  {
    for (int c = 0; c < CM_TOT; c++) {
      const CurveMap &curve = src.cm[c];
      blender_curve_mapping_Curve &dst = mapping.curves[c];
      dst.range = curve.range;
      dst.start = curve.mintable;
      copy_v2_v2(dst.before, curve.ext_in);
      copy_v2_v2(dst.after, curve.ext_out);
      if (curve.table == nullptr) {
        continue;
      }
      for (int i = 0; i <= CM_TABLE; i++) {
        tables[c * (CM_TABLE + 1) + i] = curve.table[i].y;
      }
      dst.first[0] = curve.table[0].x;
      dst.first[1] = curve.table[0].y;
      dst.last[0] = curve.table[CM_TABLE].x;
      dst.last[1] = curve.table[CM_TABLE].y;
    }
    mapping.extrapolates = (src.flag & CUMA_EXTEND_EXTRAPOLATE) != 0;
    mapping.clips = (src.flag & CUMA_DO_CLIP) != 0;
    mapping.is_film_like = src.tone == CURVE_TONE_FILMLIKE;
    mapping.clip_min = src.clipr.ymin;
    mapping.clip_max = src.clipr.ymax;
    copy_v3_v3(mapping.black, src.black);
    copy_v3_v3(mapping.scale, src.bwmul);
  }
};

}  // namespace blender
