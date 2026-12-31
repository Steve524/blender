/* SPDX-FileCopyrightText: 2008 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup edanimation
 *
 * C++ side of `keyframes_general.blood`: copy and paste, properties, and what inserts keys or
 * evaluates F-Curves.
 */

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <variant>

#include "MEM_guardedalloc.h"

#include "BLI_array.hh"
#include "BLI_listbase.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_string.hh"
#include "BLI_string_utils.hh"
#include "BLI_utildefines.hh"

#include "DNA_anim_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"
#include "DNA_space_types.h"

#include "BKE_action.hh"
#include "BKE_curve.hh"
#include "BKE_fcurve.hh"
#include "BKE_main.hh"
#include "BKE_scene.hh"

#include "RNA_access.hh"
#include "RNA_enum_types.hh"
#include "RNA_path.hh"

#include "ED_anim_filter.hh"
#include "ED_anim_filter_iter.hh"
#include "ED_keyframes_edit.hh"

#include "ANIM_action.hh"
#include "ANIM_animdata.hh"
#include "ANIM_fcurve.hh"

#include "../animation/keyframes_general_intern.hh"

#include "blender_blood.h"

namespace blender {

/* This file contains code for various keyframe-editing tools which are 'destructive'
 * (i.e. they will modify the order of the keyframes, and change the size of the array).
 * While some of these tools may eventually be moved out into blenkernel, for now, it is
 * fine to have these calls here.
 *
 * There are also a few tools here which cannot be easily coded for in the other system (yet).
 * These may also be moved around at some point, but for now, they are best added here.
 *
 * - Joshua Leung, Dec 2008
 */

/* -------------------------------------------------------------------- */
/** \name Calling Blood
 * \{ */

using BloodKey = blender_bezt_Bezt;
static_assert(sizeof(BloodKey) == sizeof(BezTriple));
static_assert(offsetof(BloodKey, center) == offsetof(BezTriple, vec[1]));
static_assert(offsetof(BloodKey, ipo) == offsetof(BezTriple, ipo));
static_assert(offsetof(BloodKey, h1) == offsetof(BezTriple, h1));
static_assert(offsetof(BloodKey, f1) == offsetof(BezTriple, f1));
static_assert(offsetof(BloodKey, back) == offsetof(BezTriple, back));

static BloodKey *blood_keys(BezTriple *bezt)
{
  return reinterpret_cast<BloodKey *>(bezt);
}

/** All keys of an F-Curve. */
#define ALL_KEYS(fcu) blood_keys((fcu)->bezt), (fcu)->totvert
/** Only the keys of the segment. */
#define SEGMENT_KEYS(fcu, segment) \
  blood_keys((fcu)->bezt) + (segment)->start_index, (segment)->length
/** Where the segment starts and stops in all keys. */
#define SEGMENT_RANGE(segment) \
  (segment)->start_index, (segment)->start_index + (segment)->length

/** \} */

/* -------------------------------------------------------------------- */
/** \name Duplicate Keys
 * \{ */

bool duplicate_fcurve_keys(FCurve *fcu)
{
  /* this can only work when there is an F-Curve, and also when there are some BezTriples */
  if (ELEM(nullptr, fcu, fcu->bezt)) {
    return false;
  }

  const int64_t selected_num = bld_keyframes_selected_num(ALL_KEYS(fcu));
  if (selected_num == 0) {
    return false;
  }

  const int64_t new_totvert = fcu->totvert + selected_num;
  BezTriple *newbezt = MEM_new_array_zeroed<BezTriple>(new_totvert, "beztriple");
  bld_keyframes_duplicate(ALL_KEYS(fcu), blood_keys(newbezt), new_totvert);
  MEM_delete(fcu->bezt);
  fcu->bezt = newbezt;
  fcu->totvert = new_totvert;
  return true;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Various Tools
 * \{ */

void clean_fcurve(FCurve *fcu,
                  const float thresh,
                  const bool cleardefault,
                  const bool only_selected_keys)
{
  BezTriple *old_bezts, *bezt, *beztn;
  BezTriple *lastb;
  int totCount, i;

  /* Check if any points. */
  if ((fcu == nullptr) || (fcu->bezt == nullptr) || (fcu->totvert == 0) ||
      (!cleardefault && fcu->totvert == 1))
  {
    return;
  }

  /* make a copy of the old BezTriples, and clear F-Curve */
  old_bezts = fcu->bezt;
  totCount = fcu->totvert;
  fcu->bezt = nullptr;
  fcu->totvert = 0;

  /* now insert first keyframe, as it should be ok */
  bezt = old_bezts;
  animrig::insert_bezt_fcurve(fcu, bezt, eInsertKeyFlags{});
  if (!(bezt->f2 & SELECT)) {
    lastb = fcu->bezt;
    lastb->f1 = lastb->f2 = lastb->f3 = eBezTriple_Flag{};
  }

  /* Loop through BezTriples, comparing them. Skip any that do
   * not fit the criteria for "ok" points.
   */
  for (i = 1; i < totCount; i++) {
    float prev[2], cur[2], next[2];

    /* get BezTriples and their values */
    if (i < (totCount - 1)) {
      beztn = (old_bezts + (i + 1));
      next[0] = beztn->vec[1][0];
      next[1] = beztn->vec[1][1];
    }
    else {
      beztn = nullptr;
      next[0] = next[1] = 0.0f;
    }
    lastb = (fcu->bezt + (fcu->totvert - 1));
    bezt = (old_bezts + i);

    /* get references for quicker access */
    prev[0] = lastb->vec[1][0];
    prev[1] = lastb->vec[1][1];
    cur[0] = bezt->vec[1][0];
    cur[1] = bezt->vec[1][1];

    if (only_selected_keys && !(bezt->f2 & SELECT)) {
      animrig::insert_bezt_fcurve(fcu, bezt, eInsertKeyFlags{});
      lastb = (fcu->bezt + (fcu->totvert - 1));
      lastb->f1 = lastb->f2 = lastb->f3 = eBezTriple_Flag{};
      continue;
    }

    /* check if current bezt occurs at same time as last ok */
    if (IS_EQT(cur[0], prev[0], thresh)) {
      /* If there is a next beztriple, and if occurs at the same time, only insert
       * if there is a considerable distance between the points, and also if the
       * current is further away than the next one is to the previous.
       */
      if (beztn && IS_EQT(cur[0], next[0], thresh) && (IS_EQT(next[1], prev[1], thresh) == 0)) {
        /* only add if current is further away from previous */
        if (cur[1] > next[1]) {
          if (IS_EQT(cur[1], prev[1], thresh) == 0) {
            /* add new keyframe */
            animrig::insert_bezt_fcurve(fcu, bezt, eInsertKeyFlags{});
          }
        }
      }
      else {
        /* only add if values are a considerable distance apart */
        if (IS_EQT(cur[1], prev[1], thresh) == 0) {
          /* add new keyframe */
          animrig::insert_bezt_fcurve(fcu, bezt, eInsertKeyFlags{});
        }
      }
    }
    else {
      /* checks required are dependent on whether this is last keyframe or not */
      if (beztn) {
        /* does current have same value as previous and next? */
        if (IS_EQT(cur[1], prev[1], thresh) == 0) {
          /* add new keyframe */
          animrig::insert_bezt_fcurve(fcu, bezt, eInsertKeyFlags{});
        }
        else if (IS_EQT(cur[1], next[1], thresh) == 0) {
          /* add new keyframe */
          animrig::insert_bezt_fcurve(fcu, bezt, eInsertKeyFlags{});
        }
      }
      else {
        /* add if value doesn't equal that of previous */
        if (IS_EQT(cur[1], prev[1], thresh) == 0) {
          /* add new keyframe */
          animrig::insert_bezt_fcurve(fcu, bezt, eInsertKeyFlags{});
        }
      }
    }
  }

  /* now free the memory used by the old BezTriples */
  if (old_bezts) {
    MEM_delete(old_bezts);
  }
}

bool delete_non_contributing_fcurves(ID &animated_id, FCurve &fcu)
{
  if (!fcu.bezt || fcu.totvert != 1) {
    return false;
  }
  float default_value = 0.0f;
  PointerRNA ptr;
  PropertyRNA *prop;
  PointerRNA id_ptr = RNA_id_pointer_create(&animated_id);

  /* Get property to read from, and get value as appropriate. */
  if (RNA_path_resolve_property(&id_ptr, fcu.rna_path_parsed(), &ptr, &prop)) {
    if (RNA_property_type(prop) == PROP_FLOAT) {
      default_value = RNA_property_float_get_default_index(&ptr, prop, fcu.array_index);
    }
  }

  if (fcu.bezt->vec[1][1] != default_value) {
    /* FCurve modifies default value. This is information we should not delete. */
    return false;
  }

  BKE_fcurve_delete_keys_all(fcu);

  AnimData *adt = BKE_animdata_from_id(&animated_id);
  if (!adt || !BKE_fcurve_is_empty(&fcu)) {
    return false;
  }
  animrig::animdata_fcurve_delete(adt, &fcu);
  return true;
}

/**
 * Find the first segment of consecutive selected curve points, starting from \a start_index.
 * Keys that have BEZT_FLAG_IGNORE_TAG set are treated as unselected.
 * \param r_segment_start_idx: returns the start index of the segment.
 * \param r_segment_len: returns the number of curve points in the segment.
 * \return whether such a segment was found or not.
 */
static bool find_fcurve_segment(FCurve *fcu,
                                const int start_index,
                                int *r_segment_start_idx,
                                int *r_segment_len)
{
  *r_segment_start_idx = 0;
  *r_segment_len = 0;

  bool in_segment = false;

  for (int i = start_index; i < fcu->totvert; i++) {
    const bool point_is_selected = fcu->bezt[i].f2 & SELECT;
    const bool point_is_ignored = fcu->bezt[i].f2 & BEZT_FLAG_IGNORE_TAG;

    if (point_is_selected && !point_is_ignored) {
      if (!in_segment) {
        *r_segment_start_idx = i;
        in_segment = true;
      }
      (*r_segment_len)++;
    }
    else if (in_segment) {
      /* If the curve point is not selected then we have reached the end of the selected curve
       * segment. */
      return true; /* Segment found. */
    }
  }

  /* If the last curve point was in the segment, `r_segment_len` and `r_segment_start_idx`
   * are already updated and true is returned. */
  return in_segment;
}

ListBaseT<FCurveSegment> find_fcurve_segments(FCurve *fcu)
{
  ListBaseT<FCurveSegment> segments = {nullptr, nullptr};

  /* Ignore baked curves. */
  if (!fcu->bezt) {
    return segments;
  }

  int segment_start_idx = 0;
  int segment_len = 0;
  int current_index = 0;

  while (find_fcurve_segment(fcu, current_index, &segment_start_idx, &segment_len)) {
    FCurveSegment *segment;
    segment = MEM_new_zeroed<FCurveSegment>("FCurveSegment");
    segment->start_index = segment_start_idx;
    segment->length = segment_len;
    BLI_addtail(&segments, segment);
    current_index = segment_start_idx + segment_len;
  }
  return segments;
}

/* ---------------- */

void blend_to_neighbor_fcurve_segment(FCurve *fcu, FCurveSegment *segment, const float factor)
{
  bld_keyframes_blend_to_neighbor(ALL_KEYS(fcu), SEGMENT_RANGE(segment), factor);
}

/* ---------------- */

float get_default_rna_value(const FCurve *fcu, PropertyRNA *prop, PointerRNA *ptr)
{
  const int len = RNA_property_array_length(ptr, prop);

  float default_value = 0;
  /* Find the default value of that property. */
  switch (RNA_property_type(prop)) {
    case PROP_BOOLEAN:
      if (len) {
        default_value = float(RNA_property_boolean_get_default_index(ptr, prop, fcu->array_index));
      }
      else {
        default_value = float(RNA_property_boolean_get_default(ptr, prop));
      }
      break;
    case PROP_INT:
      if (len) {
        default_value = RNA_property_int_get_default_index(ptr, prop, fcu->array_index);
      }
      else {
        default_value = RNA_property_int_get_default(ptr, prop);
      }
      break;
    case PROP_FLOAT:
      if (len) {
        default_value = RNA_property_float_get_default_index(ptr, prop, fcu->array_index);
      }
      else {
        default_value = RNA_property_float_get_default(ptr, prop);
      }
      break;

    default:
      break;
  }
  return default_value;
}

void blend_to_default_fcurve(PointerRNA *id_ptr, FCurve *fcu, const float factor)
{
  PointerRNA ptr;
  PropertyRNA *prop;

  /* Check if path is valid. */
  if (!RNA_path_resolve_property(id_ptr, fcu->rna_path_parsed(), &ptr, &prop)) {
    return;
  }

  const float default_value = get_default_rna_value(fcu, prop, &ptr);

  /* Blend selected keys to default. */
  if (fcu->bezt) {
    bld_keyframes_blend_to_value(ALL_KEYS(fcu), default_value, factor);
  }
}

/* ---------------- */

void scale_average_fcurve_segment(FCurve *fcu, FCurveSegment *segment, const float factor)
{
  bld_keyframes_scale_average(SEGMENT_KEYS(fcu, segment), factor);
}

/* ---------------- */

struct ButterworthCoefficients {
  Array<blender_keyframes_Section> sections;
};

ButterworthCoefficients *ED_anim_allocate_butterworth_coefficients(const int filter_order)
{
  return MEM_new<ButterworthCoefficients>(
      "Butterworth Coefficients",
      Array<blender_keyframes_Section>(filter_order, blender_keyframes_Section{}));
}

void ED_anim_free_butterworth_coefficients(ButterworthCoefficients *bw_coeff)
{
  MEM_delete(bw_coeff);
}

void ED_anim_calculate_butterworth_coefficients(const float cutoff_frequency,
                                                const float sampling_frequency,
                                                ButterworthCoefficients *bw_coeff)
{
  bld_keyframes_design_filter(cutoff_frequency,
                              sampling_frequency,
                              bw_coeff->sections.data(),
                              bw_coeff->sections.size());
}

void butterworth_smooth_fcurve_segment(FCurve *fcu,
                                       FCurveSegment *segment,
                                       float *samples,
                                       const int sample_count,
                                       const float factor,
                                       const int blend_in_out,
                                       const int sample_rate,
                                       ButterworthCoefficients *bw_coeff)
{
  bld_keyframes_butterworth_smooth(SEGMENT_KEYS(fcu, segment),
                                   samples,
                                   sample_count,
                                   factor,
                                   blend_in_out,
                                   sample_rate,
                                   bw_coeff->sections.data(),
                                   bw_coeff->sections.size());
}

/* ---------------- */

void ED_ANIM_get_1d_gauss_kernel(const float sigma, const int kernel_size, double *r_kernel)
{
  BLI_assert(sigma > 0.0f);
  BLI_assert(kernel_size > 0);
  bld_keyframes_gauss_kernel(sigma, r_kernel, kernel_size);
}

void smooth_fcurve_segment(FCurve *fcu,
                           FCurveSegment *segment,
                           const float *original_values,
                           float *samples,
                           const int sample_count,
                           const float factor,
                           const int kernel_size,
                           const double *kernel)
{
  bld_keyframes_gauss_smooth(SEGMENT_KEYS(fcu, segment),
                             original_values,
                             segment->length,
                             samples,
                             sample_count,
                             factor,
                             kernel_size,
                             kernel,
                             kernel_size + 1);
}

/* ---------------- */

void ease_fcurve_segment(FCurve *fcu,
                         FCurveSegment *segment,
                         const float factor,
                         const float width)
{
  bld_keyframes_ease(ALL_KEYS(fcu), SEGMENT_RANGE(segment), factor, width);
}

/* ---------------- */

void blend_offset_fcurve_segment(FCurve *fcu, FCurveSegment *segment, const float factor)
{
  bld_keyframes_blend_offset(ALL_KEYS(fcu), SEGMENT_RANGE(segment), factor);
}

/* ---------------- */

void blend_to_ease_fcurve_segment(FCurve *fcu, FCurveSegment *segment, const float factor)
{
  bld_keyframes_blend_to_ease(ALL_KEYS(fcu), SEGMENT_RANGE(segment), factor);
}

/* ---------------- */

bool match_slope_fcurve_segment(FCurve *fcu, FCurveSegment *segment, const float factor)
{
  return bld_keyframes_match_slope(ALL_KEYS(fcu), SEGMENT_RANGE(segment), factor);
}

/* ---------------- */

void shear_fcurve_segment(FCurve *fcu,
                          FCurveSegment *segment,
                          const float factor,
                          tShearDirection direction)
{
  bld_keyframes_shear(
      ALL_KEYS(fcu), SEGMENT_RANGE(segment), factor, direction == SHEAR_FROM_LEFT);
}

/* ---------------- */

void push_pull_fcurve_segment(FCurve *fcu, FCurveSegment *segment, const float factor)
{
  bld_keyframes_push_pull(ALL_KEYS(fcu), SEGMENT_RANGE(segment), factor);
}

/* ---------------- */

void time_offset_fcurve_segment(FCurve *fcu, FCurveSegment *segment, const float frame_offset)
{
  /* If we operate directly on the fcurve there will be a feedback loop
   * so we need to capture the "y" values on an array to then apply them. */
  Array<float, 64> values(segment->length);
  Array<float, 64> deltas(segment->length);
  bld_keyframes_offset_times(ALL_KEYS(fcu),
                             segment->start_index,
                             frame_offset,
                             values.data(),
                             values.size(),
                             deltas.data(),
                             deltas.size());
  for (float &value : values) {
    value = evaluate_fcurve(fcu, value);
  }
  bld_keyframes_set_values(
      SEGMENT_KEYS(fcu, segment), values.data(), values.size(), deltas.data(), deltas.size());
}

/* ---------------- */

void scale_from_fcurve_segment_neighbor(FCurve *fcu,
                                        FCurveSegment *segment,
                                        const float factor,
                                        const FCurveSegmentAnchor anchor)
{
  bld_keyframes_scale_from_neighbor(
      ALL_KEYS(fcu), SEGMENT_RANGE(segment), factor, anchor == FCurveSegmentAnchor::LEFT);
}

/* ---------------- */

void breakdown_fcurve_segment(FCurve *fcu, FCurveSegment *segment, const float factor)
{
  bld_keyframes_breakdown(ALL_KEYS(fcu), SEGMENT_RANGE(segment), factor);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name FCurve Decimate
 * \{ */

/* Check if the keyframe interpolation type is supported */
static bool prepare_for_decimate(FCurve *fcu, int i)
{
  return bld_keyframes_prepare_for_decimate(ALL_KEYS(fcu), i);
}

/* Decimate the given curve segment. */
static void decimate_fcurve_segment(FCurve *fcu,
                                    int bezt_segment_start_idx,
                                    int bezt_segment_len,
                                    float remove_ratio,
                                    float error_sq_max)
{
  int selected_len = bezt_segment_len;

  /* Make sure that we can remove the start/end point of the segment if they
   * are not the start/end point of the curve. BKE_curve_decimate_bezt_array
   * has a check that prevents removal of the first and last index in the
   * passed array. */
  if (bezt_segment_len + bezt_segment_start_idx != fcu->totvert &&
      prepare_for_decimate(fcu, bezt_segment_len + bezt_segment_start_idx))
  {
    bezt_segment_len++;
  }
  if (bezt_segment_start_idx != 0 && prepare_for_decimate(fcu, bezt_segment_start_idx - 1)) {
    bezt_segment_start_idx--;
    bezt_segment_len++;
  }

  const int target_fcurve_verts = ceil(bezt_segment_len - selected_len * remove_ratio);

  BKE_curve_decimate_bezt_array(&fcu->bezt[bezt_segment_start_idx],
                                bezt_segment_len,
                                12, /* The actual resolution displayed in the viewport is dynamic
                                     * so we just pick a value that preserves the curve shape. */
                                false,
                                BEZT_FLAG_SELECT,
                                BEZT_FLAG_TEMP_TAG,
                                error_sq_max,
                                target_fcurve_verts);
}

bool decimate_fcurve(bAnimListElem *ale, float remove_ratio, float error_sq_max)
{
  FCurve *fcu = static_cast<FCurve *>(ale->key_data);
  /* Check if the curve actually has any points. */
  if (fcu == nullptr || fcu->bezt == nullptr || fcu->totvert == 0) {
    return true;
  }

  BezTriple *old_bezts = fcu->bezt;

  const bool can_decimate_all_selected = bld_keyframes_prepare_all(ALL_KEYS(fcu));

  ListBaseT<FCurveSegment> segments = find_fcurve_segments(fcu);
  for (FCurveSegment &segment : segments) {
    decimate_fcurve_segment(fcu, segment.start_index, segment.length, remove_ratio, error_sq_max);
  }
  segments.free_no_destruct();

  uint old_totvert = fcu->totvert;
  fcu->bezt = nullptr;
  fcu->totvert = 0;

  for (int i = 0; i < old_totvert; i++) {
    BezTriple *bezt = (old_bezts + i);
    bezt->f2 &= ~BEZT_FLAG_IGNORE_TAG;
    if ((bezt->f2 & BEZT_FLAG_TEMP_TAG) == 0) {
      animrig::insert_bezt_fcurve(fcu, bezt, eInsertKeyFlags{});
    }
  }
  /* now free the memory used by the old BezTriples */
  if (old_bezts) {
    MEM_delete(old_bezts);
  }

  return can_decimate_all_selected;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name FCurve Smooth
 * \{ */

void smooth_fcurve(FCurve *fcu)
{
  if (fcu->bezt == nullptr) {
    return;
  }

  bld_keyframes_smooth(ALL_KEYS(fcu));

  /* recalculate handles */
  BKE_fcurve_handles_recalc(*fcu);
}

#undef ALL_KEYS
#undef SEGMENT_KEYS
#undef SEGMENT_RANGE

/** \} */

/* -------------------------------------------------------------------- */
/** \name Copy/Paste Tools
 *
 * - The copy/paste buffer currently stores a set of temporary F-Curves containing only the
 *   keyframes that were selected in each of the original F-Curves.
 * - All pasted frames are offset by the same amount.
 *   This is calculated as the difference in the times of the current frame and the
 *   `first keyframe` (i.e. the earliest one in all channels).
 * - The earliest frame is calculated per copy operation.
 * \{ */

namespace ed::animation {

KeyframeCopyBuffer *keyframe_copy_buffer = nullptr;

bool KeyframeCopyBuffer::is_empty() const
{
  /* No need to check the channelbags for having F-Curves, as they are only
   * added when an F-Curve needs to be stored. */
  return this->keyframe_data.channelbags().is_empty();
}

bool KeyframeCopyBuffer::is_single_fcurve() const
{
  if (this->keyframe_data.channelbags().size() != 1) {
    return false;
  }

  const animrig::Channelbag *channelbag = this->keyframe_data.channelbag(0);
  return channelbag->fcurves().size() == 1;
}

bool KeyframeCopyBuffer::is_bone(const FCurve &fcurve) const
{
  return this->bone_fcurves.contains(&fcurve);
}

int KeyframeCopyBuffer::num_slots() const
{
  /* The number of slots can be taken from any of these properties, so just assert that they are
   * consistent with each other. */
  BLI_assert(this->keyframe_data.channelbags().size() == this->slot_identifiers.size());

  /* Return the number of channelbags, as this is actually storing data; the `slot_identifiers`
   * field is more cache-like. Even though they should produce the same value, I (Sybren) feel more
   * comfortable using the channelbag count, as channelbags are defined as per-slot F-Curve
   * storage. */
  return this->keyframe_data.channelbags().size();
}

animrig::Channelbag *KeyframeCopyBuffer::channelbag_for_slot(const StringRef slot_identifier)
{
  /* TODO: use a nicer data structure so this loop isn't necessary any more. Or use a vector, in
   * which case we always need to loop, but it'll be small and maybe the lower overhead of Vector
   * (vs Map) will be worth it anyway. */
  for (const auto [handle, identifier] : this->slot_identifiers.items()) {
    if (identifier == slot_identifier) {
      return this->keyframe_data.channelbag_for_slot(handle);
    }
  }
  return nullptr;
}

void KeyframeCopyBuffer::debug_print() const
{
  using namespace blender::animrig;

  std::cout << "KeyframeCopyBuffer contents:" << std::endl;
  std::cout << "  frame range: " << this->first_frame << "-" << this->last_frame << std::endl;
  std::cout << "  scene frame: " << this->current_frame << std::endl;

  if (is_empty()) {
    std::cout << "  buffer is empty" << std::endl;
  }

  if (is_single_fcurve()) {
    std::cout << "  buffer has single F-Curve" << std::endl;
  }

  const StripKeyframeData &keyframe_data = this->keyframe_data;
  std::cout << "  channelbags: " << keyframe_data.channelbags().size() << std::endl;
  for (const Channelbag *channelbag : keyframe_data.channelbags()) {

    const std::string &slot_identifier = this->slot_identifiers.lookup(channelbag->slot_handle);
    if (slot_identifier == KeyframeCopyBuffer::SLOTLESS_SLOT_IDENTIFIER) {
      std::cout << "  - Channelbag for slotless F-Curves:" << std::endl;
    }
    else {
      std::cout << "  - Channelbag for slot \"" << slot_identifier << "\":" << std::endl;
    }
    for (const FCurve *fcurve : channelbag->fcurves()) {
      std::cout << "      " << fcurve->rna_path() << "[" << fcurve->array_index << "]";
      if (this->is_bone(*fcurve)) {
        std::cout << " (bone)";
      }
      std::cout << std::endl;
    }
  }
}

}  // namespace ed::animation

void ANIM_fcurves_copybuf_reset()
{
  using namespace blender::ed::animation;
  ANIM_fcurves_copybuf_free();
  keyframe_copy_buffer = MEM_new<KeyframeCopyBuffer>(__func__);
}

void ANIM_fcurves_copybuf_free()
{
  using namespace blender::ed::animation;
  if (keyframe_copy_buffer) {
    MEM_delete(keyframe_copy_buffer);
  }
}

/* ------------------- */

static bool is_animating_bone(const ed::animfilter::FCurveChannel &fcurve_channel)
{
  using namespace ed::animfilter;
  PointerRNA bone_ptr = fcurve_channel.tags().source_of_first_tag(ChannelTagType::BONE);
  return bone_ptr.data != nullptr;
};

/* XXX-OLD-ANIMFILTER-XXX */
static bool is_animating_bone(const bAnimListElem *ale)
{
  BLI_assert(ale->datatype == ALE_FCURVE);

  if (!ale->id || ale->id->id_type() != ID_OB) {
    return false;
  }

  Object *ob = reinterpret_cast<Object *>(ale->id);
  if (ob->type != OB_ARMATURE) {
    return false;
  }

  FCurve *fcurve = static_cast<FCurve *>(ale->key_data);
  const StringRefNull rna_path = fcurve->rna_path();
  if (rna_path.is_empty()) {
    return false;
  }

  char bone_name[sizeof(bPoseChannel::name)];
  if (!BLI_str_quoted_substr(rna_path.c_str(), "pose.bones[", bone_name)) {
    return false;
  }

  bPoseChannel *pchan = BKE_pose_channel_find_name(ob->pose, bone_name);
  return pchan != nullptr;
};

namespace {

using namespace blender::animrig;
using namespace blender::ed::animation;

/**
 * Utility class to help map slots from the Actions data was copied from, to the slots used by the
 * copy-paste buffer.
 *
 * To the caller, this mapping is implicit, and is just reflected in the returned `Channelbag` for
 * some `bAnimListElem`. There is a 1:1 mapping in the copy-paste buffer between slots and their
 * channelbags,
 *
 * Technically this code could be part of KeyframeCopyBuffer. The nice thing about the current
 * structure is that the properties of this class are only accessible when copying, and once the
 * work is done, this gets destructed. The KeyframeCopyBuffer class only tracks data that is
 * relevant for pasting.
 */
class SlotMapper {
 public:
  KeyframeCopyBuffer &buffer;

  /** Mapping from action + slot handle to the buffer's internal slot handle. */
  Map<std::pair<const Action *, slot_handle_t>, slot_handle_t> orig_to_buffer_slots;

  /**
   * Slot handle used for slotless keyframes.
   *
   * NOTE: this is only used in this class, and NOT used by the KeyframeCopyBuffer data structure.
   * There, the Channelbag for slotless data can be found via
   * `keyframe_copy_buffer->channelbag_for_slot(SLOTLESS_SLOT_IDENTIFIER)`.
   *
   * These are for keyframes copied from F-Curves not owned by an Action, such as drivers and NLA
   * control curves.
   */
  static constexpr animrig::slot_handle_t SLOTLESS_SLOT_HANDLE = 0;

  /**
   * Ensure a Channelbag exists in the keyframe copy buffer for the F-Curve this DataChannel points
   * to.
   */
  Channelbag &channelbag_for_fcurve_channel(const ed::animfilter::FCurveChannel &fcurve_channel)
  {
    using namespace ed::animfilter;

    /* Action and slot may be nullptr, e.g. if the FCurve is for an NLA strip control curve. */
    const Action *map_key_action = fcurve_channel.tags().data_of_first_tag<Action>(
        ChannelTagType::ACTION);
    const Slot *map_slot = fcurve_channel.tags().data_of_first_tag<Slot>(
        ChannelTagType::ACTION_SLOT);
    slot_handle_t map_key_handle;

    if (map_slot == nullptr) {
      map_key_handle = SLOTLESS_SLOT_HANDLE;
    }
    else {
      map_key_handle = map_slot->handle;
    }

    const auto map_key = std::make_pair(map_key_action, map_key_handle);

    if (const std::optional<slot_handle_t> opt_internal_slot_handle =
            this->orig_to_buffer_slots.lookup_try(map_key))
    {
      /* There already is a slot for this, and that means there is a channelbag too. */
      const slot_handle_t internal_slot_handle = *opt_internal_slot_handle;
      BLI_assert(this->buffer.slot_identifiers.contains(internal_slot_handle));

      Channelbag *channelbag = this->buffer.keyframe_data.channelbag_for_slot(
          internal_slot_handle);
      BLI_assert_msg(channelbag, "If the slot exists, so should the channelbag");

      return *channelbag;
    }

    /* Create a new Channelbag for this F-Curve. */
    const slot_handle_t internal_slot_handle = ++this->buffer.last_used_slot_handle;
    Channelbag &channelbag = this->buffer.keyframe_data.channelbag_for_slot_add(
        internal_slot_handle);
    this->orig_to_buffer_slots.add_new(map_key, internal_slot_handle);

    /* Determine the slot identifier. */
    StringRef slot_identifier;
    if (map_key_action && map_slot) {
      slot_identifier = map_slot->identifier;
    }
    else {
      slot_identifier = KeyframeCopyBuffer::SLOTLESS_SLOT_IDENTIFIER;
    }
    this->buffer.slot_identifiers.add(internal_slot_handle, slot_identifier);

    /* Might be nullptr on unassigned slots. */
    this->buffer.slot_animated_ids.add_new(
        internal_slot_handle,
        fcurve_channel.tags().data_of_first_tag<ID>(ChannelTagType::ANIMATED_ID));

    return channelbag;
  }

  /**
   * Ensure a Channelbag exists in the keyframe copy buffer for the F-Curve this 'ale' points to.
   *
   * XXX-OLD-ANIMFILTER-XXX
   */
  Channelbag &channelbag_for_ale(const bAnimListElem *ale)
  {
    /* Slots really only exist with F-Curves from Actions. */
    const Action *map_key_action;
    slot_handle_t map_key_handle;
    if (ale->fcurve_owner_id->id_type() == ID_AC) {
      map_key_action = &reinterpret_cast<bAction *>(ale->fcurve_owner_id)->wrap();
      map_key_handle = ale->slot_handle;
    }
    else {
      map_key_action = nullptr;
      map_key_handle = SLOTLESS_SLOT_HANDLE;
    }

    const auto map_key = std::make_pair(map_key_action, map_key_handle);

    if (const std::optional<slot_handle_t> opt_internal_slot_handle =
            this->orig_to_buffer_slots.lookup_try(map_key))
    {
      /* There already is a slot for this, and that means there is a channelbag too. */
      const slot_handle_t internal_slot_handle = *opt_internal_slot_handle;
      BLI_assert(this->buffer.slot_identifiers.contains(internal_slot_handle));

      Channelbag *channelbag = this->buffer.keyframe_data.channelbag_for_slot(
          internal_slot_handle);
      BLI_assert_msg(channelbag, "If the slot exists, so should the channelbag");

      return *channelbag;
    }

    /* Create a new Channelbag for this F-Curve. */
    const slot_handle_t internal_slot_handle = ++this->buffer.last_used_slot_handle;
    Channelbag &channelbag = this->buffer.keyframe_data.channelbag_for_slot_add(
        internal_slot_handle);
    this->orig_to_buffer_slots.add_new(map_key, internal_slot_handle);

    /* Determine the slot identifier. */
    StringRef slot_identifier;
    if (map_key_action) {
      const Slot *ale_slot = map_key_action->slot_for_handle(ale->slot_handle);
      BLI_assert_msg(ale_slot, "Slot for copied keyframes is expected to exist.");
      slot_identifier = ale_slot->identifier;
    }
    else {
      slot_identifier = KeyframeCopyBuffer::SLOTLESS_SLOT_IDENTIFIER;
    }
    this->buffer.slot_identifiers.add(internal_slot_handle, slot_identifier);

    /* ale->id might be nullptr on unassigned slots. */
    this->buffer.slot_animated_ids.add_new(internal_slot_handle, ale->id);

    return channelbag;
  }
};

}  // namespace

bool copy_animedit_keys(ed::animfilter::ChannelArena &arena,
                        const float current_frame,
                        const ed::animfilter::ChannelVisitRule visit_rule)
{
  using namespace ed::animfilter;

  ANIM_fcurves_copybuf_reset();

  SlotMapper slot_mapper{*keyframe_copy_buffer};

  SummaryChannel *root = arena.root();
  if (root == nullptr) {
    return false;
  }

  foreach_channel(
      *root, visit_rule | ChannelVisitRule::DATACHANNEL, [&](AnimationChannel &channel) {
        BLI_assert(channel.type() == AnimationChannelType::DATA);
        DataChannel &data_channel = static_cast<DataChannel &>(channel);
        if (data_channel.data_type() != DataChannelType::FCURVE) {
          return;
        }
        FCurveChannel &fcurve_channel = static_cast<FCurveChannel &>(channel);

        const FCurve *fcurve = fcurve_channel.source().data_as<FCurve>();
        if (fcurve == nullptr) {
          BLI_assert_unreachable();
          return;
        }

        /* Firstly, check if F-Curve has any selected keyframes. Skip if no selected
         * keyframes found (so no need to create unnecessary copy-buffer data). This
         * check should also eliminate any problems associated with using
         * sample-data. */
        if (ANIM_fcurve_keyframes_loop(
                nullptr,
                /* The const-cast is because I (Sybren) want to have `fcurve` as `const` in as much
                 * of this ListBaseT iterator as possible. The code is alternating between the
                 * to-be-copied F-Curve and the copy, and I want the compiler to help distinguish
                 * those. */
                const_cast<FCurve *>(fcurve),
                nullptr,
                ANIM_editkeyframes_ok(BEZT_OK_SELECTED_KEY),
                nullptr) == 0)
        {
          return;
        }

        Channelbag &channelbag = slot_mapper.channelbag_for_fcurve_channel(fcurve_channel);

        /* Create an F-Curve on this ChannelBag. */
        FCurve &fcurve_copy = *BKE_fcurve_create();
        fcurve_copy.rna_path_set(fcurve->rna_path());
        fcurve_copy.array_index = fcurve->array_index;
        channelbag.fcurve_append(fcurve_copy);

        if (fcurve->grp) {
          bActionGroup &group = channelbag.channel_group_ensure(fcurve->grp->name);
          channelbag.fcurve_assign_to_channel_group(fcurve_copy, group);
        }

        /* Detect if this is a bone. We do that here rather than during pasting
         * because ID pointers will get invalidated on undo / loading another file. */
        if (is_animating_bone(fcurve_channel)) {
          keyframe_copy_buffer->bone_fcurves.add(&fcurve_copy);
        }

        /* Add selected keyframes to the buffer F-Curve. */
        const TimeMapping fcurve_to_scene_time = fcurve_channel.get_time_mapping();
        int bezt_index = 0;
        BezTriple *bezt = fcurve->bezt;
        for (; bezt_index < fcurve->totvert; bezt_index++, bezt++) {
          /* Don't copy if only a handle is selected. */
          if (!BEZT_ISSEL_IDX(bezt, 1)) {
            continue;
          }

          /* Do time remapping, so that the copy buffer is in scene time. */
          BezTriple bezt_scene_time = *bezt;
          bezt_scene_time.vec[0][0] = fcurve_to_scene_time.map(bezt_scene_time.vec[0][0]);
          bezt_scene_time.vec[1][0] = fcurve_to_scene_time.map(bezt_scene_time.vec[1][0]);
          bezt_scene_time.vec[2][0] = fcurve_to_scene_time.map(bezt_scene_time.vec[2][0]);

          /* Use INSERTKEY_FAST as that avoids recalculating handles. They should
           * remain as-is in the buffer. */
          animrig::insert_bezt_fcurve(
              &fcurve_copy, &bezt_scene_time, INSERTKEY_OVERWRITE_FULL | INSERTKEY_FAST);

          /* Keep track of the extremities. */
          const float bezt_frame = bezt_scene_time.vec[1][0];
          keyframe_copy_buffer->first_frame = std::min(keyframe_copy_buffer->first_frame,
                                                       bezt_frame);
          keyframe_copy_buffer->last_frame = std::max(keyframe_copy_buffer->last_frame,
                                                      bezt_frame);
        }
      });

  keyframe_copy_buffer->current_frame = current_frame;

#ifndef NDEBUG
  /* TODO: remove this call completely when slot-aware copy-pasting has been implemented. */
  keyframe_copy_buffer->debug_print();
#endif

  return !keyframe_copy_buffer->is_empty();
}

bool copy_animedit_keys(bAnimContext *ac, ListBaseT<bAnimListElem> *anim_data)
{
  using namespace blender::ed::animation;
  using namespace blender::animrig;

  ANIM_fcurves_copybuf_reset();

  SlotMapper slot_mapper{*keyframe_copy_buffer};

  for (const bAnimListElem &ale : *anim_data) {
    BLI_assert(ale.datatype == ALE_FCURVE);
    const FCurve *fcu = static_cast<const FCurve *>(ale.key_data);

    /* Firstly, check if F-Curve has any selected keyframes. Skip if no selected
     * keyframes found (so no need to create unnecessary copy-buffer data). This
     * check should also eliminate any problems associated with using
     * sample-data. */
    if (ANIM_fcurve_keyframes_loop(
            nullptr,
            /* The const-cast is because I (Sybren) want to have `fcu` as `const` in as much of
             * this ListBaseT iterator as possible. The code is alternating between the
             * to-be-copied F-Curve and the copy, and I want the compiler to help distinguish
             * those. */
            const_cast<FCurve *>(fcu),
            nullptr,
            ANIM_editkeyframes_ok(BEZT_OK_SELECTED_KEY),
            nullptr) == 0)
    {
      continue;
    }

    Channelbag &channelbag = slot_mapper.channelbag_for_ale(&ale);

    /* Create an F-Curve on this ChannelBag. */
    FCurve &fcurve_copy = *BKE_fcurve_create();
    fcurve_copy.rna_path_set(fcu->rna_path());
    fcurve_copy.array_index = fcu->array_index;
    channelbag.fcurve_append(fcurve_copy);

    if (fcu->grp) {
      bActionGroup &group = channelbag.channel_group_ensure(fcu->grp->name);
      channelbag.fcurve_assign_to_channel_group(fcurve_copy, group);
    }

    /* Detect if this is a bone. We do that here rather than during pasting
     * because ID pointers will get invalidated on undo / loading another file. */
    if (is_animating_bone(&ale)) {
      keyframe_copy_buffer->bone_fcurves.add(&fcurve_copy);
    }

    /* Add selected keyframes to the buffer F-Curve. */
    int bezt_index = 0;
    BezTriple *bezt = fcu->bezt;
    for (; bezt_index < fcu->totvert; bezt_index++, bezt++) {
      /* Don't copy if only a handle is selected. */
      if (!BEZT_ISSEL_IDX(bezt, 1)) {
        continue;
      }

      /* Use INSERTKEY_FAST as that avoids recalculating handles. They should
       * remain as-is in the buffer. */
      animrig::insert_bezt_fcurve(&fcurve_copy, bezt, INSERTKEY_OVERWRITE_FULL | INSERTKEY_FAST);

      /* Keep track of the extremities. */
      const float bezt_frame = bezt->vec[1][0];
      keyframe_copy_buffer->first_frame = std::min(keyframe_copy_buffer->first_frame, bezt_frame);
      keyframe_copy_buffer->last_frame = std::max(keyframe_copy_buffer->last_frame, bezt_frame);
    }
  }

  keyframe_copy_buffer->current_frame = ac->scene->r.cfra;

#ifndef NDEBUG
  /* TODO: remove this call completely when slot-aware copy-pasting has been implemented. */
  keyframe_copy_buffer->debug_print();
#endif

  return !keyframe_copy_buffer->is_empty();
}

namespace ed::animation {

std::optional<std::string> flip_names(const StringRefNull rna_path)
{
  int ofs_start, ofs_end;
  if (!BLI_str_quoted_substr_range(rna_path.c_str(), "pose.bones[", &ofs_start, &ofs_end)) {
    return {};
  }

  /* NOTE: there is no need to un-escape the string to flip it.
   * However the buffer does need to be twice the size. */
  char bname_new[MAX_VGROUP_NAME * 2];

  /* Take a copy so it's 0-terminated. */
  const std::string bone_name = rna_path.substr(ofs_start, ofs_end - ofs_start);

  BLI_string_flip_side_name(bname_new, bone_name.c_str(), false);

  return rna_path.substr(0, ofs_start) + bname_new + rna_path.substr(ofs_end);
}

using pastebuf_match_func = bool (*)(Main *bmain,
                                     const FCurve &fcurve_to_match,
                                     const FCurve &fcurve_in_copy_buffer,
                                     animrig::slot_handle_t slot_handle_in_copy_buffer,
                                     bool from_single,
                                     bool to_single,
                                     bool flip);

namespace {

using namespace blender::animrig;

enum class SlotMatchMethod {
  /** No matching, just ignore slots altogether. */
  NONE = 0,
  /** Source and target F-Curve must be from a slot with the same identifier. */
  IDENTIFIER = 1,
  /** Target F-Curve must be from a selected slot, name does not matter. */
  SELECTION = 2,
  /** NAME + target F-Curve must be from a selected slot. */
  SELECTION_AND_IDENTIFIER = 3,
};

}  // namespace

/**
 * Determine whether slot names matter when matching copied data to selected-to-paste-into
 * channels.
 */
static SlotMatchMethod get_slot_match_method(const bool from_single,
                                             const bool to_single,
                                             const KeyframePasteContext &paste_context)
{
  BLI_assert_msg(!(from_single && to_single),
                 "The from-single-to-single case is expected to be implemented as a special case "
                 "in `paste_animedit_keys()`");
  UNUSED_VARS_NDEBUG(from_single);

  if (paste_context.num_fcurves_selected == 0) {
    /* No F-Curves selected to explicitly paste into. The names of the selected slots determine the
     * source Channelbag. */

    if (paste_context.num_slots_selected == 0) {
      /* Since none of the slots were selected to paste into, just do a match by name and ignore
       * their selection state. */
      return SlotMatchMethod::IDENTIFIER;
    }

    if (keyframe_copy_buffer->num_slots() == 1) {
      /* Copied from one slot, pasting into one or more selected slots. This should only look at
       * selection of the target slot, and ignore slot names. */
      return SlotMatchMethod::SELECTION;
    }

    /* Copied from multiple slots, in which case slot names do matter, and the targets should be
     * limited by their slot selection (i.e. F-Curves from unselected slots should not be pasted
     * into). */
    return SlotMatchMethod::SELECTION_AND_IDENTIFIER;
  }

  if (to_single) {
    /* Copying into a single F-Curve. Because the single-to-single case is handled somewhere else,
     * we know multiple F-Curves were copied. Slot names do not matter, matching is done purely on
     * RNA path + array index.
     *
     * TODO: slot names may matter here after all, when the copy buffer has multiple slots. In that
     * case the single F-Curve to paste into can still match multiple copied F-Curves. That's a
     * corner case to implement at some other time, though. */
    return SlotMatchMethod::NONE;
  }

  /* Pasting into multiple F-Curves. Whether slot names matter depends on how many slots the
   * key were copied from:
   * - 0 slots: impossible, then there would not be any keys at all.
   * - 1 slot: slot names do not matter. This makes it possible to copy-paste between slots.
   * - 2+ slots: slot names matter, only paste within the same slot as the copied data.
   */

  const int num_slots_copied = keyframe_copy_buffer->num_slots();
  BLI_assert_msg(num_slots_copied > 0,
                 "If any keyframes were copied, they MUST have come from some slot.");
  if (num_slots_copied > 1) {
    /* Copied from multiple slots, so do name matching. */
    return SlotMatchMethod::IDENTIFIER;
  }

  return SlotMatchMethod::NONE;
}

/**
 * Return the first item in the copy buffer that matches the given fcurve.
 *
 * \param fcurve_to_match: the fcurve that's going to be pasted into, that we're
 *        trying to find a match for in the copy buffer.
 * \param fcurve_slot: the Slot that `fcurve_to_match` belongs to. Can be nullptr
 *        for fcurves without slots (e.g. NLA control curves).
 */
static const FCurve *pastebuf_find_matching_copybuf_item(const pastebuf_match_func strategy,
                                                         const FCurve &fcurve_to_match,
                                                         const Slot *fcurve_slot,
                                                         const bool from_single,
                                                         const bool to_single,
                                                         const KeyframePasteContext &paste_context)
{
  using namespace blender::animrig;

  if (fcurve_to_match.bezt == nullptr) {
    /* Pasting into sampled FCurves not supported. */
    return nullptr;
  }

  BLI_assert_msg(!(from_single && to_single),
                 "The from-single-to-single case is expected to be implemented as a special case "
                 "in `paste_animedit_keys()`");

  /* Because `channelbags_to_paste_from` can reference `single_copy_buffer_channelbag`, the latter
   * has to live longer, hence it is declared first. */
  const Channelbag *single_copy_buffer_channelbag;
  Span<const Channelbag *> channelbags_to_paste_from;

  /* NASTINESS: this code shouldn't have to care about which slots are currently visible in
   * the channel list. But since selection state is only relevant when they CAN actually be
   * selected, it does matter. This code assumes:
   *   1. because SELECTION or SELECTION_AND_IDENTIFIER was returned, slot selection is a
   *      thing in this mode,
   *   2. because slot selection is a thing, and this F-Curve is potentially getting pasted
   *      into, its slot is visible too,
   *   3. and because of that, the selection state of this slot is enough to check here. */

  const SlotMatchMethod slot_match = get_slot_match_method(from_single, to_single, paste_context);
  switch (slot_match) {
    case SlotMatchMethod::SELECTION:
      if (!fcurve_slot->is_selected()) {
        return nullptr;
      }
      ATTR_FALLTHROUGH;

    case SlotMatchMethod::NONE:
      /* Just search through all channelbags in the copy buffer. */
      channelbags_to_paste_from = keyframe_copy_buffer->keyframe_data.channelbags();
      break;

    case SlotMatchMethod::SELECTION_AND_IDENTIFIER:
      if (!fcurve_slot->is_selected()) {
        return nullptr;
      }
      ATTR_FALLTHROUGH;

    case SlotMatchMethod::IDENTIFIER: {
      /* See if we copied from a slot whose identifier matches this ALE. */
      const std::string target_slot_identifier = fcurve_slot ?
                                                     fcurve_slot->identifier :
                                                     KeyframeCopyBuffer::SLOTLESS_SLOT_IDENTIFIER;

      single_copy_buffer_channelbag = keyframe_copy_buffer->channelbag_for_slot(
          target_slot_identifier);
      if (!single_copy_buffer_channelbag) {
        /* No data copied from a slot with this name. */
        return nullptr;
      }

      /* Only consider the F-Curves from this channelbag. Because of channelbags_to_paste_from
       * referencing single_copy_buffer_channelbag, the latter has to live longer, hence it was
       * declared first. */
      channelbags_to_paste_from = Span<const Channelbag *>(&single_copy_buffer_channelbag, 1);
      break;
    }
  }

  for (const Channelbag *channelbag : channelbags_to_paste_from) {
    for (const FCurve *fcurve : channelbag->fcurves()) {
      /* Note (Nathan): the first parameter is literally unused by all strategies,
       * so I'm just setting it to null. Probably the parameter should just be
       * removed? Leaving it for now in case there was a reason. */
      if (strategy(nullptr,
                   fcurve_to_match,
                   *fcurve,
                   channelbag->slot_handle,
                   from_single,
                   to_single,
                   paste_context.flip))
      {
        return fcurve;
      }
    }
  }

  return nullptr;
}

bool pastebuf_match_path_full(Main * /*bmain*/,
                              const FCurve &fcurve_to_match,
                              const FCurve &fcurve_in_copy_buffer,
                              animrig::slot_handle_t /*slot_handle_in_copy_buffer*/,
                              const bool from_single,
                              const bool to_single,
                              const bool flip)
{
  if (fcurve_to_match.rna_path().is_empty() || fcurve_in_copy_buffer.rna_path().is_empty()) {
    /* No paths to compare to, so only ok if pasting to a single F-Curve. */
    return to_single;
  }

  /* The 'source' of the copy data is considered 'ok' if either we're copying a single F-Curve,
   * or the array index matches (so [location X,Y,Z] can be copied to a single 'scale' property,
   * and it'll pick up the right X/Y/Z component). */
  const bool is_source_ok = from_single ||
                            fcurve_in_copy_buffer.array_index == fcurve_to_match.array_index;
  if (!is_source_ok) {
    return false;
  }

  if (!to_single && flip && keyframe_copy_buffer->is_bone(fcurve_in_copy_buffer)) {
    const std::optional<std::string> with_flipped_name = ed::animation::flip_names(
        fcurve_in_copy_buffer.rna_path());
    return with_flipped_name && with_flipped_name == fcurve_to_match.rna_path();
  }

  return to_single || fcurve_in_copy_buffer.rna_path() == fcurve_to_match.rna_path();
}

bool pastebuf_match_path_property_and_component_length(
    Main *bmain,
    const FCurve &fcurve_to_match,
    const FCurve &fcurve_in_copy_buffer,
    const animrig::slot_handle_t slot_handle_in_copy_buffer,
    const bool from_single,
    const bool to_single,
    const bool flip)
{
  if (fcurve_to_match.rna_path_parsed().size() != fcurve_in_copy_buffer.rna_path_parsed().size()) {
    return false;
  }

  return pastebuf_match_path_property(bmain,
                                      fcurve_to_match,
                                      fcurve_in_copy_buffer,
                                      slot_handle_in_copy_buffer,
                                      from_single,
                                      to_single,
                                      flip);
}

bool pastebuf_match_path_property(Main * /*bmain*/,
                                  const FCurve &fcurve_to_match,
                                  const FCurve &fcurve_in_copy_buffer,
                                  animrig::slot_handle_t /*slot_handle_in_copy_buffer*/,
                                  const bool from_single,
                                  const bool /*to_single*/,
                                  const bool /*flip*/)
{
  if (fcurve_in_copy_buffer.rna_path().is_empty() || fcurve_to_match.rna_path().is_empty()) {
    return false;
  }

  /* The 'source' of the copy data is considered 'ok' if either we're copying a single F-Curve,
   * or the array index matches (so [location X,Y,Z] can be copied to a single 'scale' property,
   * and it'll pick up the right X/Y/Z component). */
  const bool is_source_ok = from_single ||
                            fcurve_in_copy_buffer.array_index == fcurve_to_match.array_index;
  if (!is_source_ok) {
    return false;
  }

  /* See if the property name matches. */
  const ParsedRNAPathRef rnapath_to_match = fcurve_to_match.rna_path_parsed();
  const ParsedRNAPathRef rnapath_in_copy_buffer = fcurve_in_copy_buffer.rna_path_parsed();
  if (rnapath_to_match.is_empty() || rnapath_in_copy_buffer.is_empty()) {
    /* Can happen if the path is malformed. */
    return false;
  }

  const rna_path::Item last_item_to_match = rnapath_to_match.last();
  const rna_path::Item last_item_in_copy_buffer = rnapath_in_copy_buffer.last();

  /* Both last items have to be of the same type, or there is no match. */
  if (last_item_to_match.index() != last_item_in_copy_buffer.index()) {
    return false;
  }

  /* If this is a member (like '.rotation_euler') or lookup key (like `["customprop"]`) they have
   * to match. If they are LookupIndex, they also have to be preceded by the same member to match.
   */
  if (last_item_to_match != last_item_in_copy_buffer) {
    return false;
  }
  if (!std::holds_alternative<rna_path::LookupIndex>(last_item_to_match)) {
    /* For non-indexes this is enough. */
    return true;
  }

  if (rnapath_to_match.size() < 2 || rnapath_in_copy_buffer.size() < 2) {
    /* RNA paths of just an array index are not valid, so don't see this as a match. */
    return false;
  }

  const rna_path::Item preceding_item_to_match = rnapath_to_match.last(1);
  const rna_path::Item preceding_item_in_copy_buffer = rnapath_in_copy_buffer.last(1);
  return preceding_item_to_match == preceding_item_in_copy_buffer;
}

bool pastebuf_match_index_only(Main * /*bmain*/,
                               const FCurve &fcurve_to_match,
                               const FCurve &fcurve_in_copy_buffer,
                               animrig::slot_handle_t /* slot_handle_in_copy_buffer */,
                               const bool from_single,
                               const bool /*to_single*/,
                               const bool /*flip*/)
{
  return from_single || fcurve_in_copy_buffer.array_index == fcurve_to_match.array_index;
}

/* ................ */

static void do_curve_mirror_flippping(const FCurve &fcurve, BezTriple &bezt)
{
  if (!keyframe_copy_buffer->is_bone(fcurve)) {
    return;
  }

  /* TODO: pull the investigation of the RNA path out of this function, and out of the loop over
   * all keys of the F-Curve. It only has to be done once per F-Curve, and not for every single
   * key. */
  const StringRefNull rna_path = fcurve.rna_path();
  const size_t slength = rna_path.size();
  bool flip = false;
  if (BLI_strn_endswith(rna_path.c_str(), "location", slength) && fcurve.array_index == 0) {
    flip = true;
  }
  else if (BLI_strn_endswith(rna_path.c_str(), "rotation_quaternion", slength) &&
           ELEM(fcurve.array_index, 2, 3))
  {
    flip = true;
  }
  else if (BLI_strn_endswith(rna_path.c_str(), "rotation_euler", slength) &&
           ELEM(fcurve.array_index, 1, 2))
  {
    flip = true;
  }
  else if (BLI_strn_endswith(rna_path.c_str(), "rotation_axis_angle", slength) &&
           ELEM(fcurve.array_index, 2, 3))
  {
    flip = true;
  }

  if (flip) {
    bezt.vec[0][1] = -bezt.vec[0][1];
    bezt.vec[1][1] = -bezt.vec[1][1];
    bezt.vec[2][1] = -bezt.vec[2][1];
  }
}

/* helper for paste_animedit_keys() - performs the actual pasting */
static void paste_animedit_keys_fcurve(FCurve *fcu,
                                       const FCurve &fcurve_in_copy_buffer,
                                       float offset[2],
                                       const eKeyMergeMode merge_mode,
                                       bool flip)
{
  BezTriple *bezt;
  int i;

  /* First de-select existing FCurve's keyframes */
  for (i = 0, bezt = fcu->bezt; i < fcu->totvert; i++, bezt++) {
    BEZT_DESEL_ALL(bezt);
  }

  /* mix mode with existing data */
  switch (merge_mode) {
    case KEYFRAME_PASTE_MERGE_MIX:
      /* do-nothing */
      break;

    case KEYFRAME_PASTE_MERGE_OVER:
      /* remove all keys */
      BKE_fcurve_delete_keys_all(*fcu);
      break;

    case KEYFRAME_PASTE_MERGE_OVER_RANGE:
    case KEYFRAME_PASTE_MERGE_OVER_RANGE_ALL: {
      float f_min;
      float f_max;

      if (merge_mode == KEYFRAME_PASTE_MERGE_OVER_RANGE) {
        f_min = fcurve_in_copy_buffer.bezt[0].vec[1][0] + offset[0];
        f_max = fcurve_in_copy_buffer.bezt[fcurve_in_copy_buffer.totvert - 1].vec[1][0] +
                offset[0];
      }
      else { /* Entire Range */
        f_min = keyframe_copy_buffer->first_frame + offset[0];
        f_max = keyframe_copy_buffer->last_frame + offset[0];
      }

      /* remove keys in range */
      if (f_min < f_max) {
        /* select verts in range for removal */
        for (i = 0, bezt = fcu->bezt; i < fcu->totvert; i++, bezt++) {
          if ((f_min < bezt[0].vec[1][0]) && (bezt[0].vec[1][0] < f_max)) {
            bezt->f2 |= BEZT_FLAG_SELECT;
          }
        }

        /* remove frames in the range */
        BKE_fcurve_delete_keys_selected(*fcu);
      }
      break;
    }
  }

  /* just start pasting, with the first keyframe on the current frame, and so on */
  for (i = 0, bezt = fcurve_in_copy_buffer.bezt; i < fcurve_in_copy_buffer.totvert; i++, bezt++) {
    /* Create a copy to modify, before inserting it into the F-Curve. The
     * applied offset also determines the frame number of the pasted BezTriple.
     * If the insertion is done before the offset is applied, it will replace
     * the original key and _then_ move it to the new position. */
    BezTriple bezt_copy = *bezt;

    if (flip) {
      do_curve_mirror_flippping(fcurve_in_copy_buffer, bezt_copy);
    }

    add_v2_v2(bezt_copy.vec[0], offset);
    add_v2_v2(bezt_copy.vec[1], offset);
    add_v2_v2(bezt_copy.vec[2], offset);

    /* Ensure that all pasted data is selected. */
    BEZT_SEL_ALL(&bezt_copy);

    /* Only now that it has the right values, do the pasting into the F-Curve. */
    animrig::insert_bezt_fcurve(fcu, &bezt_copy, INSERTKEY_OVERWRITE_FULL);
  }

  /* recalculate F-Curve's handles? */
  BKE_fcurve_handles_recalc(*fcu);
}
}  // namespace ed::animation

static const EnumPropertyItem rna_enum_keyframe_paste_offset_items_data[] = {
    {KEYFRAME_PASTE_OFFSET_CFRA_START,
     "START",
     0,
     "Frame Start",
     "Paste keys starting at current frame"},
    {KEYFRAME_PASTE_OFFSET_CFRA_END, "END", 0, "Frame End", "Paste keys ending at current frame"},
    {KEYFRAME_PASTE_OFFSET_CFRA_RELATIVE,
     "RELATIVE",
     0,
     "Frame Relative",
     "Paste keys relative to the current frame when copying"},
    {KEYFRAME_PASTE_OFFSET_NONE, "NONE", 0, "No Offset", "Paste keys from original time"},
};

const Span<EnumPropertyItem> rna_enum_keyframe_paste_offset_items =
    rna_enum_keyframe_paste_offset_items_data;

static const EnumPropertyItem rna_enum_keyframe_paste_offset_value_items_data[] = {
    {KEYFRAME_PASTE_VALUE_OFFSET_LEFT_KEY,
     "LEFT_KEY",
     0,
     "Left Key",
     "Paste keys with the first key matching the key left of the cursor"},
    {KEYFRAME_PASTE_VALUE_OFFSET_RIGHT_KEY,
     "RIGHT_KEY",
     0,
     "Right Key",
     "Paste keys with the last key matching the key right of the cursor"},
    {KEYFRAME_PASTE_VALUE_OFFSET_CFRA,
     "CURRENT_FRAME",
     0,
     "Current Frame Value",
     "Paste keys relative to the value of the curve under the cursor"},
    {KEYFRAME_PASTE_VALUE_OFFSET_CURSOR,
     "CURSOR_VALUE",
     0,
     "Cursor Value",
     "Paste keys relative to the Y-Position of the cursor"},
    {KEYFRAME_PASTE_VALUE_OFFSET_NONE,
     "NONE",
     0,
     "No Offset",
     "Paste keys with the same value as they were copied"},
};

const Span<EnumPropertyItem> rna_enum_keyframe_paste_offset_value_items =
    rna_enum_keyframe_paste_offset_value_items_data;

static const EnumPropertyItem rna_enum_keyframe_paste_merge_items_data[] = {
    {KEYFRAME_PASTE_MERGE_MIX, "MIX", 0, "Mix", "Overlay existing with new keys"},
    {KEYFRAME_PASTE_MERGE_OVER, "OVER_ALL", 0, "Overwrite All", "Replace all keys"},
    {KEYFRAME_PASTE_MERGE_OVER_RANGE,
     "OVER_RANGE",
     0,
     "Overwrite Range",
     "Overwrite keys in pasted range"},
    {KEYFRAME_PASTE_MERGE_OVER_RANGE_ALL,
     "OVER_RANGE_ALL",
     0,
     "Overwrite Entire Range",
     "Overwrite keys in pasted range, using the range of all copied keys"},
};

const Span<EnumPropertyItem> rna_enum_keyframe_paste_merge_items =
    rna_enum_keyframe_paste_merge_items_data;

static float paste_get_y_offset(const FCurve &fcurve_in_copy_buffer,
                                FCurve &paste_target_fcurve,
                                const eKeyPasteValueOffset value_offset_mode,
                                const float current_frame,
                                const std::optional<float> graph_editor_cursor_y)
{
  switch (value_offset_mode) {
    case KEYFRAME_PASTE_VALUE_OFFSET_CURSOR: {
      /* This offset mode should only happen in the graph editor, where
       * we should have this value. */
      BLI_assert(graph_editor_cursor_y.has_value());
      if (!graph_editor_cursor_y.has_value()) {
        return 0.0f;
      }
      const float offset = *graph_editor_cursor_y - fcurve_in_copy_buffer.bezt[0].vec[1][1];
      return offset;
    }

    case KEYFRAME_PASTE_VALUE_OFFSET_CFRA: {
      const float cfra_y = evaluate_fcurve(&paste_target_fcurve, current_frame);
      const float offset = cfra_y - fcurve_in_copy_buffer.bezt[0].vec[1][1];
      return offset;
    }

    case KEYFRAME_PASTE_VALUE_OFFSET_LEFT_KEY: {
      bool replace;
      const int fcu_index = BKE_fcurve_bezt_binarysearch_index(
          paste_target_fcurve.bezt, current_frame, paste_target_fcurve.totvert, &replace);
      const BezTriple left_key = paste_target_fcurve.bezt[max_ii(fcu_index - 1, 0)];
      const float offset = left_key.vec[1][1] - fcurve_in_copy_buffer.bezt[0].vec[1][1];
      return offset;
    }

    case KEYFRAME_PASTE_VALUE_OFFSET_RIGHT_KEY: {
      bool replace;
      const int fcu_index = BKE_fcurve_bezt_binarysearch_index(
          paste_target_fcurve.bezt, current_frame, paste_target_fcurve.totvert, &replace);
      const BezTriple right_key =
          paste_target_fcurve.bezt[min_ii(fcu_index, paste_target_fcurve.totvert - 1)];
      const float offset = right_key.vec[1][1] -
                           fcurve_in_copy_buffer.bezt[fcurve_in_copy_buffer.totvert - 1].vec[1][1];
      return offset;
    }

    case KEYFRAME_PASTE_VALUE_OFFSET_NONE:
      break;
  }

  return 0.0f;
}

eKeyPasteError paste_animedit_keys(Set<ed::animfilter::FCurveChannel *> &channels,
                                   const KeyframePasteContext &paste_context,
                                   const float current_frame,
                                   const std::optional<float> graph_editor_cursor_y)
{
  using namespace ed::animfilter;
  using namespace ed::animation;

  auto apply_time_mapping = [](FCurve &fcurve, const TimeMapping &mapping) {
    if (fcurve.bezt == nullptr) {
      return;
    }
    for (int i = 0; i < fcurve.totvert; i++) {
      BezTriple &key = fcurve.bezt[i];
      key.vec[0][0] = mapping.map(key.vec[0][0]);
      key.vec[1][0] = mapping.map(key.vec[1][0]);
      key.vec[2][0] = mapping.map(key.vec[2][0]);
    }
  };
  auto apply_time_unmapping = [](FCurve &fcurve, const TimeMapping &mapping) {
    if (fcurve.bezt == nullptr) {
      return;
    }
    for (int i = 0; i < fcurve.totvert; i++) {
      BezTriple &key = fcurve.bezt[i];
      key.vec[0][0] = mapping.unmap(key.vec[0][0]);
      key.vec[1][0] = mapping.unmap(key.vec[1][0]);
      key.vec[2][0] = mapping.unmap(key.vec[2][0]);
    }
  };

  if (!keyframe_copy_buffer || keyframe_copy_buffer->is_empty()) {
    return KEYFRAME_PASTE_NOTHING_TO_PASTE;
  }
  if (channels.is_empty()) {
    return KEYFRAME_PASTE_NOWHERE_TO_PASTE;
  }

  const bool from_single = keyframe_copy_buffer->is_single_fcurve();
  const bool to_single = channels.size() == 1;
  float offset[2] = {0, 0};

  /* methods of offset */
  switch (paste_context.offset_mode) {
    case KEYFRAME_PASTE_OFFSET_CFRA_START:
      offset[0] = float(current_frame - keyframe_copy_buffer->first_frame);
      break;
    case KEYFRAME_PASTE_OFFSET_CFRA_END:
      offset[0] = float(current_frame - keyframe_copy_buffer->last_frame);
      break;
    case KEYFRAME_PASTE_OFFSET_CFRA_RELATIVE:
      offset[0] = float(current_frame - keyframe_copy_buffer->current_frame);
      break;
    case KEYFRAME_PASTE_OFFSET_NONE:
      offset[0] = 0.0f;
      break;
  }

  if (from_single && to_single) {
    /* 1:1 match, no tricky checking, just paste. */
    FCurveChannel &fcurve_channel = **channels.begin();
    FCurve *fcurve_to_paste_into =
        fcurve_channel.source().data_as<FCurve>(); /* destination F-Curve */
    if (fcurve_to_paste_into->bezt == nullptr) {
      /* Pasting into sampled FCurves not supported. */
      return KEYFRAME_PASTE_NOWHERE_TO_PASTE;
    }

    const FCurve &fcurve_in_copy_buffer =
        *keyframe_copy_buffer->keyframe_data.channelbag(0)->fcurve(0);

    offset[1] = paste_get_y_offset(fcurve_in_copy_buffer,
                                   *fcurve_to_paste_into,
                                   paste_context.value_offset_mode,
                                   current_frame,
                                   graph_editor_cursor_y);

    /* Do the actual pasting. */
    const TimeMapping fcurve_to_scene_time = fcurve_channel.get_time_mapping();
    apply_time_mapping(*fcurve_to_paste_into, fcurve_to_scene_time);
    paste_animedit_keys_fcurve(
        fcurve_to_paste_into, fcurve_in_copy_buffer, offset, paste_context.merge_mode, false);
    apply_time_unmapping(*fcurve_to_paste_into, fcurve_to_scene_time);

    ed::animfilter::tag_id_for_update(fcurve_channel);

    return KEYFRAME_PASTE_OK;
  }

  /* Try to find "matching" channels to paste keyframes into with increasingly
   * loose matching heuristics. The process finishes when at least one F-Curve
   * has been pasted into. */
  Vector<pastebuf_match_func> matchers = {pastebuf_match_path_full,
                                          pastebuf_match_path_property_and_component_length,
                                          pastebuf_match_path_property,
                                          pastebuf_match_index_only};

  for (const pastebuf_match_func matcher : matchers) {
    bool found_match = false;

    for (FCurveChannel *fcurve_channel : channels) {
      FCurve *fcurve_to_paste_into =
          fcurve_channel->source().data_as<FCurve>(); /* destination F-Curve */
      const Slot *slot = fcurve_channel->tags().data_of_first_tag<Slot>(
          ChannelTagType::ACTION_SLOT);

      /* See if there is an F-Curve in the copy buffer that matches this ALE. */
      const FCurve *fcurve_in_copy_buffer = pastebuf_find_matching_copybuf_item(
          matcher, *fcurve_to_paste_into, slot, from_single, to_single, paste_context);
      if (!fcurve_in_copy_buffer) {
        continue;
      }

      /* Copy the relevant data from the matching buffer curve. */
      offset[1] = paste_get_y_offset(*fcurve_in_copy_buffer,
                                     *fcurve_to_paste_into,
                                     paste_context.value_offset_mode,
                                     current_frame,
                                     graph_editor_cursor_y);

      /* Do the actual pasting. */
      const TimeMapping fcurve_to_scene_time = fcurve_channel->get_time_mapping();
      apply_time_mapping(*fcurve_to_paste_into, fcurve_to_scene_time);
      paste_animedit_keys_fcurve(fcurve_to_paste_into,
                                 *fcurve_in_copy_buffer,
                                 offset,
                                 paste_context.merge_mode,
                                 paste_context.flip);
      apply_time_unmapping(*fcurve_to_paste_into, fcurve_to_scene_time);

      ed::animfilter::tag_id_for_update(*fcurve_channel);

      found_match = true;
    }

    /* Don't continue if some fcurves were pasted. */
    if (found_match) {
      break;
    }
  }

  return KEYFRAME_PASTE_OK;
}

eKeyPasteError paste_animedit_keys(bAnimContext *ac,
                                   ListBaseT<bAnimListElem> *anim_data,
                                   const KeyframePasteContext &paste_context)
{
  using namespace blender::ed::animation;

  if (!keyframe_copy_buffer || keyframe_copy_buffer->is_empty()) {
    return KEYFRAME_PASTE_NOTHING_TO_PASTE;
  }
  if (anim_data->is_empty()) {
    return KEYFRAME_PASTE_NOWHERE_TO_PASTE;
  }

  const Scene *scene = (ac->scene);
  const bool from_single = keyframe_copy_buffer->is_single_fcurve();
  const bool to_single = anim_data->is_single();
  float offset[2] = {0, 0};

  /* methods of offset */
  switch (paste_context.offset_mode) {
    case KEYFRAME_PASTE_OFFSET_CFRA_START:
      offset[0] = float(scene->r.cfra - keyframe_copy_buffer->first_frame);
      break;
    case KEYFRAME_PASTE_OFFSET_CFRA_END:
      offset[0] = float(scene->r.cfra - keyframe_copy_buffer->last_frame);
      break;
    case KEYFRAME_PASTE_OFFSET_CFRA_RELATIVE:
      offset[0] = float(scene->r.cfra - keyframe_copy_buffer->current_frame);
      break;
    case KEYFRAME_PASTE_OFFSET_NONE:
      offset[0] = 0.0f;
      break;
  }

  const float current_frame = BKE_scene_frame_get(scene);

  std::optional<float> graph_editor_cursor_y = std::nullopt;
  if (ac->spacetype == SPACE_GRAPH) {
    const SpaceGraph *sipo = reinterpret_cast<SpaceGraph *>(ac->sl);
    graph_editor_cursor_y = sipo->cursorVal;
  }

  if (from_single && to_single) {
    /* 1:1 match, no tricky checking, just paste. */
    bAnimListElem *ale = anim_data->first();
    BLI_assert(ale->datatype == ALE_FCURVE);
    FCurve *fcu = static_cast<FCurve *>(ale->data); /* destination F-Curve */
    if (fcu->bezt == nullptr) {
      /* Pasting into sampled FCurves not supported. */
      return KEYFRAME_PASTE_NOWHERE_TO_PASTE;
    }

    const FCurve &fcurve_in_copy_buffer =
        *keyframe_copy_buffer->keyframe_data.channelbag(0)->fcurve(0);

    offset[1] = paste_get_y_offset(fcurve_in_copy_buffer,
                                   *fcu,
                                   paste_context.value_offset_mode,
                                   current_frame,
                                   graph_editor_cursor_y);

    ANIM_nla_mapping_apply_if_needed_fcurve(ale, fcu, false, false);
    paste_animedit_keys_fcurve(
        fcu, fcurve_in_copy_buffer, offset, paste_context.merge_mode, false);
    ANIM_nla_mapping_apply_if_needed_fcurve(ale, fcu, true, false);

    ale->update |= ANIM_UPDATE_DEFAULT;

    ANIM_animdata_update(ac, anim_data);

    return KEYFRAME_PASTE_OK;
  }

  /* Try to find "matching" channels to paste keyframes into with increasingly
   * loose matching heuristics. The process finishes when at least one F-Curve
   * has been pasted into. */
  Vector<pastebuf_match_func> matchers = {pastebuf_match_path_full,
                                          pastebuf_match_path_property_and_component_length,
                                          pastebuf_match_path_property,
                                          pastebuf_match_index_only};

  for (const pastebuf_match_func matcher : matchers) {
    bool found_match = false;

    for (bAnimListElem &ale : *anim_data) {
      BLI_assert(ale.datatype == ALE_FCURVE);
      FCurve *fcurve_to_paste_into = static_cast<FCurve *>(ale.data);
      const Slot *ale_slot = nullptr;
      if (ale.fcurve_owner_id->id_type() == ID_AC) {
        const Action &ale_action = reinterpret_cast<bAction *>(ale.fcurve_owner_id)->wrap();
        ale_slot = ale_action.slot_for_handle(ale.slot_handle);
        BLI_assert(ale_slot);
      }

      /* See if there is an F-Curve in the copy buffer that matches this ALE. */
      const FCurve *fcurve_in_copy_buffer = pastebuf_find_matching_copybuf_item(
          matcher, *fcurve_to_paste_into, ale_slot, from_single, to_single, paste_context);
      if (!fcurve_in_copy_buffer) {
        continue;
      }

      /* Copy the relevant data from the matching buffer curve. */
      offset[1] = paste_get_y_offset(*fcurve_in_copy_buffer,
                                     *fcurve_to_paste_into,
                                     paste_context.value_offset_mode,
                                     current_frame,
                                     graph_editor_cursor_y);

      ANIM_nla_mapping_apply_if_needed_fcurve(&ale, fcurve_to_paste_into, false, false);
      paste_animedit_keys_fcurve(fcurve_to_paste_into,
                                 *fcurve_in_copy_buffer,
                                 offset,
                                 paste_context.merge_mode,
                                 paste_context.flip);
      ANIM_nla_mapping_apply_if_needed_fcurve(&ale, fcurve_to_paste_into, true, false);

      found_match = true;
      ale.update |= ANIM_UPDATE_DEFAULT;
    }

    /* Don't continue if some fcurves were pasted. */
    if (found_match) {
      break;
    }
  }

  ANIM_animdata_update(ac, anim_data);

  return KEYFRAME_PASTE_OK;
}

/** \} */

}  // namespace blender
