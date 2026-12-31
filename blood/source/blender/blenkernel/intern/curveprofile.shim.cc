/* SPDX-FileCopyrightText: 2019 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `curveprofile.blood`. Allocates the points and tables. */

#include <cstddef>

#include "MEM_guardedalloc.h"

#include "DNA_curve_types.h"
#include "DNA_curveprofile_types.h"

#include "BLI_math_base_c.hh"
#include "BLI_rect.hh"
#include "BLI_utildefines.hh"

#include "BKE_curveprofile.h"
#include "BKE_idprop.hh"

#include "BLO_read_write.hh"

#include "blender_blood.h"

namespace blender {

/** Number of points in high resolution table is dynamic up to a maximum. */
#define PROF_TABLE_MAX 512

using BloodPoint = blender_curveprofile_Point;
using BloodVec2 = blender_curveprofile_Vec2;

static_assert(sizeof(CurveProfilePoint) == sizeof(BloodPoint));
static_assert(offsetof(CurveProfilePoint, h2_loc) == offsetof(BloodPoint, h2_co));
static_assert(offsetof(CurveProfilePoint, profile) == offsetof(BloodPoint, profile));
static_assert(HD_FREE == 0 && HD_AUTO == 1 && HD_VECT == 2 && HD_ALIGN == 3);

static BloodPoint *ptr(CurveProfilePoint *points)
{
  return reinterpret_cast<BloodPoint *>(points);
}

static const BloodPoint *ptr(const CurveProfilePoint *points)
{
  return reinterpret_cast<const BloodPoint *>(points);
}

static blender_curveprofile_Clip get_clip(const CurveProfile *profile)
{
  const rctf &rect = profile->clip_rect;
  return {bool(profile->flag & PROF_USE_CLIP), {rect.xmin, rect.ymin}, {rect.xmax, rect.ymax}};
}

static void replace_path(CurveProfile *profile, CurveProfilePoint *new_path, const int new_len)
{
  MEM_delete(profile->path);
  profile->path = new_path;
  profile->path_len = new_len;
}

/* -------------------------------------------------------------------- */
/** \name Data Handling
 * \{ */

CurveProfile *BKE_curveprofile_add(eCurveProfilePresets preset)
{
  CurveProfile *profile = MEM_new<CurveProfile>(__func__);

  BKE_curveprofile_set_defaults(profile);
  profile->preset = preset;
  BKE_curveprofile_reset(profile);
  BKE_curveprofile_update(profile, 0);

  return profile;
}

void BKE_curveprofile_free_data(CurveProfile *profile)
{
  MEM_SAFE_DELETE(profile->path);
  MEM_SAFE_DELETE(profile->table);
  MEM_SAFE_DELETE(profile->segments);
}

void BKE_curveprofile_free(CurveProfile *profile)
{
  if (profile) {
    BKE_curveprofile_free_data(profile);
    MEM_delete(profile);
  }
}

void BKE_curveprofile_copy_data(CurveProfile *target, const CurveProfile *profile)
{
  *target = *profile;

  target->path = MEM_dupalloc(profile->path);
  target->table = MEM_dupalloc(profile->table);
  target->segments = MEM_dupalloc(profile->segments);

  /* Update the reference the points have to the profile. */
  for (int i = 0; i < target->path_len; i++) {
    target->path[i].profile = target;
  }
}

CurveProfile *BKE_curveprofile_copy(const CurveProfile *profile)
{
  if (profile) {
    CurveProfile *new_prdgt = MEM_dupalloc(profile);
    BKE_curveprofile_copy_data(new_prdgt, profile);
    return new_prdgt;
  }
  return nullptr;
}

void BKE_curveprofile_blend_write(BlendWriter *writer, const CurveProfile *profile)
{
  writer->write_struct(profile, [&](BlendStructWriter<CurveProfile> &struct_writer) {
    if (!writer->is_undo()) {
      struct_writer.shallow_data.changed_timestamp = 0;
    }
  });
  writer->write_struct_array(profile->path_len, profile->path);
}

void BKE_curveprofile_blend_read(BlendDataReader *reader, CurveProfile *profile)
{
  BLO_read_array_and_validate_size(reader, &profile->path, &profile->path_len);
  profile->table = nullptr;
  profile->segments = nullptr;

  /* Reset the points' pointers to the profile. */
  for (int i = 0; i < profile->path_len; i++) {
    profile->path[i].profile = profile;
  }

  BKE_curveprofile_init(profile, profile->segments_len);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Editing
 * \{ */

bool BKE_curveprofile_move_handle(CurveProfilePoint *point,
                                  const bool handle_1,
                                  const bool snap,
                                  const float delta[2])
{
  const BloodVec2 offset = delta ? BloodVec2{delta[0], delta[1]} : BloodVec2{};
  return bld_curveprofile_move_handle(ptr(point), handle_1, snap, &offset);
}

bool BKE_curveprofile_move_point(CurveProfile *profile,
                                 CurveProfilePoint *point,
                                 const bool snap,
                                 const float delta[2])
{
  /* Don't move the first and final points. */
  if (ELEM(point, profile->path, &profile->path[profile->path_len - 1])) {
    return false;
  }
  const BloodVec2 offset = {delta[0], delta[1]};
  const blender_curveprofile_Clip clip = get_clip(profile);
  return bld_curveprofile_move_point(ptr(point), snap, &offset, &clip);
}

void BKE_curveprofile_translate_selection(CurveProfile *profile, const blender::float2 &offset)
{
  const BloodVec2 delta = {offset.x, offset.y};
  const blender_curveprofile_Clip clip = get_clip(profile);
  bld_curveprofile_move_selected(ptr(profile->path), profile->path_len, &delta, &clip);
}

bool BKE_curveprofile_remove_point(CurveProfile *profile, CurveProfilePoint *point)
{
  /* Must have 2 points minimum. */
  if (profile->path_len <= 2) {
    return false;
  }

  /* Input point must be within the array. */
  if (!(point > profile->path && point < profile->path + profile->path_len)) {
    return false;
  }

  CurveProfilePoint *new_path = MEM_new_array<CurveProfilePoint>(size_t(profile->path_len),
                                                                 __func__);

  int i_delete = int(point - profile->path);
  BLI_assert(i_delete > 0);

  /* Copy the before and after the deleted point. */
  memcpy(new_path, profile->path, sizeof(CurveProfilePoint) * i_delete);
  memcpy(new_path + i_delete,
         profile->path + i_delete + 1,
         sizeof(CurveProfilePoint) * (profile->path_len - i_delete - 1));

  replace_path(profile, new_path, profile->path_len - 1);
  return true;
}

void BKE_curveprofile_remove_by_flag(CurveProfile *profile, const short flag)
{
  CurveProfilePoint *new_path = MEM_new_array<CurveProfilePoint>(size_t(profile->path_len),
                                                                 __func__);
  const int new_len = bld_curveprofile_remove_flagged(
      ptr(profile->path), profile->path_len, flag, ptr(new_path), profile->path_len);
  replace_path(profile, new_path, new_len);
}

CurveProfilePoint *BKE_curveprofile_insert(CurveProfile *profile, float x, float y)
{
  /* Don't add more control points than the maximum size of the higher resolution table. */
  if (profile->path_len == PROF_TABLE_MAX - 1) {
    return nullptr;
  }
  const int new_len = profile->path_len + 1;
  CurveProfilePoint *new_path = MEM_new_array<CurveProfilePoint>(size_t(new_len), __func__);
  const BloodVec2 co = {x, y};
  const int index = bld_curveprofile_insert(
      ptr(profile->path), profile->path_len, &co, ptr(new_path), new_len);
  new_path[index].profile = profile;
  replace_path(profile, new_path, new_len);
  return &new_path[index];
}

void BKE_curveprofile_selected_handle_set(CurveProfile *profile, int type_1, int type_2)
{
  bld_curveprofile_set_handles(ptr(profile->path), profile->path_len, type_1, type_2);
}

void BKE_curveprofile_reverse(CurveProfile *profile)
{
  /* When there are only two points, reversing shouldn't do anything. */
  if (profile->path_len == 2) {
    return;
  }
  CurveProfilePoint *new_path = MEM_new_array<CurveProfilePoint>(size_t(profile->path_len),
                                                                 __func__);
  bld_curveprofile_reverse(
      ptr(profile->path), profile->path_len, ptr(new_path), profile->path_len);
  for (int i = 0; i < profile->path_len; i++) {
    new_path[i].profile = profile;
  }
  replace_path(profile, new_path, profile->path_len);
}

void BKE_curveprofile_reset_view(CurveProfile *profile)
{
  profile->view_rect = profile->clip_rect;
}

void BKE_curveprofile_reset(CurveProfile *profile)
{
  MEM_SAFE_DELETE(profile->path);

  profile->path_len = bld_curveprofile_preset_size(profile->preset, profile->segments_len);
  profile->path = MEM_new_array<CurveProfilePoint>(profile->path_len, __func__);
  bld_curveprofile_preset(profile->preset, ptr(profile->path), profile->path_len);

  profile->flag &= ~PROF_DIRTY_PRESET;

  /* Ensure each point has a reference to the profile. */
  for (int i = 0; i < profile->path_len; i++) {
    profile->path[i].profile = profile;
  }

  MEM_SAFE_DELETE(profile->table);
}

void BKE_curveprofile_activate_nearest_point(CurveProfile *profile, const int i_last)
{
  bld_curveprofile_activate_nearest(ptr(profile->path), profile->path_len, i_last);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Sampling and Evaluation
 * \{ */

int BKE_curveprofile_table_size(const CurveProfile *profile)
{
  return bld_curveprofile_table_size(profile->path_len);
}

void BKE_curveprofile_set_defaults(CurveProfile *profile)
{
  profile->flag = PROF_USE_CLIP;

  BLI_rctf_init(&profile->view_rect, 0.0f, 1.0f, 0.0f, 1.0f);
  profile->clip_rect = profile->view_rect;

  profile->path_len = 2;
  profile->path = MEM_new_array<CurveProfilePoint>(2, __func__);

  profile->path[0].x = 1.0f;
  profile->path[0].y = 0.0f;
  profile->path[0].profile = profile;
  profile->path[1].x = 1.0f;
  profile->path[1].y = 1.0f;
  profile->path[1].profile = profile;

  profile->changed_timestamp = 0;
}

void BKE_curveprofile_init(CurveProfile *profile, short segments_len)
{
  if (segments_len != profile->segments_len) {
    profile->flag |= PROF_DIRTY_PRESET;
  }
  profile->segments_len = segments_len;

  /* Calculate the higher resolution / segments tables for display and evaluation. */
  BKE_curveprofile_update(profile, PROF_UPDATE_NONE);
}

/**
 * Creates a higher resolution table by sampling the curved points.
 * This table is used for display and evenly spaced evaluation.
 */
static void curveprofile_make_table(CurveProfile *profile)
{
  const int n_samples = BKE_curveprofile_table_size(profile);
  CurveProfilePoint *new_table = MEM_new_array<CurveProfilePoint>((n_samples + 1), __func__);

  if (n_samples > 1) {
    bld_curveprofile_sample(
        ptr(profile->path), profile->path_len, false, ptr(new_table), n_samples);
  }

  /* Manually add last point at the end of the profile */
  new_table[n_samples - 1].x = 0.0f;
  new_table[n_samples - 1].y = 1.0f;

  MEM_SAFE_DELETE(profile->table);
  profile->table = new_table;
}

/**
 * Creates the table of points used for displaying a preview of the sampled segment locations on
 * the widget itself.
 */
static void curveprofile_make_segments_table(CurveProfile *profile)
{
  const int n_samples = profile->segments_len;
  if (n_samples <= 0) {
    return;
  }
  CurveProfilePoint *new_table = MEM_new_array<CurveProfilePoint>((n_samples + 1), __func__);

  if (profile->flag & PROF_SAMPLE_EVEN_LENGTHS) {
    /* Even length sampling incompatible with only straight edge sampling for now. */
    bld_curveprofile_sample_even(
        ptr(profile->table), BKE_curveprofile_table_size(profile), ptr(new_table), n_samples + 1);
  }
  else {
    bld_curveprofile_sample(ptr(profile->path),
                            profile->path_len,
                            profile->flag & PROF_SAMPLE_STRAIGHT_EDGES,
                            ptr(new_table),
                            n_samples + 1);
  }

  MEM_SAFE_DELETE(profile->segments);
  profile->segments = new_table;
}

void BKE_curveprofile_update(CurveProfile *profile, const int update_flags)
{
  const rctf *clipr = &profile->clip_rect;

  profile->changed_timestamp++;

  /* Clamp with the clipping rect in case something got past. */
  if (profile->flag & PROF_USE_CLIP) {
    /* Move points inside the clip rectangle. */
    if (update_flags & PROF_UPDATE_CLIP) {
      const blender_curveprofile_Clip clip = get_clip(profile);
      bld_curveprofile_clip(ptr(profile->path), profile->path_len, &clip);
    }
    /* Ensure zoom-level respects clipping. */
    if (BLI_rctf_size_x(&profile->view_rect) > BLI_rctf_size_x(&profile->clip_rect)) {
      profile->view_rect.xmin = profile->clip_rect.xmin;
      profile->view_rect.xmax = profile->clip_rect.xmax;
    }
    if (BLI_rctf_size_y(&profile->view_rect) > BLI_rctf_size_y(&profile->clip_rect)) {
      profile->view_rect.ymin = profile->clip_rect.ymin;
      profile->view_rect.ymax = profile->clip_rect.ymax;
    }
  }

  /* Remove doubles with a threshold set at 1% of default range.
   * Assumes 1 deletion per update call is ok. */
  if (update_flags & PROF_UPDATE_REMOVE_DOUBLES && profile->path_len > 2) {
    const float thresh = pow2f(0.01f * BLI_rctf_size_x(clipr));
    const int index = bld_curveprofile_find_double(ptr(profile->path), profile->path_len, thresh);
    if (index != -1) {
      BKE_curveprofile_remove_point(profile, &profile->path[index]);
    }
  }

  /* Create the high resolution table for drawing and some evaluation functions. */
  curveprofile_make_table(profile);

  /* Store a table of samples for the segment locations for a preview and the table's user. */
  if (profile->segments_len > 0) {
    curveprofile_make_segments_table(profile);
  }
}

CurveProfilePoint *BKE_curveprofile_active_get(CurveProfile *profile)
{
  const int index = bld_curveprofile_active(ptr(profile->path), profile->path_len);
  return index == -1 ? nullptr : &profile->path[index];
}

float *BKE_curveprofile_active_location_get(CurveProfilePoint *point)
{
  if (point->flag & PROF_ACTIVE) {
    return &point->x;
  }
  if (point->flag & PROF_H1_ACTIVE) {
    return &point->h1_loc[0];
  }
  if (point->flag & PROF_H2_ACTIVE) {
    return &point->h2_loc[0];
  }
  /* If no active point or handles, return the selected location. */
  if (point->flag & PROF_SELECT) {
    return &point->x;
  }
  if (point->flag & PROF_H1_SELECT) {
    return &point->h1_loc[0];
  }
  if (point->flag & PROF_H2_SELECT) {
    return &point->h2_loc[0];
  }

  /* Either the input point itself or its handle should be labeled as active. */
  BLI_assert_unreachable();
  return nullptr;
}

void BKE_curveprofile_evaluate_length_portion(const CurveProfile *profile,
                                              float length_portion,
                                              float *x_out,
                                              float *y_out)
{
  const BloodVec2 co = bld_curveprofile_evaluate(
      ptr(profile->table), BKE_curveprofile_table_size(profile), length_portion);
  *x_out = co.x;
  *y_out = co.y;
}

static void *idp_struct_curveprofile_create()
{
  return BKE_curveprofile_add(PROF_PRESET_LINE);
}

static void *idp_struct_curveprofile_copy(const void *src, const int /*flag*/)
{
  return BKE_curveprofile_copy(static_cast<const CurveProfile *>(src));
}

static void idp_struct_curveprofile_free(void *data)
{
  BKE_curveprofile_free(static_cast<CurveProfile *>(data));
}

static void idp_struct_curveprofile_blend_write(BlendWriter *writer, const void *data)
{
  BKE_curveprofile_blend_write(writer, static_cast<const CurveProfile *>(data));
}

static void idp_struct_curveprofile_blend_read(BlendDataReader *reader, void **data_p)
{
  CurveProfile **profile = reinterpret_cast<CurveProfile **>(data_p);
  BLO_read_struct(reader, CurveProfile, profile);
  if (*profile) {
    BKE_curveprofile_blend_read(reader, *profile);
  }
}

bool BKE_curveprofile_equals(const CurveProfile *a_ptr, const CurveProfile *b_ptr)
{
  const CurveProfile &a = *a_ptr;
  const CurveProfile &b = *b_ptr;
  if (a.path_len != b.path_len || a.segments_len != b.segments_len || a.preset != b.preset ||
      a.flag != b.flag)
  {
    return false;
  }
  for (const int i : IndexRange(a.path_len)) {
    const CurveProfilePoint &a_point = a.path[i];
    const CurveProfilePoint &b_point = b.path[i];
    if (a_point.x != b_point.x || a_point.y != b_point.y || a_point.h1 != b_point.h1 ||
        a_point.h2 != b_point.h2)
    {
      return false;
    }
    if (float2(a_point.h1_loc) != float2(b_point.h1_loc)) {
      return false;
    }
    if (float2(a_point.h2_loc) != float2(b_point.h2_loc)) {
      return false;
    }
  }
  return true;
}

static bool idp_struct_curveprofile_equals(const void *a, const void *b)
{
  return BKE_curveprofile_equals(static_cast<const CurveProfile *>(a),
                                 static_cast<const CurveProfile *>(b));
}

static const IDPropertyStructTypeInfo idp_struct_type_curveprofile = {
    .idp_type = IDP_CURVE_PROFILE,
    .rna_identifier = "CurveProfile",
    .create_default = idp_struct_curveprofile_create,
    .copy = idp_struct_curveprofile_copy,
    .free = idp_struct_curveprofile_free,
    .blend_write = idp_struct_curveprofile_blend_write,
    .blend_read = idp_struct_curveprofile_blend_read,
    .equals = idp_struct_curveprofile_equals,
};

void BKE_curveprofile_idproperty_type_register()
{
  IDP_struct_type_register(idp_struct_type_curveprofile);
}

/** \} */

}  // namespace blender
