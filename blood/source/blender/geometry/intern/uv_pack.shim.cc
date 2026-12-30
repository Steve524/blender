/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `uv_pack.blood`: collects triangles, and has what Blood calls back for.
 *
 * Methods of #PackIsland that only upstream's `uv_pack.cc` uses are not here: they need the type
 * `UVPhi`, which is private to that file. */

#include <cmath>

#include "GEO_uv_pack.hh"

#include "BKE_global.hh"

#include "BLI_boxpack_2d.hh"
#include "BLI_convexhull_2d.hh"
#include "BLI_heap.hh"
#include "BLI_memarena.hh"
#include "BLI_polyfill_2d.hh"
#include "BLI_polyfill_2d_beautify.hh"
#include "BLI_vector.hh"

#include "blender_blood.h"

namespace blender::geometry {

using Hooks = blender_uv_pack_Hooks;
using IslandData = blender_uv_pack_IslandData;
using Params = blender_uv_pack_Params;

/* Stays in C++: it runs once per UV and is too small to pay for a call into the Blood library.
 * Computes `r = mat * (a + b)` in double precision. */
void mul_v2_m2_add_v2v2(float r[2], const float mat[2][2], const float a[2], const float b[2])
{
  const double x = double(a[0]) + double(b[0]);
  const double y = double(a[1]) + double(b[1]);

  r[0] = float(mat[0][0] * x + mat[1][0] * y);
  r[1] = float(mat[0][1] * x + mat[1][1] * y);
}

/* -------------------------------------------------------------------- */
/** \name PackIsland
 * \{ */

PackIsland::PackIsland()
{
  /* Initialize to the identity transform. */
  aspect_y = 1.0f;
  pinned = false;
  pre_translate = float2(0.0f);
  angle = 0.0f;
  caller_index = -31415927; /* Accidentally -pi */
  pivot_ = float2(0.0f);
  half_diagonal_ = float2(0.0f);
  pre_rotate_sincos_ = float2(0.0f, 1.0f);
}

void PackIsland::add_triangle(const float2 uv0, const float2 uv1, const float2 uv2)
{
  /* Blood makes the winding consistent, for all triangles at once. */
  triangle_vertices_.extend({uv0, uv1, uv2});
}

static void fill_polygon(const Span<float2> uvs, uint (*r_tris)[3], MemArena *arena, Heap *heap)
{
  const float (*source)[2] = reinterpret_cast<const float (*)[2]>(uvs.data());
  const uint vert_count = uint(uvs.size());
  BLI_polyfill_calc_arena(source, vert_count, 0, r_tris, arena);

  /* Beautify improves performance of packer. (Optional)
   * Long thin triangles, especially at 45 degree angles, can trigger worst-case performance. */
  BLI_polyfill_beautify(source, vert_count, r_tris, arena, heap);
  BLI_heap_clear(heap, nullptr);
}

void PackIsland::add_polygon(const Span<float2> uvs, MemArena *arena, Heap *heap)
{
  BLI_assert(uvs.size() >= 3);
  if (uvs.size() == 3) {
    this->add_triangle(uvs[0], uvs[1], uvs[2]);
    return;
  }
  const int64_t tris_num = uvs.size() - 2;
  uint(*tris)[3] = static_cast<uint(*)[3]>(
      BLI_memarena_alloc(arena, sizeof(*tris) * size_t(tris_num)));
  fill_polygon(uvs, tris, arena, heap);
  for (int64_t i = 0; i < tris_num; i++) {
    this->add_triangle(uvs[tris[i][0]], uvs[tris[i][1]], uvs[tris[i][2]]);
  }
}

void PackIsland::build_transformation(const float scale,
                                      const double angle,
                                      float (*r_matrix)[2]) const
{
  bld_uv_pack_transformation(sin(angle), cos(angle), scale, aspect_y, r_matrix[0], 4);
}

bool PackIsland::can_scale_(const UVPackIsland_Params &params) const
{
  return bld_uv_pack_can_scale(pinned, params.scale_to_fit, params.pin_method);
}

UVPackIsland_Params::UVPackIsland_Params()
{
  rotate_method = ED_UVPACK_ROTATION_NONE;
  scale_to_fit = true;
  only_selected_uvs = false;
  only_selected_faces = false;
  use_seams = false;
  correct_aspect = false;
  pin_method = ED_UVPACK_PIN_NONE;
  pin_unselected = false;
  merge_overlap = false;
  margin = 0.001f;
  margin_method = ED_UVPACK_MARGIN_SCALED;
  udim_base_offset[0] = 0.0f;
  udim_base_offset[1] = 0.0f;
  target_extent = 1.0f;   /* Assume unit square. */
  target_aspect_y = 1.0f; /* Assume unit square. */
  shape_method = ED_UVPACK_SHAPE_AABB;
  stop = nullptr;
  do_update = nullptr;
  progress = nullptr;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Functions for Blood
 * \{ */

struct HookData {
  const UVPackIsland_Params *params;
  MemArena *arena;
  Heap *heap;
};

static Span<float2> as_points(const float (*points)[2], const size_t len)
{
  return {reinterpret_cast<const float2 *>(points), int64_t(len)};
}

static int hook_hull(const float (*points)[2], size_t len, int *indices, size_t /*indices_len*/)
{
  return BLI_convexhull_2d(as_points(points, len), indices);
}

static void hook_fit_box(const float (*points)[2], size_t len, float *sin_cos, size_t /*len*/)
{
  const float2 result = BLI_convexhull_aabb_fit_points_2d_as_sincos(as_points(points, len));
  sin_cos[0] = result[0];
  sin_cos[1] = result[1];
}

static void hook_fill(
    uint64_t data, const float (*points)[2], size_t len, uint32_t *tris, size_t /*tris_len*/)
{
  const HookData &hook = *reinterpret_cast<const HookData *>(data);
  fill_polygon(
      as_points(points, len), reinterpret_cast<uint(*)[3]>(tris), hook.arena, hook.heap);
  BLI_memarena_clear(hook.arena);
}

static void hook_pack_boxes(float (*boxes)[2], size_t len, float *total, size_t /*total_len*/)
{
  Array<BoxPack> array(len);
  for (const int64_t i : array.index_range()) {
    array[i].w = boxes[i][0];
    array[i].h = boxes[i][1];
  }
  const bool sort_boxes = false; /* They are sorted already. */
  BLI_box_pack_2d(array.data(), uint(len), sort_boxes, &total[0], &total[1]);
  for (const int64_t i : array.index_range()) {
    boxes[i][0] = array[i].x;
    boxes[i][1] = array[i].y;
  }
}

static bool hook_is_cancelled(uint64_t data)
{
  const UVPackIsland_Params &params = *reinterpret_cast<const HookData *>(data)->params;
  if (params.stop && G.is_break) {
    *params.stop = true;
  }
  return params.isCancelled();
}

static void hook_advance(uint64_t data, float reduction)
{
  const UVPackIsland_Params &params = *reinterpret_cast<const HookData *>(data)->params;
  *params.do_update = true;
  *params.progress = 1.0f - (1.0f - *params.progress) * reduction;
}

static double hook_sin(double x)
{
  return sin(x);
}
static double hook_cos(double x)
{
  return cos(x);
}
static float hook_cos_float(float x)
{
  return cosf(x);
}
static float hook_atan2(float y, float x)
{
  return atan2f(y, x);
}

/** \} */

float pack_islands(const Span<PackIsland *> islands, const UVPackIsland_Params &params)
{
  BLI_assert(0.0f <= params.margin);
  BLI_assert(0.0f <= params.target_aspect_y);

  if (islands.is_empty()) {
    return 1.0f; /* Nothing to do, just create a safe default. */
  }

  Array<IslandData> data(islands.size());
  int64_t corners_num = 0;
  for (const int64_t i : islands.index_range()) {
    data[i] = {};
    data[i].corner_count = islands[i]->triangle_vertices_.size();
    data[i].aspect_y = islands[i]->aspect_y;
    data[i].pinned = islands[i]->pinned;
    data[i].angle = islands[i]->angle;
    data[i].pre_translate[0] = islands[i]->pre_translate[0];
    data[i].pre_translate[1] = islands[i]->pre_translate[1];
    corners_num += islands[i]->triangle_vertices_.size();
  }
  Vector<float2> corners;
  corners.reserve(corners_num);
  for (const PackIsland *island : islands) {
    corners.extend(island->triangle_vertices_);
  }

  Params p = {};
  p.margin_method = params.margin_method;
  p.rotate_method = params.rotate_method;
  p.shape_method = params.shape_method;
  p.pin_method = params.pin_method;
  p.margin = params.margin;
  p.target_extent = params.target_extent;
  p.target_aspect_y = params.target_aspect_y;
  p.udim_offset[0] = params.udim_base_offset[0];
  p.udim_offset[1] = params.udim_base_offset[1];
  p.scale_to_fit = params.scale_to_fit;
  p.merge_overlap = params.merge_overlap;
  p.has_progress = params.progress != nullptr;

  HookData hook_data;
  hook_data.params = &params;
  hook_data.arena = BLI_memarena_new(BLI_MEMARENA_STD_BUFSIZE, __func__);
  hook_data.heap = BLI_heap_new();

  Hooks hooks = {};
  hooks.data = uint64_t(&hook_data);
  hooks.hull = uint64_t(hook_hull);
  hooks.fit_box = uint64_t(hook_fit_box);
  hooks.fill = uint64_t(hook_fill);
  hooks.pack_boxes = uint64_t(hook_pack_boxes);
  hooks.is_cancelled = uint64_t(hook_is_cancelled);
  hooks.advance = uint64_t(hook_advance);
  hooks.sin_f64 = uint64_t(hook_sin);
  hooks.cos_f64 = uint64_t(hook_cos);
  hooks.cos_f32 = uint64_t(hook_cos_float);
  hooks.atan2_f32 = uint64_t(hook_atan2);

  const float scale = bld_uv_pack_islands(data.data(),
                                          data.size(),
                                          reinterpret_cast<const float (*)[2]>(corners.data()),
                                          corners.size(),
                                          &p,
                                          &hooks);

  BLI_heap_free(hook_data.heap, nullptr);
  BLI_memarena_free(hook_data.arena);

  for (const int64_t i : islands.index_range()) {
    islands[i]->pinned = data[i].pinned;
    islands[i]->angle = data[i].angle;
    islands[i]->pre_translate = float2(data[i].pre_translate);
  }
  return scale;
}

}  // namespace blender::geometry
