/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `uv_parametrizer.blood`: the UV pointers, and what Blood calls back for. */

#include <atomic>
#include <cmath>

#include "GEO_uv_parametrizer.hh"

#include "BLI_array.hh"
#include "BLI_convexhull_2d.hh"
#include "BLI_heap.hh"
#include "BLI_memarena.hh"
#include "BLI_polyfill_2d.hh"
#include "BLI_polyfill_2d_beautify.hh"
#include "BLI_task.hh"
#include "BLI_utildefines.hh"
#include "BLI_vector.hh"

#ifdef WITH_UV_SLIM
#  include "slim_matrix_transfer.h"
#endif

#include "GEO_uv_pack.hh"

#include "eigen_capi.h"

#include "blender_blood.h"

namespace blender::geometry {

using Corner = blender_uv_parametrizer_Corner;
using Command = blender_uv_parametrizer_Command;
using Counts = blender_uv_parametrizer_Counts;
using Hooks = blender_uv_parametrizer_Hooks;

/* The header leaves this type to the implementation. The handle points to one. */
struct PChart {
  /** The `Param` in Blood. */
  uint64_t param;

  /** Faces and seams to add in #uv_parametrizer_construct_end, with all of their corners. */
  Vector<Command> commands;
  Vector<Corner> corners;

  /** Where the UV of each corner goes. May be null. */
  Vector<float *> uvs;
};

/* -------------------------------------------------------------------- */
/** \name Functions for Blood
 * \{ */

static void hook_fill(
    uint64_t data, const float *points, size_t points_len, uint32_t *tris, size_t /*tris_len*/)
{
  ParamHandle *handle = reinterpret_cast<ParamHandle *>(data);
  const float (*coords)[2] = reinterpret_cast<const float (*)[2]>(points);
  uint(*r_tris)[3] = reinterpret_cast<uint(*)[3]>(tris);
  const uint coords_num = uint(points_len / 2);
  BLI_polyfill_calc_arena(coords, coords_num, 1, r_tris, handle->polyfill_arena);
  /* Beautify helps avoid thin triangles that give numerical problems. */
  BLI_polyfill_beautify(
      coords, coords_num, r_tris, handle->polyfill_arena, handle->polyfill_heap);
  BLI_memarena_clear(handle->polyfill_arena);
}

static void hook_fit_box(const float *points, size_t points_len, float *sin_cos, size_t /*len*/)
{
  const Span<float2> span(reinterpret_cast<const float2 *>(points), int64_t(points_len / 2));
  const float2 result = BLI_convexhull_aabb_fit_points_2d_as_sincos(span);
  sin_cos[0] = result[0];
  sin_cos[1] = result[1];
}

static void hook_sin_cos_all(const float *angles,
                             size_t len,
                             float *sines,
                             size_t /*sines_len*/,
                             float *cosines,
                             size_t /*cosines_len*/)
{
  for (size_t i = 0; i < len; i++) {
    const double angle = angles[i];
    sines[i] = sin(angle);
    cosines[i] = cos(angle);
  }
}

static LinearSolver *solver_from_id(uint64_t solver)
{
  return reinterpret_cast<LinearSolver *>(solver);
}

static uint64_t hook_solver_new(int rows, int columns, bool least_squares)
{
  return uint64_t(least_squares ? EIG_linear_least_squares_solver_new(rows, columns, 1) :
                                  EIG_linear_solver_new(rows, columns, 1));
}

static void hook_solver_delete(uint64_t solver)
{
  EIG_linear_solver_delete(solver_from_id(solver));
}

static void hook_solver_lock(uint64_t solver, int index, double value)
{
  EIG_linear_solver_variable_lock(solver_from_id(solver), index);
  EIG_linear_solver_variable_set(solver_from_id(solver), 0, index, value);
}

static void hook_solver_add(uint64_t solver,
                            const int *rows,
                            size_t len,
                            const int *columns,
                            size_t /*columns_len*/,
                            const double *values,
                            size_t /*values_len*/)
{
  for (size_t i = 0; i < len; i++) {
    EIG_linear_solver_matrix_add(solver_from_id(solver), rows[i], columns[i], values[i]);
  }
}

static void hook_solver_add_rhs(
    uint64_t solver, const int *rows, size_t len, const double *values, size_t /*values_len*/)
{
  for (size_t i = 0; i < len; i++) {
    EIG_linear_solver_right_hand_side_add(solver_from_id(solver), 0, rows[i], values[i]);
  }
}

static bool hook_solver_solve(uint64_t solver)
{
  return EIG_linear_solver_solve(solver_from_id(solver));
}

static void hook_solver_get(uint64_t solver, double *values, size_t len)
{
  for (size_t i = 0; i < len; i++) {
    values[i] = EIG_linear_solver_variable_get(solver_from_id(solver), 0, int(i));
  }
}

/* Finds the factors of nodes in `uv_solver.blood` that don't need each other. */
static bool hook_run_nodes(const blender_uv_solver_Node *nodes,
                           size_t nodes_num,
                           uint64_t first,
                           uint64_t count,
                           const int *rows,
                           size_t rows_num,
                           const int *row_starts,
                           size_t row_starts_num,
                           const int *columns,
                           size_t columns_num,
                           const double *values,
                           size_t values_num,
                           const double *below,
                           size_t below_num,
                           double *factors,
                           size_t /*factors_num*/,
                           double *changes,
                           size_t /*changes_num*/)
{
  std::atomic<bool> ok = true;
  threading::parallel_for(IndexRange(first, count), 1, [&](const IndexRange range) {
    for (const int64_t i : range) {
      const blender_uv_solver_Node &node = nodes[i];
      const size_t own = 2 * (node.end - node.start);
      const size_t later = 2 * (node.rows_end - node.rows_start);
      if (ok && !bld_uv_solver_node(nodes,
                                    nodes_num,
                                    i,
                                    rows,
                                    rows_num,
                                    row_starts,
                                    row_starts_num,
                                    columns,
                                    columns_num,
                                    values,
                                    values_num,
                                    below,
                                    below_num,
                                    factors + node.factors,
                                    own * (own + later),
                                    changes + node.changes,
                                    later * later))
      {
        ok = false;
      }
    }
  });
  return ok;
}

static Hooks hooks_for(ParamHandle *phandle)
{
  Hooks hooks = {};
  hooks.fill_data = uint64_t(phandle);
  hooks.fill = uint64_t(hook_fill);
  hooks.fit_box = uint64_t(hook_fit_box);
  hooks.sin_cos_all = uint64_t(hook_sin_cos_all);
  hooks.solver_new = uint64_t(hook_solver_new);
  hooks.solver_delete = uint64_t(hook_solver_delete);
  hooks.solver_lock = uint64_t(hook_solver_lock);
  hooks.solver_add = uint64_t(hook_solver_add);
  hooks.solver_add_rhs = uint64_t(hook_solver_add_rhs);
  hooks.solver_solve = uint64_t(hook_solver_solve);
  hooks.solver_get = uint64_t(hook_solver_get);
  hooks.run_nodes = uint64_t(hook_run_nodes);
  return hooks;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Handle and UV pointers
 * \{ */

static uint64_t param_of(const ParamHandle *phandle)
{
  return phandle->construction_chart->param;
}

static Array<float> gather_uvs(const ParamHandle *phandle)
{
  const Span<float *> uvs = phandle->construction_chart->uvs;
  Array<float> result(uvs.size() * 2, 0.0f);
  for (const int64_t i : uvs.index_range()) {
    if (const float *uv = uvs[i]) {
      result[i * 2] = uv[0];
      result[i * 2 + 1] = uv[1];
    }
  }
  return result;
}

static void scatter_uvs(ParamHandle *phandle, const Span<float> values)
{
  const Span<float *> uvs = phandle->construction_chart->uvs;
  for (const int64_t i : uvs.index_range()) {
    if (float *uv = uvs[i]) {
      uv[0] = values[i * 2];
      uv[1] = values[i * 2 + 1];
    }
  }
}

ParamHandle::ParamHandle()
{
  polyfill_arena = BLI_memarena_new(BLI_MEMARENA_STD_BUFSIZE, "param polyfill arena");
  polyfill_heap = BLI_heap_new_ex(BLI_POLYFILL_ALLOC_NGON_RESERVE);
  construction_chart = MEM_new<PChart>("PChart");
  construction_chart->param = bld_uv_parametrizer_new();
}

ParamHandle::~ParamHandle()
{
  bld_uv_parametrizer_free(construction_chart->param);
  MEM_delete(construction_chart);
  construction_chart = nullptr;
  BLI_memarena_free(polyfill_arena);
  polyfill_arena = nullptr;
  BLI_heap_free(polyfill_heap, nullptr);
  polyfill_heap = nullptr;
}

void uv_parametrizer_aspect_ratio(ParamHandle *phandle, const float aspect_y)
{
  BLI_assert(aspect_y > 0.0f);
  phandle->aspect_y = aspect_y;
}

ParamKey uv_find_pin_index(ParamHandle *handle, const int bmvertindex, const float uv[2])
{
  if (handle->unique_pin_count == 0) {
    return bmvertindex; /* No verts pinned. */
  }
  return bld_uv_parametrizer_find_pin(param_of(handle), bmvertindex, uv[0], uv[1]);
}

void uv_prepare_pin_index(ParamHandle *handle, const int bmvertindex, const float uv[2])
{
  handle->unique_pin_count = int(
      bld_uv_parametrizer_add_pin(param_of(handle), bmvertindex, uv[0], uv[1]));
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Construction
 * \{ */

void uv_parametrizer_face_add(ParamHandle *phandle,
                              const ParamKey key,
                              const int nverts,
                              const ParamKey *vkeys,
                              const float **co,
                              float **uv,
                              const float *weight,
                              const bool *pin,
                              const bool *select)
{
  BLI_assert(nverts >= 3);
  BLI_assert(phandle->state == PHANDLE_STATE_ALLOCATED);

  PChart &data = *phandle->construction_chart;
  data.commands.append({key, uint(nverts), false});
  for (int i = 0; i < nverts; i++) {
    Corner corner = {};
    corner.key = vkeys[i];
    corner.co[0] = co[i][0];
    corner.co[1] = co[i][1];
    corner.co[2] = co[i][2];
    corner.weight = weight ? weight[i] : 1.0f;
    corner.pin = pin && pin[i];
    corner.select = select && select[i];
    corner.has_uv = uv[i] != nullptr;
    data.corners.append(corner);
    data.uvs.append(uv[i]);
  }
}

void uv_parametrizer_edge_set_seam(ParamHandle *phandle, const ParamKey *vkeys)
{
  BLI_assert(phandle->state == PHANDLE_STATE_ALLOCATED);

  PChart &data = *phandle->construction_chart;
  data.commands.append({0, 2, true});
  for (int i = 0; i < 2; i++) {
    Corner corner = {};
    corner.key = vkeys[i];
    data.corners.append(corner);
    data.uvs.append(nullptr);
  }
}

void uv_parametrizer_construct_end(ParamHandle *phandle,
                                   bool fill_holes,
                                   bool topology_from_uvs,
                                   int *r_count_failed)
{
  BLI_assert(phandle->state == PHANDLE_STATE_ALLOCATED);

  PChart &data = *phandle->construction_chart;
  const Array<float> uvs = gather_uvs(phandle);
  const Hooks hooks = hooks_for(phandle);
  const Counts counts = bld_uv_parametrizer_construct(data.param,
                                                      data.commands.data(),
                                                      data.commands.size(),
                                                      data.corners.data(),
                                                      data.corners.size(),
                                                      uvs.data(),
                                                      uvs.size(),
                                                      phandle->aspect_y,
                                                      fill_holes,
                                                      topology_from_uvs,
                                                      &hooks);
  data.commands.clear_and_shrink();
  data.corners.clear_and_shrink();

  phandle->ncharts = counts.changed;
  if (r_count_failed) {
    *r_count_failed += counts.failed;
  }
  phandle->state = PHANDLE_STATE_CONSTRUCTED;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Least Squares Conformal Maps
 * \{ */

void uv_parametrizer_lscm_begin(ParamHandle *phandle,
                                bool live,
                                bool abf,
                                const bool use_original_bounds)
{
  BLI_assert(phandle->state == PHANDLE_STATE_CONSTRUCTED);
  phandle->state = PHANDLE_STATE_LSCM;

  const Array<float> uvs = gather_uvs(phandle);
  const Hooks hooks = hooks_for(phandle);
  bld_uv_parametrizer_lscm_begin(
      param_of(phandle), uvs.data(), uvs.size(), live, abf, use_original_bounds, &hooks);
}

void uv_parametrizer_lscm_solve(ParamHandle *phandle, int *count_changed, int *count_failed)
{
  BLI_assert(phandle->state == PHANDLE_STATE_LSCM);

  const Array<float> uvs = gather_uvs(phandle);
  const Hooks hooks = hooks_for(phandle);
  const Counts counts = bld_uv_parametrizer_lscm_solve(
      param_of(phandle), uvs.data(), uvs.size(), phandle->aspect_y, &hooks);
  if (count_changed != nullptr) {
    *count_changed += counts.changed;
  }
  if (count_failed != nullptr) {
    *count_failed += counts.failed;
  }
}

void uv_parametrizer_lscm_end(ParamHandle *phandle)
{
  BLI_assert(phandle->state == PHANDLE_STATE_LSCM);

  const Hooks hooks = hooks_for(phandle);
  bld_uv_parametrizer_lscm_end(param_of(phandle), &hooks);
  phandle->state = PHANDLE_STATE_CONSTRUCTED;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Stretch
 * \{ */

void uv_parametrizer_stretch_begin(ParamHandle *phandle)
{
  BLI_assert(phandle->state == PHANDLE_STATE_CONSTRUCTED);
  phandle->state = PHANDLE_STATE_STRETCH;
  phandle->blend = 0.0f;

  const Array<float> uvs = gather_uvs(phandle);
  bld_uv_parametrizer_stretch_begin(param_of(phandle), uvs.data(), uvs.size());
}

void uv_parametrizer_stretch_blend(ParamHandle *phandle, float blend)
{
  BLI_assert(phandle->state == PHANDLE_STATE_STRETCH);
  phandle->blend = blend;
}

void uv_parametrizer_stretch_iter(ParamHandle *phandle)
{
  BLI_assert(phandle->state == PHANDLE_STATE_STRETCH);
  bld_uv_parametrizer_stretch_iter(param_of(phandle));
}

void uv_parametrizer_stretch_end(ParamHandle *phandle)
{
  BLI_assert(phandle->state == PHANDLE_STATE_STRETCH);
  phandle->state = PHANDLE_STATE_CONSTRUCTED;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Packing, Bounds and Flushing
 * \{ */

void uv_parametrizer_pack(ParamHandle *handle, const UVPackIsland_Params &params)
{
  if (handle->ncharts == 0) {
    return;
  }
  const uint64_t param = param_of(handle);

  bld_uv_parametrizer_scale_x(param, 1.0f / handle->aspect_y);

  Vector<PackIsland *> pack_island_vector;
  Vector<float> triangles;

  for (int i = 0; i < handle->ncharts; i++) {
    const blender_uv_parametrizer_ChartInfo info = bld_uv_parametrizer_chart_info(param, i);
    if (params.pin_method == ED_UVPACK_PIN_NONE && info.has_pins) {
      continue;
    }

    PackIsland *pack_island = new PackIsland();
    pack_island->caller_index = i;
    pack_island->aspect_y = handle->aspect_y;
    pack_island->pinned = info.has_pins;

    triangles.resize(int64_t(info.faces) * 6);
    bld_uv_parametrizer_chart_triangles(param, i, triangles.data(), triangles.size());
    for (int64_t t = 0; t < triangles.size(); t += 6) {
      const float *uv = &triangles[t];
      pack_island->add_triangle(float2(uv), float2(uv + 2), float2(uv + 4));
    }

    pack_island_vector.append(pack_island);
  }

  const float scale = pack_islands(pack_island_vector, params);

  for (PackIsland *pack_island : pack_island_vector) {
    const float island_scale = pack_island->can_scale_(params) ? scale : 1.0f;
    float matrix[2][2];
    pack_island->build_transformation(island_scale, pack_island->angle, matrix);
    bld_uv_parametrizer_chart_place(param,
                                    pack_island->caller_index,
                                    matrix[0],
                                    4,
                                    pack_island->pre_translate,
                                    2,
                                    params.udim_base_offset,
                                    2);
    delete pack_island;
  }

  bld_uv_parametrizer_scale_x(param, handle->aspect_y);
}

void uv_parametrizer_original_bounds(ParamHandle *phandle)
{
  bld_uv_parametrizer_original_bounds(param_of(phandle));
}

void uv_parametrizer_average(ParamHandle *phandle, bool ignore_pinned, bool scale_uv, bool shear)
{
  bld_uv_parametrizer_average(param_of(phandle), ignore_pinned, scale_uv, shear);
}

void uv_parametrizer_flush(ParamHandle *phandle)
{
  Array<float> uvs = gather_uvs(phandle);
  bld_uv_parametrizer_flush(
      param_of(phandle), uvs.data(), uvs.size(), phandle->aspect_y, phandle->blend);
  scatter_uvs(phandle, uvs);
}

void uv_parametrizer_flush_restore(ParamHandle *phandle)
{
  Array<float> uvs = gather_uvs(phandle);
  bld_uv_parametrizer_restore(param_of(phandle), uvs.data(), uvs.size());
  scatter_uvs(phandle, uvs);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name SLIM Integration
 * \{ */

#ifdef WITH_UV_SLIM

static void slim_transfer_data_to_slim(ParamHandle *phandle,
                                       const ParamSlimOptions *slim_options,
                                       const bool use_original_bounds)
{
  slim::MatrixTransfer *mt = new slim::MatrixTransfer();
  mt->use_weights = slim_options->weight_influence > 0.0f;
  mt->weight_influence = slim_options->weight_influence;
  mt->n_iterations = slim_options->iterations;
  mt->reflection_mode = slim_options->no_flip;
  mt->skip_initialization = slim_options->skip_init;
  mt->charts.resize(phandle->ncharts);
  phandle->slim_mt = mt;

  const uint64_t param = param_of(phandle);
  for (int i = 0; i < phandle->ncharts; i++) {
    slim::MatrixTransferChart &chart = mt->charts[i];
    const blender_uv_parametrizer_SlimSizes sizes = bld_uv_parametrizer_slim_prepare(
        param, i, use_original_bounds);
    chart.verts_num = sizes.verts;
    chart.faces_num = sizes.faces;
    chart.edges_num = sizes.edges;
    chart.boundary_vertices_num = sizes.boundary;
    chart.pinned_vertices_num = sizes.pins;

    chart.v_matrices.resize(sizes.verts * 3);
    chart.uv_matrices.resize(sizes.verts * 2);
    chart.pp_matrices.resize(sizes.pins * 2);
    chart.f_matrices.resize(sizes.faces * 3);
    chart.p_matrices.resize(sizes.pins);
    chart.w_vectors.resize(sizes.verts, 0.0f);
    chart.e_matrices.resize((sizes.edges + sizes.boundary) * 2);
    chart.el_vectors.resize(sizes.edges * 2);
    chart.b_vectors.resize(sizes.boundary);
    for (int j = 0; j < sizes.boundary; j++) {
      chart.b_vectors[j] = j;
    }

    bld_uv_parametrizer_slim_verts(param,
                                   i,
                                   chart.v_matrices.data(),
                                   chart.v_matrices.size(),
                                   chart.uv_matrices.data(),
                                   chart.uv_matrices.size(),
                                   chart.w_vectors.data(),
                                   mt->use_weights ? chart.w_vectors.size() : 0,
                                   chart.p_matrices.data(),
                                   chart.p_matrices.size(),
                                   chart.pp_matrices.data(),
                                   chart.pp_matrices.size());
    chart.succeeded = bld_uv_parametrizer_slim_topology(param,
                                                        i,
                                                        chart.e_matrices.data(),
                                                        chart.e_matrices.size(),
                                                        chart.el_vectors.data(),
                                                        chart.el_vectors.size(),
                                                        chart.f_matrices.data(),
                                                        chart.f_matrices.size());
  }
}

/** Set UV on each vertex after SLIM parametrization, for each chart. */
static void slim_flush_uvs(ParamHandle *phandle,
                           int *count_changed,
                           int *count_failed,
                           const bool live = false)
{
  for (int i = 0; i < phandle->ncharts; i++) {
    const slim::MatrixTransferChart &chart = phandle->slim_mt->charts[i];
    if (chart.succeeded) {
      if (count_changed) {
        (*count_changed)++;
      }
      bld_uv_parametrizer_slim_store(
          param_of(phandle), i, chart.uv_matrices.data(), chart.uv_matrices.size());
    }
    else {
      if (count_failed) {
        (*count_failed)++;
      }
      if (!live) {
        bld_uv_parametrizer_slim_store(param_of(phandle), i, nullptr, 0);
      }
    }
  }
}

static void slim_free_matrix_transfer(ParamHandle *phandle)
{
  delete phandle->slim_mt;
  phandle->slim_mt = nullptr;
}

#endif /* WITH_UV_SLIM */

void uv_parametrizer_slim_solve(ParamHandle *phandle,
                                const ParamSlimOptions *slim_options,
                                bool use_original_bounds,
                                int *count_changed,
                                int *count_failed)
{
#ifdef WITH_UV_SLIM
  slim_transfer_data_to_slim(phandle, slim_options, use_original_bounds);
  phandle->slim_mt->parametrize();
  slim_flush_uvs(phandle, count_changed, count_failed);
  slim_free_matrix_transfer(phandle);
#else
  UNUSED_VARS(phandle, slim_options, use_original_bounds, count_changed, count_failed);
#endif
}

void uv_parametrizer_slim_live_begin(ParamHandle *phandle, const ParamSlimOptions *slim_options)
{
#ifdef WITH_UV_SLIM
  slim_transfer_data_to_slim(phandle, slim_options, false);

  const Array<float> uvs = gather_uvs(phandle);
  bld_uv_parametrizer_backup(param_of(phandle), uvs.data(), uvs.size());

  for (int i = 0; i < phandle->ncharts; i++) {
    slim::MatrixTransferChart &chart = phandle->slim_mt->charts[i];
    if (bld_uv_parametrizer_slim_live_begin(param_of(phandle), i)) {
      phandle->slim_mt->setup_slim_data(chart);
    }
    else {
      chart.succeeded = false;
    }
  }
#else
  UNUSED_VARS(phandle, slim_options);
#endif
}

void uv_parametrizer_slim_stretch_iteration(ParamHandle *phandle, const float blend)
{
#ifdef WITH_UV_SLIM
  /* Do one iteration and transfer UVs. */
  for (int i = 0; i < phandle->ncharts; i++) {
    phandle->slim_mt->charts[i].parametrize_single_iteration();
    phandle->slim_mt->charts[i].transfer_uvs_blended(blend);
  }
  slim_flush_uvs(phandle, nullptr, nullptr);
#else
  UNUSED_VARS(phandle, blend);
#endif
}

void uv_parametrizer_slim_live_solve_iteration(ParamHandle *phandle)
{
#ifdef WITH_UV_SLIM
  slim::MatrixTransfer *mt = phandle->slim_mt;
  const Array<float> uvs = gather_uvs(phandle);

  for (int i = 0; i < phandle->ncharts; i++) {
    slim::MatrixTransferChart &chart = mt->charts[i];
    if (!chart.data) {
      continue;
    }

    slim::PinnedVertexData &pins = mt->pinned_vertex_data;
    pins.pinned_vertex_indices.resize(chart.verts_num);
    pins.pinned_vertex_positions_2D.resize(chart.verts_num * 2);
    Array<bool> is_selected(chart.verts_num, false);
    const int count = bld_uv_parametrizer_slim_pins(param_of(phandle),
                                                    i,
                                                    uvs.data(),
                                                    uvs.size(),
                                                    phandle->aspect_y,
                                                    pins.pinned_vertex_indices.data(),
                                                    pins.pinned_vertex_indices.size(),
                                                    pins.pinned_vertex_positions_2D.data(),
                                                    pins.pinned_vertex_positions_2D.size(),
                                                    is_selected.data(),
                                                    is_selected.size());
    pins.pinned_vertex_indices.resize(count);
    pins.pinned_vertex_positions_2D.resize(count * 2);
    pins.selected_pins.clear();
    for (int j = 0; j < count; j++) {
      if (is_selected[j]) {
        pins.selected_pins.push_back(pins.pinned_vertex_indices[j]);
      }
    }
    chart.pinned_vertices_num = count;

    mt->parametrize_live(chart, pins);
  }

  const bool live = true;
  slim_flush_uvs(phandle, nullptr, nullptr, live);
#else
  UNUSED_VARS(phandle);
#endif
}

void uv_parametrizer_slim_live_end(ParamHandle *phandle)
{
#ifdef WITH_UV_SLIM
  for (slim::MatrixTransferChart &chart : phandle->slim_mt->charts) {
    chart.free_slim_data();
  }
  slim_free_matrix_transfer(phandle);
#else
  UNUSED_VARS(phandle);
#endif
}

bool uv_parametrizer_is_slim(const ParamHandle *phandle)
{
#ifdef WITH_UV_SLIM
  return phandle->slim_mt != nullptr;
#else
  UNUSED_VARS(phandle);
  return false;
#endif
}

/** \} */

}  // namespace blender::geometry
