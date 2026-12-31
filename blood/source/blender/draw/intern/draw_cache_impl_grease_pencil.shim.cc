/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `draw_cache_impl_grease_pencil.blood`: the drawings, attributes, buffers and
 * threads. */

#include "BKE_attribute.hh"
#include "BKE_curves.hh"
#include "BKE_curves_utils.hh"
#include "BKE_grease_pencil.h"
#include "BKE_grease_pencil.hh"
#include "BKE_grease_pencil_fills.hh"
#include "BKE_material.hh"

#include "BLI_array_utils.hh"
#include "BLI_listbase.hh"
#include "BLI_offset_indices.hh"
#include "BLI_task.hh"
#include "BLI_task_size_hints.hh"

#include "DNA_grease_pencil_types.h"
#include "DNA_material_types.h"

#include "DRW_engine.hh"
#include "DRW_render.hh"

#include "ED_curves.hh"
#include "ED_grease_pencil.hh"

#include "GPU_batch.hh"

#include "draw_cache.hh"
#include "draw_cache_impl.hh"

#include "../../../../../source/blender/draw/engines/gpencil/gpencil_defines.hh"
#include "../../../../../source/blender/draw/engines/gpencil/gpencil_shader_shared.hh"

#include "blender_blood.h"

namespace blender::draw {

#define EDIT_CURVES_NURBS_CONTROL_POINT (1u)
#define EDIT_CURVES_BEZIER_HANDLE (1u << 1)
#define EDIT_CURVES_ACTIVE_HANDLE (1u << 2)
/* Bezier curve control point lying on the curve.
 * The one between left and right handles. */
#define EDIT_CURVES_BEZIER_KNOT (1u << 3)
#define EDIT_CURVES_HANDLE_TYPES_SHIFT (4u)

struct GreasePencilBatchCache {
  /** Instancing Data */
  gpu::VertBuf *vbo;
  gpu::VertBuf *vbo_col;
  /** Indices in material order, then stroke order with fill first. */
  gpu::IndexBuf *ibo;
  /** Batches */
  Batch *geom_batch;
  Batch *lines_batch;
  Batch *edit_points;
  Batch *edit_lines;
  Batch *edit_handles;

  /* Crazy-space point positions for original points. */
  gpu::VertBuf *edit_points_pos;
  gpu::VertBuf *edit_points_rad;
  /* Selection of original points. */
  gpu::VertBuf *edit_points_selection;
  /* vflag of original points. */
  gpu::VertBuf *edit_points_vflag;
  /* Indices of visible points. */
  gpu::IndexBuf *edit_points_indices;

  /* Crazy-space point positions for all line points. */
  gpu::VertBuf *edit_line_pos;
  /* Selection of line points. */
  gpu::VertBuf *edit_line_selection;
  /* Indices for lines segments. */
  gpu::IndexBuf *edit_line_indices;

  /* Additional data needed for shader to choose color for each point in edit_points_pos.
   * If first bit is set, then point is NURBS control point. EDIT_CURVES_NURBS_CONTROL_POINT is
   * used to set and test. If second, then point is Bezier handle point. Set and tested with
   * EDIT_CURVES_BEZIER_HANDLE.
   * In Bezier case two handle types of HandleType are also encoded.
   * Byte structure for Bezier knot point (handle middle point):
   * | left handle type | right handle type |      | BEZIER|  NURBS|
   * | 7              6 | 5               4 | 3  2 |     1 |     0 |
   *
   * If it is left or right handle point, then same handle type is repeated in both slots.
   */
  gpu::VertBuf *edit_points_info;

  gpu::IndexBuf *edit_handles_ibo;

  /** Cache is dirty. */
  bool is_dirty;
  /** Last cached frame. */
  int cache_frame;
};

/* These expand to a pointer and a size. */
#define BLOOD_SPAN(span) (span).data(), size_t((span).size())
#define BLOOD_CAST(type, span) reinterpret_cast<const type *>((span).data()), size_t((span).size())
#define BLOOD_CAST_MUTABLE(type, span) \
  reinterpret_cast<type *>((span).data()), size_t((span).size())

/* An attribute as a single value or one for each element. */
template<typename T> struct BloodValues {
  std::optional<T> single;
  VArraySpan<T> values;

  BloodValues(const VArray<T> &varray) : single(varray.get_if_single())
  {
    if (!single) {
      values = VArraySpan<T>(varray);
    }
  }
  const T *data() const
  {
    return single ? &*single : values.data();
  }
  int64_t size() const
  {
    return single ? 1 : values.size();
  }
};

static Array<int> visible_curves(const IndexMask &mask)
{
  Array<int> indices(mask.size());
  mask.to_indices<int>(indices);
  return indices;
}

/* -------------------------------------------------------------------- */
/** \name Vertex Formats
 * \{ */

/* MUST match the format below. */
struct GreasePencilStrokeVert {
  /** Position and radius packed in the same attribute. */
  float pos[3], radius;
  /** Material Index, Stroke Index, Point Index, Packed aspect + hardness + rotation. */
  int32_t mat, stroke_id, point_id, packed_asp_hard_rot;
  /** UV and opacity packed in the same attribute. */
  float uv_fill[2], u_stroke, opacity;
};

static const GPUVertFormat *grease_pencil_stroke_format()
{
  static const GPUVertFormat format = []() {
    GPUVertFormat format{};
    GPU_vertformat_attr_add(&format, "pos", gpu::VertAttrType::SFLOAT_32_32_32_32);
    GPU_vertformat_attr_add(&format, "ma", gpu::VertAttrType::SINT_32_32_32_32);
    GPU_vertformat_attr_add(&format, "uv", gpu::VertAttrType::SFLOAT_32_32_32_32);
    return format;
  }();
  return &format;
}

/* MUST match the format below. */
struct GreasePencilColorVert {
  float vcol[4]; /* Vertex color */
  float fcol[4]; /* Fill color */
};

static const GPUVertFormat *grease_pencil_color_format()
{
  static const GPUVertFormat format = []() {
    GPUVertFormat format{};
    GPU_vertformat_attr_add(&format, "col", gpu::VertAttrType::SFLOAT_32_32_32_32);
    GPU_vertformat_attr_add(&format, "fcol", gpu::VertAttrType::SFLOAT_32_32_32_32);
    return format;
  }();
  return &format;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Internal Utilities
 * \{ */

static bool grease_pencil_batch_cache_valid(const GreasePencil &grease_pencil)
{
  BLI_assert(grease_pencil.runtime != nullptr);
  const GreasePencilBatchCache *cache = grease_pencil.runtime->batch_cache;
  return (cache && cache->is_dirty == false &&
          cache->cache_frame == grease_pencil.runtime->eval_frame);
}

static GreasePencilBatchCache *grease_pencil_batch_cache_init(GreasePencil &grease_pencil)
{
  BLI_assert(grease_pencil.runtime != nullptr);
  GreasePencilBatchCache *cache = grease_pencil.runtime->batch_cache;
  if (cache == nullptr) {
    cache = MEM_new<GreasePencilBatchCache>(__func__);
    grease_pencil.runtime->batch_cache = cache;
  }
  else {
    *cache = {};
  }

  cache->is_dirty = false;
  cache->cache_frame = grease_pencil.runtime->eval_frame;

  return cache;
}

static void grease_pencil_batch_cache_clear(GreasePencil &grease_pencil)
{
  BLI_assert(grease_pencil.runtime != nullptr);
  GreasePencilBatchCache *cache = grease_pencil.runtime->batch_cache;
  if (cache == nullptr) {
    return;
  }

  MEM_SAFE_DELETE(cache->geom_batch);
  GPU_VERTBUF_DISCARD_SAFE(cache->vbo);
  GPU_VERTBUF_DISCARD_SAFE(cache->vbo_col);
  GPU_INDEXBUF_DISCARD_SAFE(cache->ibo);

  MEM_SAFE_DELETE(cache->lines_batch);
  MEM_SAFE_DELETE(cache->edit_points);
  MEM_SAFE_DELETE(cache->edit_lines);
  MEM_SAFE_DELETE(cache->edit_handles);

  GPU_VERTBUF_DISCARD_SAFE(cache->edit_points_pos);
  GPU_VERTBUF_DISCARD_SAFE(cache->edit_points_rad);
  GPU_VERTBUF_DISCARD_SAFE(cache->edit_points_selection);
  GPU_VERTBUF_DISCARD_SAFE(cache->edit_points_vflag);
  GPU_INDEXBUF_DISCARD_SAFE(cache->edit_points_indices);
  GPU_VERTBUF_DISCARD_SAFE(cache->edit_points_info);
  GPU_INDEXBUF_DISCARD_SAFE(cache->edit_handles_ibo);

  GPU_VERTBUF_DISCARD_SAFE(cache->edit_line_pos);
  GPU_VERTBUF_DISCARD_SAFE(cache->edit_line_selection);
  GPU_INDEXBUF_DISCARD_SAFE(cache->edit_line_indices);

  cache->is_dirty = true;
}

static GreasePencilBatchCache *grease_pencil_batch_cache_get(GreasePencil &grease_pencil)
{
  BLI_assert(grease_pencil.runtime != nullptr);
  GreasePencilBatchCache *cache = grease_pencil.runtime->batch_cache;
  if (!grease_pencil_batch_cache_valid(grease_pencil)) {
    grease_pencil_batch_cache_clear(grease_pencil);
    return grease_pencil_batch_cache_init(grease_pencil);
  }

  return cache;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Vertex Buffers
 * \{ */

[[maybe_unused]] static bool grease_pencil_batch_cache_is_edit_discarded(
    GreasePencilBatchCache *cache)
{
  return cache->edit_points_pos == nullptr && cache->edit_line_indices == nullptr &&
         cache->edit_points_indices == nullptr && cache->edit_points == nullptr &&
         cache->edit_lines == nullptr;
}

static IndexMask grease_pencil_get_editable_non_nurbs_curves(
    Object &object,
    const bke::greasepencil::Drawing &drawing,
    const int layer_index,
    IndexMaskMemory &memory)
{
  const bke::CurvesGeometry &curves = drawing.strokes();
  const IndexMask editable_strokes = ed::greasepencil::retrieve_editable_strokes(
      object, drawing, layer_index, memory);
  if (!curves.has_curve_with_type(CURVE_TYPE_NURBS)) {
    return editable_strokes;
  }

  const VArray<int8_t> types = curves.curve_types();
  return IndexMask::from_predicate(editable_strokes, memory, [&](const int64_t curve) {
    return types[curve] != CURVE_TYPE_NURBS;
  });
}

static IndexMask grease_pencil_get_visible_non_nurbs_curves(
    Object &object, const bke::greasepencil::Drawing &drawing, IndexMaskMemory &memory)
{
  const bke::CurvesGeometry &curves = drawing.strokes();

  const IndexMask visible_strokes = ed::greasepencil::retrieve_visible_strokes(
      object, drawing, memory);
  if (!curves.has_curve_with_type(CURVE_TYPE_NURBS)) {
    return visible_strokes;
  }

  const VArray<int8_t> types = curves.curve_types();
  return IndexMask::from_predicate(visible_strokes, memory, [&](const int64_t curve) {
    return types[curve] != CURVE_TYPE_NURBS;
  });
}

static void index_buf_add_line_points(const bke::greasepencil::Drawing &drawing,
                                      const IndexMask &curves_mask,
                                      MutableSpan<uint> lines_data,
                                      int *r_drawing_line_index,
                                      int *r_drawing_line_start_offset)
{
  const bke::CurvesGeometry &curves = drawing.strokes();
  const VArraySpan<bool> cyclic(curves.cyclic());
  const Array<int> visible = visible_curves(curves_mask);

  /* Fill line indices. */
  if (!visible.is_empty()) {
    *r_drawing_line_index += bld_draw_grease_pencil_point_indices(
        BLOOD_SPAN(visible),
        BLOOD_SPAN(curves.evaluated_points_by_curve().data()),
        BLOOD_CAST(uint8_t, cyclic),
        true,
        *r_drawing_line_start_offset,
        BLOOD_SPAN(lines_data.drop_front(*r_drawing_line_index)));
  }
  *r_drawing_line_start_offset += curves.evaluated_points_num();
}

static void index_buf_add_points(const bke::greasepencil::Drawing &drawing,
                                 const IndexMask &curves_mask,
                                 MutableSpan<uint> points_data,
                                 int *r_drawing_point_index,
                                 int *r_drawing_start_offset)
{
  const bke::CurvesGeometry &curves = drawing.strokes();
  const Array<int> visible = visible_curves(curves_mask);

  /* Fill point indices. */
  if (!visible.is_empty()) {
    *r_drawing_point_index += bld_draw_grease_pencil_point_indices(
        BLOOD_SPAN(visible),
        BLOOD_SPAN(curves.offsets()),
        nullptr,
        0,
        false,
        *r_drawing_start_offset,
        BLOOD_SPAN(points_data.drop_front(*r_drawing_point_index)));
  }
  *r_drawing_start_offset += curves.points_num();
}

static IndexMask grease_pencil_get_editable_selected_nurbs_curves(
    Object &object,
    const bke::greasepencil::Drawing &drawing,
    int layer_index,
    IndexMaskMemory &memory)
{
  const bke::CurvesGeometry &curves = drawing.strokes();

  if (!curves.has_curve_with_type(CURVE_TYPE_NURBS)) {
    return IndexMask(0);
  }

  const IndexMask selected_editable_strokes =
      ed::greasepencil::retrieve_editable_and_selected_strokes(
          object, drawing, layer_index, memory);

  return bke::curves::indices_for_type(curves.curve_types(),
                                       curves.curve_type_counts(),
                                       CURVE_TYPE_NURBS,
                                       selected_editable_strokes,
                                       memory);
}

static IndexMask grease_pencil_get_visible_nurbs_curves(Object &object,
                                                        const bke::greasepencil::Drawing &drawing,
                                                        int layer_index,
                                                        IndexMaskMemory &memory)
{
  const bke::CurvesGeometry &curves = drawing.strokes();

  if (!curves.has_curve_with_type(CURVE_TYPE_NURBS)) {
    return IndexMask(0);
  }

  const IndexMask selected_editable_strokes = ed::greasepencil::retrieve_editable_strokes(
      object, drawing, layer_index, memory);

  return bke::curves::indices_for_type(curves.curve_types(),
                                       curves.curve_type_counts(),
                                       CURVE_TYPE_NURBS,
                                       selected_editable_strokes,
                                       memory);
}

static void gather_transformed_positions(const Span<float3> src,
                                         const IndexMask &mask,
                                         const float4x4 &transform,
                                         MutableSpan<float3> dst)
{
  mask.foreach_index_optimized<int>(
      [&](const int i, const int pos) { dst[pos] = math::transform_point(transform, src[i]); },
      exec_mode::grain_size(4096));
}
static void grease_pencil_cache_add_nurbs(const bke::greasepencil::Drawing &drawing,
                                          const IndexMask &nurbs_curves,
                                          const VArray<float> &selected_point,
                                          const float4x4 &layer_space_to_object_space,
                                          MutableSpan<float3> edit_line_points,
                                          MutableSpan<float> edit_line_selection,
                                          int *r_drawing_line_start_offset,
                                          int *r_total_line_ids_num)
{
  if (nurbs_curves.is_empty()) {
    return;
  }

  const bke::CurvesGeometry &curves = drawing.strokes();
  const Span<float3> positions = curves.positions();

  IndexMaskMemory memory;
  const IndexMask nurbs_points = bke::curves::curve_to_point_selection(
      curves.points_by_curve(), nurbs_curves, memory);
  const IndexRange eval_slice = IndexRange(*r_drawing_line_start_offset, nurbs_points.size());

  MutableSpan<float3> positions_eval_slice = edit_line_points.slice(eval_slice);

  gather_transformed_positions(
      positions, nurbs_points, layer_space_to_object_space, positions_eval_slice);

  MutableSpan<float> selection_eval_slice = edit_line_selection.slice(eval_slice);

  array_utils::gather(selected_point, nurbs_points, selection_eval_slice);

  /* Add one point for each NURBS point. */
  *r_drawing_line_start_offset += nurbs_points.size();
  *r_total_line_ids_num += nurbs_points.size();

  /* Add one id for the restart after every NURBS. */
  *r_total_line_ids_num += nurbs_curves.size();
}

static void index_buf_add_nurbs_lines(const bke::greasepencil::Drawing &drawing,
                                      const IndexMask &nurbs_curves,
                                      MutableSpan<uint> lines_data,
                                      int *r_drawing_line_index,
                                      int *r_drawing_line_start_offset)
{
  const bke::CurvesGeometry &curves = drawing.strokes();
  const OffsetIndices<int> points_by_curve = curves.points_by_curve();
  if (nurbs_curves.is_empty()) {
    return;
  }

  int line_index = *r_drawing_line_index;

  /* Add all NURBS points. */
  nurbs_curves.foreach_index([&](const int curve_i) {
    const IndexRange points = points_by_curve[curve_i];

    for (const int point : points.index_range()) {
      lines_data[line_index++] = point + *r_drawing_line_start_offset;
    }

    lines_data[line_index++] = gpu::RESTART_INDEX;

    *r_drawing_line_start_offset += points.size();
  });

  *r_drawing_line_index = line_index;
}

static void grease_pencil_weight_batch_ensure(Object &object,
                                              const GreasePencil &grease_pencil,
                                              const Scene &scene)
{
  using namespace blender::bke::greasepencil;

  constexpr float no_active_weight = 666.0f;

  BLI_assert(grease_pencil.runtime != nullptr);
  GreasePencilBatchCache *cache = grease_pencil.runtime->batch_cache;

  if (cache->edit_points_pos != nullptr) {
    return;
  }

  /* Should be discarded together. */
  BLI_assert(grease_pencil_batch_cache_is_edit_discarded(cache));

  /* Get active vertex group. */
  const bDeformGroup *active_defgroup = static_cast<bDeformGroup *>(BLI_findlink(
      &grease_pencil.vertex_group_names, grease_pencil.vertex_group_active_index - 1));
  const char *active_defgroup_name = (active_defgroup == nullptr) ? "" : active_defgroup->name;

  /* Get the visible drawings. */
  const Vector<ed::greasepencil::DrawingInfo> drawings =
      ed::greasepencil::retrieve_visible_drawings(scene, grease_pencil, false);

  const Span<const Layer *> layers = grease_pencil.layers();

  static const GPUVertFormat format_points_pos = GPU_vertformat_from_attribute(
      "pos", gpu::VertAttrType::SFLOAT_32_32_32);

  static const GPUVertFormat format_points_weight = GPU_vertformat_from_attribute(
      "selection", gpu::VertAttrType::SFLOAT_32);

  static const GPUVertFormat format_edit_line_pos = GPU_vertformat_from_attribute(
      "pos", gpu::VertAttrType::SFLOAT_32_32_32);

  static const GPUVertFormat format_edit_line_selection = GPU_vertformat_from_attribute(
      "selection", gpu::VertAttrType::SFLOAT_32);

  GPUUsageType vbo_flag = GPU_USAGE_STATIC | GPU_USAGE_FLAG_BUFFER_TEXTURE_ONLY;
  cache->edit_points_pos = GPU_vertbuf_create_with_format_ex(format_points_pos, vbo_flag);
  cache->edit_points_selection = GPU_vertbuf_create_with_format_ex(format_points_weight, vbo_flag);
  cache->edit_line_pos = GPU_vertbuf_create_with_format_ex(format_edit_line_pos, vbo_flag);
  cache->edit_line_selection = GPU_vertbuf_create_with_format_ex(format_edit_line_selection,
                                                                 vbo_flag);

  int visible_points_num = 0;
  int total_line_ids_num = 0;
  int total_points_num = 0;
  int total_line_points_num = 0;
  for (const ed::greasepencil::DrawingInfo &info : drawings) {
    const Layer &layer = *layers[info.layer_index];
    const bke::CurvesGeometry &curves = info.drawing.strokes();
    total_line_points_num += curves.evaluated_points_num();

    /* Do not show points for locked layers. */
    if (layer.is_locked()) {
      continue;
    }

    total_points_num += curves.points_num();

    IndexMaskMemory memory;
    const IndexMask nurbs_curves = grease_pencil_get_visible_nurbs_curves(
        object, info.drawing, info.layer_index, memory);
    const IndexMask nurbs_points = bke::curves::curve_to_point_selection(
        curves.points_by_curve(), nurbs_curves, memory);

    /* Add one point for each NURBS point. */
    total_line_points_num += nurbs_points.size();
  }

  if (total_points_num == 0) {
    return;
  }

  GPU_vertbuf_data_alloc(*cache->edit_points_pos, total_points_num);
  GPU_vertbuf_data_alloc(*cache->edit_points_selection, total_points_num);
  GPU_vertbuf_data_alloc(*cache->edit_line_pos, total_line_points_num);
  GPU_vertbuf_data_alloc(*cache->edit_line_selection, total_line_points_num);

  MutableSpan<float3> points_pos = cache->edit_points_pos->data<float3>();
  MutableSpan<float> points_weight = cache->edit_points_selection->data<float>();
  MutableSpan<float3> edit_line_points = cache->edit_line_pos->data<float3>();
  MutableSpan<float> edit_line_weight = cache->edit_line_selection->data<float>();

  int drawing_start_offset = 0;
  int drawing_line_start_offset = 0;
  for (const ed::greasepencil::DrawingInfo &info : drawings) {
    const Layer &layer = *layers[info.layer_index];
    const float4x4 layer_space_to_object_space = layer.to_object_space(object);
    const bke::CurvesGeometry &curves = info.drawing.strokes();
    const OffsetIndices<int> points_by_curve_eval = curves.evaluated_points_by_curve();
    const OffsetIndices<int> points_by_curve = curves.points_by_curve();
    const VArray<bool> cyclic = curves.cyclic();
    IndexMaskMemory memory;

    const IndexMask visible_strokes_for_points = ed::greasepencil::retrieve_editable_strokes(
        object, info.drawing, info.layer_index, memory);
    const IndexMask visible_strokes_for_lines = grease_pencil_get_visible_non_nurbs_curves(
        object, info.drawing, memory);

    const IndexRange points(drawing_start_offset, curves.points_num());
    const IndexRange points_eval(drawing_line_start_offset, curves.evaluated_points_num());

    math::transform_points(curves.evaluated_positions(),
                           layer_space_to_object_space,
                           edit_line_points.slice(points_eval));

    drawing_line_start_offset += curves.evaluated_points_num();

    /* Add one id for the restart after every curve. */
    total_line_ids_num += visible_strokes_for_lines.size();
    /* Add one id for every non-cyclic segment. */
    total_line_ids_num += offset_indices::sum_group_sizes(points_by_curve_eval,
                                                          visible_strokes_for_lines);
    /* Add one id for the last segment of every cyclic curve. */
    total_line_ids_num += array_utils::count_booleans(curves.cyclic(), visible_strokes_for_lines);

    /* Get vertex weights of the active vertex group in this drawing. */
    const VArray<float> weights = *curves.attributes().lookup_or_default<float>(
        active_defgroup_name, bke::AttrDomain::Point, no_active_weight);

    MutableSpan<float> line_weights_slice = edit_line_weight.slice(points_eval);

    /* Poly curves evaluated points match the curve points, no need to interpolate. */
    if (curves.is_single_type(CURVE_TYPE_POLY)) {
      array_utils::copy(weights, line_weights_slice);
    }
    else {
      Array<float> weights_array(curves.points_num());
      array_utils::copy(weights, weights_array.as_mutable_span());
      if (curves.has_curve_with_type(CURVE_TYPE_CATMULL_ROM)) {
        /* Interpolated attributes from Catmull Rom can go outside of the original range.
         * So clamp the weight to ensure the range. Interpolate to a separate array first, since
         * the vertex buffer data should not be read. */
        Array<float> weights_eval(line_weights_slice.size());
        curves.interpolate_to_evaluated(weights_array.as_span(), weights_eval.as_mutable_span());
        for (const int point : weights_eval.index_range()) {
          const float weight = weights_eval[point];
          line_weights_slice[point] = weight == no_active_weight ? weight :
                                                                   math::clamp(weight, 0.0f, 1.0f);
        }
      }
      else {
        curves.interpolate_to_evaluated(weights_array.as_span(), line_weights_slice);
      }
    }

    /* Do not show points for locked layers. */
    if (layer.is_locked()) {
      continue;
    }

    math::transform_points(
        curves.positions(), layer_space_to_object_space, points_pos.slice(points));
    MutableSpan<float> weights_slice = points_weight.slice(points);
    array_utils::copy(weights, weights_slice);

    drawing_start_offset += curves.points_num();

    const IndexMask nurbs_curves = grease_pencil_get_visible_nurbs_curves(
        object, info.drawing, info.layer_index, memory);
    grease_pencil_cache_add_nurbs(info.drawing,
                                  nurbs_curves,
                                  weights,
                                  layer_space_to_object_space,
                                  edit_line_points,
                                  edit_line_weight,
                                  &drawing_line_start_offset,
                                  &total_line_ids_num);

    const int drawing_visible_points_num = offset_indices::sum_group_sizes(
        points_by_curve, visible_strokes_for_points);
    visible_points_num += drawing_visible_points_num;
  }

  GPUIndexBufBuilder lines_builder;
  GPU_indexbuf_init_ex(&lines_builder, GPU_PRIM_LINE_STRIP, total_line_ids_num, total_points_num);
  MutableSpan<uint> lines_data = GPU_indexbuf_get_data(&lines_builder);
  int lines_ibo_index = 0;

  GPUIndexBufBuilder points_builder;
  GPU_indexbuf_init(&points_builder, GPU_PRIM_POINTS, visible_points_num, total_points_num);
  MutableSpan<uint> points_data = GPU_indexbuf_get_data(&points_builder);
  int points_ibo_index = 0;

  /* Fill point index buffer with data. */
  drawing_start_offset = 0;
  drawing_line_start_offset = 0;
  for (const ed::greasepencil::DrawingInfo &info : drawings) {
    const Layer &layer = *layers[info.layer_index];
    IndexMaskMemory memory;

    const IndexMask visible_strokes_for_lines = grease_pencil_get_visible_non_nurbs_curves(
        object, info.drawing, memory);
    const IndexMask visible_strokes_for_points = ed::greasepencil::retrieve_editable_strokes(
        object, info.drawing, info.layer_index, memory);

    index_buf_add_line_points(info.drawing,
                              visible_strokes_for_lines,
                              lines_data,
                              &lines_ibo_index,
                              &drawing_line_start_offset);

    /* Do not show points for locked layers. */
    if (layer.is_locked()) {
      continue;
    }

    const IndexMask nurbs_curves = grease_pencil_get_visible_nurbs_curves(
        object, info.drawing, info.layer_index, memory);
    index_buf_add_nurbs_lines(
        info.drawing, nurbs_curves, lines_data, &lines_ibo_index, &drawing_line_start_offset);
    index_buf_add_points(info.drawing,
                         visible_strokes_for_points,
                         points_data,
                         &points_ibo_index,
                         &drawing_start_offset);
  }

  cache->edit_line_indices = GPU_indexbuf_build_ex(&lines_builder, 0, INT_MAX, true);
  cache->edit_points_indices = GPU_indexbuf_build_ex(&points_builder, 0, INT_MAX, false);

  /* Create the batches. */
  cache->edit_points = MEM_new<Batch>(
      __func__,
      GPU_batch_create(GPU_PRIM_POINTS, cache->edit_points_pos, cache->edit_points_indices));
  GPU_batch_vertbuf_add(cache->edit_points->gpu_batch(), cache->edit_points_selection, false);

  cache->edit_lines = MEM_new<Batch>(
      __func__,
      GPU_batch_create(GPU_PRIM_LINE_STRIP, cache->edit_line_pos, cache->edit_line_indices));
  GPU_batch_vertbuf_add(cache->edit_lines->gpu_batch(), cache->edit_line_selection, false);

  /* Allow creation of buffer texture. */
  GPU_vertbuf_use(cache->edit_points_pos);
  GPU_vertbuf_use(cache->edit_points_selection);
  GPU_vertbuf_use(cache->edit_line_pos);
  GPU_vertbuf_use(cache->edit_line_selection);

  cache->is_dirty = false;
}

static void index_buf_add_bezier_handle_lines(const IndexMask bezier_points,
                                              const int all_points,
                                              MutableSpan<uint2> handle_lines,
                                              int *r_drawing_line_index,
                                              const int *r_drawing_line_start_offset)
{
  if (bezier_points.is_empty()) {
    return;
  }

  const int offset = *r_drawing_line_start_offset;
  int line_index = *r_drawing_line_index;

  /* Add all bezier handle lines. */
  bezier_points.foreach_index([&](const int point_i, const int pos) {
    handle_lines[line_index++] = uint2(offset + all_points + pos + bezier_points.size() * 0,
                                       offset + point_i);
    handle_lines[line_index++] = uint2(offset + all_points + pos + bezier_points.size() * 1,
                                       offset + point_i);
  });

  *r_drawing_line_index = line_index;
}

static uint32_t bezier_data_value(int8_t handle_type, bool is_active)
{
  return (handle_type << EDIT_CURVES_HANDLE_TYPES_SHIFT) | EDIT_CURVES_BEZIER_HANDLE |
         (is_active ? EDIT_CURVES_ACTIVE_HANDLE : 0);
}

static void index_buf_add_bezier_line_points(const IndexMask bezier_points,
                                             MutableSpan<uint> points_data,
                                             int *r_drawing_point_index,
                                             int *r_drawing_start_offset)
{
  if (bezier_points.is_empty()) {
    return;
  }

  const int offset = *r_drawing_start_offset;
  int ibo_index = *r_drawing_point_index;

  /* Add all bezier points. */
  for (const int point : IndexRange(bezier_points.size() * 2)) {
    points_data[ibo_index++] = point + offset;
  }

  *r_drawing_point_index = ibo_index;
  *r_drawing_start_offset += bezier_points.size() * 2;
}

/* Still use legacy vflag for GPv3 for now due to common shader defines. */
#define GREASE_PENCIL_EDIT_POINT_SELECTED (1 << 0)
#define GREASE_PENCIL_EDIT_STROKE_SELECTED (1 << 1)
#define GREASE_PENCIL_EDIT_MULTIFRAME (1 << 2)
#define GREASE_PENCIL_EDIT_STROKE_START (1 << 3)
#define GREASE_PENCIL_EDIT_STROKE_END (1 << 4)
#define GREASE_PENCIL_EDIT_POINT_DIMMED (1 << 5)

static void grease_pencil_edit_batch_ensure(Object &object,
                                            const GreasePencil &grease_pencil,
                                            const Scene &scene)
{
  using namespace blender::bke::greasepencil;
  BLI_assert(grease_pencil.runtime != nullptr);
  GreasePencilBatchCache *cache = grease_pencil.runtime->batch_cache;

  if (cache->edit_points_pos != nullptr) {
    return;
  }

  /* Should be discarded together. */
  BLI_assert(grease_pencil_batch_cache_is_edit_discarded(cache));

  /* Get the visible drawings. */
  const Vector<ed::greasepencil::DrawingInfo> drawings =
      ed::greasepencil::retrieve_visible_drawings(scene, grease_pencil, false);

  const Span<const Layer *> layers = grease_pencil.layers();

  static const GPUVertFormat format_edit_points_pos = GPU_vertformat_from_attribute(
      "pos", gpu::VertAttrType::SFLOAT_32_32_32);

  static const GPUVertFormat format_edit_points_rad = GPU_vertformat_from_attribute(
      "rad", gpu::VertAttrType::SFLOAT_32);

  static const GPUVertFormat format_edit_line_pos = GPU_vertformat_from_attribute(
      "pos", gpu::VertAttrType::SFLOAT_32_32_32);

  static const GPUVertFormat format_edit_points_selection = GPU_vertformat_from_attribute(
      "selection", gpu::VertAttrType::SFLOAT_32);

  static const GPUVertFormat format_edit_points_vflag = GPU_vertformat_from_attribute(
      "vflag", gpu::VertAttrType::UINT_32);

  static const GPUVertFormat format_edit_line_selection = GPU_vertformat_from_attribute(
      "selection", gpu::VertAttrType::SFLOAT_32);

  static const GPUVertFormat format_edit_points_info = GPU_vertformat_from_attribute(
      "data", gpu::VertAttrType::UINT_32);

  GPUUsageType vbo_flag = GPU_USAGE_STATIC | GPU_USAGE_FLAG_BUFFER_TEXTURE_ONLY;
  cache->edit_points_pos = GPU_vertbuf_create_with_format_ex(format_edit_points_pos, vbo_flag);
  cache->edit_points_rad = GPU_vertbuf_create_with_format_ex(format_edit_points_rad, vbo_flag);
  cache->edit_points_selection = GPU_vertbuf_create_with_format_ex(format_edit_points_selection,
                                                                   vbo_flag);
  cache->edit_points_vflag = GPU_vertbuf_create_with_format_ex(format_edit_points_vflag, vbo_flag);
  cache->edit_line_pos = GPU_vertbuf_create_with_format_ex(format_edit_line_pos, vbo_flag);
  cache->edit_line_selection = GPU_vertbuf_create_with_format_ex(format_edit_line_selection,
                                                                 vbo_flag);
  cache->edit_points_info = GPU_vertbuf_create_with_format_ex(format_edit_points_info, vbo_flag);

  int total_points_num = 0;
  for (const ed::greasepencil::DrawingInfo &info : drawings) {
    const Layer &layer = *layers[info.layer_index];
    /* Do not show points for locked layers. */
    if (layer.is_locked()) {
      continue;
    }

    const bke::CurvesGeometry &curves = info.drawing.strokes();
    total_points_num += curves.points_num();
  }

  int total_line_points_num = 0;
  for (const ed::greasepencil::DrawingInfo &info : drawings) {
    const bke::CurvesGeometry &curves = info.drawing.strokes();
    total_line_points_num += curves.evaluated_points_num();
  }

  int total_bezier_point_num = 0;
  for (const ed::greasepencil::DrawingInfo &info : drawings) {
    IndexMaskMemory memory;
    const IndexMask bezier_points = ed::greasepencil::retrieve_visible_bezier_handle_points(
        object, info.drawing, info.layer_index, CURVE_HANDLE_ALL, memory);

    total_bezier_point_num += bezier_points.size();
  }

  for (const ed::greasepencil::DrawingInfo &info : drawings) {
    const bke::CurvesGeometry &curves = info.drawing.strokes();

    IndexMaskMemory memory;
    const IndexMask nurbs_curves = grease_pencil_get_editable_selected_nurbs_curves(
        object, info.drawing, info.layer_index, memory);
    const IndexMask nurbs_points = bke::curves::curve_to_point_selection(
        curves.points_by_curve(), nurbs_curves, memory);

    /* Add one point for each NURBS point. */
    total_line_points_num += nurbs_points.size();
  }

  /* Add two for each bezier point, (one left, one right). */
  total_points_num += total_bezier_point_num * 2;

  if (total_points_num == 0) {
    return;
  }

  GPU_vertbuf_data_alloc(*cache->edit_points_pos, total_points_num);
  GPU_vertbuf_data_alloc(*cache->edit_points_rad, total_points_num);
  GPU_vertbuf_data_alloc(*cache->edit_points_selection, total_points_num);
  GPU_vertbuf_data_alloc(*cache->edit_points_vflag, total_points_num);
  GPU_vertbuf_data_alloc(*cache->edit_line_pos, total_line_points_num);
  GPU_vertbuf_data_alloc(*cache->edit_line_selection, total_line_points_num);
  GPU_vertbuf_data_alloc(*cache->edit_points_info, total_points_num);

  MutableSpan<float3> edit_points = cache->edit_points_pos->data<float3>();
  MutableSpan<float> edit_rad = cache->edit_points_rad->data<float>();
  MutableSpan<float> edit_points_selection = cache->edit_points_selection->data<float>();
  MutableSpan<uint32_t> edit_points_vflag = cache->edit_points_vflag->data<uint32_t>();
  MutableSpan<float3> edit_line_points = cache->edit_line_pos->data<float3>();
  MutableSpan<float> edit_line_selection = cache->edit_line_selection->data<float>();
  MutableSpan<uint32_t> edit_points_info = cache->edit_points_info->data<uint32_t>();
  edit_points_selection.fill(0.0f);
  edit_points_vflag.fill(0);
  edit_points_info.fill(0);
  edit_line_selection.fill(0.0f);
  edit_rad.fill(0.0f);

  int visible_points_num = 0;
  int total_line_ids_num = 0;
  int total_bezier_num = 0;
  int drawing_start_offset = 0;
  int drawing_line_start_offset = 0;
  for (const ed::greasepencil::DrawingInfo &info : drawings) {
    const Layer &layer = *layers[info.layer_index];
    const float4x4 layer_space_to_object_space = layer.to_object_space(object);
    const bke::CurvesGeometry &curves = info.drawing.strokes();
    const OffsetIndices<int> points_by_curve_eval = curves.evaluated_points_by_curve();
    const OffsetIndices<int> points_by_curve = curves.points_by_curve();

    const VArraySpan<float> radii = curves.radius();

    IndexMaskMemory memory;
    const IndexMask visible_strokes_for_lines = grease_pencil_get_editable_non_nurbs_curves(
        object, info.drawing, info.layer_index, memory);

    const IndexRange points(drawing_start_offset, curves.points_num());
    const IndexRange points_eval(drawing_line_start_offset, curves.evaluated_points_num());

    if (!layer.is_locked()) {
      math::transform_points(
          curves.positions(), layer_space_to_object_space, edit_points.slice(points));
      edit_rad.slice(points).copy_from(radii);
    }

    math::transform_points(curves.evaluated_positions(),
                           layer_space_to_object_space,
                           edit_line_points.slice(points_eval));

    /* Do not show selection for locked layers. */
    if (!layer.is_locked()) {

      /* Flag the start and end points. */
      for (const int curve_i : curves.curves_range()) {
        const IndexRange sub_points = points_by_curve[curve_i].shift(drawing_start_offset);
        /* Assign rather than combine flags, the vertex buffer data should not be read. */
        if (sub_points.size() == 1) {
          edit_points_vflag[sub_points.first()] = GREASE_PENCIL_EDIT_STROKE_START |
                                                  GREASE_PENCIL_EDIT_STROKE_END;
        }
        else {
          edit_points_vflag[sub_points.first()] = GREASE_PENCIL_EDIT_STROKE_START;
          edit_points_vflag[sub_points.last()] = GREASE_PENCIL_EDIT_STROKE_END;
        }
      }

      const IndexMask selected_editable_points =
          ed::greasepencil::retrieve_editable_and_selected_points(
              object, info.drawing, info.layer_index, memory);

      MutableSpan<float> selection_slice = edit_points_selection.slice(points);
      index_mask::masked_fill(selection_slice, 1.0f, selected_editable_points);

      const IndexMask selected_editable_points_with_bezier =
          ed::greasepencil::retrieve_editable_and_all_selected_points(
              object, info.drawing, info.layer_index, CURVE_HANDLE_ALL, memory);

      MutableSpan<float> line_selection_slice = edit_line_selection.slice(points_eval);

      /* Poly curves evaluated points match the curve points, no need to interpolate. */
      if (curves.is_single_type(CURVE_TYPE_POLY)) {
        index_mask::masked_fill(line_selection_slice, 1.0f, selected_editable_points_with_bezier);
      }
      else {
        Array<float> selected_points(curves.points_num(), 0.0f);
        index_mask::masked_fill(
            selected_points.as_mutable_span(), 1.0f, selected_editable_points_with_bezier);
        curves.interpolate_to_evaluated(selected_points.as_span(), line_selection_slice);
      }
    }

    drawing_line_start_offset += curves.evaluated_points_num();

    /* Add one id for the restart after every curve. */
    total_line_ids_num += visible_strokes_for_lines.size();
    /* Add one id for every non-cyclic segment. */
    total_line_ids_num += offset_indices::sum_group_sizes(points_by_curve_eval,
                                                          visible_strokes_for_lines);
    /* Add one id for the last segment of every cyclic curve. */
    total_line_ids_num += array_utils::count_booleans(curves.cyclic(), visible_strokes_for_lines);

    /* Do not show points for locked layers. */
    if (layer.is_locked()) {
      continue;
    }

    drawing_start_offset += curves.points_num();
    const IndexMask selected_editable_strokes =
        ed::greasepencil::retrieve_editable_and_selected_strokes(
            object, info.drawing, info.layer_index, memory);

    const IndexMask selected_editable_fill_strokes = bke::greasepencil::selected_mask_to_fills(
        selected_editable_strokes, curves, bke::AttrDomain::Curve, memory);

    /* Add one id for every point in a selected curve. */
    visible_points_num += offset_indices::sum_group_sizes(points_by_curve,
                                                          selected_editable_fill_strokes);

    const VArray<float> selected_point = *curves.attributes().lookup_or_default<float>(
        ".selection", bke::AttrDomain::Point, true);

    const IndexMask nurbs_curves = grease_pencil_get_editable_selected_nurbs_curves(
        object, info.drawing, info.layer_index, memory);
    grease_pencil_cache_add_nurbs(info.drawing,
                                  nurbs_curves,
                                  selected_point,
                                  layer_space_to_object_space,
                                  edit_line_points,
                                  edit_line_selection,
                                  &drawing_line_start_offset,
                                  &total_line_ids_num);

    const IndexMask bezier_points = ed::greasepencil::retrieve_visible_bezier_handle_points(
        object, info.drawing, info.layer_index, CURVE_HANDLE_ALL, memory);
    if (bezier_points.is_empty()) {
      continue;
    }

    const IndexRange left_slice = IndexRange(drawing_start_offset, bezier_points.size());
    const IndexRange right_slice = IndexRange(drawing_start_offset + bezier_points.size(),
                                              bezier_points.size());

    MutableSpan<float3> positions_slice_left = edit_points.slice(left_slice);
    MutableSpan<float3> positions_slice_right = edit_points.slice(right_slice);

    MutableSpan<float> radius_slice_left = edit_rad.slice(left_slice);
    MutableSpan<float> radius_slice_right = edit_rad.slice(right_slice);

    if (const std::optional<Span<float3>> handles_left = curves.handle_positions_left()) {
      gather_transformed_positions(
          *handles_left, bezier_points, layer_space_to_object_space, positions_slice_left);
    }
    else {
      positions_slice_left.fill(float3(0.0f));
    }
    if (const std::optional<Span<float3>> handles_right = curves.handle_positions_right()) {
      gather_transformed_positions(
          *handles_right, bezier_points, layer_space_to_object_space, positions_slice_right);
    }
    else {
      positions_slice_right.fill(float3(0.0f));
    }

    const VArray<float> selected_left = *curves.attributes().lookup_or_default<float>(
        ".selection_handle_left", bke::AttrDomain::Point, true);
    const VArray<float> selected_right = *curves.attributes().lookup_or_default<float>(
        ".selection_handle_right", bke::AttrDomain::Point, true);

    MutableSpan<float> selection_slice_left = edit_points_selection.slice(left_slice);
    MutableSpan<float> selection_slice_right = edit_points_selection.slice(right_slice);
    array_utils::gather(selected_left, bezier_points, selection_slice_left);
    array_utils::gather(selected_right, bezier_points, selection_slice_right);

    const VArray<int8_t> types_left = curves.handle_types_left();
    const VArray<int8_t> types_right = curves.handle_types_right();

    bezier_points.foreach_index([&](const int point_i, const int pos) {
      const bool selected = selected_point[point_i] || selected_left[point_i] ||
                            selected_right[point_i];
      edit_points_info.slice(left_slice)[pos] = bezier_data_value(types_left[point_i], selected);
      edit_points_info.slice(right_slice)[pos] = bezier_data_value(types_right[point_i], selected);

      radius_slice_left[pos] = radii[point_i];
      radius_slice_right[pos] = radii[point_i];

      edit_points_info.slice(points)[point_i] = EDIT_CURVES_BEZIER_KNOT;
    });

    /* Add two for each bezier point, (one left, one right). */
    visible_points_num += bezier_points.size() * 2;
    drawing_start_offset += bezier_points.size() * 2;

    total_bezier_num += bezier_points.size();
  }

  GPUIndexBufBuilder lines_builder;
  GPU_indexbuf_init_ex(
      &lines_builder, GPU_PRIM_LINE_STRIP, total_line_ids_num, total_line_points_num);
  MutableSpan<uint> lines_data = GPU_indexbuf_get_data(&lines_builder);
  int lines_ibo_index = 0;

  GPUIndexBufBuilder points_builder;
  GPU_indexbuf_init(&points_builder, GPU_PRIM_POINTS, visible_points_num, total_points_num);
  MutableSpan<uint> points_data = GPU_indexbuf_get_data(&points_builder);
  int points_ibo_index = 0;

  GPUIndexBufBuilder handles_builder;
  GPU_indexbuf_init(&handles_builder, GPU_PRIM_LINES, total_bezier_num * 2, total_points_num);
  MutableSpan<uint2> handle_lines = GPU_indexbuf_get_data(&handles_builder).cast<uint2>();

  int handle_lines_id = 0;
  /* Fill line index and point index buffers with data. */
  drawing_start_offset = 0;
  drawing_line_start_offset = 0;
  for (const ed::greasepencil::DrawingInfo &info : drawings) {
    const Layer *layer = layers[info.layer_index];
    IndexMaskMemory memory;

    const IndexMask visible_strokes_for_lines = grease_pencil_get_editable_non_nurbs_curves(
        object, info.drawing, info.layer_index, memory);

    index_buf_add_line_points(info.drawing,
                              visible_strokes_for_lines,
                              lines_data,
                              &lines_ibo_index,
                              &drawing_line_start_offset);

    if (!layer->is_locked()) {
      const IndexMask bezier_points = ed::greasepencil::retrieve_visible_bezier_handle_points(
          object, info.drawing, info.layer_index, CURVE_HANDLE_ALL, memory);
      const IndexMask selected_editable_strokes =
          ed::greasepencil::retrieve_editable_and_selected_strokes(
              object, info.drawing, info.layer_index, memory);
      const IndexMask nurbs_curves = grease_pencil_get_editable_selected_nurbs_curves(
          object, info.drawing, info.layer_index, memory);
      const IndexMask selected_editable_fill_strokes = bke::greasepencil::selected_mask_to_fills(
          selected_editable_strokes, info.drawing.strokes(), bke::AttrDomain::Curve, memory);

      index_buf_add_nurbs_lines(
          info.drawing, nurbs_curves, lines_data, &lines_ibo_index, &drawing_line_start_offset);
      index_buf_add_bezier_handle_lines(bezier_points,
                                        info.drawing.strokes().points_num(),
                                        handle_lines,
                                        &handle_lines_id,
                                        &drawing_start_offset);
      index_buf_add_points(info.drawing,
                           selected_editable_fill_strokes,
                           points_data,
                           &points_ibo_index,
                           &drawing_start_offset);
      index_buf_add_bezier_line_points(
          bezier_points, points_data, &points_ibo_index, &drawing_start_offset);
    }
  }

  cache->edit_line_indices = GPU_indexbuf_build_ex(&lines_builder, 0, INT_MAX, true);
  cache->edit_points_indices = GPU_indexbuf_build_ex(&points_builder, 0, INT_MAX, false);
  cache->edit_handles_ibo = GPU_indexbuf_build_ex(&handles_builder, 0, INT_MAX, false);

  /* Create the batches */
  cache->edit_points = MEM_new<Batch>(
      __func__,
      GPU_batch_create(GPU_PRIM_POINTS, cache->edit_points_pos, cache->edit_points_indices));
  GPU_batch_vertbuf_add(cache->edit_points->gpu_batch(), cache->edit_points_selection, false);
  GPU_batch_vertbuf_add(cache->edit_points->gpu_batch(), cache->edit_points_vflag, false);
  GPU_batch_vertbuf_add(cache->edit_points->gpu_batch(), cache->edit_points_info, false);

  cache->edit_lines = MEM_new<Batch>(
      __func__,
      GPU_batch_create(GPU_PRIM_LINE_STRIP, cache->edit_line_pos, cache->edit_line_indices));
  GPU_batch_vertbuf_add(cache->edit_lines->gpu_batch(), cache->edit_line_selection, false);

  cache->edit_handles = MEM_new<Batch>(
      __func__, GPU_batch_create(GPU_PRIM_LINES, cache->edit_points_pos, cache->edit_handles_ibo));
  GPU_batch_vertbuf_add(cache->edit_handles->gpu_batch(), cache->edit_points_info, false);
  GPU_batch_vertbuf_add(cache->edit_handles->gpu_batch(), cache->edit_points_rad, false);
  GPU_batch_vertbuf_add(cache->edit_handles->gpu_batch(), cache->edit_points_selection, false);

  /* Allow creation of buffer texture. */
  GPU_vertbuf_use(cache->edit_points_pos);
  GPU_vertbuf_use(cache->edit_line_pos);
  GPU_vertbuf_use(cache->edit_points_selection);
  GPU_vertbuf_use(cache->edit_line_selection);
  GPU_vertbuf_use(cache->edit_points_vflag);
  GPU_vertbuf_use(cache->edit_points_info);

  cache->is_dirty = false;
}

template<typename T>
static VArray<T> attribute_interpolate(const VArray<T> &input, const bke::CurvesGeometry &curves)
{
  if (curves.is_single_type(CURVE_TYPE_POLY)) {
    return input;
  }

  Array<T> out(curves.evaluated_points_num());
  curves.interpolate_to_evaluated(VArraySpan(input), out.as_mutable_span());
  return VArray<T>::from_container(std::move(out));
};

static VArray<float> interpolate_corners(const bke::CurvesGeometry &curves)
{
  const VArray<float> miter_angles = *curves.attributes().lookup_or_default<float>(
      "miter_angle", bke::AttrDomain::Point, GP_STROKE_MITER_ANGLE_ROUND);

  if (curves.is_single_type(CURVE_TYPE_POLY)) {
    return miter_angles;
  }

  if (miter_angles.is_single() &&
      miter_angles.get_internal_single() == GP_STROKE_MITER_ANGLE_ROUND)
  {
    return VArray<float>::from_single(GP_STROKE_MITER_ANGLE_ROUND, curves.evaluated_points_num());
  }

  /* Default all the evaluated points to be round.
   * This is done so that the added points look as smooth as possible. */
  Array<float> eval_corners(curves.evaluated_points_num(), GP_STROKE_MITER_ANGLE_ROUND);

  const BloodValues<int8_t> types(curves.curve_types());
  const BloodValues<float> angles(miter_angles);
  threading::parallel_for(curves.curves_range(), 128, [&](const IndexRange range) {
    bld_draw_grease_pencil_corners(size_t(range.start()),
                                   size_t(range.one_after_last()),
                                   BLOOD_SPAN(types),
                                   BLOOD_SPAN(curves.offsets()),
                                   BLOOD_SPAN(curves.evaluated_points_by_curve().data()),
                                   BLOOD_SPAN(curves.bezier_evaluated_offsets()),
                                   BLOOD_SPAN(angles),
                                   BLOOD_SPAN(eval_corners));
  });
  return VArray<float>::from_container(std::move(eval_corners));
}

/* How the texture coordinate along the stroke is calculated, see
 * `draw_cache_impl_grease_pencil.blood`. */
static int8_t get_placement(const MaterialGPencilStyle &gp_style)
{
  enum { AlongLength = 0, AlongPoints = 1, OnePerPoint = 2, AlongRadii = 3 };
  if (gp_style.mode == GP_MATERIAL_MODE_LINE) {
    return AlongLength;
  }
  switch (gp_style.placement_mode) {
    case GP_MATERIAL_PLACEMENT_COUNT:
      return gp_style.placement_count == 1 ? OnePerPoint : AlongPoints;
    case GP_MATERIAL_PLACEMENT_RADIUS:
      return AlongRadii;
    case GP_MATERIAL_PLACEMENT_DENSITY:
      return AlongLength;
  }
  /* Fallback to single dot per point. */
  return OnePerPoint;
}

static void grease_pencil_geom_batch_ensure(Object &object,
                                            const GreasePencil &grease_pencil,
                                            const Scene &scene)
{
  using namespace blender::bke::greasepencil;
  BLI_assert(grease_pencil.runtime != nullptr);
  GreasePencilBatchCache *cache = grease_pencil.runtime->batch_cache;

  if (cache->vbo != nullptr) {
    return;
  }

  /* Should be discarded together. */
  BLI_assert(cache->vbo == nullptr && cache->ibo == nullptr);
  BLI_assert(cache->geom_batch == nullptr);

  /* Get the visible drawings. */
  const Vector<ed::greasepencil::DrawingInfo> drawings =
      ed::greasepencil::retrieve_visible_drawings(scene, grease_pencil, true);

  /* First, count how many vertices and triangles are needed for the whole object. Also record the
   * offsets into the curves for the vertices. */
  int total_verts_num = 0;
  int total_triangles_num = 0;
  Vector<Array<int>> verts_start_offsets_per_visible_drawing;
  for (const ed::greasepencil::DrawingInfo &info : drawings) {
    const bke::CurvesGeometry &curves = info.drawing.strokes();
    const VArraySpan<bool> cyclic(curves.cyclic());
    IndexMaskMemory memory;
    const IndexMask visible_fills = ed::greasepencil::retrieve_visible_fills(
        object, info.drawing, memory);
    const IndexMask visible_strokes = ed::greasepencil::retrieve_visible_strokes(
        object, info.drawing, memory);
    const std::optional<GroupedSpan<int3>> triangles = info.drawing.triangles();
    const GroupedSpan<float3> intersection_points = info.drawing.intersection_points();

    Array<int> verts_start_offsets(curves.curves_num() + 1, 0);

    int num_drawn_verts = 0;

    total_triangles_num += triangles ?
                               offset_indices::sum_group_sizes(triangles->offsets, visible_fills) :
                               0;

    /* Calculate the vertex offsets for all the visible curves. */
    const Array<int> visible = visible_curves(visible_strokes);
    if (!visible.is_empty()) {
      total_verts_num = bld_draw_grease_pencil_count_verts(
          BLOOD_SPAN(curves.evaluated_points_by_curve().data()),
          BLOOD_CAST(uint8_t, cyclic),
          BLOOD_SPAN(visible),
          total_verts_num,
          BLOOD_SPAN(verts_start_offsets),
          &num_drawn_verts);
    }

    verts_start_offsets.last() = total_verts_num;

    for (const int fill_index : intersection_points.index_range()) {
      const Span<float3> inter_points = intersection_points[fill_index];

      total_verts_num += inter_points.size();
    }

    total_triangles_num += num_drawn_verts * 2;

    verts_start_offsets_per_visible_drawing.append(std::move(verts_start_offsets));
  }

  GPUUsageType vbo_flag = GPU_USAGE_STATIC | GPU_USAGE_FLAG_BUFFER_TEXTURE_ONLY;
  /* Create VBOs. */
  const GPUVertFormat *format = grease_pencil_stroke_format();
  const GPUVertFormat *format_col = grease_pencil_color_format();
  cache->vbo = GPU_vertbuf_create_with_format_ex(*format, vbo_flag);
  cache->vbo_col = GPU_vertbuf_create_with_format_ex(*format_col, vbo_flag);
  /* Add extra space at the end of the buffer because of quad load. */
  GPU_vertbuf_data_alloc(*cache->vbo, total_verts_num + 2);
  GPU_vertbuf_data_alloc(*cache->vbo_col, total_verts_num + 2);

  MutableSpan<GreasePencilStrokeVert> verts = cache->vbo->data<GreasePencilStrokeVert>();
  MutableSpan<GreasePencilColorVert> cols = cache->vbo_col->data<GreasePencilColorVert>();
  /* Create IBO. */
  GPUIndexBufBuilder ibo;
  GPU_indexbuf_init(&ibo, GPU_PRIM_TRIS, total_triangles_num, INT_MAX);
  MutableSpan<uint3> triangle_ibo_data = GPU_indexbuf_get_data(&ibo).cast<uint3>();
  int triangle_ibo_index = 0;

  /* Fill buffers with data. */
  for (const int drawing_i : drawings.index_range()) {
    const ed::greasepencil::DrawingInfo &info = drawings[drawing_i];
    const Layer &layer = grease_pencil.layer(info.layer_index);
    const float4x4 layer_space_to_object_space = layer.to_object_space(object);
    const float4x4 object_space_to_layer_space = math::invert(layer_space_to_object_space);
    const bke::CurvesGeometry &curves = info.drawing.strokes();
    if (curves.evaluated_points_num() == 0) {
      continue;
    }

    const bke::AttributeAccessor attributes = curves.attributes();
    const OffsetIndices<int> points_by_curve = curves.evaluated_points_by_curve();
    const Span<float3> positions = curves.evaluated_positions();
    const VArraySpan<bool> cyclic(curves.cyclic());

    const BloodValues<float> radii = attribute_interpolate<float>(info.drawing.radii(), curves);
    const BloodValues<float> opacities = attribute_interpolate<float>(info.drawing.opacities(),
                                                                      curves);
    const BloodValues<float> rotations = attribute_interpolate<float>(
        *attributes.lookup_or_default<float>("rotation", bke::AttrDomain::Point, 0.0f), curves);
    const BloodValues<ColorGeometry4f> vertex_colors = attribute_interpolate<ColorGeometry4f>(
        *attributes.lookup_or_default<ColorGeometry4f>(
            "vertex_color", bke::AttrDomain::Point, ColorGeometry4f(0.0f, 0.0f, 0.0f, 0.0f)),
        curves);
    const BloodValues<float> miter_angles = interpolate_corners(curves);

    const BloodValues<int8_t> start_caps = *attributes.lookup_or_default<int8_t>(
        "start_cap", bke::AttrDomain::Curve, GP_STROKE_CAP_TYPE_ROUND);
    const BloodValues<int8_t> end_caps = *attributes.lookup_or_default<int8_t>(
        "end_cap", bke::AttrDomain::Curve, 0);
    const BloodValues<float> stroke_softness = *attributes.lookup_or_default<float>(
        "softness", bke::AttrDomain::Curve, 0.0f);
    const BloodValues<float> stroke_point_aspect_ratios = *attributes.lookup_or_default<float>(
        "aspect_ratio", bke::AttrDomain::Curve, 1.0f);
    const BloodValues<ColorGeometry4f> stroke_fill_colors = info.drawing.fill_colors();
    const BloodValues<int> materials = *attributes.lookup_or_default<int>(
        "material_index", bke::AttrDomain::Curve, 0);
    const BloodValues<float> u_translations = *attributes.lookup_or_default<float>(
        "u_translation", bke::AttrDomain::Curve, 0.0f);
    const BloodValues<float> u_scales = *attributes.lookup_or_default<float>(
        "u_scale", bke::AttrDomain::Curve, 1.0f);
    const BloodValues<float> fill_opacities = *attributes.lookup_or_default<float>(
        "fill_opacity", bke::AttrDomain::Curve, 1.0f);
    const BloodValues<int> fill_ids = *attributes.lookup_or_default<int>(
        "fill_id", bke::AttrDomain::Curve, 0);

    const std::optional<GroupedSpan<int3>> triangles = info.drawing.triangles();
    const std::optional<GroupedSpan<int>> fills = info.drawing.fills();
    const GroupedSpan<float3> intersection_points = info.drawing.intersection_points();
    const OffsetIndices<int> intersection_offsets = intersection_points.offsets;
    const Span<float4x2> texture_matrices = info.drawing.texture_matrices();
    const Span<int> verts_start_offsets = verts_start_offsets_per_visible_drawing[drawing_i];
    IndexMaskMemory memory;
    const IndexMask visible_strokes = ed::greasepencil::retrieve_visible_strokes(
        object, info.drawing, memory);

    const Span<float> evaluated_lengths = curves.evaluated_lengths();

    const Array<int> visible = visible_curves(visible_strokes);

    /* What fill each curve belongs to, and the first curve of that. */
    Array<int> curve_fills(fills ? curves.curves_num() : 0);
    Array<int> first_curves(curves.curves_num());
    if (fills) {
      bld_draw_grease_pencil_find_fills(BLOOD_SPAN(fill_ids),
                                        BLOOD_SPAN(fills->offsets.data()),
                                        BLOOD_SPAN(fills->data),
                                        BLOOD_SPAN(curve_fills),
                                        BLOOD_SPAN(first_curves));
    }
    else {
      array_utils::fill_index_range<int>(first_curves);
    }

    Array<int8_t> placements(curves.curves_num());
    for (const int curve_i : visible) {
      const int mat_id = materials.single ? *materials.single : materials.values[curve_i];
      placements[curve_i] = get_placement(*BKE_gpencil_material_settings(&object, mat_id + 1));
    }

    threading::parallel_for(
        visible.index_range(),
        1024,
        [&](const IndexRange range) {
          Array<float4x2> matrices(range.size());
          for (const int i : range.index_range()) {
            matrices[i] = texture_matrices[first_curves[visible[range[i]]]] *
                          object_space_to_layer_space;
          }
          bld_draw_grease_pencil_strokes(
              BLOOD_SPAN(visible.as_span().slice(range)),
              BLOOD_SPAN(points_by_curve.data()),
              BLOOD_CAST(uint8_t, cyclic),
              BLOOD_SPAN(verts_start_offsets),
              BLOOD_SPAN(first_curves),
              reinterpret_cast<const blender_vec3_M4 *>(&layer_space_to_object_space),
              BLOOD_CAST(blender_vec3_V3, positions),
              BLOOD_SPAN(evaluated_lengths),
              BLOOD_SPAN(radii),
              BLOOD_SPAN(opacities),
              BLOOD_SPAN(rotations),
              BLOOD_SPAN(miter_angles),
              BLOOD_CAST(blender_draw_gp_Color, vertex_colors),
              BLOOD_SPAN(start_caps),
              BLOOD_SPAN(end_caps),
              BLOOD_SPAN(stroke_softness),
              BLOOD_SPAN(stroke_point_aspect_ratios),
              BLOOD_SPAN(u_translations),
              BLOOD_SPAN(u_scales),
              BLOOD_SPAN(placements),
              BLOOD_SPAN(materials),
              BLOOD_CAST(blender_draw_gp_Color, stroke_fill_colors),
              BLOOD_SPAN(fill_opacities),
              BLOOD_CAST(blender_draw_gp_TextureMatrix, matrices),
              BLOOD_CAST_MUTABLE(blender_draw_gp_Vert, verts),
              BLOOD_CAST_MUTABLE(blender_draw_gp_ColorVert, cols));
        },
        threading::accumulated_task_sizes([&](const IndexRange range) {
          return offset_indices::sum_group_sizes(points_by_curve, visible_strokes.slice(range));
        }));

    /* Add all of the intersection points at the end. */
    if (fills) {
      for (const int fill_index : intersection_points.index_range()) {
        const Span<float3> inter_points = intersection_points[fill_index];
        if (inter_points.is_empty()) {
          continue;
        }
        const int first_curve = (*fills)[fill_index].first();
        const float4x2 texture_matrix = texture_matrices[first_curve] *
                                        object_space_to_layer_space;
        const IndexRange range(verts_start_offsets.last() +
                                   intersection_offsets[fill_index].start(),
                               inter_points.size());
        const auto value = [&](const auto &values) {
          return values.data()[values.size() == 1 ? 0 : first_curve];
        };
        const ColorGeometry4f fill_color = value(stroke_fill_colors);
        bld_draw_grease_pencil_intersections(
            int(range.start()),
            verts_start_offsets[first_curve],
            value(materials),
            reinterpret_cast<const blender_vec3_M4 *>(&layer_space_to_object_space),
            reinterpret_cast<const blender_draw_gp_TextureMatrix *>(&texture_matrix),
            reinterpret_cast<const blender_draw_gp_Color *>(&fill_color),
            value(fill_opacities),
            BLOOD_CAST(blender_vec3_V3, inter_points),
            BLOOD_CAST_MUTABLE(blender_draw_gp_Vert, verts.slice(range)),
            BLOOD_CAST_MUTABLE(blender_draw_gp_ColorVert, cols.slice(range)));
      }
    }

    /* Fill in IBO in series. */
    const Span<int> fill_offsets = fills ? fills->offsets.data() : Span<int>();
    const Span<int> fill_curves = fills ? fills->data : Span<int>();
    const Span<int> tri_offsets = triangles ? triangles->offsets.data() : Span<int>();
    const Span<int3> tris = triangles ? triangles->data : Span<int3>();
    const Span<int> crossing_offsets = intersection_points.is_empty() ?
                                           Span<int>() :
                                           intersection_offsets.data();
    triangle_ibo_index += bld_draw_grease_pencil_tris(
        BLOOD_SPAN(visible),
        BLOOD_SPAN(points_by_curve.data()),
        BLOOD_CAST(uint8_t, cyclic),
        BLOOD_SPAN(verts_start_offsets),
        BLOOD_SPAN(curve_fills),
        BLOOD_SPAN(first_curves),
        BLOOD_SPAN(fill_offsets),
        BLOOD_SPAN(fill_curves),
        BLOOD_SPAN(tri_offsets),
        BLOOD_CAST(blender_draw_gp_Tri, tris),
        verts_start_offsets.last(),
        BLOOD_SPAN(crossing_offsets),
        BLOOD_CAST_MUTABLE(blender_draw_gp_IndexTri,
                           triangle_ibo_data.drop_front(triangle_ibo_index)));
  }

  /* Mark last 2 verts as invalid. */
  verts[total_verts_num + 0].mat = -1;
  verts[total_verts_num + 1].mat = -1;
  /* Also mark first vert as invalid. */
  verts[0].mat = -1;

  /* Finish the IBO. */
  cache->ibo = GPU_indexbuf_build_ex(&ibo, 0, INT_MAX, false);
  /* Create the batches */
  cache->geom_batch = MEM_new<Batch>(__func__,
                                     GPU_batch_create(GPU_PRIM_TRIS, cache->vbo, cache->ibo));
  /* Allow creation of buffer texture. */
  GPU_vertbuf_use(cache->vbo);
  GPU_vertbuf_use(cache->vbo_col);

  cache->is_dirty = false;
}

static_assert(sizeof(blender_draw_gp_Vert) == sizeof(GreasePencilStrokeVert));
static_assert(offsetof(blender_draw_gp_Vert, material) == offsetof(GreasePencilStrokeVert, mat));
static_assert(offsetof(blender_draw_gp_Vert, uv_fill) ==
              offsetof(GreasePencilStrokeVert, uv_fill));
static_assert(offsetof(blender_draw_gp_Vert, opacity) ==
              offsetof(GreasePencilStrokeVert, opacity));
static_assert(sizeof(blender_draw_gp_ColorVert) == sizeof(GreasePencilColorVert));
static_assert(sizeof(blender_draw_gp_TextureMatrix) == sizeof(float4x2));

static void grease_pencil_wire_batch_ensure(Object &object,
                                            const GreasePencil &grease_pencil,
                                            const Scene &scene)
{
  using namespace blender::bke::greasepencil;

  BLI_assert(grease_pencil.runtime != nullptr);
  GreasePencilBatchCache *cache = grease_pencil.runtime->batch_cache;

  if (cache->lines_batch != nullptr) {
    return;
  }

  grease_pencil_geom_batch_ensure(object, grease_pencil, scene);
  uint32_t max_index = GPU_vertbuf_get_vertex_len(cache->vbo);

  /* Get the visible drawings. */
  const Vector<ed::greasepencil::DrawingInfo> drawings =
      ed::greasepencil::retrieve_visible_drawings(scene, grease_pencil, true);

  Vector<int> index_start_per_curve;
  Vector<bool> cyclic_per_curve;
  Vector<bool> is_onion_per_curve;
  Vector<int> curve_intersections_start_offsets;

  int index_len = 0;
  int curve_inter_offset = 0;
  for (const ed::greasepencil::DrawingInfo &info : drawings) {
    const bke::CurvesGeometry &curves = info.drawing.strokes();
    const OffsetIndices<int> points_by_curve = curves.evaluated_points_by_curve();
    const GroupedSpan<float3> intersection_points = info.drawing.intersection_points();
    const VArray<bool> cyclic = curves.cyclic();
    IndexMaskMemory memory;
    const IndexMask visible_strokes = ed::greasepencil::retrieve_visible_strokes(
        object, info.drawing, memory);

    visible_strokes.foreach_index([&](const int curve_i) {
      const IndexRange points = points_by_curve[curve_i];
      const int point_len = points.size();
      const int point_start = index_len;
      const bool is_cyclic = cyclic[curve_i] && (point_len > 2);
      /* Count the primitive restart. */
      index_len += point_len + (is_cyclic ? 1 : 0) + 1;
      /* Don't draw the onion frames in wireframe mode. */
      index_start_per_curve.append(point_start);
      cyclic_per_curve.append(is_cyclic);
      is_onion_per_curve.append(info.onion_id != 0);
    });

    curve_intersections_start_offsets.append_n_times(curve_inter_offset, visible_strokes.size());
    curve_inter_offset += intersection_points.offsets.total_size();
  }
  index_start_per_curve.append(index_len);

  GPUIndexBufBuilder elb;
  GPU_indexbuf_init_ex(&elb, GPU_PRIM_LINE_STRIP, index_len, max_index);

  MutableSpan<uint32_t> indices = GPU_indexbuf_get_data(&elb);

  threading::parallel_for(cyclic_per_curve.index_range(), 1024, [&](const IndexRange range) {
    bld_draw_grease_pencil_wire_lines(size_t(range.start()),
                                      size_t(range.one_after_last()),
                                      BLOOD_SPAN(index_start_per_curve),
                                      BLOOD_CAST(uint8_t, cyclic_per_curve),
                                      BLOOD_CAST(uint8_t, is_onion_per_curve),
                                      BLOOD_SPAN(curve_intersections_start_offsets),
                                      BLOOD_SPAN(indices));
  });

  gpu::IndexBuf *ibo = GPU_indexbuf_build_ex(&elb, 0, max_index, true);

  cache->lines_batch = MEM_new<Batch>(
      __func__, GPU_batch_create_ex(GPU_PRIM_LINE_STRIP, cache->vbo, ibo, GPU_BATCH_OWNS_INDEX));

  cache->is_dirty = false;
}

/** \} */

void DRW_grease_pencil_batch_cache_dirty_tag(GreasePencil *grease_pencil, int mode)
{
  BLI_assert(grease_pencil->runtime != nullptr);
  GreasePencilBatchCache *cache = grease_pencil->runtime->batch_cache;
  if (cache == nullptr) {
    return;
  }
  switch (mode) {
    case BKE_GREASEPENCIL_BATCH_DIRTY_ALL:
      cache->is_dirty = true;
      break;
    default:
      BLI_assert_unreachable();
  }
}

void DRW_grease_pencil_batch_cache_validate(GreasePencil *grease_pencil)
{
  BLI_assert(grease_pencil->runtime != nullptr);
  if (!grease_pencil_batch_cache_valid(*grease_pencil)) {
    grease_pencil_batch_cache_clear(*grease_pencil);
    grease_pencil_batch_cache_init(*grease_pencil);
  }
}

void DRW_grease_pencil_batch_cache_free(GreasePencil *grease_pencil)
{
  grease_pencil_batch_cache_clear(*grease_pencil);
  MEM_delete(grease_pencil->runtime->batch_cache);
  grease_pencil->runtime->batch_cache = nullptr;
}

Batch *DRW_cache_grease_pencil_get(const Scene *scene, Object *ob)
{
  GreasePencil &grease_pencil = DRW_object_get_data_for_drawing<GreasePencil>(*ob);
  GreasePencilBatchCache *cache = grease_pencil_batch_cache_get(grease_pencil);
  grease_pencil_geom_batch_ensure(*ob, grease_pencil, *scene);

  return cache->geom_batch;
}

Batch *DRW_cache_grease_pencil_edit_points_get(const Scene *scene, Object *ob)
{
  GreasePencil &grease_pencil = DRW_object_get_data_for_drawing<GreasePencil>(*ob);
  GreasePencilBatchCache *cache = grease_pencil_batch_cache_get(grease_pencil);
  grease_pencil_edit_batch_ensure(*ob, grease_pencil, *scene);

  /* Can be `nullptr` when there's no Grease Pencil drawing visible. */
  return cache->edit_points;
}

Batch *DRW_cache_grease_pencil_edit_lines_get(const Scene *scene, Object *ob)
{
  GreasePencil &grease_pencil = DRW_object_get_data_for_drawing<GreasePencil>(*ob);
  GreasePencilBatchCache *cache = grease_pencil_batch_cache_get(grease_pencil);
  grease_pencil_edit_batch_ensure(*ob, grease_pencil, *scene);

  /* Can be `nullptr` when there's no Grease Pencil drawing visible. */
  return cache->edit_lines;
}

Batch *DRW_cache_grease_pencil_edit_handles_get(const Scene *scene, Object *ob)
{
  GreasePencil &grease_pencil = DRW_object_get_data_for_drawing<GreasePencil>(*ob);
  GreasePencilBatchCache *cache = grease_pencil_batch_cache_get(grease_pencil);
  grease_pencil_edit_batch_ensure(*ob, grease_pencil, *scene);

  /* Can be `nullptr` when there's no Grease Pencil drawing visible. */
  return cache->edit_handles;
}

gpu::VertBuf *DRW_cache_grease_pencil_position_buffer_get(const Scene *scene, Object *ob)
{
  GreasePencil &grease_pencil = DRW_object_get_data_for_drawing<GreasePencil>(*ob);
  GreasePencilBatchCache *cache = grease_pencil_batch_cache_get(grease_pencil);
  grease_pencil_geom_batch_ensure(*ob, grease_pencil, *scene);

  return cache->vbo;
}

gpu::VertBuf *DRW_cache_grease_pencil_color_buffer_get(const Scene *scene, Object *ob)
{
  GreasePencil &grease_pencil = DRW_object_get_data_for_drawing<GreasePencil>(*ob);
  GreasePencilBatchCache *cache = grease_pencil_batch_cache_get(grease_pencil);
  grease_pencil_geom_batch_ensure(*ob, grease_pencil, *scene);

  return cache->vbo_col;
}

Batch *DRW_cache_grease_pencil_weight_points_get(const Scene *scene, Object *ob)
{
  GreasePencil &grease_pencil = DRW_object_get_data_for_drawing<GreasePencil>(*ob);
  GreasePencilBatchCache *cache = grease_pencil_batch_cache_get(grease_pencil);
  grease_pencil_weight_batch_ensure(*ob, grease_pencil, *scene);

  /* Can be `nullptr` when there's no Grease Pencil drawing visible. */
  return cache->edit_points;
}

Batch *DRW_cache_grease_pencil_weight_lines_get(const Scene *scene, Object *ob)
{
  GreasePencil &grease_pencil = DRW_object_get_data_for_drawing<GreasePencil>(*ob);
  GreasePencilBatchCache *cache = grease_pencil_batch_cache_get(grease_pencil);
  grease_pencil_weight_batch_ensure(*ob, grease_pencil, *scene);

  /* Can be `nullptr` when there's no Grease Pencil drawing visible. */
  return cache->edit_lines;
}

Batch *DRW_cache_grease_pencil_face_wireframe_get(const Scene *scene, Object *ob)
{
  GreasePencil &grease_pencil = DRW_object_get_data_for_drawing<GreasePencil>(*ob);
  GreasePencilBatchCache *cache = grease_pencil_batch_cache_get(grease_pencil);
  grease_pencil_wire_batch_ensure(*ob, grease_pencil, *scene);

  return cache->lines_batch;
}

}  // namespace blender::draw
