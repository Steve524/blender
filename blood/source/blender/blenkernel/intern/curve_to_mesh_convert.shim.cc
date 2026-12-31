/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `curve_to_mesh_convert.blood`: creating the mesh, copying attributes to it, and the
 * threading. */

#include <limits>
#include <numbers>

#include "BLI_array.hh"
#include "BLI_array_utils.hh"
#include "BLI_bytes_type_common.hh"
#include "BLI_math_matrix.hh"
#include "BLI_task.hh"

#include "BKE_attribute_math.hh"
#include "BKE_curves.hh"
#include "BKE_customdata.hh"
#include "BKE_geometry_set.hh"
#include "BKE_mesh.hh"

#include "BKE_curve_to_mesh.hh"

#include "../../geometry/curve_shim.hh"

namespace blender::bke {

struct CurvesInfo {
  const CurvesGeometry &main;
  const CurvesGeometry &profile;

  /* Make sure these are spans because they are potentially accessed many times. */
  VArraySpan<bool> main_cyclic;
  VArraySpan<bool> profile_cyclic;
};
static CurvesInfo get_curves_info(const CurvesGeometry &main, const CurvesGeometry &profile)
{
  return {main, profile, main.cyclic(), profile.cyclic()};
}

static bool offsets_contain_single_point(const OffsetIndices<int> offsets)
{
  for (const int64_t i : offsets.index_range()) {
    if (offsets[i].size() == 1) {
      return true;
    }
  }
  return false;
}

struct ResultOffsets {
  /** The total number of curve combinations. */
  int total;

  /** Offsets into the result mesh for each combination. */
  Array<int> vert;
  Array<int> edge;
  Array<int> loop;
  Array<int> face;

  /* The indices of the main and profile curves that form each combination. */
  Array<int> main_indices;
  Array<int> profile_indices;

  /** Whether any curve in the profile or curve input has only a single evaluated point. */
  bool any_single_point_main;
  bool any_single_point_profile;
};
static ResultOffsets calculate_result_offsets(const CurvesInfo &info, const bool fill_caps)
{
  ResultOffsets result;
  result.total = info.main.curves_num() * info.profile.curves_num();

  const OffsetIndices<int> main_offsets = info.main.evaluated_points_by_curve();
  const OffsetIndices<int> profile_offsets = info.profile.evaluated_points_by_curve();

  result.vert.reinitialize(result.total + 1);
  result.edge.reinitialize(result.total + 1);
  result.loop.reinitialize(result.total + 1);
  result.face.reinitialize(result.total + 1);
  result.main_indices.reinitialize(result.total);
  result.profile_indices.reinitialize(result.total);
  if (result.total == 0) {
    /* Without curves the offsets are a null pointer with a size of one, which Blood refuses. */
    result.vert.fill(0);
    result.edge.fill(0);
    result.loop.fill(0);
    result.face.fill(0);
    result.any_single_point_main = false;
    result.any_single_point_profile = false;
    return result;
  }
  bld_curve_to_mesh_offsets(BLD_SPAN(main_offsets.data()),
                            BLD_SPAN(profile_offsets.data()),
                            BLD_BOOLS(info.main_cyclic),
                            BLD_BOOLS(info.profile_cyclic),
                            fill_caps,
                            BLD_SPAN(result.vert),
                            BLD_SPAN(result.edge),
                            BLD_SPAN(result.face),
                            BLD_SPAN(result.loop),
                            BLD_SPAN(result.main_indices),
                            BLD_SPAN(result.profile_indices));

  result.any_single_point_main = offsets_contain_single_point(main_offsets);
  result.any_single_point_profile = offsets_contain_single_point(profile_offsets);
  return result;
}

static AttrDomain get_attribute_domain_for_mesh(const AttributeAccessor &mesh_attributes,
                                                const StringRef name)
{
  /* Only use a different domain if it is builtin and must only exist on one domain. */
  if (!mesh_attributes.is_builtin(name)) {
    return AttrDomain::Point;
  }

  std::optional<AttributeMetaData> meta_data = mesh_attributes.lookup_meta_data(name);
  if (!meta_data) {
    return AttrDomain::Point;
  }

  return meta_data->domain;
}

static bool should_add_attribute_to_mesh(const AttributeAccessor &curve_attributes,
                                         const AttributeAccessor &mesh_attributes,
                                         const StringRef name,
                                         const AttributeMetaData &meta_data,
                                         const AttributeFilter &attribute_filter)
{

  if (ELEM(name, "position", ".edge_verts", ".corner_vert", ".corner_edge")) {
    /* These attributes have non-generic evaluation. */
    return false;
  }
  if (name == "custom_normal") {
    /* The custom normal attribute is builtin on both meshes and curves, but has a different
     * meaning and shouldn't be directly propagated. */
    return false;
  }
  /* Don't propagate built-in curves attributes that are not built-in on meshes. */
  if (curve_attributes.is_builtin(name) && !mesh_attributes.is_builtin(name)) {
    return false;
  }
  if (attribute_filter.allow_skip(name)) {
    return false;
  }
  if (meta_data.data_type == AttrType::String) {
    return false;
  }
  return true;
}

static GSpan evaluate_attribute(const GVArray &src,
                                const CurvesGeometry &curves,
                                Vector<std::byte> &buffer)
{
  /* Poly curves evaluated points match the curve points, no need to interpolate. */
  if (curves.is_single_type(CURVE_TYPE_POLY)) {
    if (src.is_span()) {
      return src.get_internal_span();
    }
    buffer.reinitialize(curves.points_num() * src.type().size);
    src.materialize(buffer.data());
    GMutableSpan eval{src.type(), buffer.data(), curves.points_num()};
    return eval;
  }

  if (src.is_span()) {
    buffer.reinitialize(curves.evaluated_points_num() * src.type().size);
    GMutableSpan eval{src.type(), buffer.data(), curves.evaluated_points_num()};
    curves.interpolate_to_evaluated(src.get_internal_span(), eval);
    return eval;
  }
  GVArraySpan src_buffer(src);
  buffer.reinitialize(curves.evaluated_points_num() * src.type().size);
  GMutableSpan eval{src.type(), buffer.data(), curves.evaluated_points_num()};
  curves.interpolate_to_evaluated(src_buffer, eval);
  return eval;
}

/** Information at a specific combination of main and profile curves. */
struct CombinationInfo {
  int i_main;
  int i_profile;

  IndexRange main_points;
  IndexRange profile_points;

  bool main_cyclic;
  bool profile_cyclic;

  int main_segment_num;
  int profile_segment_num;

  IndexRange vert_range;
  IndexRange edge_range;
  IndexRange face_range;
  IndexRange loop_range;
};
template<typename Fn>
static void foreach_curve_combination(const CurvesInfo &info,
                                      const ResultOffsets &offsets,
                                      const Fn &fn)
{
  const OffsetIndices<int> main_offsets = info.main.evaluated_points_by_curve();
  const OffsetIndices<int> profile_offsets = info.profile.evaluated_points_by_curve();
  const OffsetIndices<int> vert_offsets(offsets.vert);
  const OffsetIndices<int> edge_offsets(offsets.edge);
  const OffsetIndices<int> face_offsets(offsets.face);
  const OffsetIndices<int> loop_offsets(offsets.loop);
  threading::parallel_for(IndexRange(offsets.total), 512, [&](IndexRange range) {
    for (const int i : range) {
      const int i_main = offsets.main_indices[i];
      const int i_profile = offsets.profile_indices[i];

      const IndexRange main_points = main_offsets[i_main];
      const IndexRange profile_points = profile_offsets[i_profile];
      if (main_points.is_empty() || profile_points.is_empty()) {
        continue;
      }

      const bool main_cyclic = info.main_cyclic[i_main];
      const bool profile_cyclic = info.profile_cyclic[i_profile];

      /* Pass all information in a struct to avoid repeating arguments in many lambdas.
       * The idea is that inlining `fn` will help avoid accessing unnecessary information,
       * though that may or may not happen in practice. */
      fn(CombinationInfo{i_main,
                         i_profile,
                         main_points,
                         profile_points,
                         main_cyclic,
                         profile_cyclic,
                         curves::segments_num(main_points.size(), main_cyclic),
                         curves::segments_num(profile_points.size(), profile_cyclic),
                         vert_offsets[i],
                         edge_offsets[i],
                         face_offsets[i],
                         loop_offsets[i]});
    }
  });
}

/** Calls `fn` with parts of the combinations, for the functions in Blood. */
template<typename Fn>
static void foreach_part(const ResultOffsets &offsets, const bool fill_caps, const Fn &fn)
{
  threading::parallel_for(IndexRange(offsets.total), 512, [&](const IndexRange range) {
    blender_curve_to_mesh_Part part = {};
    part.start = range.start();
    part.end = range.one_after_last();
    part.fill_caps = fill_caps;
    fn(part, range);
  });
}

/** The arguments that all of these functions have in common. */
#define BLD_CURVES(info) \
  BLD_SPAN((info).main.evaluated_points_by_curve().data()), \
      BLD_SPAN((info).profile.evaluated_points_by_curve().data()), BLD_BOOLS((info).main_cyclic), \
      BLD_BOOLS((info).profile_cyclic)

static MutableSpan<uint8_t> as_bytes(MutableSpan<bool> span)
{
  return span.cast<uint8_t>();
}

static void build_mesh_positions(const CurvesInfo &curves_info,
                                 const ResultOffsets &offsets,
                                 const VArray<float> &scales,
                                 const std::optional<float> miter_scale_limit,
                                 Vector<std::byte> &eval_buffer,
                                 Mesh &mesh)
{
  BLI_assert(!mesh.attributes().contains("position"));
  const Span<float3> profile_positions = curves_info.profile.evaluated_positions();
  const bool ignore_profile_position = profile_positions.size() == 1 &&
                                       math::is_equal(profile_positions.first(), float3(0.0f));
  if (ignore_profile_position) {
    if (mesh.verts_num == curves_info.main.points_num() &&
        /* NURBS can have equal evaluated and positions sizes, but different coords. */
        !curves_info.main.has_curve_with_type(CURVE_TYPE_NURBS))
    {
      const GAttributeReader src = curves_info.main.attributes().lookup("position");
      if (src.sharing_info && src.varray.is_span()) {
        const AttributeInitShared init(src.varray.get_internal_span().data(), *src.sharing_info);
        if (mesh.attributes_for_write().add<float3>("position", AttrDomain::Point, init)) {
          return;
        }
      }
    }
  }
  const Span<float3> main_positions = curves_info.main.evaluated_positions();
  mesh.attributes_for_write().add<float3>("position", AttrDomain::Point, AttributeInitConstruct());
  MutableSpan<float3> positions = mesh.vert_positions_for_write();
  if (ignore_profile_position) {
    array_utils::copy(main_positions, positions);
    return;
  }
  const Span<float3> tangents = curves_info.main.evaluated_tangents();
  const Span<float3> normals = curves_info.main.evaluated_normals();
  Span<float> eval_scales;
  if (!scales.is_empty() && scales.get_if_single() != 1.0f) {
    eval_scales = evaluate_attribute(scales, curves_info.main, eval_buffer).typed<float>();
  }
  foreach_part(
      offsets, false, [&](const blender_curve_to_mesh_Part &part, const IndexRange range) {
        MutableSpan<float3> result = positions.slice(OffsetIndices<int>(offsets.vert)[range]);
        bld_curve_to_mesh_positions(&part,
                                    BLD_CURVES(curves_info),
                                    BLD_FLOAT3(main_positions),
                                    BLD_FLOAT3(tangents),
                                    BLD_FLOAT3(normals),
                                    BLD_SPAN(eval_scales),
                                    BLD_FLOAT3(profile_positions),
                                    miter_scale_limit.value_or(0.0f),
                                    BLD_FLOAT3_MUT(result));
      });
}

template<typename T>
static void copy_main_point_data_to_mesh_verts(const Span<T> src,
                                               const int profile_point_num,
                                               MutableSpan<T> dst)
{
  for (const int i_ring : src.index_range()) {
    const int ring_vert_start = i_ring * profile_point_num;
    dst.slice(ring_vert_start, profile_point_num).fill(src[i_ring]);
  }
}

template<typename T>
static void copy_main_point_data_to_mesh_edges(const Span<T> src,
                                               const int profile_point_num,
                                               const int main_segment_num,
                                               const int profile_segment_num,
                                               MutableSpan<T> dst)
{
  const int edges_start = profile_point_num * main_segment_num;
  for (const int i_ring : src.index_range()) {
    const int ring_edge_start = edges_start + profile_segment_num * i_ring;
    dst.slice(ring_edge_start, profile_segment_num).fill(src[i_ring]);
  }
}

template<typename T>
static void copy_main_point_data_to_mesh_faces(const Span<T> src,
                                               const int main_segment_num,
                                               const int profile_segment_num,
                                               MutableSpan<T> dst)
{
  for (const int i_ring : IndexRange(main_segment_num)) {
    const int ring_face_start = profile_segment_num * i_ring;
    dst.slice(ring_face_start, profile_segment_num).fill(src[i_ring]);
  }
}

static bool try_sharing_point_data(const CurvesGeometry &main,
                                   const StringRef name,
                                   const GAttributeReader &src,
                                   MutableAttributeAccessor mesh_attributes)
{
  if (mesh_attributes.domain_size(AttrDomain::Point) != main.points_num()) {
    return false;
  }
  if (!src.sharing_info || !src.varray.is_span()) {
    return false;
  }
  return mesh_attributes.add(
      name,
      AttrDomain::Point,
      bke::cpp_type_to_attribute_type(src.varray.type()),
      AttributeInitShared(src.varray.get_internal_span().data(), *src.sharing_info));
}

static bool try_direct_evaluate_point_data(const CurvesGeometry &main,
                                           const GAttributeReader &src,
                                           GMutableSpan dst)
{
  if (dst.size() != main.evaluated_points_num()) {
    return false;
  }
  if (!src.varray.is_span()) {
    return false;
  }
  main.interpolate_to_evaluated(src.varray.get_internal_span(), dst);
  return true;
}

static void copy_main_point_domain_attribute_to_mesh(const CurvesInfo &curves_info,
                                                     const StringRef name,
                                                     const ResultOffsets &offsets,
                                                     const AttrDomain dst_domain,
                                                     const GAttributeReader &src_attribute,
                                                     Vector<std::byte> &eval_buffer,
                                                     MutableAttributeAccessor mesh_attributes)
{
  if (dst_domain == AttrDomain::Point) {
    if (try_sharing_point_data(curves_info.main, name, src_attribute, mesh_attributes)) {
      return;
    }
  }
  GSpanAttributeWriter dst_attribute = mesh_attributes.lookup_or_add_for_write_only_span(
      name, dst_domain, bke::cpp_type_to_attribute_type(src_attribute.varray.type()));
  if (!dst_attribute) {
    return;
  }
  if (dst_domain == AttrDomain::Point) {
    if (try_direct_evaluate_point_data(curves_info.main, src_attribute, dst_attribute.span)) {
      dst_attribute.finish();
      return;
    }
  }
  const GSpan src_all = evaluate_attribute(*src_attribute, curves_info.main, eval_buffer);
  attribute_math::to_static_bytes_type(src_attribute.varray.type(), [&]<typename T>() {
    const Span<T> src = bytes_type::typed<T>(src_all);
    MutableSpan<T> dst = bytes_type::typed<T>(dst_attribute.span);
    switch (dst_domain) {
      case AttrDomain::Point:
        foreach_curve_combination(curves_info, offsets, [&](const CombinationInfo &info) {
          copy_main_point_data_to_mesh_verts(
              src.slice(info.main_points), info.profile_points.size(), dst.slice(info.vert_range));
        });
        break;
      case AttrDomain::Edge:
        foreach_curve_combination(curves_info, offsets, [&](const CombinationInfo &info) {
          copy_main_point_data_to_mesh_edges(src.slice(info.main_points),
                                             info.profile_points.size(),
                                             info.main_segment_num,
                                             info.profile_segment_num,
                                             dst.slice(info.edge_range));
        });
        break;
      case AttrDomain::Face:
        foreach_curve_combination(curves_info, offsets, [&](const CombinationInfo &info) {
          copy_main_point_data_to_mesh_faces(src.slice(info.main_points),
                                             info.main_segment_num,
                                             info.profile_segment_num,
                                             dst.slice(info.face_range));
        });
        break;
      case AttrDomain::Corner:
        /* Unsupported for now, since there are no builtin attributes to convert into. */
        break;
      default:
        BLI_assert_unreachable();
        break;
    }
  });
  dst_attribute.finish();
}

template<typename T>
static void copy_profile_point_data_to_mesh_verts(const Span<T> src,
                                                  const int main_point_num,
                                                  MutableSpan<T> dst)
{
  for (const int i_ring : IndexRange(main_point_num)) {
    const int profile_vert_start = i_ring * src.size();
    for (const int i_profile : src.index_range()) {
      dst[profile_vert_start + i_profile] = src[i_profile];
    }
  }
}

template<typename T>
static void copy_profile_point_data_to_mesh_edges(const Span<T> src,
                                                  const int main_segment_num,
                                                  MutableSpan<T> dst)
{
  for (const int i_profile : src.index_range()) {
    const int profile_edge_offset = i_profile * main_segment_num;
    dst.slice(profile_edge_offset, main_segment_num).fill(src[i_profile]);
  }
}

template<typename T>
static void copy_profile_point_data_to_mesh_faces(const Span<T> src,
                                                  const int main_segment_num,
                                                  const int profile_segment_num,
                                                  MutableSpan<T> dst)
{
  for (const int i_ring : IndexRange(main_segment_num)) {
    const int profile_face_start = i_ring * profile_segment_num;
    for (const int i_profile : IndexRange(profile_segment_num)) {
      dst[profile_face_start + i_profile] = src[i_profile];
    }
  }
}

static void copy_profile_point_domain_attribute_to_mesh(const CurvesInfo &curves_info,
                                                        const ResultOffsets &offsets,
                                                        const AttrDomain dst_domain,
                                                        const GSpan src_all,
                                                        GMutableSpan dst_all)
{
  attribute_math::to_static_bytes_type(src_all.type(), [&]<typename T>() {
    const Span<T> src = bytes_type::typed<T>(src_all);
    MutableSpan<T> dst = bytes_type::typed<T>(dst_all);
    switch (dst_domain) {
      case AttrDomain::Point:
        foreach_curve_combination(curves_info, offsets, [&](const CombinationInfo &info) {
          copy_profile_point_data_to_mesh_verts(
              src.slice(info.profile_points), info.main_points.size(), dst.slice(info.vert_range));
        });
        break;
      case AttrDomain::Edge:
        foreach_curve_combination(curves_info, offsets, [&](const CombinationInfo &info) {
          copy_profile_point_data_to_mesh_edges(
              src.slice(info.profile_points), info.main_segment_num, dst.slice(info.edge_range));
        });
        break;
      case AttrDomain::Face:
        foreach_curve_combination(curves_info, offsets, [&](const CombinationInfo &info) {
          copy_profile_point_data_to_mesh_faces(src.slice(info.profile_points),
                                                info.main_segment_num,
                                                info.profile_segment_num,
                                                dst.slice(info.face_range));
        });
        break;
      case AttrDomain::Corner:
        /* Unsupported for now, since there are no builtin attributes to convert into. */
        break;
      default:
        BLI_assert_unreachable();
        break;
    }
  });
}

template<typename T>
static void copy_indices_to_offset_ranges(const Span<T> src,
                                          const Span<int> curve_indices,
                                          const OffsetIndices<int> mesh_offsets,
                                          MutableSpan<T> dst)
{
  threading::parallel_for(curve_indices.index_range(), 512, [&](IndexRange range) {
    for (const int i : range) {
      dst.slice(mesh_offsets[i]).fill(src[curve_indices[i]]);
    }
  });
}

static void copy_curve_domain_attribute_to_mesh(const ResultOffsets &mesh_offsets,
                                                const Span<int> curve_indices,
                                                const AttrDomain dst_domain,
                                                const GVArray &src,
                                                GMutableSpan dst)
{
  Span<int> offsets;
  switch (dst_domain) {
    case AttrDomain::Point:
      offsets = mesh_offsets.vert;
      break;
    case AttrDomain::Edge:
      offsets = mesh_offsets.edge;
      break;
    case AttrDomain::Face:
      offsets = mesh_offsets.face;
      break;
    case AttrDomain::Corner:
      offsets = mesh_offsets.loop;
      break;
    default:
      BLI_assert_unreachable();
      return;
  }
  const GVArraySpan src_span(src);
  attribute_math::to_static_bytes_type(src.type(), [&]<typename T>() {
    copy_indices_to_offset_ranges(
        bytes_type::typed<T>(src_span), curve_indices, offsets, bytes_type::typed<T>(dst));
  });
}

static void write_sharp_bezier_edges(const CurvesInfo &curves_info,
                                     const ResultOffsets &offsets,
                                     MutableAttributeAccessor mesh_attributes,
                                     SpanAttributeWriter<bool> &sharp_edges)
{
  const CurvesGeometry &profile = curves_info.profile;
  if (!profile.has_curve_with_type(CURVE_TYPE_BEZIER)) {
    return;
  }
  const VArraySpan<int8_t> handle_types_left{profile.handle_types_left()};
  const VArraySpan<int8_t> handle_types_right{profile.handle_types_right()};
  if (!handle_types_left.contains(BEZIER_HANDLE_VECTOR) &&
      !handle_types_right.contains(BEZIER_HANDLE_VECTOR))
  {
    return;
  }

  sharp_edges = mesh_attributes.ensure_for_write_span<bool>("sharp_edge", AttrDomain::Edge);

  const OffsetIndices profile_points_by_curve = profile.points_by_curve();
  const VArraySpan<int8_t> types = profile.curve_types();
  const Span<int> bezier_offsets = profile.bezier_evaluated_offsets();
  foreach_part(
      offsets, false, [&](const blender_curve_to_mesh_Part &part, const IndexRange range) {
        /* As upstream, this can also mark the first edge after the ones of a combination, see
         * `curve_to_mesh_convert.blood`. That edge can belong to another thread, but no thread
         * writes anything else than true here. */
        const IndexRange edges = OffsetIndices<int>(offsets.edge)[range];
        MutableSpan<bool> result = sharp_edges.span.drop_front(edges.start())
                                       .take_front(edges.size() + 1);
        bld_curve_to_mesh_sharp_corners(&part,
                                        BLD_CURVES(curves_info),
                                        BLD_SPAN(offsets.edge),
                                        BLD_SPAN(types),
                                        BLD_SPAN(profile_points_by_curve.data()),
                                        BLD_SPAN(bezier_offsets),
                                        BLD_SPAN(handle_types_left),
                                        BLD_SPAN(handle_types_right),
                                        BLD_SPAN(as_bytes(result)));
      });
}

Mesh *curve_to_mesh_sweep(const CurvesGeometry &main,
                          const CurvesGeometry &profile,
                          const VArray<float> &scales,
                          const bool fill_caps,
                          const std::optional<float> miter_limit_angle,
                          const AttributeFilter &attribute_filter)
{
  /* Convert the limit turn angle to the maximum allowed miter scale factor (`1 / cos(angle / 2)`).
   * At or past a 180 degree turn there is effectively no clamp. */
  const std::optional<float> miter_scale_limit = [&]() -> std::optional<float> {
    if (!miter_limit_angle) {
      return std::nullopt;
    }
    return *miter_limit_angle >= std::numbers::pi_v<float> ?
               std::numeric_limits<float>::max() :
               1.0f / math::cos(*miter_limit_angle / 2.0f);
  }();

  const CurvesInfo curves_info = get_curves_info(main, profile);

  const ResultOffsets offsets = calculate_result_offsets(curves_info, fill_caps);
  if (offsets.vert.last() == 0) {
    return nullptr;
  }

  /* Add the position attribute later so it can be shared in some cases. */
  Mesh *mesh = BKE_mesh_new_nomain(
      0, offsets.edge.last(), offsets.face.last(), offsets.loop.last());
  mesh->attribute_storage.wrap().remove("position");
  mesh->verts_num = offsets.vert.last();

  MutableSpan<int2> edges = mesh->edges_for_write();
  MutableSpan<int> face_offsets = mesh->face_offsets_for_write();
  MutableSpan<int> corner_verts = mesh->corner_verts_for_write();
  MutableSpan<int> corner_edges = mesh->corner_edges_for_write();
  MutableAttributeAccessor mesh_attributes = mesh->attributes_for_write();

  foreach_part(
      offsets, fill_caps, [&](const blender_curve_to_mesh_Part &part, const IndexRange range) {
        const IndexRange edge_range = OffsetIndices<int>(offsets.edge)[range];
        const IndexRange face_range = OffsetIndices<int>(offsets.face)[range];
        const IndexRange loop_range = OffsetIndices<int>(offsets.loop)[range];
        bld_curve_to_mesh_topology(
            &part,
            BLD_CURVES(curves_info),
            BLD_SPAN(offsets.vert),
            BLD_SPAN(offsets.edge),
            BLD_SPAN(offsets.face),
            BLD_SPAN(offsets.loop),
            reinterpret_cast<int (*)[2]>(edges.slice(edge_range).data()),
            edge_range.size(),
            BLD_SPAN(corner_verts.slice(loop_range)),
            BLD_SPAN(corner_edges.slice(loop_range)),
            /* Without faces there are no offsets. */
            BLD_SPAN(face_range.is_empty() ? MutableSpan<int>() : face_offsets.slice(face_range)));
      });

  if (fill_caps) {
    /* TODO: This is used to keep the tests passing after refactoring mesh shade smooth flags. It
     * can be removed if the tests are updated and the final shading results will be the same. */
    SpanAttributeWriter<bool> sharp_faces = mesh_attributes.ensure_for_write_span<bool>(
        "sharp_face", AttrDomain::Face);
    foreach_part(
        offsets, true, [&](const blender_curve_to_mesh_Part &part, const IndexRange range) {
          MutableSpan<bool> result = sharp_faces.span.slice(
              OffsetIndices<int>(offsets.face)[range]);
          bld_curve_to_mesh_sharp_caps(&part,
                                       BLD_CURVES(curves_info),
                                       BLD_SPAN(offsets.face),
                                       BLD_SPAN(as_bytes(result)));
        });
    sharp_faces.finish();
  }

  Vector<std::byte> eval_buffer;

  build_mesh_positions(curves_info, offsets, scales, miter_scale_limit, eval_buffer, *mesh);

  mesh->tag_overlapping_none();
  if (!offsets.any_single_point_main) {
    /* If there are no single point curves, every combination will have at least loose edges. */
    mesh->tag_loose_verts_none();
    if (!offsets.any_single_point_profile) {
      /* If there are no single point profiles, every combination will have faces. */
      mesh->tag_loose_edges_none();
    }
  }

  SpanAttributeWriter<bool> sharp_edges;
  write_sharp_bezier_edges(curves_info, offsets, mesh_attributes, sharp_edges);
  if (fill_caps) {
    if (!sharp_edges) {
      sharp_edges = mesh_attributes.ensure_for_write_span<bool>("sharp_edge", AttrDomain::Edge);
    }
    foreach_part(
        offsets, true, [&](const blender_curve_to_mesh_Part &part, const IndexRange range) {
          MutableSpan<bool> result = sharp_edges.span.slice(
              OffsetIndices<int>(offsets.edge)[range]);
          bld_curve_to_mesh_sharp_ends(&part,
                                       BLD_CURVES(curves_info),
                                       BLD_SPAN(offsets.edge),
                                       BLD_SPAN(as_bytes(result)));
        });
  }
  sharp_edges.finish();

  const AttributeAccessor main_attributes = main.attributes();
  main_attributes.foreach_attribute([&](const AttributeIter &iter) {
    if (!should_add_attribute_to_mesh(main_attributes,
                                      mesh_attributes,
                                      iter.name,
                                      {iter.domain, iter.data_type},
                                      attribute_filter))
    {
      return;
    }

    const AttrDomain src_domain = iter.domain;
    const AttrType type = iter.data_type;
    const GAttributeReader src = iter.get();
    const AttrDomain dst_domain = get_attribute_domain_for_mesh(mesh_attributes, iter.name);
    const CommonVArrayInfo info = src.varray.common_info();
    if (info.type == CommonVArrayInfo::Type::Single) {
      const GPointer value(src.varray.type(), info.data);
      if (mesh_attributes.add(iter.name, dst_domain, type, bke::AttributeInitValue(value))) {
        return;
      }
    }

    if (src_domain == AttrDomain::Point) {
      copy_main_point_domain_attribute_to_mesh(
          curves_info, iter.name, offsets, dst_domain, src, eval_buffer, mesh_attributes);
    }
    else if (src_domain == AttrDomain::Curve) {
      GSpanAttributeWriter dst = mesh_attributes.lookup_or_add_for_write_only_span(
          iter.name, dst_domain, type);
      if (dst) {
        copy_curve_domain_attribute_to_mesh(
            offsets, offsets.main_indices, dst_domain, *src, dst.span);
      }
      dst.finish();
    }
  });

  const AttributeAccessor profile_attributes = profile.attributes();
  profile_attributes.foreach_attribute([&](const AttributeIter &iter) {
    if (main_attributes.contains(iter.name)) {
      return;
    }
    if (!should_add_attribute_to_mesh(profile_attributes,
                                      mesh_attributes,
                                      iter.name,
                                      {iter.domain, iter.data_type},
                                      attribute_filter))
    {
      return;
    }
    const AttrDomain src_domain = iter.domain;
    const AttrType type = iter.data_type;
    const GVArray src = *iter.get();
    const AttrDomain dst_domain = get_attribute_domain_for_mesh(mesh_attributes, iter.name);
    const CommonVArrayInfo info = src.common_info();
    if (info.type == CommonVArrayInfo::Type::Single) {
      const GPointer value(src.type(), info.data);
      if (mesh_attributes.add(iter.name, dst_domain, type, bke::AttributeInitValue(value))) {
        return;
      }
    }

    GSpanAttributeWriter dst = mesh_attributes.lookup_or_add_for_write_only_span(
        iter.name, dst_domain, type);
    if (!dst) {
      return;
    }

    if (src_domain == AttrDomain::Point) {
      copy_profile_point_domain_attribute_to_mesh(curves_info,
                                                  offsets,
                                                  dst_domain,
                                                  evaluate_attribute(src, profile, eval_buffer),
                                                  dst.span);
    }
    else if (src_domain == AttrDomain::Curve) {
      copy_curve_domain_attribute_to_mesh(
          offsets, offsets.profile_indices, dst_domain, src, dst.span);
    }

    dst.finish();
  });

  return mesh;
}

static CurvesGeometry get_curve_single_vert()
{
  CurvesGeometry curves(1, 1);
  curves.offsets_for_write().last() = 1;
  curves.positions_for_write().fill(float3(0.0f));
  curves.fill_curve_types(CURVE_TYPE_POLY);

  return curves;
}

Mesh *curve_to_wire_mesh(const CurvesGeometry &curve, const AttributeFilter &attribute_filter)
{
  static const CurvesGeometry vert_curve = get_curve_single_vert();
  return curve_to_mesh_sweep(curve, vert_curve, {}, false, std::nullopt, attribute_filter);
}

}  // namespace blender::bke
