/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `interpolate_curves.blood`: finding and creating attributes, evaluating them on
 * curves, attributes that aren't made of floats, and the threading. */

#include "BLI_math_quaternion.hh"

#include "BKE_anonymous_attribute_id.hh"
#include "BKE_attribute_math.hh"
#include "BKE_curves.hh"

#include "BLI_array_utils.hh"
#include "BLI_assert.hh"
#include "BLI_length_parameterize.hh"
#include "BLI_offset_indices.hh"
#include "BLI_task.hh"

#include "GEO_interpolate_curves.hh"
#include "GEO_resample_curves.hh"

#include "../curve_shim.hh"

namespace blender::geometry {

using bke::CurvesGeometry;

static void sample_curve_padded(const Span<float3> positions,
                                const bool cyclic,
                                const bool reverse,
                                MutableSpan<int> r_indices,
                                MutableSpan<float> r_factors)
{
  BLI_assert(r_indices.size() == r_factors.size());
  bld_interpolate_curves_sample_padded(
      BLD_FLOAT3(positions), cyclic, reverse, BLD_SPAN(r_indices), BLD_SPAN(r_factors));
}

void sample_curve_padded(const Span<float3> positions,
                         const bool cyclic,
                         MutableSpan<int> r_indices,
                         MutableSpan<float> r_factors)
{
  sample_curve_padded(positions, cyclic, false, r_indices, r_factors);
}

void sample_curve_padded(const bke::CurvesGeometry &curves,
                         const int curve_index,
                         const bool cyclic,
                         const bool reverse,
                         MutableSpan<int> r_indices,
                         MutableSpan<float> r_factors)
{
  BLI_assert(curves.curves_range().contains(curve_index));
  const IndexRange points = curves.points_by_curve()[curve_index];
  sample_curve_padded(curves.positions().slice(points), cyclic, reverse, r_indices, r_factors);
}

/**
 * Return true if the attribute should be copied/interpolated to the result curves.
 * Don't output attributes that correspond to curve types that have no curves in the result.
 */
static bool interpolate_attribute_to_curves(const StringRef name,
                                            const std::array<int, CURVE_TYPES_NUM> &type_counts)
{
  if (bke::attribute_name_is_anonymous(name)) {
    return true;
  }
  /* Bezier handles and types are interpolated manually. */
  if (ELEM(name, "handle_type_left", "handle_type_right", "handle_left", "handle_right")) {
    return false;
  }
  if (ELEM(name, "nurbs_weight")) {
    return type_counts[CURVE_TYPE_NURBS] != 0;
  }
  return true;
}

/**
 * Return true if the attribute should be copied to poly curves.
 */
static bool interpolate_attribute_to_poly_curve(const StringRef name)
{
  static const Set<StringRef> no_interpolation{{
      "handle_type_left",
      "handle_type_right",
      "handle_right",
      "handle_left",
      "nurbs_weight",
  }};
  return !no_interpolation.contains(name);
}

struct AttributesForInterpolation {
  Vector<GVArraySpan> src_from;
  Vector<GVArraySpan> src_to;

  Vector<bke::GSpanAttributeWriter> dst;
};

/**
 * Retrieve spans from source and result attributes.
 */
static AttributesForInterpolation retrieve_attribute_spans(const Span<StringRef> names,
                                                           const CurvesGeometry &src_from_curves,
                                                           const CurvesGeometry &src_to_curves,
                                                           const bke::AttrDomain domain,
                                                           CurvesGeometry &dst_curves)
{
  AttributesForInterpolation result;

  const bke::AttributeAccessor src_from_attributes = src_from_curves.attributes();
  const bke::AttributeAccessor src_to_attributes = src_to_curves.attributes();
  bke::MutableAttributeAccessor dst_attributes = dst_curves.attributes_for_write();
  for (const int i : names.index_range()) {
    bke::AttrType data_type;

    const GVArray src_from_attribute = *src_from_attributes.lookup(names[i], domain);
    if (src_from_attribute) {
      data_type = bke::cpp_type_to_attribute_type(src_from_attribute.type());

      const GVArray src_to_attribute = *src_to_attributes.lookup(names[i], domain, data_type);

      result.src_from.append(src_from_attribute);
      result.src_to.append(src_to_attribute ? src_to_attribute : GVArraySpan{});
    }
    else {
      const GVArray src_to_attribute = *src_to_attributes.lookup(names[i], domain);
      /* Attribute should exist on at least one of the geometries. */
      BLI_assert(src_to_attribute);

      data_type = bke::cpp_type_to_attribute_type(src_to_attribute.type());

      result.src_from.append(GVArraySpan{});
      result.src_to.append(src_to_attribute);
    }

    /* Append even on failure, writers must stay aligned with the source arrays. */
    result.dst.append(dst_attributes.lookup_or_add_for_write_span(names[i], domain, data_type));
  }

  return result;
}

/**
 * Gather a set of all generic attribute IDs to copy to the result curves.
 */
static AttributesForInterpolation gather_point_attributes_to_interpolate(
    const CurvesGeometry &from_curves, const CurvesGeometry &to_curves, CurvesGeometry &dst_curves)
{
  VectorSet<StringRef> names;
  auto add_attribute = [&](const bke::AttributeIter &iter) {
    if (iter.domain != bke::AttrDomain::Point) {
      return;
    }
    if (iter.data_type == bke::AttrType::String) {
      return;
    }
    if (!interpolate_attribute_to_curves(iter.name, dst_curves.curve_type_counts())) {
      return;
    }
    if (!interpolate_attribute_to_poly_curve(iter.name)) {
      return;
    }
    /* Position is handled differently since it has non-generic interpolation for Bezier
     * curves and because the evaluated positions are cached for each evaluated point. */
    if (iter.name == "position") {
      return;
    }

    names.add(iter.name);
  };

  from_curves.attributes().foreach_attribute(add_attribute);
  to_curves.attributes().foreach_attribute(add_attribute);

  return retrieve_attribute_spans(
      names, from_curves, to_curves, bke::AttrDomain::Point, dst_curves);
}

/**
 * Gather a set of all generic attribute IDs to copy to the result curves.
 */
static AttributesForInterpolation gather_curve_attributes_to_interpolate(
    const CurvesGeometry &from_curves, const CurvesGeometry &to_curves, CurvesGeometry &dst_curves)
{
  VectorSet<StringRef> names;
  auto add_attribute = [&](const bke::AttributeIter &iter) {
    if (iter.domain != bke::AttrDomain::Curve) {
      return;
    }
    if (iter.data_type == bke::AttrType::String) {
      return;
    }
    if (bke::attribute_name_is_anonymous(iter.name)) {
      return;
    }
    /* Interpolation tool always outputs poly curves. */
    if (iter.name == "curve_type") {
      return;
    }

    names.add(iter.name);
  };

  from_curves.attributes().foreach_attribute(add_attribute);
  to_curves.attributes().foreach_attribute(add_attribute);

  return retrieve_attribute_spans(
      names, from_curves, to_curves, bke::AttrDomain::Curve, dst_curves);
}

/** Curves whose points are already evaluated, to interpolate many short ones in a single call. */
struct EvaluatedCurves {
  Vector<int16_t, 256> curves;
  Vector<int, 256> sources;

  void append(const int16_t curve, const int source)
  {
    curves.append(curve);
    sources.append(source);
  }

  /** For the curves of one segment, with values that are `size` floats each. */
  void interpolate(const int64_t segment_offset,
                   const OffsetIndices<int> src_points_by_curve,
                   const OffsetIndices<int> dst_points_by_curve,
                   const int size,
                   const Span<float> src,
                   const Span<int> indices,
                   const Span<float> factors,
                   MutableSpan<float> dst)
  {
    if (!curves.is_empty()) {
      bld_interpolate_curves_interpolate_curves(BLD_SPAN(curves),
                                                segment_offset,
                                                BLD_SPAN(sources),
                                                BLD_SPAN(src_points_by_curve.data()),
                                                BLD_SPAN(dst_points_by_curve.data()),
                                                BLD_SPAN(src),
                                                size,
                                                BLD_SPAN(indices),
                                                BLD_SPAN(factors),
                                                BLD_SPAN(dst));
    }
    curves.clear();
    sources.clear();
  }
};

/* Resample a span of attribute values from source curves to a destination buffer. */
static void sample_curve_attribute(const bke::CurvesGeometry &src_curves,
                                   const Span<int> src_curve_indices,
                                   const OffsetIndices<int> dst_points_by_curve,
                                   const GSpan src_data,
                                   const IndexMask &dst_curve_mask,
                                   const Span<int> dst_sample_indices,
                                   const Span<float> dst_sample_factors,
                                   GMutableSpan dst_data)
{
  const CPPType &type = src_data.type();
  BLI_assert(dst_data.type() == type);

  const OffsetIndices<int> src_points_by_curve = src_curves.points_by_curve();
  const OffsetIndices<int> src_evaluated_points_by_curve = src_curves.evaluated_points_by_curve();
  const VArray<int8_t> curve_types = src_curves.curve_types();
  const VArray<int> resolutions = src_curves.resolution();
  const Span<int> src_bezier_offsets = src_curves.bezier_evaluated_offsets();
  const Span<bke::curves::nurbs::BasisCache> src_nurbs_basis_caches =
      src_curves.nurbs_basis_caches();
  const VArray<bool> src_cyclic = src_curves.cyclic();
  const VArray<int8_t> src_nurbs_orders = src_curves.nurbs_orders();
  const std::optional<Span<float>> src_nurbs_weights = src_curves.nurbs_weights();

#ifndef NDEBUG
  const int dst_points_num = dst_data.size();
  BLI_assert(dst_sample_indices.size() == dst_points_num);
  BLI_assert(dst_sample_factors.size() == dst_points_num);
#endif

  bke::attribute_math::to_static_type(type, [&]<typename T>() {
    if constexpr (!std::is_same_v<T, std::string>) {
      Span<T> src = src_data.typed<T>();
      MutableSpan<T> dst = dst_data.typed<T>();

      Vector<T> evaluated_data;
      const int floats_num = blood::floats_per_value(type);
      EvaluatedCurves evaluated_curves;
      auto sample_curve = [&](const int i_dst_curve, const int i_src_curve) {
        const IndexRange src_points = src_points_by_curve[i_src_curve];
        const IndexRange dst_points = dst_points_by_curve[i_dst_curve];

        if (curve_types[i_src_curve] == CURVE_TYPE_POLY) {
          length_parameterize::interpolate(src.slice(src_points),
                                           dst_sample_indices.slice(dst_points),
                                           dst_sample_factors.slice(dst_points),
                                           dst.slice(dst_points));
        }
        else {
          const IndexRange src_evaluated_points = src_evaluated_points_by_curve[i_src_curve];
          evaluated_data.reinitialize(src_evaluated_points.size());
          bke::curves::interpolate_to_evaluated(src_points_by_curve,
                                                curve_types,
                                                src_cyclic,
                                                resolutions,
                                                src_bezier_offsets,
                                                src_nurbs_basis_caches,
                                                src_nurbs_orders,
                                                src_nurbs_weights,
                                                i_src_curve,
                                                src.slice(src_points),
                                                evaluated_data.as_mutable_span());

          const int8_t curve_type = curve_types[i_src_curve];
          const Span<int> offsets = curve_type == CURVE_TYPE_BEZIER ?
                                        bke::curves::bezier::evaluated_offsets_for_curve(
                                            src_bezier_offsets, src_points_by_curve, i_src_curve) :
                                        Span<int>();
          blender_interpolate_curves_Evaluated info = {};
          info.kind = curve_type;
          info.resolution = resolutions[i_src_curve];
          info.points = src_points.size();
          info.evaluated_points = src_evaluated_points.size();
          const Span<int> indices = dst_sample_indices.slice(dst_points);
          const Span<float> factors = dst_sample_factors.slice(dst_points);

          if (floats_num != 0) {
            bld_interpolate_curves_interpolate_evaluated(
                &info,
                BLD_SPAN(offsets),
                BLD_SPAN(blood::as_floats(GSpan(evaluated_data.as_span()))),
                floats_num,
                BLD_SPAN(indices),
                BLD_SPAN(factors),
                BLD_SPAN(blood::as_floats(GMutableSpan(dst.slice(dst_points)))));
            return;
          }
          Array<int> indices_eval(dst_points.size());
          Array<float> factors_eval(dst_points.size());
          bld_interpolate_curves_samples_on_evaluated(&info,
                                                      BLD_SPAN(offsets),
                                                      BLD_SPAN(indices),
                                                      BLD_SPAN(factors),
                                                      BLD_SPAN(indices_eval),
                                                      BLD_SPAN(factors_eval));
          length_parameterize::interpolate(evaluated_data.as_span(),
                                           indices_eval.as_span(),
                                           factors_eval.as_span(),
                                           dst.slice(dst_points));
        }
      };
      dst_curve_mask.foreach_segment([&](const IndexMaskSegment segment, const int64_t start) {
        for (const int64_t i : segment.index_range()) {
          const int i_src_curve = src_curve_indices[start + i];
          if (i_src_curve < 0) {
            continue;
          }
          if (floats_num != 0 && curve_types[i_src_curve] == CURVE_TYPE_POLY) {
            evaluated_curves.append(segment.base_span()[i], i_src_curve);
            continue;
          }
          sample_curve(int(segment[i]), i_src_curve);
        }
        evaluated_curves.interpolate(segment.offset(),
                                     src_points_by_curve,
                                     dst_points_by_curve,
                                     floats_num,
                                     blood::as_floats(src_data),
                                     dst_sample_indices,
                                     dst_sample_factors,
                                     blood::as_floats(dst_data));
      });
    }
  });
}

/* Resample the positions and handles. */
static void sample_curve_positions_and_handles(const bke::CurvesGeometry &src_curves,
                                               const Span<int> src_curve_indices,
                                               const OffsetIndices<int> dst_points_by_curve,
                                               const VArray<int8_t> dst_types,
                                               const IndexMask &dst_curve_mask,
                                               const Span<int> dst_sample_indices,
                                               const Span<float> dst_sample_factors,
                                               MutableSpan<float3> dst_positions,
                                               MutableSpan<float3> dst_handles_left,
                                               MutableSpan<float3> dst_handles_right,
                                               MutableSpan<int8_t> dst_handle_types_left,
                                               MutableSpan<int8_t> dst_handle_types_right)
{
  const OffsetIndices<int> src_points_by_curve = src_curves.points_by_curve();
  const VArray<int8_t> src_types = src_curves.curve_types();
  const Span<float3> src_positions = src_curves.positions();
  const VArray<bool> src_cyclic = src_curves.cyclic();
  const std::optional<Span<float3>> src_handle_left = src_curves.handle_positions_left();
  const std::optional<Span<float3>> src_handle_right = src_curves.handle_positions_right();
  const VArraySpan<int8_t> src_handle_types_left = src_curves.handle_types_left();
  const VArraySpan<int8_t> src_handle_types_right = src_curves.handle_types_right();

#ifndef NDEBUG
  const int dst_points_num = dst_positions.size();
  BLI_assert(dst_handles_left.size() == dst_points_num);
  BLI_assert(dst_handles_right.size() == dst_points_num);
  BLI_assert(dst_sample_indices.size() == dst_points_num);
  BLI_assert(dst_sample_factors.size() == dst_points_num);
#endif

  auto sample_curve = [&](const int i_dst_curve, const int i_src_curve) {
    const bool cyclic = src_cyclic[i_src_curve];

    const IndexRange src_points = src_points_by_curve[i_src_curve];
    const IndexRange dst_points = dst_points_by_curve[i_dst_curve];

    const Span<float3> src_pos = src_positions.slice(src_points);
    const Span<int8_t> src_types_left = src_handle_types_left.slice(src_points);
    const Span<int8_t> src_types_right = src_handle_types_right.slice(src_points);
    const Span<int> dst_indices = dst_sample_indices.slice(dst_points);
    const Span<float> dst_factors = dst_sample_factors.slice(dst_points);

    MutableSpan<float3> dst_pos = dst_positions.slice(dst_points);
    MutableSpan<float3> dst_left = dst_handles_left.slice(dst_points);
    MutableSpan<float3> dst_right = dst_handles_right.slice(dst_points);
    MutableSpan<int8_t> dst_types_left = dst_handle_types_left.slice(dst_points);
    MutableSpan<int8_t> dst_types_right = dst_handle_types_right.slice(dst_points);

    switch (CurveType(src_types[i_src_curve])) {
      case CURVE_TYPE_NURBS:
        /* These don't have handles. */
        BLI_assert_unreachable();
        break;
      case CURVE_TYPE_POLY:
        bld_interpolate_curves_sample_poly(cyclic,
                                           BLD_FLOAT3(src_pos),
                                           BLD_SPAN(dst_indices),
                                           BLD_SPAN(dst_factors),
                                           BLD_FLOAT3_MUT(dst_pos),
                                           BLD_FLOAT3_MUT(dst_left),
                                           BLD_FLOAT3_MUT(dst_right),
                                           BLD_SPAN(dst_types_left),
                                           BLD_SPAN(dst_types_right));
        break;
      case CURVE_TYPE_CATMULL_ROM:
        bld_interpolate_curves_sample_catmull_rom(
            cyclic,
            dst_types[i_dst_curve] == CURVE_TYPE_BEZIER,
            src_points.size(),
            BLD_FLOAT3(src_positions.drop_front(src_points.start())),
            BLD_SPAN(dst_indices),
            BLD_SPAN(dst_factors),
            BLD_FLOAT3_MUT(dst_pos),
            BLD_FLOAT3_MUT(dst_left),
            BLD_FLOAT3_MUT(dst_right),
            BLD_SPAN(dst_types_left),
            BLD_SPAN(dst_types_right));
        break;
      case CURVE_TYPE_BEZIER:
        BLI_assert(src_handle_left);
        BLI_assert(src_handle_right);
        bld_interpolate_curves_sample_bezier(cyclic,
                                             BLD_FLOAT3(src_pos),
                                             BLD_FLOAT3(src_handle_left->slice(src_points)),
                                             BLD_FLOAT3(src_handle_right->slice(src_points)),
                                             BLD_SPAN(src_types_left),
                                             BLD_SPAN(src_types_right),
                                             BLD_SPAN(dst_indices),
                                             BLD_SPAN(dst_factors),
                                             BLD_FLOAT3_MUT(dst_pos),
                                             BLD_FLOAT3_MUT(dst_left),
                                             BLD_FLOAT3_MUT(dst_right),
                                             BLD_SPAN(dst_types_left),
                                             BLD_SPAN(dst_types_right));
        break;
    }
  };

  EvaluatedCurves evaluated_curves;
  dst_curve_mask.foreach_segment([&](const IndexMaskSegment segment, const int64_t start) {
    for (const int64_t i : segment.index_range()) {
      const int i_src_curve = src_curve_indices[start + i];
      if (i_src_curve < 0) {
        continue;
      }
      const int8_t src_type = src_types[i_src_curve];
      const bool to_bezier = dst_types[segment[i]] == CURVE_TYPE_BEZIER;
      /* NURBS take priority over Bezier, so we should never be trying to be Bezier. */
      BLI_assert(src_type != CURVE_TYPE_NURBS || !to_bezier);
      if (src_type == CURVE_TYPE_NURBS || (src_type == CURVE_TYPE_POLY && !to_bezier)) {
        evaluated_curves.append(segment.base_span()[i], i_src_curve);
        continue;
      }
      sample_curve(int(segment[i]), i_src_curve);
    }
    evaluated_curves.interpolate(segment.offset(),
                                 src_points_by_curve,
                                 dst_points_by_curve,
                                 3,
                                 blood::as_floats(GSpan(src_positions)),
                                 dst_sample_indices,
                                 dst_sample_factors,
                                 blood::as_floats(GMutableSpan(dst_positions)));
  });
}

template<typename T>
static void mix_arrays(const Span<T> from,
                       const Span<T> to,
                       const float mix_factor,
                       const MutableSpan<T> dst)
{
  if (mix_factor == 0.0f) {
    dst.copy_from(from);
  }
  else if (mix_factor == 1.0f) {
    dst.copy_from(to);
  }
  else {
    for (const int i : dst.index_range()) {
      dst[i] = math::interpolate(from[i], to[i], mix_factor);
    }
  }
}

static void mix_arrays(const GSpan src_from,
                       const GSpan src_to,
                       const Span<float> mix_factors,
                       const IndexMask &selection,
                       const GMutableSpan dst)
{
  if (const int size = blood::floats_per_value(dst.type())) {
    selection.foreach_segment(
        [&](const IndexMaskSegment segment) {
          const IndexRange curves = blood::segment_bounds(segment);
          bld_interpolate_curves_mix_values(
              BLD_SPAN(segment.base_span()),
              segment.offset(),
              BLD_SPAN(mix_factors),
              size,
              BLD_SPAN(blood::as_floats(src_from)),
              BLD_SPAN(blood::as_floats(src_to)),
              BLD_SPAN(blood::as_floats(dst.slice(curves))));
        },
        exec_mode::grain_size(512));
    return;
  }
  bke::attribute_math::to_static_type(dst.type(), [&]<typename T>() {
    if constexpr (!std::is_same_v<T, std::string>) {
      const Span<T> from = src_from.typed<T>();
      const Span<T> to = src_to.typed<T>();
      const MutableSpan<T> dst_typed = dst.typed<T>();
      selection.foreach_index(
          [&](const int curve) {
            const float mix_factor = mix_factors[curve];
            if (mix_factor == 0.0f) {
              dst_typed[curve] = from[curve];
            }
            else if (mix_factor == 1.0f) {
              dst_typed[curve] = to[curve];
            }
            else {
              dst_typed[curve] = math::interpolate(from[curve], to[curve], mix_factor);
            }
          },
          exec_mode::grain_size(512));
    }
  });
}

static void mix_arrays(const GSpan src_from,
                       const GSpan src_to,
                       const Span<float> mix_factors,
                       const IndexMask &group_selection,
                       const OffsetIndices<int> groups,
                       const GMutableSpan dst)
{
  if (const int size = blood::floats_per_value(dst.type())) {
    group_selection.foreach_segment(
        [&](const IndexMaskSegment segment) {
          const IndexRange points = blood::segment_points(groups, segment);
          const blender_curve_math_Part part = blood::make_part(segment, points);
          bld_interpolate_curves_mix_groups(BLD_SPAN(segment.base_span()),
                                            &part,
                                            BLD_SPAN(groups.data()),
                                            BLD_SPAN(mix_factors),
                                            size,
                                            BLD_SPAN(blood::as_floats(src_from)),
                                            BLD_SPAN(blood::as_floats(src_to)),
                                            BLD_SPAN(blood::as_floats(dst.slice(points))));
        },
        exec_mode::grain_size(32));
    return;
  }
  group_selection.foreach_index(
      [&](const int curve) {
        const IndexRange range = groups[curve];
        bke::attribute_math::to_static_type(dst.type(), [&]<typename T>() {
          if constexpr (!std::is_same_v<T, std::string>) {
            const Span<T> from = src_from.typed<T>();
            const Span<T> to = src_to.typed<T>();
            const MutableSpan<T> dst_typed = dst.typed<T>();
            mix_arrays(
                from.slice(range), to.slice(range), mix_factors[curve], dst_typed.slice(range));
          }
        });
      },
      exec_mode::grain_size(32));
}

static void mix_handle_type_arrays(const Span<int8_t> src_from,
                                   const Span<int8_t> src_to,
                                   const IndexMask &group_selection,
                                   const OffsetIndices<int> groups,
                                   const MutableSpan<int8_t> dst)
{
  group_selection.foreach_segment(
      [&](const IndexMaskSegment segment) {
        const IndexRange points = blood::segment_points(groups, segment);
        const blender_curve_math_Part part = blood::make_part(segment, points);
        bld_interpolate_curves_mix_handle_types(BLD_SPAN(segment.base_span()),
                                                &part,
                                                BLD_SPAN(groups.data()),
                                                BLD_SPAN(src_from),
                                                BLD_SPAN(src_to),
                                                BLD_SPAN(dst.slice(points)));
      },
      exec_mode::grain_size(32));
}

/* Calculate the new curve's type by using the type with highest priority. */
static void mix_curve_type(const Span<int> from_curve_indices,
                           const Span<int> to_curve_indices,
                           const VArray<int8_t> &from_types,
                           const VArray<int8_t> &to_types,
                           const IndexMask &dst_curve_mask,
                           MutableSpan<int8_t> dst_curve_types)
{
  const VArraySpan<int8_t> from_types_span = from_types;
  const VArraySpan<int8_t> to_types_span = to_types;
  dst_curve_mask.foreach_segment([&](const IndexMaskSegment segment, const int64_t pos) {
    const IndexRange pairs(pos, segment.size());
    bld_interpolate_curves_mix_curve_types(BLD_SPAN(segment.base_span()),
                                           segment.offset(),
                                           BLD_SPAN(from_curve_indices.slice(pairs)),
                                           BLD_SPAN(to_curve_indices.slice(pairs)),
                                           BLD_SPAN(from_types_span),
                                           BLD_SPAN(to_types_span),
                                           BLD_SPAN(dst_curve_types));
  });
}

void interpolate_curves_with_samples(const CurvesGeometry &from_curves,
                                     const CurvesGeometry &to_curves,
                                     const Span<int> from_curve_indices,
                                     const Span<int> to_curve_indices,
                                     const Span<int> from_sample_indices,
                                     const Span<int> to_sample_indices,
                                     const Span<float> from_sample_factors,
                                     const Span<float> to_sample_factors,
                                     const IndexMask &dst_curve_mask,
                                     const float mix_factor,
                                     CurvesGeometry &dst_curves,
                                     IndexMaskMemory &memory)
{
  BLI_assert(from_curve_indices.size() == dst_curve_mask.size());
  BLI_assert(to_curve_indices.size() == dst_curve_mask.size());
  BLI_assert(from_sample_indices.size() == dst_curves.points_num());
  BLI_assert(to_sample_indices.size() == dst_curves.points_num());
  BLI_assert(from_sample_factors.size() == dst_curves.points_num());
  BLI_assert(to_sample_factors.size() == dst_curves.points_num());

  if (from_curves.is_empty() || to_curves.is_empty()) {
    return;
  }

  mix_curve_type(from_curve_indices,
                 to_curve_indices,
                 from_curves.curve_types(),
                 to_curves.curve_types(),
                 dst_curve_mask,
                 dst_curves.curve_types_for_write());

  dst_curves.update_curve_types();

  MutableSpan<float3> dst_positions = dst_curves.positions_for_write();
  MutableSpan<float3> dst_left = dst_curves.handle_positions_left_for_write();
  MutableSpan<float3> dst_right = dst_curves.handle_positions_right_for_write();
  MutableSpan<int8_t> dst_types_left = dst_curves.handle_types_left_for_write();
  MutableSpan<int8_t> dst_types_right = dst_curves.handle_types_right_for_write();

  AttributesForInterpolation point_attributes = gather_point_attributes_to_interpolate(
      from_curves, to_curves, dst_curves);
  AttributesForInterpolation curve_attributes = gather_curve_attributes_to_interpolate(
      from_curves, to_curves, dst_curves);

  const OffsetIndices dst_points_by_curve = dst_curves.points_by_curve();

  Array<bool> mix_from_to(dst_curves.curves_num());
  Array<bool> exclusive_from(dst_curves.curves_num());
  Array<bool> exclusive_to(dst_curves.curves_num());
  Array<float> mix_factors(dst_curves.curves_num());
  dst_curve_mask.foreach_index(
      [&](const int i_dst_curve, const int pos) {
        const int i_from_curve = from_curve_indices[pos];
        const int i_to_curve = to_curve_indices[pos];
        if (i_from_curve >= 0 && i_to_curve >= 0) {
          mix_factors[i_dst_curve] = mix_factor;
          mix_from_to[i_dst_curve] = true;
          exclusive_from[i_dst_curve] = false;
          exclusive_to[i_dst_curve] = false;
        }
        else if (i_to_curve >= 0) {
          mix_factors[i_dst_curve] = 1.0f;
          mix_from_to[i_dst_curve] = false;
          exclusive_from[i_dst_curve] = false;
          exclusive_to[i_dst_curve] = true;
        }
        else {
          mix_factors[i_dst_curve] = 0.0f;
          mix_from_to[i_dst_curve] = false;
          exclusive_from[i_dst_curve] = true;
          exclusive_to[i_dst_curve] = false;
        }
      },
      exec_mode::grain_size(512));

  /* Curve mask contains indices that may not be valid for both "from" and "to" curves. These need
   * to be filtered out before use with the generic array utils. These masks are exclusive so that
   * each element is only mixed in by one mask. */
  const IndexMask mix_curve_mask = IndexMask::from_bools(dst_curve_mask, mix_from_to, memory);
  const IndexMask from_curve_mask = IndexMask::from_bools(dst_curve_mask, exclusive_from, memory);
  const IndexMask to_curve_mask = IndexMask::from_bools(dst_curve_mask, exclusive_to, memory);

  /* For every attribute, evaluate attributes from every curve in the range in the original
   * curve's "evaluated points", then use linear interpolation to sample to the result. */
  for (const int i_attribute : point_attributes.dst.index_range()) {
    /* Attributes that exist already on another domain can not be written to. */
    if (!point_attributes.dst[i_attribute]) {
      continue;
    }

    const GSpan src_from = point_attributes.src_from[i_attribute];
    const GSpan src_to = point_attributes.src_to[i_attribute];
    GMutableSpan dst = point_attributes.dst[i_attribute].span;

    /* Mix factors depend on which of the from/to curves geometries has attribute data. If
     * only one geometry has attribute data it gets the full mix weight. */
    if (!src_from.is_empty() && !src_to.is_empty()) {
      GArray<> from_samples(dst.type(), dst.size());
      GArray<> to_samples(dst.type(), dst.size());
      sample_curve_attribute(from_curves,
                             from_curve_indices,
                             dst_points_by_curve,
                             src_from,
                             dst_curve_mask,
                             from_sample_indices,
                             from_sample_factors,
                             from_samples);
      sample_curve_attribute(to_curves,
                             to_curve_indices,
                             dst_points_by_curve,
                             src_to,
                             dst_curve_mask,
                             to_sample_indices,
                             to_sample_factors,
                             to_samples);
      mix_arrays(from_samples, to_samples, mix_factors, dst_curve_mask, dst_points_by_curve, dst);
    }
    else if (!src_from.is_empty()) {
      sample_curve_attribute(from_curves,
                             from_curve_indices,
                             dst_points_by_curve,
                             src_from,
                             dst_curve_mask,
                             from_sample_indices,
                             from_sample_factors,
                             dst);
    }
    else if (!src_to.is_empty()) {
      sample_curve_attribute(to_curves,
                             to_curve_indices,
                             dst_points_by_curve,
                             src_to,
                             dst_curve_mask,
                             to_sample_indices,
                             to_sample_factors,
                             dst);
    }
  }

  {
    const VArray<int8_t> dst_types = dst_curves.curve_types();

    Array<float3> from_pos(dst_positions.size());
    Array<float3> to_pos(dst_positions.size());
    Array<float3> from_left(dst_left.size());
    Array<float3> to_left(dst_left.size());
    Array<float3> from_right(dst_right.size());
    Array<float3> to_right(dst_right.size());

    Array<int8_t> from_types_left(dst_left.size());
    Array<int8_t> to_types_left(dst_left.size());
    Array<int8_t> from_types_right(dst_right.size());
    Array<int8_t> to_types_right(dst_right.size());

    /* Interpolate the positions and handles to the resampled curves. */
    sample_curve_positions_and_handles(from_curves,
                                       from_curve_indices,
                                       dst_points_by_curve,
                                       dst_types,
                                       dst_curve_mask,
                                       from_sample_indices,
                                       from_sample_factors,
                                       from_pos.as_mutable_span(),
                                       from_left.as_mutable_span(),
                                       from_right.as_mutable_span(),
                                       from_types_left.as_mutable_span(),
                                       from_types_right.as_mutable_span());
    sample_curve_positions_and_handles(to_curves,
                                       to_curve_indices,
                                       dst_points_by_curve,
                                       dst_types,
                                       dst_curve_mask,
                                       to_sample_indices,
                                       to_sample_factors,
                                       to_pos.as_mutable_span(),
                                       to_left.as_mutable_span(),
                                       to_right.as_mutable_span(),
                                       to_types_left.as_mutable_span(),
                                       to_types_right.as_mutable_span());

    mix_arrays(from_pos.as_span(),
               to_pos.as_span(),
               mix_factors,
               dst_curve_mask,
               dst_points_by_curve,
               dst_positions);
    mix_arrays(from_left.as_span(),
               to_left.as_span(),
               mix_factors,
               dst_curve_mask,
               dst_points_by_curve,
               dst_left);
    mix_arrays(from_right.as_span(),
               to_right.as_span(),
               mix_factors,
               dst_curve_mask,
               dst_points_by_curve,
               dst_right);

    mix_handle_type_arrays(from_types_left.as_span(),
                           to_types_left.as_span(),
                           dst_curve_mask,
                           dst_points_by_curve,
                           dst_types_left);
    mix_handle_type_arrays(from_types_right.as_span(),
                           to_types_right.as_span(),
                           dst_curve_mask,
                           dst_points_by_curve,
                           dst_types_right);

    dst_curves.calculate_bezier_auto_handles();
  }

  for (const int i_attribute : curve_attributes.dst.index_range()) {
    /* Attributes that exist already on another domain can not be written to. */
    if (!curve_attributes.dst[i_attribute]) {
      continue;
    }

    const GSpan src_from = curve_attributes.src_from[i_attribute];
    const GSpan src_to = curve_attributes.src_to[i_attribute];
    GMutableSpan dst = curve_attributes.dst[i_attribute].span;

    /* Only mix "safe" attribute types for now. Other types (int, bool, etc.) are just copied from
     * the first curve of each pair. */
    const bool can_mix_attribute = ELEM(bke::cpp_type_to_attribute_type(dst.type()),
                                        bke::AttrType::Float,
                                        bke::AttrType::Float2,
                                        bke::AttrType::Float3,
                                        bke::AttrType::Float4);
    if (can_mix_attribute && !src_from.is_empty() && !src_to.is_empty()) {
      array_utils::copy(GVArray::from_span(src_from), from_curve_mask, dst);
      array_utils::copy(GVArray::from_span(src_to), to_curve_mask, dst);

      GArray<> from_samples(dst.type(), dst.size());
      GArray<> to_samples(dst.type(), dst.size());
      array_utils::copy(GVArray::from_span(src_from), mix_curve_mask, from_samples);
      array_utils::copy(GVArray::from_span(src_to), mix_curve_mask, to_samples);
      mix_arrays(from_samples, to_samples, mix_factors, mix_curve_mask, dst);
    }
    else if (!src_from.is_empty()) {
      array_utils::copy(GVArray::from_span(src_from), from_curve_mask, dst);
      array_utils::copy(GVArray::from_span(src_from), mix_curve_mask, dst);
    }
    else if (!src_to.is_empty()) {
      array_utils::copy(GVArray::from_span(src_to), to_curve_mask, dst);
      array_utils::copy(GVArray::from_span(src_to), mix_curve_mask, dst);
    }
  }

  for (bke::GSpanAttributeWriter &attribute : point_attributes.dst) {
    attribute.finish();
  }
  for (bke::GSpanAttributeWriter &attribute : curve_attributes.dst) {
    attribute.finish();
  }

  dst_curves.tag_topology_changed();
}

static void sample_curve_uniform(const Span<float> segment_lengths,
                                 const bool cyclic,
                                 const bool reverse,
                                 MutableSpan<int> r_segment_indices,
                                 MutableSpan<float> r_factors)
{
  /* Samples can differ in the last bit depending on where sampling starts, so split the curve
   * exactly like #length_parameterize::sample_uniform. */
  threading::parallel_for(r_segment_indices.index_range(), 512, [&](const IndexRange range) {
    bld_interpolate_curves_sample_uniform(BLD_SPAN(segment_lengths),
                                          cyclic,
                                          reverse,
                                          r_segment_indices.size(),
                                          range.start(),
                                          BLD_SPAN(r_segment_indices.slice(range)),
                                          BLD_SPAN(r_factors.slice(range)));
  });
};

void interpolate_curves(const CurvesGeometry &from_curves,
                        const CurvesGeometry &to_curves,
                        const Span<int> from_curve_indices,
                        const Span<int> to_curve_indices,
                        const IndexMask &dst_curve_mask,
                        const Span<bool> dst_curve_flip_direction,
                        const float mix_factor,
                        CurvesGeometry &dst_curves,
                        IndexMaskMemory &memory)
{
  const VArray<bool> from_curves_cyclic = from_curves.cyclic();
  const VArray<bool> to_curves_cyclic = to_curves.cyclic();
  const OffsetIndices dst_points_by_curve = dst_curves.points_by_curve();

  /* Sampling arbitrary attributes works by first interpolating them to the curve's standard
   * "evaluated points" and then interpolating that result with the uniform samples. This is
   * potentially wasteful when down-sampling a curve to many fewer points. There are two possible
   * solutions: only sample the necessary points for interpolation, or first sample curve
   * parameter/segment indices and evaluate the curve directly. */
  Array<int> from_sample_indices(dst_curves.points_num());
  Array<int> to_sample_indices(dst_curves.points_num());
  Array<float> from_sample_factors(dst_curves.points_num());
  Array<float> to_sample_factors(dst_curves.points_num());

  const OffsetIndices from_evaluated_points_by_curve = from_curves.evaluated_points_by_curve();
  const OffsetIndices to_evaluated_points_by_curve = to_curves.evaluated_points_by_curve();
  const Span<float> from_evaluated_lengths = from_curves.evaluated_lengths();
  const Span<float> to_evaluated_lengths = to_curves.evaluated_lengths();

  /* Gather uniform samples based on the accumulated lengths of the original curve. */
  dst_curve_mask.foreach_index(
      [&](const int i_dst_curve, const int pos) {
        const int i_from_curve = from_curve_indices[pos];
        const int i_to_curve = to_curve_indices[pos];

        const IndexRange dst_points = dst_points_by_curve[i_dst_curve];
        /* First curve is sampled in forward direction, second curve may be reversed. */
        const bool from_cyclic = from_curves_cyclic[i_from_curve];
        const bool to_cyclic = to_curves_cyclic[i_to_curve];
        sample_curve_uniform(
            bke::curves::evaluated_lengths_for_curve(
                from_evaluated_lengths, from_evaluated_points_by_curve, i_from_curve, from_cyclic),
            from_cyclic,
            false,
            from_sample_indices.as_mutable_span().slice(dst_points),
            from_sample_factors.as_mutable_span().slice(dst_points));
        sample_curve_uniform(
            bke::curves::evaluated_lengths_for_curve(
                to_evaluated_lengths, to_evaluated_points_by_curve, i_to_curve, to_cyclic),
            to_cyclic,
            dst_curve_flip_direction[i_dst_curve],
            to_sample_indices.as_mutable_span().slice(dst_points),
            to_sample_factors.as_mutable_span().slice(dst_points));
      },
      exec_mode::grain_size(32));

  interpolate_curves_with_samples(from_curves,
                                  to_curves,
                                  from_curve_indices,
                                  to_curve_indices,
                                  from_sample_indices,
                                  to_sample_indices,
                                  from_sample_factors,
                                  to_sample_factors,
                                  dst_curve_mask,
                                  mix_factor,
                                  dst_curves,
                                  memory);
}

}  // namespace blender::geometry
