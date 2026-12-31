/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `node_geo_interpolate_curves.blood`: sockets, fields, threads, the KD-tree and other
 * attributes. */

#include "node_geometry_util.hh"

#include "BLI_math_vector.hh"

#include "BLI_kdtree_new.hh"
#include "BLI_length_parameterize.hh"
#include "BLI_task.hh"

#include "BKE_curves.hh"

#include "FN_multi_function_registry.hh"

#include "GEO_randomize.hh"

#include "blender_blood.h"

namespace blender::nodes::node_geo_interpolate_curves_cc {

using BloodVec = blender_vec3_V3;
using BloodNearest = blender_nodes_interpolate_curves_Nearest;

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Guide Curves"_ustr)
      .description("Base curves that new curves are interpolated between");
  b.add_input<decl::Vector>("Guide Up"_ustr)
      .evaluated_geometry_field({0})
      .hide_value()
      .description("Optional up vector that is typically a surface normal");
  b.add_input<decl::Int>("Guide Group ID"_ustr)
      .evaluated_geometry_field({0})
      .hide_value()
      .description(
          "Splits guides into separate groups. New curves interpolate existing curves "
          "from a single group");
  b.add_input<decl::Geometry>("Points"_ustr)
      .description("First control point positions for new interpolated curves");
  b.add_input<decl::Vector>("Point Up"_ustr)
      .evaluated_geometry_field({3})
      .hide_value()
      .description("Optional up vector that is typically a surface normal");
  b.add_input<decl::Int>("Point Group ID"_ustr)
      .evaluated_geometry_field({3})
      .hide_value()
      .description("The curve group to interpolate in");
  b.add_input<decl::Int>("Max Neighbors"_ustr)
      .default_value(4)
      .min(1)
      .description(
          "Maximum amount of close guide curves that are taken into account for interpolation");
  b.add_output<decl::Geometry>("Curves"_ustr).propagate_all_geometry();
  b.add_output<decl::Int>("Closest Index"_ustr)
      .anonymous_attribute_output()
      .description("Index of the closest guide curve for each generated curve");
  b.add_output<decl::Float>("Closest Weight"_ustr)
      .anonymous_attribute_output()
      .description("Weight of the closest guide curve for each generated curve");
}

/**
 * Checks if all curves within a group have the same number of points. If yes, a better
 * interpolation algorithm can be used, that does not require resampling curves.
 */
static Array<int> compute_points_per_curve_by_group(const GroupedSpan<int> guides_by_group,
                                                    const bke::CurvesGeometry &guide_curves)
{
  const OffsetIndices points_by_curve = guide_curves.points_by_curve();
  /* Indexed by group; -1 means the curves in that group don't all have the same point count. */
  Array<int> points_per_curve_by_group(guides_by_group.size());
  for (const int group : guides_by_group.index_range()) {
    const Span<int> guide_curve_indices = guides_by_group[group];
    int group_control_points = points_by_curve[guide_curve_indices[0]].size();
    for (const int guide_curve_i : guide_curve_indices.drop_front(1)) {
      const int control_points = points_by_curve[guide_curve_i].size();
      if (group_control_points != control_points) {
        group_control_points = -1;
        break;
      }
    }
    points_per_curve_by_group[group] = group_control_points;
  }
  return points_per_curve_by_group;
}

/**
 * Build a kdtree for every guide group.
 */
static Array<std::unique_ptr<KDTree<float3>>> build_kdtrees_for_root_positions(
    const GroupedSpan<int> guides_by_group, const Span<float3> root_positions)
{
  Array<std::unique_ptr<KDTree<float3>>> kdtrees(guides_by_group.size());
  threading::parallel_for(
      guides_by_group.index_range(),
      1024,
      [&](const IndexRange range) {
        for (const int group : range) {
          kdtrees[group] = std::make_unique<KDTree<float3>>(root_positions,
                                                            guides_by_group[group]);
        }
      },
      threading::accumulated_task_sizes(
          [&](const IndexRange range) { return guides_by_group.offsets[range].size(); }));

  return kdtrees;
}

/**
 * For every start point of newly generated curves, find the closest guide curves within the same
 * group and compute a weight for each of them.
 */
static void find_neighbor_guides(const Span<float3> positions,
                                 const Span<int> point_group_indices,
                                 const Span<std::unique_ptr<KDTree<float3>>> kdtrees,
                                 const GroupedSpan<int> guides_by_group,
                                 const int max_neighbor_count,
                                 MutableSpan<int> r_all_neighbor_indices,
                                 MutableSpan<float> r_all_neighbor_weights,
                                 MutableSpan<int> r_all_neighbor_counts)
{
  using Nearest = KDTree<float3>::Nearest;
  static_assert(sizeof(Nearest) == sizeof(BloodNearest));
  threading::parallel_for(positions.index_range(), 128, [&](const IndexRange range) {
    constexpr int64_t block_size = 64;
    const int64_t stride = int64_t(max_neighbor_count) + 1;
    Array<Nearest> nearest(std::min(range.size(), block_size) * stride);
    uint8_t has_extra[block_size];
    for (int64_t start = range.start(); start < range.one_after_last(); start += block_size) {
      const IndexRange block = IndexRange::from_begin_end(
          start, std::min(start + block_size, range.one_after_last()));
      for (const int64_t i : block.index_range()) {
        const int group = point_group_indices[block[i]];
        /* Finding an additional neighbor that currently has weight zero is necessary to ensure
         * that curves close by but with different guides still look similar. Otherwise there can
         * be visible artifacts. */
        has_extra[i] = group != -1 && guides_by_group[group].size() > max_neighbor_count;
        r_all_neighbor_counts[block[i]] =
            group == -1 ?
                0 :
                kdtrees[group]->find_nearest_n(positions[block[i]],
                                               std::numeric_limits<float>::max(),
                                               nearest.as_mutable_span().slice(
                                                   i * stride, max_neighbor_count + has_extra[i]));
      }
      const IndexRange neighbors_range{start * max_neighbor_count,
                                       block.size() * max_neighbor_count};
      bld_interpolate_curves_weights(max_neighbor_count,
                                     reinterpret_cast<const BloodNearest *>(nearest.data()),
                                     nearest.size(),
                                     has_extra,
                                     block.size(),
                                     &r_all_neighbor_counts[start],
                                     block.size(),
                                     r_all_neighbor_indices.slice(neighbors_range).data(),
                                     neighbors_range.size(),
                                     r_all_neighbor_weights.slice(neighbors_range).data(),
                                     neighbors_range.size());
    }
  });
}

/**
 * Compute how many points each generated curve will have. This is determined by looking at
 * neighboring points.
 */
static void compute_point_counts_per_child(const bke::CurvesGeometry &guide_curves,
                                           const Span<int> point_group_indices,
                                           const Span<int> points_per_curve_by_group,
                                           const Span<int> all_neighbor_indices,
                                           const Span<float> all_neighbor_weights,
                                           const Span<int> all_neighbor_counts,
                                           const int max_neighbors,
                                           MutableSpan<int> r_points_per_child,
                                           MutableSpan<bool> r_use_direct_interpolation)
{
  const Span<int> guide_offsets = guide_curves.offsets();
  threading::parallel_for(r_points_per_child.index_range(), 512, [&](const IndexRange range) {
    const IndexRange neighbors_range{range.start() * max_neighbors, range.size() * max_neighbors};
    bld_interpolate_curves_point_counts(
        max_neighbors,
        guide_offsets.data(),
        guide_offsets.size(),
        &point_group_indices[range.start()],
        range.size(),
        points_per_curve_by_group.data(),
        points_per_curve_by_group.size(),
        all_neighbor_indices.slice(neighbors_range).data(),
        neighbors_range.size(),
        all_neighbor_weights.slice(neighbors_range).data(),
        neighbors_range.size(),
        &all_neighbor_counts[range.start()],
        range.size(),
        &r_points_per_child[range.start()],
        range.size(),
        reinterpret_cast<uint8_t *>(&r_use_direct_interpolation[range.start()]),
        range.size());
  });
}

/**
 * Prepares parameterized guide curves so that they can be used efficiently during interpolation.
 */
static void parameterize_guide_curves(const bke::CurvesGeometry &guide_curves,
                                      Array<int> &r_parameterized_guide_offsets,
                                      Array<float> &r_parameterized_guide_lengths)
{
  r_parameterized_guide_offsets.reinitialize(guide_curves.curves_num() + 1);
  const OffsetIndices guide_points_by_curve = guide_curves.points_by_curve();
  threading::parallel_for(guide_curves.curves_range(), 1024, [&](const IndexRange range) {
    for (const int guide_curve_i : range) {
      r_parameterized_guide_offsets[guide_curve_i] = length_parameterize::segments_num(
          guide_points_by_curve[guide_curve_i].size(), false);
    }
  });
  offset_indices::accumulate_counts_to_offsets(r_parameterized_guide_offsets);

  r_parameterized_guide_lengths.reinitialize(r_parameterized_guide_offsets.last());
  const Span<float3> guide_positions = guide_curves.positions();
  threading::parallel_for(guide_curves.curves_range(), 256, [&](const IndexRange range) {
    bld_interpolate_curves_guide_lengths(
        &guide_curves.offsets()[range.start()],
        range.size() + 1,
        &r_parameterized_guide_offsets[range.start()],
        range.size() + 1,
        reinterpret_cast<const BloodVec *>(guide_positions.data()),
        guide_positions.size(),
        r_parameterized_guide_lengths.data(),
        r_parameterized_guide_lengths.size());
  });
}

/**
 * Initialize child curve positions by interpolating between guide curves.
 */
static void interpolate_curve_shapes(bke::CurvesGeometry &child_curves,
                                     const bke::CurvesGeometry &guide_curves,
                                     const int max_neighbors,
                                     const Span<int> all_neighbor_indices,
                                     const Span<float> all_neighbor_weights,
                                     const Span<int> all_neighbor_counts,
                                     const VArray<float3> &guides_up,
                                     const VArray<float3> &points_up,
                                     const Span<float3> point_positions,
                                     const OffsetIndices<int> parameterized_guide_offsets,
                                     const Span<float> parameterized_guide_lengths,
                                     const Span<bool> use_direct_interpolation_per_child)
{
  const Span<int> guide_offsets = guide_curves.offsets();
  const Span<int> child_offsets = child_curves.offsets();
  const MutableSpan<float3> children_positions = child_curves.positions_for_write();
  const Span<float3> guide_positions = guide_curves.positions();
  const Span<int> length_offsets = parameterized_guide_offsets.data();
  const VArraySpan<float3> guides_up_span(guides_up);
  const VArraySpan<float3> points_up_span(points_up);

  /* Calls Blood for some curves, and the points that belong to them. */
  const auto calc_shapes = [&](const IndexRange range,
                               const IndexRange points,
                               const int64_t first_point) {
    const IndexRange neighbors_range{range.start() * max_neighbors, range.size() * max_neighbors};
    bld_interpolate_curves_shapes(
        max_neighbors,
        first_point,
        &child_offsets[range.start()],
        range.size() + 1,
        guide_offsets.data(),
        guide_offsets.size(),
        reinterpret_cast<const BloodVec *>(guide_positions.data()),
        guide_positions.size(),
        reinterpret_cast<const BloodVec *>(guides_up_span.data()),
        guides_up_span.size(),
        length_offsets.data(),
        length_offsets.size(),
        parameterized_guide_lengths.data(),
        parameterized_guide_lengths.size(),
        reinterpret_cast<const BloodVec *>(&point_positions[range.start()]),
        range.size(),
        reinterpret_cast<const BloodVec *>(&points_up_span[range.start()]),
        range.size(),
        all_neighbor_indices.slice(neighbors_range).data(),
        neighbors_range.size(),
        all_neighbor_weights.slice(neighbors_range).data(),
        neighbors_range.size(),
        &all_neighbor_counts[range.start()],
        range.size(),
        reinterpret_cast<const uint8_t *>(&use_direct_interpolation_per_child[range.start()]),
        range.size(),
        reinterpret_cast<BloodVec *>(children_positions.slice(points).data()),
        points.size());
  };

  /* Samples can differ in the last bit depending on where sampling starts, so curves with many
   * points are split exactly like in #length_parameterize::sample_at_lengths. */
  constexpr int64_t sample_grain_size = 512;
  const OffsetIndices<int> child_points_by_curve = child_curves.points_by_curve();
  threading::parallel_for(child_curves.curves_range(), 128, [&](const IndexRange range) {
    int64_t start = range.start();
    const auto calc_until = [&](const int64_t end) {
      if (start < end) {
        const IndexRange curves = IndexRange::from_begin_end(start, end);
        calc_shapes(curves, child_points_by_curve[curves], 0);
      }
    };
    for (const int64_t i : range) {
      const IndexRange points = child_points_by_curve[i];
      if (points.size() <= sample_grain_size) {
        continue;
      }
      calc_until(i);
      threading::parallel_for(
          points.index_range(), sample_grain_size, [&](const IndexRange sub_range) {
            calc_shapes(IndexRange(i, 1), points.slice(sub_range), sub_range.start());
          });
      start = i + 1;
    }
    calc_until(range.one_after_last());
  });

  /* Can only create catmull rom curves for now. */
  child_curves.fill_curve_types(CURVE_TYPE_CATMULL_ROM);
}

/**
 * Propagate attributes from the guides and source points to the child curves.
 */
static void interpolate_curve_attributes(bke::CurvesGeometry &child_curves,
                                         const bke::CurvesGeometry &guide_curves,
                                         const AttributeAccessor &point_attributes,
                                         const AttributeFilter &attribute_filter,
                                         const int max_neighbors,
                                         const Span<int> all_neighbor_indices,
                                         const Span<float> all_neighbor_weights,
                                         const Span<int> all_neighbor_counts,
                                         const OffsetIndices<int> parameterized_guide_offsets,
                                         const Span<float> parameterized_guide_lengths,
                                         const Span<bool> use_direct_interpolation_per_child)
{
  const AttributeAccessor guide_curve_attributes = guide_curves.attributes();
  MutableAttributeAccessor children_attributes = child_curves.attributes_for_write();

  const OffsetIndices child_points_by_curve = child_curves.points_by_curve();
  const OffsetIndices guide_points_by_curve = guide_curves.points_by_curve();

  /* Interpolate attributes from guide curves to child curves. Attributes stay on the same domain
   * that they had on the guides. */
  guide_curve_attributes.foreach_attribute([&](const bke::AttributeIter &iter) {
    if (attribute_filter.allow_skip(iter.name)) {
      return;
    }
    const bke::AttrType type = iter.data_type;
    if (type == bke::AttrType::String) {
      return;
    }
    if (iter.is_builtin && !ELEM(iter.name, "radius", "tilt", "resolution", "cyclic")) {
      return;
    }

    const GVArray src_attr = *iter.get();
    const CommonVArrayInfo info = src_attr.common_info();
    if (info.type == CommonVArrayInfo::Type::Single) {
      const GPointer value(src_attr.type(), info.data);
      if (children_attributes.add(iter.name, iter.domain, type, bke::AttributeInitValue(value))) {
        return;
      }
    }

    const GVArraySpan src_generic = src_attr;

    if (iter.domain == AttrDomain::Curve) {
      GSpanAttributeWriter dst_generic = children_attributes.lookup_or_add_for_write_only_span(
          iter.name, AttrDomain::Curve, type);
      if (!dst_generic) {
        return;
      }
      bke::attribute_math::to_static_type(type, [&]<typename T>() {
        if constexpr (!std::is_void_v<bke::attribute_math::DefaultMixer<T>>) {
          const Span<T> src = src_generic.typed<T>();
          MutableSpan<T> dst = dst_generic.span.typed<T>();

          threading::parallel_for(child_curves.curves_range(), 256, [&](const IndexRange range) {
            for (const int child_curve_i : range) {
              const int neighbor_count = all_neighbor_counts[child_curve_i];
              const IndexRange neighbors_range{child_curve_i * max_neighbors, neighbor_count};
              dst[child_curve_i] = bke::attribute_math::mix_indices(
                  src,
                  all_neighbor_indices.slice(neighbors_range),
                  all_neighbor_weights.slice(neighbors_range));
            }
          });
        }
      });

      dst_generic.finish();
    }
    else {
      BLI_assert(iter.domain == AttrDomain::Point);
      GSpanAttributeWriter dst_generic = children_attributes.lookup_or_add_for_write_only_span(
          iter.name, AttrDomain::Point, type);
      if (!dst_generic) {
        return;
      }

      bke::attribute_math::to_static_type(type, [&]<typename T>() {
        if constexpr (!std::is_void_v<bke::attribute_math::DefaultMixer<T>>) {
          const Span<T> src = src_generic.typed<T>();
          MutableSpan<T> dst = dst_generic.span.typed<T>();

          bke::attribute_math::DefaultMixer<T> mixer(dst);
          threading::parallel_for(child_curves.curves_range(), 256, [&](const IndexRange range) {
            Vector<float, 16> sample_lengths;
            Vector<int, 16> sample_segments;
            Vector<float, 16> sample_factors;
            for (const int child_curve_i : range) {
              const IndexRange points = child_points_by_curve[child_curve_i];
              const int neighbor_count = all_neighbor_counts[child_curve_i];
              const IndexRange neighbors_range{child_curve_i * max_neighbors, neighbor_count};
              const Span<float> neighbor_weights = all_neighbor_weights.slice(neighbors_range);
              const Span<int> neighbor_indices = all_neighbor_indices.slice(neighbors_range);
              const bool use_direct_interpolation =
                  use_direct_interpolation_per_child[child_curve_i];

              for (const int neighbor_i : IndexRange(neighbor_count)) {
                const int neighbor_index = neighbor_indices[neighbor_i];
                const float neighbor_weight = neighbor_weights[neighbor_i];
                const IndexRange guide_points = guide_points_by_curve[neighbor_index];

                if (use_direct_interpolation) {
                  for (const int i : IndexRange(points.size())) {
                    mixer.mix_in(points[i], src[guide_points[i]], neighbor_weight);
                  }
                }
                else {
                  const IndexRange guide_offsets = parameterized_guide_offsets[neighbor_index];
                  if (guide_offsets.is_empty()) {
                    /* Single point curve. */
                    const T &curve_value = src[guide_points.first()];
                    for (const int i : points) {
                      mixer.mix_in(i, curve_value, neighbor_weight);
                    }
                    continue;
                  }

                  const Span<float> lengths = parameterized_guide_lengths.slice(guide_offsets);
                  const float neighbor_length = lengths.last();

                  sample_lengths.reinitialize(points.size());
                  const float sample_length_factor = math::safe_divide(neighbor_length,
                                                                       float(points.size() - 1));
                  for (const int i : sample_lengths.index_range()) {
                    sample_lengths[i] = i * sample_length_factor;
                  }

                  sample_segments.reinitialize(points.size());
                  sample_factors.reinitialize(points.size());
                  length_parameterize::sample_at_lengths(
                      lengths, sample_lengths, sample_segments, sample_factors);

                  for (const int i : IndexRange(points.size())) {
                    const int segment = sample_segments[i];
                    const float factor = sample_factors[i];
                    const T value = math::interpolate(
                        src[guide_points[segment]], src[guide_points[segment + 1]], factor);
                    mixer.mix_in(points[i], value, neighbor_weight);
                  }
                }
              }
            }
            mixer.finalize(child_points_by_curve[range]);
          });
        }
      });

      dst_generic.finish();
    }
  });

  /* Interpolate attributes from the points to child curves. All attributes become curve
   * attributes. */
  point_attributes.foreach_attribute([&](const bke::AttributeIter &iter) {
    if (iter.is_builtin && !children_attributes.is_builtin(iter.name)) {
      return;
    }
    if (guide_curve_attributes.contains(iter.name)) {
      return;
    }
    if (attribute_filter.allow_skip(iter.name)) {
      return;
    }
    if (iter.data_type == bke::AttrType::String) {
      return;
    }

    const GAttributeReader src = iter.get();
    if (src.sharing_info && src.varray.is_span()) {
      const bke::AttributeInitShared init(src.varray.get_internal_span().data(),
                                          *src.sharing_info);
      children_attributes.add(iter.name, AttrDomain::Curve, iter.data_type, init);
    }
    else {
      children_attributes.add(
          iter.name, AttrDomain::Curve, iter.data_type, bke::AttributeInitVArray(src.varray));
    }
  });
}

static void store_output_attributes(bke::CurvesGeometry &child_curves,
                                    const std::optional<StringRef> &weight_attribute_id,
                                    const std::optional<StringRef> &index_attribute_id,
                                    const int max_neighbors,
                                    const Span<int> all_neighbor_counts,
                                    const Span<int> all_neighbor_indices,
                                    const Span<float> all_neighbor_weights)
{
  if (!weight_attribute_id && !index_attribute_id) {
    return;
  }
  SpanAttributeWriter<float> weight_attribute;
  if (weight_attribute_id) {
    weight_attribute =
        child_curves.attributes_for_write().lookup_or_add_for_write_only_span<float>(
            *weight_attribute_id, AttrDomain::Curve);
  }
  SpanAttributeWriter<int> index_attribute;
  if (index_attribute_id) {
    index_attribute = child_curves.attributes_for_write().lookup_or_add_for_write_only_span<int>(
        *index_attribute_id, AttrDomain::Curve);
  }
  threading::parallel_for(child_curves.curves_range(), 512, [&](const IndexRange range) {
    const IndexRange neighbors_range{range.start() * max_neighbors, range.size() * max_neighbors};
    bld_interpolate_curves_closest(
        max_neighbors,
        all_neighbor_indices.slice(neighbors_range).data(),
        neighbors_range.size(),
        all_neighbor_weights.slice(neighbors_range).data(),
        neighbors_range.size(),
        &all_neighbor_counts[range.start()],
        range.size(),
        index_attribute ? &index_attribute.span[range.start()] : nullptr,
        index_attribute ? range.size() : 0,
        weight_attribute ? &weight_attribute.span[range.start()] : nullptr,
        weight_attribute ? range.size() : 0);
  });
  if (index_attribute) {
    index_attribute.finish();
  }
  if (weight_attribute) {
    weight_attribute.finish();
  }
}

static GeometrySet generate_interpolated_curves(
    const Curves &guide_curves_id,
    const AttributeAccessor &point_attributes,
    const VArray<float3> &guides_up,
    const VArray<float3> &points_up,
    const Span<int> guide_group_ids,
    const VArray<int> &point_group_ids,
    const int max_neighbors,
    const AttributeFilter &attribute_filter,
    const std::optional<StringRef> &index_attribute_id,
    const std::optional<StringRef> &weight_attribute_id)
{
  const bke::CurvesGeometry &guide_curves = guide_curves_id.geometry.wrap();

  /* Guides are split into groups. Every point will only interpolate between guides within the
   * group with the same id. Groups are identified by an arbitrary id, which is first translated
   * into a compact index that can be used for array lookups. */
  const VectorSet<int> guide_group_indexing(guide_group_ids);

  Array<int> guide_group_indices(guide_group_ids.size());
  threading::parallel_for(guide_group_ids.index_range(), 4096, [&](const IndexRange range) {
    for (const int i : range) {
      guide_group_indices[i] = guide_group_indexing.index_of(guide_group_ids[i]);
    }
  });

  Array<int> group_offset_data;
  Array<int> group_index_data;
  const GroupedSpan<int> guides_by_group = offset_indices::build_groups_from_indices(
      guide_group_indices, guide_group_indexing.size(), group_offset_data, group_index_data);

  const Array<int> points_per_curve_by_group = compute_points_per_curve_by_group(guides_by_group,
                                                                                 guide_curves);

  Array<float3> root_positions(guide_curves.curves_num());
  array_utils::gather(guide_curves.positions(),
                      guide_curves.offsets().take_front(guide_curves.curves_num()),
                      root_positions.as_mutable_span());

  Array<std::unique_ptr<KDTree<float3>>> kdtrees = build_kdtrees_for_root_positions(
      guides_by_group, root_positions);

  const VArraySpan point_positions = *point_attributes.lookup<float3>("position");
  const int num_child_curves = point_attributes.domain_size(AttrDomain::Point);

  /* Points may reference a group id that no guide belongs to, in which case there are no
   * neighbors to interpolate from. */
  Array<int> point_group_indices(num_child_curves);
  threading::parallel_for(IndexRange(num_child_curves), 4096, [&](const IndexRange range) {
    for (const int i : range) {
      point_group_indices[i] = int(guide_group_indexing.index_of_try(point_group_ids[i]));
    }
  });

  /* The set of guides per child are stored in a flattened array to allow fast access, reduce
   * memory consumption and reduce number of allocations. */
  Array<int> all_neighbor_indices(num_child_curves * max_neighbors);
  Array<float> all_neighbor_weights(num_child_curves * max_neighbors);
  Array<int> all_neighbor_counts(num_child_curves);

  find_neighbor_guides(point_positions,
                       point_group_indices,
                       kdtrees,
                       guides_by_group,
                       max_neighbors,
                       all_neighbor_indices,
                       all_neighbor_weights,
                       all_neighbor_counts);

  Curves *child_curves_id = bke::curves_new_nomain(0, num_child_curves);
  bke::CurvesGeometry &child_curves = child_curves_id->geometry.wrap();
  MutableSpan<int> children_curve_offsets = child_curves.offsets_for_write();

  Array<bool> use_direct_interpolation_per_child(num_child_curves);
  compute_point_counts_per_child(guide_curves,
                                 point_group_indices,
                                 points_per_curve_by_group,
                                 all_neighbor_indices,
                                 all_neighbor_weights,
                                 all_neighbor_counts,
                                 max_neighbors,
                                 children_curve_offsets.drop_back(1),
                                 use_direct_interpolation_per_child);
  offset_indices::accumulate_counts_to_offsets(children_curve_offsets);
  const int num_child_points = children_curve_offsets.last();
  child_curves.resize(num_child_points, num_child_curves);

  /* Stores parameterization of all guide curves in flat arrays. */
  Array<int> parameterized_guide_offsets;
  Array<float> parameterized_guide_lengths;
  parameterize_guide_curves(
      guide_curves, parameterized_guide_offsets, parameterized_guide_lengths);

  interpolate_curve_shapes(child_curves,
                           guide_curves,
                           max_neighbors,
                           all_neighbor_indices,
                           all_neighbor_weights,
                           all_neighbor_counts,
                           guides_up,
                           points_up,
                           point_positions,
                           OffsetIndices<int>(parameterized_guide_offsets),
                           parameterized_guide_lengths,
                           use_direct_interpolation_per_child);
  interpolate_curve_attributes(child_curves,
                               guide_curves,
                               point_attributes,
                               attribute_filter,
                               max_neighbors,
                               all_neighbor_indices,
                               all_neighbor_weights,
                               all_neighbor_counts,
                               OffsetIndices<int>(parameterized_guide_offsets),
                               parameterized_guide_lengths,
                               use_direct_interpolation_per_child);

  store_output_attributes(child_curves,
                          weight_attribute_id,
                          index_attribute_id,
                          max_neighbors,
                          all_neighbor_counts,
                          all_neighbor_indices,
                          all_neighbor_weights);

  if (guide_curves_id.mat != nullptr) {
    child_curves_id->mat = MEM_dupalloc(guide_curves_id.mat);
    child_curves_id->totcol = guide_curves_id.totcol;
  }

  geometry::debug_randomize_curve_order(&child_curves);

  return GeometrySet::from_curves(child_curves_id);
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet guide_curves_geometry = params.extract_input<GeometrySet>("Guide Curves"_ustr);
  const GeometrySet points_geometry = params.extract_input<GeometrySet>("Points"_ustr);

  if (!guide_curves_geometry.has_curves() ||
      guide_curves_geometry.get_curves()->geometry.curve_num == 0)
  {
    params.set_default_remaining_outputs();
    return;
  }
  const GeometryComponent *points_component = points_geometry.get_component<PointCloudComponent>();
  if (points_component == nullptr) {
    points_component = points_geometry.get_component<MeshComponent>();
  }
  if (points_component == nullptr || points_geometry.is_empty()) {
    params.set_default_remaining_outputs();
    return;
  }

  const int max_neighbors = std::max<int>(1, params.extract_input<int>("Max Neighbors"_ustr));

  static const mf::MultiFunction &normalize_fn = fn::multi_function::registry::lookup(
      "normalize(float3)"_ustr);

  /* Normalize up fields so that is done as part of field evaluation. */
  Field<float3> guides_up_field(
      FieldOperation::from(normalize_fn, {params.extract_input<Field<float3>>("Guide Up"_ustr)}));
  Field<float3> points_up_field(
      FieldOperation::from(normalize_fn, {params.extract_input<Field<float3>>("Point Up"_ustr)}));

  Field<int> guide_group_field = params.extract_input<Field<int>>("Guide Group ID"_ustr);
  Field<int> point_group_field = params.extract_input<Field<int>>("Point Group ID"_ustr);

  const Curves &guide_curves_id = *guide_curves_geometry.get_curves();

  const bke::CurvesFieldContext curves_context{guide_curves_id, AttrDomain::Curve};
  fn::FieldEvaluator curves_evaluator{curves_context, guide_curves_id.geometry.curve_num};
  curves_evaluator.add(guides_up_field);
  curves_evaluator.add(guide_group_field);
  curves_evaluator.evaluate();
  const VArray<float3> guides_up = curves_evaluator.get_evaluated<float3>(0);
  const VArraySpan<int> guide_group_ids = curves_evaluator.get_evaluated<int>(1);

  const bke::GeometryFieldContext points_context(*points_component, AttrDomain::Point);
  fn::FieldEvaluator points_evaluator{points_context,
                                      points_component->attribute_domain_size(AttrDomain::Point)};
  points_evaluator.add(points_up_field);
  points_evaluator.add(point_group_field);
  points_evaluator.evaluate();
  const VArray<float3> points_up = points_evaluator.get_evaluated<float3>(0);
  const VArray<int> point_group_ids = points_evaluator.get_evaluated<int>(1);

  const NodeAttributeFilter &attribute_filter = params.get_attribute_filter("Curves"_ustr);

  std::optional<std::string> index_attribute_id =
      params.get_output_anonymous_attribute_id_if_needed("Closest Index"_ustr);
  std::optional<std::string> weight_attribute_id =
      params.get_output_anonymous_attribute_id_if_needed("Closest Weight"_ustr);

  GeometrySet new_curves = generate_interpolated_curves(guide_curves_id,
                                                        *points_component->attributes(),
                                                        guides_up,
                                                        points_up,
                                                        guide_group_ids,
                                                        point_group_ids,
                                                        max_neighbors,
                                                        attribute_filter,
                                                        index_attribute_id,
                                                        weight_attribute_id);

  GeometryComponentEditData::remember_deformed_positions_if_necessary(guide_curves_geometry);
  if (const auto *curve_edit_data =
          guide_curves_geometry.get_component<GeometryComponentEditData>())
  {
    new_curves.add(*curve_edit_data);
  }
  new_curves.set_name(guide_curves_geometry.name());
  new_curves.copy_bundle_from(guide_curves_geometry);

  params.set_output("Curves"_ustr, std::move(new_curves));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeInterpolateCurves"_ustr, GEO_NODE_INTERPOLATE_CURVES);
  ntype.ui_name = "Interpolate Curves";
  ntype.ui_description = "Generate new curves on points by interpolating between existing curves";
  ntype.enum_name_legacy = "INTERPOLATE_CURVES";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_interpolate_curves_cc
