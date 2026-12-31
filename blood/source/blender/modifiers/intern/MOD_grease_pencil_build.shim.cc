/* SPDX-FileCopyrightText: 2024 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `MOD_grease_pencil_build.blood`. */

#include "BLI_array.hh"
#include "BLI_sort.hh"

#include "BLT_translation.hh"

#include "BLO_read_write.hh"

#include "DNA_object_types.h"
#include "DNA_scene_types.h"
#include "DNA_screen_types.h"

#include "DEG_depsgraph_query.hh"

#include "BKE_curves.hh"
#include "BKE_geometry_set.hh"
#include "BKE_grease_pencil.hh"
#include "BKE_lib_query.hh"
#include "BKE_modifier.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "MOD_grease_pencil_util.hh"
#include "MOD_modifiertypes.hh"
#include "MOD_ui_common.hh"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "GEO_reorder.hh"

#include "mod_grease_pencil.hh"

namespace blender {

/* The time in seconds strokes will take when the `delta_time` attribute does not exist. */
constexpr float GP_BUILD_TIME_DEFAULT_STROKES = 1.0f;

static ModifierData *new_data()
{
  GreasePencilBuildModifierData *gpmd = MEM_new<GreasePencilBuildModifierData>(__func__);
  modifier::greasepencil::init_influence_data(&gpmd->influence, false);
  return &gpmd->modifier;
}

static ModifierData *copy_data(const ModifierData *md, const int flags)
{
  const auto *omd = reinterpret_cast<const GreasePencilBuildModifierData *>(md);
  GreasePencilBuildModifierData *tomd = MEM_new<GreasePencilBuildModifierData>(__func__, *omd);
  modifier::greasepencil::copy_influence_data(&omd->influence, &tomd->influence, flags);
  return &tomd->modifier;
}

static void free_data(ModifierData *md)
{
  auto *omd = reinterpret_cast<GreasePencilBuildModifierData *>(md);
  modifier::greasepencil::free_influence_data(&omd->influence);
  MEM_delete(omd);
}

static void foreach_ID_link(ModifierData *md, Object *ob, IDWalkFunc walk, void *user_data)
{
  auto *omd = reinterpret_cast<GreasePencilBuildModifierData *>(md);
  modifier::greasepencil::foreach_influence_ID_link(&omd->influence, ob, walk, user_data);
  walk(user_data, ob, reinterpret_cast<ID **>(&omd->object), IDWALK_CB_NOP);
}

static void update_depsgraph(ModifierData *md, const ModifierUpdateDepsgraphContext *ctx)
{
  auto *mmd = reinterpret_cast<GreasePencilBuildModifierData *>(md);
  if (mmd->object != nullptr) {
    DEG_add_object_relation(ctx->node, mmd->object, DEG_OB_COMP_TRANSFORM, "Build Modifier");
  }
  DEG_add_object_relation(ctx->node, ctx->object, DEG_OB_COMP_TRANSFORM, "Build Modifier");
}

static void blend_write(BlendWriter *writer, const ID * /*id_owner*/, const ModifierData *md)
{
  const auto *mmd = reinterpret_cast<const GreasePencilBuildModifierData *>(md);

  writer->write_struct(mmd);
  modifier::greasepencil::write_influence_data(writer, &mmd->influence);
}

static void blend_read(BlendDataReader *reader, ModifierData *md)
{
  auto *mmd = reinterpret_cast<GreasePencilBuildModifierData *>(md);

  modifier::greasepencil::read_influence_data(reader, &mmd->influence);
}

static blender_mod_grease_pencil_build_Settings blood_settings(
    const GreasePencilBuildTransition transition,
    const float factor,
    const float factor_start,
    const float factor_opacity,
    const float factor_radii)
{
  blender_mod_grease_pencil_build_Settings settings = {};
  settings.factor = factor;
  settings.factor_start = factor_start;
  settings.opacity = factor_opacity;
  settings.radius = factor_radii;
  settings.reverse = transition != MOD_GREASE_PENCIL_BUILD_TRANSITION_GROW;
  settings.vanish = transition == MOD_GREASE_PENCIL_BUILD_TRANSITION_VANISH;
  return settings;
}

/** Copies the attributes of the curves and points that are kept. */
static bke::CurvesGeometry gather_curves(const bke::CurvesGeometry &curves,
                                         const Span<int> dst_to_src_curve,
                                         const Span<int> dst_to_src_point,
                                         bke::CurvesGeometry dst_curves)
{
  const bke::AttributeAccessor src_attributes = curves.attributes();
  bke::MutableAttributeAccessor dst_attributes = dst_curves.attributes_for_write();

  gather_attributes(src_attributes,
                    bke::AttrDomain::Point,
                    bke::AttrDomain::Point,
                    {},
                    dst_to_src_point,
                    dst_attributes);
  gather_attributes(src_attributes,
                    bke::AttrDomain::Curve,
                    bke::AttrDomain::Curve,
                    {},
                    dst_to_src_curve,
                    dst_attributes);

  dst_curves.update_curve_types();

  return dst_curves;
}

static bke::CurvesGeometry build_concurrent(bke::greasepencil::Drawing &drawing,
                                            bke::CurvesGeometry &curves,
                                            const IndexMask &selection,
                                            const GreasePencilBuildTimeAlignment time_alignment,
                                            const GreasePencilBuildTransition transition,
                                            const float factor,
                                            const float factor_start,
                                            const float factor_opacity,
                                            const float factor_radii,
                                            StringRefNull target_vgname)
{
  const bool has_fade = factor_start != factor;
  blender_mod_grease_pencil_build_Settings settings = blood_settings(
      transition, factor, factor_start, factor_opacity, factor_radii);
  settings.time_alignment = time_alignment;

  const int curves_num = curves.curves_num();
  const Span<int> offsets = curves.offsets();
  Array<bool> select(curves_num);
  selection.to_bools(select.as_mutable_span());
  Array<float> lengths(curves_num);
  {
    const VArray<bool> cyclic = curves.cyclic();
    const OffsetIndices<int> evaluated_points_by_curve = curves.evaluated_points_by_curve();
    const Span<float> evaluated_lengths = curves.evaluated_lengths();
    for (const int i : curves.curves_range()) {
      lengths[i] = evaluated_points_by_curve[i].is_empty() ?
                       0.0f :
                       bke::curves::evaluated_length_total_for_curve(
                           evaluated_lengths, evaluated_points_by_curve, i, cyclic[i]);
    }
  }

  Array<int> counts(curves_num, 0);
  const blender_mod_grease_pencil_build_Size size = bld_gp_build_counts(&settings,
                                                                       factor,
                                                                       true,
                                                                       BLOOD_SPAN(offsets),
                                                                       BLOOD_SPAN(select),
                                                                       BLOOD_SPAN(lengths),
                                                                       BLOOD_SPAN(counts));
  if (size.curves == 0) {
    return {};
  }
  Array<int> starts(has_fade ? curves_num : 0, 0);
  Array<int> ends(has_fade ? curves_num : 0, 0);
  bld_gp_build_counts(&settings,
                      factor_start,
                      false,
                      BLOOD_SPAN(offsets),
                      BLOOD_SPAN(select),
                      BLOOD_SPAN(lengths),
                      BLOOD_SPAN(starts));
  bld_gp_build_counts(&settings,
                      factor,
                      false,
                      BLOOD_SPAN(offsets),
                      BLOOD_SPAN(select),
                      BLOOD_SPAN(lengths),
                      BLOOD_SPAN(ends));

  MutableSpan<float> opacities = drawing.opacities_for_write();
  MutableSpan<float> radii = drawing.radii_for_write();
  bke::MutableAttributeAccessor attributes = curves.attributes_for_write();
  bke::SpanAttributeWriter<float> weights = attributes.lookup_for_write_span<float>(target_vgname);

  bke::CurvesGeometry dst_curves(size.points, size.curves);
  Array<int> dst_to_src_point(size.points, 0);
  Array<int> dst_to_src_curve(size.curves, 0);
  MutableSpan<int> dst_offsets = dst_curves.offsets_for_write();
  bld_gp_build_concurrent(&settings,
                          BLOOD_SPAN(offsets),
                          BLOOD_SPAN(counts),
                          BLOOD_SPAN(starts),
                          BLOOD_SPAN(ends),
                          BLOOD_SPAN(opacities),
                          BLOOD_SPAN(radii),
                          BLOOD_SPAN(weights.span),
                          BLOOD_SPAN(dst_offsets),
                          BLOOD_SPAN(dst_to_src_curve),
                          BLOOD_SPAN(dst_to_src_point));
  weights.finish();

  return gather_curves(curves, dst_to_src_curve, dst_to_src_point, std::move(dst_curves));
}

static bke::CurvesGeometry build_sequential(bke::greasepencil::Drawing &drawing,
                                            bke::CurvesGeometry &curves,
                                            const IndexMask &selection,
                                            const GreasePencilBuildTransition transition,
                                            const float factor,
                                            const float factor_start,
                                            const float factor_opacity,
                                            const float factor_radii,
                                            StringRefNull target_vgname)
{
  const blender_mod_grease_pencil_build_Settings settings = blood_settings(
      transition, factor, factor_start, factor_opacity, factor_radii);
  const Span<int> offsets = curves.offsets();
  Array<bool> select(curves.curves_num());
  selection.to_bools(select.as_mutable_span());

  const blender_mod_grease_pencil_build_Size size = bld_gp_build_sequential_size(
      &settings, factor, true, BLOOD_SPAN(offsets), BLOOD_SPAN(select));
  if (size.curves == 0) {
    return {};
  }
  const blender_mod_grease_pencil_build_Size start = bld_gp_build_sequential_size(
      &settings, factor_start, false, BLOOD_SPAN(offsets), BLOOD_SPAN(select));
  const blender_mod_grease_pencil_build_Size end = bld_gp_build_sequential_size(
      &settings, factor, false, BLOOD_SPAN(offsets), BLOOD_SPAN(select));

  MutableSpan<float> opacities = drawing.opacities_for_write();
  MutableSpan<float> radii = drawing.radii_for_write();
  bke::MutableAttributeAccessor attributes = curves.attributes_for_write();
  bke::SpanAttributeWriter<float> weights = attributes.lookup_for_write_span<float>(target_vgname);

  bke::CurvesGeometry dst_curves(size.points, size.curves);
  Array<int> dst_to_src_point(size.points, 0);
  Array<int> dst_to_src_curve(size.curves, 0);
  MutableSpan<int> dst_offsets = dst_curves.offsets_for_write();
  const bool complete = bld_gp_build_sequential(&settings,
                                                start.points,
                                                end.points,
                                                BLOOD_SPAN(offsets),
                                                BLOOD_SPAN(select),
                                                BLOOD_SPAN(opacities),
                                                BLOOD_SPAN(radii),
                                                BLOOD_SPAN(weights.span),
                                                BLOOD_SPAN(dst_offsets),
                                                BLOOD_SPAN(dst_to_src_curve),
                                                BLOOD_SPAN(dst_to_src_point));
  weights.finish();
  BLI_assert(complete);
  if (!complete) {
    return curves;
  }

  return gather_curves(curves, dst_to_src_curve, dst_to_src_point, std::move(dst_curves));
}

static bke::CurvesGeometry reorder_strokes(const bke::CurvesGeometry &curves,
                                           const Span<bool> select,
                                           const Object &object,
                                           MutableSpan<bool> r_selection)
{
  Array<float> values(curves.curves_num(), 0.0f);
  const blender_mod_math_V3 center = blood_vec(object.object_to_world().location());
  bld_gp_build_distances(
      &center, BLOOD_SPAN(curves.offsets()), BLOOD_V3(curves.positions()), BLOOD_SPAN(values));

  struct Pair {
    float value;
    int index;
    bool selected;
  };

  Array<Pair> distances(curves.curves_num());
  for (const int stroke : curves.curves_range()) {
    distances[stroke].value = values[stroke];
    distances[stroke].index = stroke;
    distances[stroke].selected = select[stroke];
  }

  parallel_sort(distances.begin(), distances.end(), [](const Pair &a, const Pair &b) {
    return a.value < b.value;
  });

  Array<int> new_order(curves.curves_num());
  for (const int i : curves.curves_range()) {
    new_order[i] = distances[i].index;
    r_selection[i] = distances[i].selected;
  }

  return geometry::reorder_curves_geometry(curves, new_order.as_span(), {});
}

static float get_factor_from_draw_speed(const bke::CurvesGeometry &curves,
                                        const float time_elapsed,
                                        const float speed_fac,
                                        const float max_gap,
                                        const float frame_duration)
{
  const OffsetIndices<int> points_by_curve = curves.points_by_curve();
  const bke::AttributeAccessor attributes = curves.attributes();
  const VArray<float> init_times = *attributes.lookup_or_default<float>(
      "init_time", bke::AttrDomain::Curve, 0.0f);
  const VArray<float> src_delta_times = *attributes.lookup_or_default<float>(
      "delta_time", bke::AttrDomain::Point, 0.0f);

  Array<float> delta_times(curves.points_num());

  if (const std::optional<float> src_delta_time = src_delta_times.get_if_single()) {
    delta_times.fill(*src_delta_time);
  }
  else {
    array_utils::copy(src_delta_times, delta_times.as_mutable_span());
  }

  /**
   * Make any strokes that completes in zero seconds to instead take
   * `GP_BUILD_TIME_DEFAULT_STROKES` seconds.
   */
  for (const int curve : curves.curves_range()) {
    const IndexRange points = points_by_curve[curve];
    if (delta_times[points.last()] == 0.0f && points.size() != 1) {
      for (const int point_id : points.index_range()) {
        const int point_i = points[point_id];
        delta_times[point_i] = GP_BUILD_TIME_DEFAULT_STROKES * float(point_id) /
                               float(points.size() - 1);
      }
    }
  }

  Array<float> start_times(curves.curves_num());
  start_times[0] = 0;
  float accumulated_shift_delta_time = init_times[0];
  for (const int curve : curves.curves_range().drop_front(1)) {
    const float previous_start_time = start_times[curve - 1];
    const float init_time = init_times[curve];
    const float previous_delta_time = delta_times[points_by_curve[curve - 1].last()];
    const float previous_end_time = previous_start_time + previous_delta_time;
    float shifted_start_time = init_time - accumulated_shift_delta_time;

    /* Make each stroke have no gap, if the `init_time` is at the default. */
    if (init_time == 0.0f) {
      shifted_start_time = previous_end_time;
    }

    const float gap_delta_time = math::min(math::abs(shifted_start_time - previous_end_time),
                                           max_gap);

    start_times[curve] = previous_end_time + gap_delta_time;
    accumulated_shift_delta_time += math::max(shifted_start_time - start_times[curve], 0.0f);
  }

  /* Calculates the maximum time of this frame, which is the time between the beginning of the
   * first stroke and the end of the last stroke. `start_times.last()` gives the starting time of
   * the last stroke related to frame beginning, and `delta_time.last()` gives how long that stroke
   * lasted. */
  const float max_time = start_times.last() + delta_times.last();

  /* If the time needed for building the frame is shorter than frame length, this gives the
   * percentage of time it needs to be compared to original drawing time. `max_time/speed_fac`
   * gives time after speed scaling, then divided by `frame_duration` gives the percentage. */
  const float time_compress_factor = math::max(max_time / speed_fac / frame_duration, 1.0f);

  /* Finally actual building limit is then scaled with speed factor and time compress factor. */
  const float limit = time_elapsed * speed_fac * time_compress_factor;

  for (const int curve : curves.curves_range()) {
    const float start_time = start_times[curve];
    for (const int point : points_by_curve[curve]) {
      if (start_time + delta_times[point] >= limit) {
        return math::clamp(float(point) / float(curves.points_num()), 0.0f, 1.0f);
      }
    }
  }

  return 1.0f;
}

static float get_build_factor(const GreasePencilBuildTimeMode time_mode,
                              const int current_frame,
                              const int start_frame,
                              const int frame_duration,
                              const int length,
                              const float percentage,
                              const bke::CurvesGeometry &curves,
                              const float scene_fps,
                              const float speed_fac,
                              const float max_gap,
                              const float fade)
{
  const float use_time = math::round(float(current_frame) /
                                     float(math::min(frame_duration, length)) * float(length));
  const float build_factor_frames = math::clamp(
                                        float(use_time - start_frame) / length, 0.0f, 1.0f) *
                                    (1.0f + fade);
  switch (time_mode) {
    case MOD_GREASE_PENCIL_BUILD_TIMEMODE_FRAMES:
      return build_factor_frames;
    case MOD_GREASE_PENCIL_BUILD_TIMEMODE_PERCENTAGE:
      return percentage * (1.0f + fade);
    case MOD_GREASE_PENCIL_BUILD_TIMEMODE_DRAWSPEED:
      return get_factor_from_draw_speed(curves,
                                        float(current_frame) / scene_fps,
                                        speed_fac,
                                        max_gap,
                                        float(frame_duration) / scene_fps) *
             (1.0f + fade);
  }
  BLI_assert_unreachable();
  return 0.0f;
}

static void build_drawing(const GreasePencilBuildModifierData &mmd,
                          const Object &ob,
                          bke::greasepencil::Drawing &drawing,
                          const bke::greasepencil::Drawing *previous_drawing,
                          const int current_time,
                          const int frame_duration,
                          const float scene_fps)
{
  modifier::greasepencil::ensure_no_bezier_curves(drawing);
  bke::CurvesGeometry &curves = drawing.strokes_for_write();

  if (curves.is_empty()) {
    return;
  }

  IndexMaskMemory memory;
  IndexMask selection = modifier::greasepencil::get_filtered_stroke_mask(
      &ob, curves, mmd.influence, memory);

  /* Remove a count of #prev_strokes. */
  if (mmd.mode == MOD_GREASE_PENCIL_BUILD_MODE_ADDITIVE && previous_drawing != nullptr) {
    const bke::CurvesGeometry &prev_curves = previous_drawing->strokes();
    const int prev_strokes = prev_curves.curves_num();
    const int added_strokes = curves.curves_num() - prev_strokes;
    if (added_strokes > 0) {
      Array<bool> work_on_select(curves.curves_num());
      selection.to_bools(work_on_select.as_mutable_span());
      work_on_select.as_mutable_span().take_front(prev_strokes).fill(false);
      selection = IndexMask::from_bools(work_on_select, memory);
    }
  }

  if (mmd.object) {
    const int curves_num = curves.curves_num();
    Array<bool> select(curves_num), reordered_select(curves_num);
    selection.to_bools(select);
    curves = reorder_strokes(
        curves, select.as_span(), *mmd.object, reordered_select.as_mutable_span());
    selection = IndexMask::from_bools(reordered_select, memory);
  }

  const float fade_factor = ((mmd.flag & MOD_GREASE_PENCIL_BUILD_USE_FADING) != 0) ? mmd.fade_fac :
                                                                                     0.0f;
  float factor = get_build_factor(GreasePencilBuildTimeMode(mmd.time_mode),
                                  current_time,
                                  mmd.start_delay,
                                  frame_duration,
                                  mmd.length,
                                  mmd.percentage_fac,
                                  curves,
                                  scene_fps,
                                  mmd.speed_fac,
                                  mmd.speed_maxgap,
                                  fade_factor);
  float factor_start = factor - fade_factor;
  if (mmd.transition != MOD_GREASE_PENCIL_BUILD_TRANSITION_GROW) {
    std::swap(factor, factor_start);
  }

  const GreasePencilBuildTimeAlignment use_time_alignment =
      mmd.transition != MOD_GREASE_PENCIL_BUILD_TRANSITION_GROW ?
          ((mmd.time_alignment == MOD_GREASE_PENCIL_BUILD_TIMEALIGN_START) ?
               MOD_GREASE_PENCIL_BUILD_TIMEALIGN_END :
               MOD_GREASE_PENCIL_BUILD_TIMEALIGN_START) :
          mmd.time_alignment;
  switch (mmd.mode) {
    default:
    case MOD_GREASE_PENCIL_BUILD_MODE_SEQUENTIAL:
      curves = build_sequential(drawing,
                                curves,
                                selection,
                                mmd.transition,
                                factor,
                                factor_start,
                                mmd.fade_opacity_strength,
                                mmd.fade_thickness_strength,
                                mmd.target_vgname);
      break;
    case MOD_GREASE_PENCIL_BUILD_MODE_CONCURRENT:
      curves = build_concurrent(drawing,
                                curves,
                                selection,
                                use_time_alignment,
                                mmd.transition,
                                factor,
                                factor_start,
                                mmd.fade_opacity_strength,
                                mmd.fade_thickness_strength,
                                mmd.target_vgname);
      break;
    case MOD_GREASE_PENCIL_BUILD_MODE_ADDITIVE:
      curves = build_sequential(drawing,
                                curves,
                                selection,
                                mmd.transition,
                                factor,
                                factor_start,
                                mmd.fade_opacity_strength,
                                mmd.fade_thickness_strength,
                                mmd.target_vgname);
      break;
  }

  drawing.tag_topology_changed();
}

static void modify_geometry_set(ModifierData *md,
                                const ModifierEvalContext *ctx,
                                bke::GeometrySet *geometry_set)
{
  const auto *mmd = reinterpret_cast<GreasePencilBuildModifierData *>(md);

  if (!geometry_set->has_grease_pencil()) {
    return;
  }

  GreasePencil &grease_pencil = *geometry_set->get_grease_pencil_for_write();
  const int eval_frame = grease_pencil.runtime->eval_frame;

  IndexMaskMemory mask_memory;
  const IndexMask layer_mask = modifier::greasepencil::get_filtered_layer_mask(
      grease_pencil, mmd->influence, mask_memory);
  const Vector<modifier::greasepencil::LayerDrawingInfo> drawing_infos =
      modifier::greasepencil::get_drawing_infos_by_layer(grease_pencil, layer_mask, eval_frame);

  if (mmd->flag & MOD_GREASE_PENCIL_BUILD_RESTRICT_TIME) {
    if (eval_frame < mmd->start_frame || eval_frame > mmd->end_frame) {
      return;
    }
  }

  const Scene &scene = *DEG_get_evaluated_scene(ctx->depsgraph);
  const float scene_fps = float(scene.r.frs_sec) / scene.r.frs_sec_base;
  const Span<const bke::greasepencil::Layer *> layers = grease_pencil.layers();

  threading::parallel_for_each(
      drawing_infos, [&](modifier::greasepencil::LayerDrawingInfo drawing_info) {
        const bke::greasepencil::Layer &layer = *layers[drawing_info.layer_index];

        /* This will always return a valid start frame because we're iterating over the valid
         * drawings on `eval_frame`. Each drawing will have a start frame. */
        const int start_frame = *layer.start_frame_at(eval_frame);
        BLI_assert(start_frame <= eval_frame);

        const bke::greasepencil::Drawing *prev_drawing = grease_pencil.get_drawing_at(
            layer, start_frame - 1);

        const int relative_start_frame = eval_frame - start_frame;

        const int frame_index = layer.sorted_keys_index_at(eval_frame);
        BLI_assert(frame_index != -1);

        int frame_duration = INT_MAX;
        if (frame_index != layer.sorted_keys().index_range().last()) {
          const int next_frame = layer.sorted_keys()[frame_index + 1];
          frame_duration = math::distance(start_frame, next_frame);
        }

        build_drawing(*mmd,
                      *ctx->object,
                      *drawing_info.drawing,
                      prev_drawing,
                      relative_start_frame,
                      frame_duration,
                      scene_fps);
      });
}

static void panel_draw(const bContext *C, Panel *panel)
{
  ui::Layout &layout = *panel->layout;

  PointerRNA ob_ptr;
  PointerRNA *ptr = modifier_panel_get_property_pointers(panel, &ob_ptr);

  const GreasePencilBuildMode mode = RNA_enum_get<GreasePencilBuildMode>(ptr, "mode");
  GreasePencilBuildTimeMode time_mode = RNA_enum_get<GreasePencilBuildTimeMode>(ptr, "time_mode");

  layout.use_property_split_set(true);

  /* First: Build mode and build settings. */
  layout.prop(ptr, "mode", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  if (mode == MOD_GREASE_PENCIL_BUILD_MODE_SEQUENTIAL) {
    layout.prop(ptr, "transition", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  }
  if (mode == MOD_GREASE_PENCIL_BUILD_MODE_CONCURRENT) {
    /* Concurrent mode doesn't support MOD_GREASE_PENCIL_BUILD_TIMEMODE_DRAWSPEED, so unset it. */
    if (time_mode == MOD_GREASE_PENCIL_BUILD_TIMEMODE_DRAWSPEED) {
      RNA_enum_set(ptr, "time_mode", MOD_GREASE_PENCIL_BUILD_TIMEMODE_FRAMES);
      time_mode = MOD_GREASE_PENCIL_BUILD_TIMEMODE_FRAMES;
    }
    layout.prop(ptr, "transition", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  }
  layout.separator();

  /* Second: Time mode and time settings. */

  layout.prop(ptr, "time_mode", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  if (mode == MOD_GREASE_PENCIL_BUILD_MODE_CONCURRENT) {
    layout.prop(ptr, "concurrent_time_alignment", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  }
  switch (time_mode) {
    case MOD_GREASE_PENCIL_BUILD_TIMEMODE_DRAWSPEED:
      layout.prop(ptr, "speed_factor", UI_ITEM_NONE, std::nullopt, ICON_NONE);
      layout.prop(ptr, "speed_maxgap", UI_ITEM_NONE, std::nullopt, ICON_NONE);
      break;
    case MOD_GREASE_PENCIL_BUILD_TIMEMODE_FRAMES:
      layout.prop(ptr, "length", UI_ITEM_NONE, IFACE_("Frames"), ICON_NONE);
      if (mode != MOD_GREASE_PENCIL_BUILD_MODE_ADDITIVE) {
        layout.prop(ptr, "start_delay", UI_ITEM_NONE, std::nullopt, ICON_NONE);
      }
      break;
    case MOD_GREASE_PENCIL_BUILD_TIMEMODE_PERCENTAGE:
      layout.prop(ptr, "percentage_factor", UI_ITEM_NONE, std::nullopt, ICON_NONE);
      break;
    default:
      break;
  }
  layout.separator();
  layout.prop(ptr, "object", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  ui::PanelLayout restrict_frame_range_layout = layout.panel_prop_with_bool_header(
      C,
      ptr,
      "open_frame_range_panel",
      ptr,
      "use_restrict_frame_range",
      IFACE_("Effective Range"));
  if (ui::Layout *panel = restrict_frame_range_layout.body) {
    const bool active = RNA_boolean_get(ptr, "use_restrict_frame_range");
    ui::Layout &col = panel->column(false);
    col.active_set(active);
    col.prop(ptr, "frame_start", UI_ITEM_NONE, IFACE_("Start"), ICON_NONE);
    col.prop(ptr, "frame_end", UI_ITEM_NONE, IFACE_("End"), ICON_NONE);
  }
  ui::PanelLayout fading_layout = layout.panel_prop_with_bool_header(
      C, ptr, "open_fading_panel", ptr, "use_fading", IFACE_("Fading"));
  if (ui::Layout *panel = fading_layout.body) {
    const bool active = RNA_boolean_get(ptr, "use_fading");
    ui::Layout &col = panel->column(false);
    col.active_set(active);

    col.prop(ptr, "fade_factor", UI_ITEM_NONE, IFACE_("Factor"), ICON_NONE);

    ui::Layout &subcol = col.column(true);
    subcol.prop(ptr, "fade_thickness_strength", UI_ITEM_NONE, IFACE_("Thickness"), ICON_NONE);
    subcol.prop(ptr, "fade_opacity_strength", UI_ITEM_NONE, IFACE_("Opacity"), ICON_NONE);

    col.prop_search(
        ptr, "target_vertex_group", &ob_ptr, "vertex_groups", IFACE_("Weight Output"), ICON_NONE);
  }

  if (ui::Layout *influence_panel = layout.panel_prop(
          C, ptr, "open_influence_panel", IFACE_("Influence")))
  {
    modifier::greasepencil::draw_layer_filter_settings(C, *influence_panel, ptr);
    modifier::greasepencil::draw_material_filter_settings(C, *influence_panel, ptr);
  }

  modifier_error_message_draw(layout, ptr);
}

static void panel_register(ARegionType *region_type)
{
  modifier_panel_register(region_type, eModifierType_GreasePencilBuild, panel_draw);
}

ModifierTypeInfo modifierType_GreasePencilBuild = {
    /*idname*/ "GreasePencilBuildModifier",
    /*name*/ N_("Build"),
    /*struct_name*/ "GreasePencilBuildModifierData",
    /*struct_size*/ sizeof(GreasePencilBuildModifierData),
    /*srna*/ &RNA_GreasePencilBuildModifier,
    /*type*/ ModifierTypeType::Nonconstructive,
    /*flags*/
    eModifierTypeFlag_AcceptsGreasePencil | eModifierTypeFlag_EnableInEditmode |
        eModifierTypeFlag_SupportsEditmode,
    /*icon*/ ICON_MOD_LENGTH,

    /*new_data*/ new_data,
    /*copy_data*/ copy_data,
    /*free_data*/ free_data,

    /*deform_verts*/ nullptr,
    /*deform_matrices*/ nullptr,
    /*deform_verts_EM*/ nullptr,
    /*deform_matrices_EM*/ nullptr,
    /*modify_mesh*/ nullptr,
    /*modify_geometry_set*/ modify_geometry_set,

    /*required_data_mask*/ nullptr,
    /*is_disabled*/ nullptr,
    /*update_depsgraph*/ update_depsgraph,
    /*depends_on_time*/ nullptr,
    /*depends_on_normals*/ nullptr,
    /*foreach_ID_link*/ foreach_ID_link,
    /*foreach_tex_link*/ nullptr,
    /*free_runtime_data*/ nullptr,
    /*panel_register*/ panel_register,
    /*blend_write*/ blend_write,
    /*blend_read*/ blend_read,
};

}  // namespace blender
