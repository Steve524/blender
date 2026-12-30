/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `smaa.blood`. */

#include "BLI_assert.hh"
#include "BLI_math_vector.hh"

#include "IMB_colormanagement.hh"

#include "GPU_shader.hh"
#include "GPU_texture.hh"

#include "COM_context.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "COM_algorithm_smaa.hh"

#include "COM_smaa_precomputed_textures.hh"

#include "pixels.hh"

namespace blender::compositor {

/* Rows per task to detect edges. A task also needs the luminance of three rows around its own. */
static constexpr int64_t ROW_GRAIN = 16;

static float3 get_luminance_coefficients(ResultType type)
{
  switch (type) {
    case ResultType::Color: {
      float3 luminance_coefficients;
      IMB_colormanagement_get_luminance_coefficients(luminance_coefficients);
      return luminance_coefficients;
    }
    case ResultType::Float:
      return float3(1.0f, 0.0f, 0.0f);
    default:
      break;
  }

  BLI_assert_unreachable();
  return float3(0.0f);
}

static Result detect_edges_gpu(Context &context,
                               const Result &input,
                               const float threshold,
                               const float local_contrast_adaptation_factor)
{
  gpu::Shader *shader = context.get_shader("compositor_smaa_edge_detection");
  GPU_shader_bind(shader);

  const float3 luminance_coefficients = get_luminance_coefficients(input.type());
  GPU_shader_uniform_3fv(shader, "luminance_coefficients", luminance_coefficients);
  GPU_shader_uniform_1f(shader, "smaa_threshold", threshold);
  GPU_shader_uniform_1f(
      shader, "smaa_local_contrast_adaptation_factor", local_contrast_adaptation_factor);

  GPU_texture_filter_mode(input, true);
  input.bind_as_texture(shader, "input_tx");

  Result edges = context.create_result(ResultType::Color);
  edges.allocate_texture(input.domain());
  edges.bind_as_image(shader, "edges_img");

  compute_dispatch_threads_at_least(shader, input.domain().data_size);

  GPU_shader_unbind();
  input.unbind_as_texture();
  edges.unbind_as_image();

  return edges;
}

static Result detect_edges_cpu(Context &context,
                               const Result &input,
                               const float threshold,
                               const float local_contrast_adaptation_factor)
{
  const float3 luminance_coefficients = get_luminance_coefficients(input.type());

  Result edges = context.create_result(ResultType::Float2);
  edges.allocate_texture(input.domain());

  const int2 size = input.domain().data_size;
  const Span<float> pixels = blood_pixels(input);
  blood_parallel_rows(edges, ROW_GRAIN, [&](const int64_t first, MutableSpan<float> rows) {
    bld_smaa_detect_edges(pixels.data(),
                          pixels.size(),
                          input.type() == ResultType::Color ? 4 : 1,
                          size.x,
                          size.y,
                          threshold,
                          &luminance_coefficients.x,
                          3,
                          local_contrast_adaptation_factor,
                          int(first),
                          rows.data(),
                          rows.size());
  });

  return edges;
}

static Result detect_edges(Context &context,
                           const Result &input,
                           const float threshold,
                           const float local_contrast_adaptation_factor)
{
  if (context.use_gpu()) {
    return detect_edges_gpu(context, input, threshold, local_contrast_adaptation_factor);
  }

  return detect_edges_cpu(context, input, threshold, local_contrast_adaptation_factor);
}

static Result calculate_blending_weights_gpu(Context &context,
                                             const Result &edges,
                                             const int corner_rounding)
{
  gpu::Shader *shader = context.get_shader("compositor_smaa_blending_weight_calculation");
  GPU_shader_bind(shader);

  GPU_shader_uniform_1i(shader, "smaa_corner_rounding", corner_rounding);

  GPU_texture_filter_mode(edges, true);
  edges.bind_as_texture(shader, "edges_tx");

  const SMAAPrecomputedTextures &smaa_precomputed_textures =
      context.cache_manager().smaa_precomputed_textures.get(context);
  smaa_precomputed_textures.bind_area_texture(shader, "area_tx");
  smaa_precomputed_textures.bind_search_texture(shader, "search_tx");

  Result weights = context.create_result(ResultType::Float4);
  weights.allocate_texture(edges.domain());
  weights.bind_as_image(shader, "weights_img");

  compute_dispatch_threads_at_least(shader, edges.domain().data_size);

  GPU_shader_unbind();
  edges.unbind_as_texture();
  smaa_precomputed_textures.unbind_area_texture();
  smaa_precomputed_textures.unbind_search_texture();
  weights.unbind_as_image();

  return weights;
}

static Result calculate_blending_weights_cpu(Context &context,
                                             const Result &edges,
                                             const int corner_rounding)
{
  const SMAAPrecomputedTextures &smaa_precomputed_textures =
      context.cache_manager().smaa_precomputed_textures.get(context);

  Result weights_result = context.create_result(ResultType::Float4);
  weights_result.allocate_texture(edges.domain());

  const int2 size = edges.domain().data_size;
  const Span<float> edge_pixels = blood_pixels(edges);
  const Span<float> area = blood_pixels(smaa_precomputed_textures.area_texture);
  const Span<float> search = blood_pixels(smaa_precomputed_textures.search_texture);
  blood_parallel_rows(weights_result, 1, [&](const int64_t first, MutableSpan<float> rows) {
    bld_smaa_blending_weights(edge_pixels.data(),
                              edge_pixels.size(),
                              area.data(),
                              area.size(),
                              search.data(),
                              search.size(),
                              size.x,
                              size.y,
                              corner_rounding,
                              int(first),
                              rows.data(),
                              rows.size());
  });

  return weights_result;
}

static Result calculate_blending_weights(Context &context,
                                         const Result &edges,
                                         const int corner_rounding)
{
  if (context.use_gpu()) {
    return calculate_blending_weights_gpu(context, edges, corner_rounding);
  }

  return calculate_blending_weights_cpu(context, edges, corner_rounding);
}

static const char *get_blend_shader_name(ResultType type)
{
  switch (type) {
    case ResultType::Color:
      return "compositor_smaa_neighborhood_blending_float4";
    case ResultType::Float:
      return "compositor_smaa_neighborhood_blending_float";
    default:
      break;
  }

  BLI_assert_unreachable();
  return "";
}

static void blend_neighborhood_gpu(Context &context,
                                   const Result &input,
                                   const Result &weights,
                                   Result &output)
{
  gpu::Shader *shader = context.get_shader(get_blend_shader_name(input.type()));
  GPU_shader_bind(shader);

  GPU_texture_filter_mode(input, true);
  input.bind_as_texture(shader, "input_tx");

  GPU_texture_filter_mode(weights, true);
  weights.bind_as_texture(shader, "weights_tx");

  output.allocate_texture(input.domain());
  output.bind_as_image(shader, "output_img");

  compute_dispatch_threads_at_least(shader, input.domain().data_size);

  GPU_shader_unbind();
  input.unbind_as_texture();
  weights.unbind_as_texture();
  output.unbind_as_image();
}

static void blend_neighborhood_cpu(const Result &input, const Result &weights, Result &output)
{
  output.allocate_texture(input.domain());

  const int2 size = input.domain().data_size;

  const Span<float> pixels = blood_pixels(input);
  const Span<float> weight_pixels = blood_pixels(weights);
  blood_parallel_rows(output, 1, [&](const int64_t first, MutableSpan<float> rows) {
    bld_smaa_blend(pixels.data(),
                   pixels.size(),
                   weight_pixels.data(),
                   weight_pixels.size(),
                   input.type() == ResultType::Color ? 4 : 1,
                   size.x,
                   size.y,
                   int(first),
                   rows.data(),
                   rows.size());
  });
}

static void blend_neighborhood(Context &context,
                               const Result &input,
                               const Result &weights,
                               Result &output)
{
  if (context.use_gpu()) {
    blend_neighborhood_gpu(context, input, weights, output);
  }
  else {
    blend_neighborhood_cpu(input, weights, output);
  }
}

void smaa(Context &context,
          const Result &input,
          Result &output,
          const float threshold,
          const float local_contrast_adaptation_factor,
          const int corner_rounding)
{
  if (input.is_single_value()) {
    output.share_data(input);
    return;
  }

  Result edges = detect_edges(context, input, threshold, local_contrast_adaptation_factor);
  Result weights = calculate_blending_weights(context, edges, corner_rounding);
  edges.reset();
  blend_neighborhood(context, input, weights, output);
}

}  // namespace blender::compositor
