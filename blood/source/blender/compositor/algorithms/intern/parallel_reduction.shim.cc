/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `parallel_reduction.blood`. */

#include <limits>

#include "BLI_index_range.hh"
#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_task.hh"

#include "MEM_guardedalloc.h"

#include "GPU_compute.hh"
#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_texture.hh"
#include "GPU_texture_pool.hh"

#include "COM_context.hh"
#include "COM_result.hh"

#include "COM_algorithm_parallel_reduction.hh"

#include "pixels.hh"

namespace blender::compositor {

/* Reduces the given texture into a single value and returns it. The return value should be freed
 * by a call to MEM_delete. The return value is either a pointer to a float, or a pointer to an
 * array of floats that represents a vector. This depends on the given format, which should be
 * compatible with the reduction shader.
 *
 * The given reduction shader should be bound when calling the function and the shader is expected
 * to be derived from the compositor_parallel_reduction.glsl shader, see that file for more
 * information. Also see the compositor_parallel_reduction_info.hh file for example shader
 * definitions. */
static float *parallel_reduction_dispatch(gpu::Texture *texture,
                                          gpu::Shader *shader,
                                          gpu::TextureFormat format)
{
  GPU_shader_uniform_1b(shader, "is_initial_reduction", true);

  gpu::Texture *texture_to_reduce = texture;
  int2 size_to_reduce = int2(GPU_texture_width(texture), GPU_texture_height(texture));

  /* Dispatch the reduction shader until the texture reduces to a single pixel. */
  while (size_to_reduce != int2(1)) {
    const int2 reduced_size = math::divide_ceil(size_to_reduce, int2(16));
    gpu::Texture *reduced_texture = gpu::TexturePool::get().acquire_texture_2d(
        reduced_size, 1, format, GPU_TEXTURE_USAGE_GENERAL);

    GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH);
    const int texture_image_unit = GPU_shader_get_sampler_binding(shader, "input_tx");
    GPU_texture_bind(texture_to_reduce, texture_image_unit);

    const int image_unit = GPU_shader_get_sampler_binding(shader, "output_img");
    GPU_texture_image_bind(reduced_texture, image_unit);

    GPU_compute_dispatch(shader, reduced_size.x, reduced_size.y, 1);

    GPU_texture_image_unbind(reduced_texture);
    GPU_texture_unbind(texture_to_reduce);

    /* Release the input texture only if it is not the source texture, since the source texture is
     * not acquired or owned by the function. */
    if (texture_to_reduce != texture) {
      gpu::TexturePool::get().release_texture(texture_to_reduce);
    }

    texture_to_reduce = reduced_texture;
    size_to_reduce = reduced_size;

    GPU_shader_uniform_1b(shader, "is_initial_reduction", false);
  }

  GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE);
  float *pixel = static_cast<float *>(GPU_texture_read(texture_to_reduce, GPU_DATA_FLOAT, 0));

  /* Release the final texture only if it is not the source texture, since the source texture is
   * not acquired or owned by the function. */
  if (texture_to_reduce != texture) {
    gpu::TexturePool::get().release_texture(texture_to_reduce);
  }

  return pixel;
}

/* Reduces the floats of an image in parallel over its rows. The given function gets the floats of
 * some rows as well as the result of the pixels before, and returns the new result. The reduction
 * function gets two values and returns their reduction. */
template<typename Value, typename Function, typename Reduction>
static Value parallel_reduce(const Result &input,
                             const Value &identity,
                             const Function &function,
                             const Reduction &reduction)
{
  const int2 size = input.domain().data_size;
  const Span<float> pixels = blood_pixels(input);
  const int64_t row_size = size.y == 0 ? 0 : pixels.size() / size.y;
  return threading::parallel_reduce(
      IndexRange(size.y),
      64,
      identity,
      [&](const IndexRange rows, const Value &initial_value) {
        return function(pixels.slice(rows.start() * row_size, rows.size() * row_size),
                        initial_value);
      },
      reduction);
}

static blender_compositor_parallel_reduction_Coefficients blood_coefficients(
    const float3 &luminance_coefficients)
{
  return {luminance_coefficients.x, luminance_coefficients.y, luminance_coefficients.z};
}

/* --------------------------------------------------------------------
 * Sum Reductions.
 */

static float4 sum_color_gpu(Context &context, const Result &input)
{
  gpu::Shader *shader = context.get_shader("compositor_sum_color", ResultPrecision::Full);
  GPU_shader_bind(shader);

  float *reduced_value = parallel_reduction_dispatch(
      input, shader, Result::gpu_texture_format(ResultType::Color, ResultPrecision::Full));
  const float4 sum = float4(reduced_value);
  MEM_delete(reduced_value);
  GPU_shader_unbind();

  return sum;
}

static float4 sum_color_cpu(const Result &input)
{
  return float4(parallel_reduce(
      input,
      double4(0.0),
      [&](const Span<float> pixels, double4 result) {
        bld_parallel_reduction_sum_color(pixels.data(), pixels.size(), &result.x, 4);
        return result;
      },
      [&](const double4 &a, const double4 &b) { return a + b; }));
}

float4 sum_color(Context &context, const Result &input)
{
  if (context.use_gpu()) {
    return sum_color_gpu(context, input);
  }

  return sum_color_cpu(input);
}

static float sum_log_luminance_gpu(Context &context,
                                   const Result &input,
                                   const float3 &luminance_coefficients)
{
  gpu::Shader *shader = context.get_shader("compositor_sum_log_luminance", ResultPrecision::Full);
  GPU_shader_bind(shader);

  GPU_shader_uniform_3fv(shader, "luminance_coefficients", luminance_coefficients);

  float *reduced_value = parallel_reduction_dispatch(
      input, shader, Result::gpu_texture_format(ResultType::Float, ResultPrecision::Full));
  const float sum = *reduced_value;
  MEM_delete(reduced_value);
  GPU_shader_unbind();

  return sum;
}

static float sum_log_luminance_cpu(const Result &input, const float3 &luminance_coefficients)
{
  const auto coefficients = blood_coefficients(luminance_coefficients);
  return float(parallel_reduce(
      input,
      0.0,
      [&](const Span<float> pixels, double result) {
        return bld_parallel_reduction_sum_log_luminance(
            pixels.data(), pixels.size(), &coefficients, result);
      },
      [&](const double &a, const double &b) { return a + b; }));
}

float sum_log_luminance(Context &context,
                        const Result &input,
                        const float3 &luminance_coefficients)
{
  if (context.use_gpu()) {
    return sum_log_luminance_gpu(context, input, luminance_coefficients);
  }

  return sum_log_luminance_cpu(input, luminance_coefficients);
}

/* --------------------------------------------------------------------
 * Sum Of Squared Difference Reductions.
 */

static float4 sum_squared_difference_color_gpu(Context &context,
                                               const Result &input,
                                               const float4 subtrahend)
{
  gpu::Shader *shader = context.get_shader("compositor_sum_squared_difference_color",
                                           ResultPrecision::Full);
  GPU_shader_bind(shader);

  GPU_shader_uniform_4fv(shader, "subtrahend", subtrahend);

  float *reduced_value = parallel_reduction_dispatch(
      input, shader, Result::gpu_texture_format(ResultType::Color, ResultPrecision::Full));
  const float4 sum = float4(reduced_value);
  MEM_delete(reduced_value);
  GPU_shader_unbind();

  return sum;
}

static float4 sum_squared_difference_color_cpu(const Result &input, const float4 subtrahend)
{
  return float4(parallel_reduce(
      input,
      double4(0.0),
      [&](const Span<float> pixels, double4 result) {
        bld_parallel_reduction_sum_squared_difference_color(
            pixels.data(), pixels.size(), &subtrahend.x, 4, &result.x, 4);
        return result;
      },
      [&](const double4 &a, const double4 &b) { return a + b; }));
}

float4 sum_squared_difference_color(Context &context, const Result &input, const float4 subtrahend)
{
  BLI_assert(input.type() == ResultType::Color);
  if (context.use_gpu()) {
    return sum_squared_difference_color_gpu(context, input, subtrahend);
  }

  return sum_squared_difference_color_cpu(input, subtrahend);
}

/* --------------------------------------------------------------------
 * Minimum Reductions.
 */

static float minimum_float_gpu(Context &context, const Result &input)
{
  gpu::Shader *shader = context.get_shader("compositor_minimum_float", ResultPrecision::Full);
  GPU_shader_bind(shader);

  float *reduced_value = parallel_reduction_dispatch(
      input, shader, Result::gpu_texture_format(ResultType::Float, ResultPrecision::Full));
  const float minimum = *reduced_value;
  MEM_delete(reduced_value);
  GPU_shader_unbind();

  return minimum;
}

static float minimum_float_cpu(const Result &input)
{
  return float(parallel_reduce(
      input,
      std::numeric_limits<float>::max(),
      [&](const Span<float> pixels, float result) {
        return bld_parallel_reduction_limit_float(pixels.data(), pixels.size(), false, result);
      },
      [&](const float &a, const float &b) { return math::min(a, b); }));
}

float minimum_float(Context &context, const Result &input)
{
  if (context.use_gpu()) {
    return minimum_float_gpu(context, input);
  }

  return minimum_float_cpu(input);
}

static Color minimum_color_cpu(const Result &input)
{
  return Color(parallel_reduce(
      input,
      float4(std::numeric_limits<float>::max()),
      [&](const Span<float> pixels, float4 result) {
        bld_parallel_reduction_limit_color(pixels.data(), pixels.size(), false, &result.x, 4);
        return result;
      },
      [&](const float4 &a, const float4 &b) { return math::min(a, b); }));
}

static Color minimum_color_gpu(Context &context, const Result &input)
{
  gpu::Shader *shader = context.get_shader("compositor_minimum_float4", ResultPrecision::Full);
  GPU_shader_bind(shader);

  float *reduced_value = parallel_reduction_dispatch(
      input, shader, Result::gpu_texture_format(ResultType::Color, ResultPrecision::Full));
  const Color minimum = reduced_value;
  MEM_delete(reduced_value);
  GPU_shader_unbind();

  return minimum;
}

Color minimum_color(Context &context, const Result &input)
{
  if (context.use_gpu()) {
    return minimum_color_gpu(context, input);
  }

  return minimum_color_cpu(input);
}

static float minimum_luminance_gpu(Context &context,
                                   const Result &input,
                                   const float3 &luminance_coefficients)
{
  gpu::Shader *shader = context.get_shader("compositor_minimum_luminance", ResultPrecision::Full);
  GPU_shader_bind(shader);

  GPU_shader_uniform_3fv(shader, "luminance_coefficients", luminance_coefficients);

  float *reduced_value = parallel_reduction_dispatch(
      input, shader, Result::gpu_texture_format(ResultType::Float, ResultPrecision::Full));
  const float minimum = *reduced_value;
  MEM_delete(reduced_value);
  GPU_shader_unbind();

  return minimum;
}

static float minimum_luminance_cpu(const Result &input, const float3 &luminance_coefficients)
{
  const auto coefficients = blood_coefficients(luminance_coefficients);
  return float(parallel_reduce(
      input,
      std::numeric_limits<float>::max(),
      [&](const Span<float> pixels, float result) {
        return bld_parallel_reduction_limit_luminance(
            pixels.data(), pixels.size(), false, &coefficients, result);
      },
      [&](const float &a, const float &b) { return math::min(a, b); }));
}

float minimum_luminance(Context &context,
                        const Result &input,
                        const float3 &luminance_coefficients)
{
  if (context.use_gpu()) {
    return minimum_luminance_gpu(context, input, luminance_coefficients);
  }

  return minimum_luminance_cpu(input, luminance_coefficients);
}

static float minimum_float_in_range_gpu(Context &context,
                                        const Result &input,
                                        const float lower_bound,
                                        const float upper_bound)
{
  gpu::Shader *shader = context.get_shader("compositor_minimum_float_in_range",
                                           ResultPrecision::Full);
  GPU_shader_bind(shader);

  GPU_shader_uniform_1f(shader, "lower_bound", lower_bound);
  GPU_shader_uniform_1f(shader, "upper_bound", upper_bound);

  float *reduced_value = parallel_reduction_dispatch(
      input, shader, Result::gpu_texture_format(ResultType::Float, ResultPrecision::Full));
  const float minimum = *reduced_value;
  MEM_delete(reduced_value);
  GPU_shader_unbind();

  return minimum;
}

static float minimum_float_in_range_cpu(const Result &input,
                                        const float lower_bound,
                                        const float upper_bound)
{
  return float(parallel_reduce(
      input,
      upper_bound,
      [&](const Span<float> pixels, float result) {
        return bld_parallel_reduction_limit_float_in_range(
            pixels.data(), pixels.size(), false, lower_bound, upper_bound, result);
      },
      [&](const float &a, const float &b) { return math::min(a, b); }));
}

float minimum_float_in_range(Context &context,
                             const Result &input,
                             const float lower_bound,
                             const float upper_bound)
{
  if (context.use_gpu()) {
    return minimum_float_in_range_gpu(context, input, lower_bound, upper_bound);
  }

  return minimum_float_in_range_cpu(input, lower_bound, upper_bound);
}

/* --------------------------------------------------------------------
 * Maximum Reductions.
 */

static float maximum_float_gpu(Context &context, const Result &input)
{
  gpu::Shader *shader = context.get_shader("compositor_maximum_float", ResultPrecision::Full);
  GPU_shader_bind(shader);

  float *reduced_value = parallel_reduction_dispatch(
      input, shader, Result::gpu_texture_format(ResultType::Float, ResultPrecision::Full));
  const float maximum = *reduced_value;
  MEM_delete(reduced_value);
  GPU_shader_unbind();

  return maximum;
}

static float maximum_float_cpu(const Result &input)
{
  return float(parallel_reduce(
      input,
      std::numeric_limits<float>::lowest(),
      [&](const Span<float> pixels, float result) {
        return bld_parallel_reduction_limit_float(pixels.data(), pixels.size(), true, result);
      },
      [&](const float &a, const float &b) { return math::max(a, b); }));
}

float maximum_float(Context &context, const Result &input)
{
  if (context.use_gpu()) {
    return maximum_float_gpu(context, input);
  }

  return maximum_float_cpu(input);
}

static float2 maximum_float2_gpu(Context &context, const Result &input)
{
  gpu::Shader *shader = context.get_shader("compositor_maximum_float2", ResultPrecision::Full);
  GPU_shader_bind(shader);

  float *reduced_value = parallel_reduction_dispatch(
      input, shader, Result::gpu_texture_format(ResultType::Float2, ResultPrecision::Full));
  const float2 maximum = reduced_value;
  MEM_delete(reduced_value);
  GPU_shader_unbind();

  return maximum;
}

static float2 maximum_float2_cpu(const Result &input)
{
  return float2(parallel_reduce(
      input,
      float2(std::numeric_limits<float>::lowest()),
      [&](const Span<float> pixels, float2 result) {
        bld_parallel_reduction_maximum_float2(pixels.data(), pixels.size(), &result.x, 2);
        return result;
      },
      [&](const float2 &a, const float2 &b) { return math::max(a, b); }));
}

float2 maximum_float2(Context &context, const Result &input)
{
  if (context.use_gpu()) {
    return maximum_float2_gpu(context, input);
  }

  return maximum_float2_cpu(input);
}

static Color maximum_color_gpu(Context &context, const Result &input)
{
  gpu::Shader *shader = context.get_shader("compositor_maximum_float4", ResultPrecision::Full);
  GPU_shader_bind(shader);

  float *reduced_value = parallel_reduction_dispatch(
      input, shader, Result::gpu_texture_format(ResultType::Color, ResultPrecision::Full));
  const Color maximum = Color(reduced_value);
  MEM_delete(reduced_value);
  GPU_shader_unbind();

  return maximum;
}

static Color maximum_color_cpu(const Result &input)
{
  return Color(parallel_reduce(
      input,
      float4(std::numeric_limits<float>::lowest()),
      [&](const Span<float> pixels, float4 result) {
        bld_parallel_reduction_limit_color(pixels.data(), pixels.size(), true, &result.x, 4);
        return result;
      },
      [&](const float4 &a, const float4 &b) { return math::max(a, b); }));
}

Color maximum_color(Context &context, const Result &input)
{
  if (context.use_gpu()) {
    return maximum_color_gpu(context, input);
  }

  return maximum_color_cpu(input);
}

static float maximum_luminance_gpu(Context &context,
                                   const Result &input,
                                   const float3 &luminance_coefficients)
{
  gpu::Shader *shader = context.get_shader("compositor_maximum_luminance", ResultPrecision::Full);
  GPU_shader_bind(shader);

  GPU_shader_uniform_3fv(shader, "luminance_coefficients", luminance_coefficients);

  float *reduced_value = parallel_reduction_dispatch(
      input, shader, Result::gpu_texture_format(ResultType::Float, ResultPrecision::Full));
  const float maximum = *reduced_value;
  MEM_delete(reduced_value);
  GPU_shader_unbind();

  return maximum;
}

static float maximum_luminance_cpu(const Result &input, const float3 &luminance_coefficients)
{
  const auto coefficients = blood_coefficients(luminance_coefficients);
  return float(parallel_reduce(
      input,
      std::numeric_limits<float>::lowest(),
      [&](const Span<float> pixels, float result) {
        return bld_parallel_reduction_limit_luminance(
            pixels.data(), pixels.size(), true, &coefficients, result);
      },
      [&](const float &a, const float &b) { return math::max(a, b); }));
}

float maximum_luminance(Context &context,
                        const Result &input,
                        const float3 &luminance_coefficients)
{
  if (context.use_gpu()) {
    return maximum_luminance_gpu(context, input, luminance_coefficients);
  }

  return maximum_luminance_cpu(input, luminance_coefficients);
}

static float maximum_float_in_range_gpu(Context &context,
                                        const Result &input,
                                        const float lower_bound,
                                        const float upper_bound)
{
  gpu::Shader *shader = context.get_shader("compositor_maximum_float_in_range",
                                           ResultPrecision::Full);
  GPU_shader_bind(shader);

  GPU_shader_uniform_1f(shader, "lower_bound", lower_bound);
  GPU_shader_uniform_1f(shader, "upper_bound", upper_bound);

  float *reduced_value = parallel_reduction_dispatch(
      input, shader, Result::gpu_texture_format(ResultType::Float, ResultPrecision::Full));
  const float maximum = *reduced_value;
  MEM_delete(reduced_value);
  GPU_shader_unbind();

  return maximum;
}

static float maximum_float_in_range_cpu(const Result &input,
                                        const float lower_bound,
                                        const float upper_bound)
{
  return float(parallel_reduce(
      input,
      lower_bound,
      [&](const Span<float> pixels, float result) {
        return bld_parallel_reduction_limit_float_in_range(
            pixels.data(), pixels.size(), true, lower_bound, upper_bound, result);
      },
      [&](const float &a, const float &b) { return math::max(a, b); }));
}

float maximum_float_in_range(Context &context,
                             const Result &input,
                             const float lower_bound,
                             const float upper_bound)
{
  if (context.use_gpu()) {
    return maximum_float_in_range_gpu(context, input, lower_bound, upper_bound);
  }

  return maximum_float_in_range_cpu(input, lower_bound, upper_bound);
}

}  // namespace blender::compositor
