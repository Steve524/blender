/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `symmetric_separable_blur.blood`. */

#include <type_traits>

#include "BLI_assert.hh"
#include "BLI_math_vector_types.hh"

#include "GPU_shader.hh"

#include "COM_context.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "COM_algorithm_pad.hh"
#include "COM_algorithm_symmetric_separable_blur.hh"

#include "COM_symmetric_separable_blur_weights.hh"

#include "pixels.hh"

namespace blender::compositor {

static void blur_columns(const Result &input, const Result &weights, Result &output)
{
  const int2 size = input.domain().data_size;
  const Span<float> pixels = blood_pixels(input);
  const Span<float> weight_values = blood_pixels(weights);
  const int64_t channels = input.type() == ResultType::Float ? 1 : 4;

  blood_parallel_rows(
      output, BLOOD_STRIP_GRAIN, [&](const int64_t first, MutableSpan<float> rows) {
        bld_symmetric_separable_blur(pixels.data(),
                                     pixels.size(),
                                     size.x,
                                     size.y,
                                     channels,
                                     weight_values.data(),
                                     weight_values.size(),
                                     first,
                                     rows.data(),
                                     rows.size());
      });
}

static const char *get_blur_shader(const ResultType type)
{
  switch (type) {
    case ResultType::Float:
      return "compositor_symmetric_separable_blur_float";
    case ResultType::Float4:
    case ResultType::Color:
      return "compositor_symmetric_separable_blur_float4";
    default:
      break;
  }

  BLI_assert_unreachable();
  return nullptr;
}

static void blur_pass_gpu(Context &context,
                          const Result &input,
                          Result &output,
                          const float radius,
                          const math::FilterKernel filter_type)
{
  gpu::Shader *shader = context.get_shader(get_blur_shader(input.type()));
  GPU_shader_bind(shader);

  input.bind_as_texture(shader, "input_tx");

  const Result &weights = context.cache_manager().symmetric_separable_blur_weights.get(
      context, filter_type, radius);
  weights.bind_as_texture(shader, "weights_tx");

  /* We allocate an output image of a transposed size, that is, with a height equivalent to the
   * width of the input and vice versa. This is done as a performance optimization. The shader
   * will blur the image horizontally and write it to the intermediate output transposed. Then
   * the vertical pass will execute the same horizontal blur shader, but since its input is
   * transposed, it will effectively do a vertical blur and write to the output transposed,
   * effectively undoing the transposition in the horizontal pass. This is done to improve
   * spatial cache locality in the shader and to avoid having two separate shaders for each blur
   * pass. */
  output.allocate_texture(input.domain().transposed());
  switch (input.type()) {
    case ResultType::Float:
      output.bind_as_image(shader, "output_float_img");
      break;
    case ResultType::Float4:
    case ResultType::Color:
      output.bind_as_image(shader, "output_float4_img");
      break;
    default:
      BLI_assert_unreachable();
      break;
  }

  compute_dispatch_threads_at_least(shader, input.domain().data_size);

  GPU_shader_unbind();
  input.unbind_as_texture();
  weights.unbind_as_texture();
  output.unbind_as_image();
}

static void blur_pass_cpu(Context &context,
                          const Result &input,
                          Result &output,
                          const float radius,
                          const math::FilterKernel filter_type)
{
  const Result &weights = context.cache_manager().symmetric_separable_blur_weights.get(
      context, filter_type, radius);

  /* We allocate an output image of a transposed size, that is, with a height equivalent to the
   * width of the input and vice versa. This is done as a performance optimization. The code will
   * blur the image horizontally and write it to the intermediate output transposed. Then the
   * vertical pass will execute the same horizontal blur shader, but since its input is transposed,
   * it will effectively do a vertical blur and write to the output transposed, effectively undoing
   * the transposition in the horizontal pass. This is done to improve spatial cache locality in
   * the shader and to avoid having two separate shaders for each blur pass. */
  output.allocate_texture(input.domain().transposed());

  switch (input.type()) {
    case ResultType::Float:
    case ResultType::Float4:
    case ResultType::Color:
      blur_columns(input, weights, output);
      break;
    default:
      BLI_assert_unreachable();
      break;
  }
}

static void blur_pass(Context &context,
                      const Result &input,
                      Result &output,
                      const float radius,
                      const math::FilterKernel filter_type)
{
  if (context.use_gpu()) {
    blur_pass_gpu(context, input, output, radius, filter_type);
    return;
  }
  blur_pass_cpu(context, input, output, radius, filter_type);
}

void symmetric_separable_blur(Context &context,
                              const Result &input,
                              Result &output,
                              const float2 &radius,
                              const math::FilterKernel filter_type,
                              const bool extend_bounds)
{
  if (extend_bounds) {
    const int2 padding_size = int2(math::ceil(radius));
    Result padded_input = context.create_result(input.type());
    pad(context, input, padded_input, int2(padding_size.x, 0), PaddingMethod::Zero);

    Result horizontal_pass_result = context.create_result(input.type());
    blur_pass(context, padded_input, horizontal_pass_result, radius.x, filter_type);
    padded_input.reset();

    Result padded_horizontal_pass_result = context.create_result(input.type());
    pad(context,
        horizontal_pass_result,
        padded_horizontal_pass_result,
        int2(padding_size.y, 0),
        PaddingMethod::Zero);
    horizontal_pass_result.reset();

    blur_pass(context, padded_horizontal_pass_result, output, radius.y, filter_type);
  }
  else {
    Result horizontal_pass_result = context.create_result(input.type());
    blur_pass(context, input, horizontal_pass_result, radius.x, filter_type);
    blur_pass(context, horizontal_pass_result, output, radius.y, filter_type);
  }
}

}  // namespace blender::compositor
