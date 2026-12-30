/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `van_vliet_gaussian_blur.blood`. */

#include "BLI_assert.hh"
#include "BLI_math_vector.hh"

#include "GPU_shader.hh"

#include "COM_context.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "COM_algorithm_pad.hh"
#include "COM_algorithm_van_vliet_gaussian_blur.hh"
#include "COM_van_vliet_gaussian_coefficients.hh"

#include "pixels.hh"

namespace blender::compositor {

static void sum_causal_and_non_causal_results_gpu(Context &context,
                                                  const Result &first_causal_input,
                                                  const Result &first_non_causal_input,
                                                  const Result &second_causal_input,
                                                  const Result &second_non_causal_input,
                                                  Result &output)
{
  gpu::Shader *shader = context.get_shader("compositor_van_vliet_gaussian_blur_sum");
  GPU_shader_bind(shader);

  first_causal_input.bind_as_texture(shader, "first_causal_input_tx");
  first_non_causal_input.bind_as_texture(shader, "first_non_causal_input_tx");
  second_causal_input.bind_as_texture(shader, "second_causal_input_tx");
  second_non_causal_input.bind_as_texture(shader, "second_non_causal_input_tx");

  const Domain domain = first_causal_input.domain();
  const Domain transposed_domain = domain.transposed();
  output.allocate_texture(transposed_domain);
  output.bind_as_image(shader, "output_img");

  compute_dispatch_threads_at_least(shader, domain.data_size);

  GPU_shader_unbind();
  first_causal_input.unbind_as_texture();
  first_non_causal_input.unbind_as_texture();
  second_causal_input.unbind_as_texture();
  second_non_causal_input.unbind_as_texture();
  output.unbind_as_image();
}

/* See sum_causal_and_non_causal_results. */
static void sum_causal_and_non_causal_results_cpu(const Result &first_causal_input,
                                                  const Result &first_non_causal_input,
                                                  const Result &second_causal_input,
                                                  const Result &second_non_causal_input,
                                                  Result &output)
{
  const Domain domain = first_causal_input.domain();
  output.allocate_texture(domain.transposed());

  const Span<float> first_causal = blood_pixels(first_causal_input);
  const Span<float> first_non_causal = blood_pixels(first_non_causal_input);
  const Span<float> second_causal = blood_pixels(second_causal_input);
  const Span<float> second_non_causal = blood_pixels(second_non_causal_input);
  blood_parallel_rows(
      output, BLOOD_STRIP_GRAIN, [&](const int64_t first, MutableSpan<float> rows) {
        bld_van_vliet_gaussian_blur_sum(first_causal.data(),
                                        first_causal.size(),
                                        first_non_causal.data(),
                                        first_non_causal.size(),
                                        second_causal.data(),
                                        second_causal.size(),
                                        second_non_causal.data(),
                                        second_non_causal.size(),
                                        domain.data_size.x,
                                        domain.data_size.y,
                                        first,
                                        rows.data(),
                                        rows.size());
      });
}

/* Sum all four of the causal and non causal outputs of the first and second filters and write the
 * sum to the output. This is because the Van Vliet filter is implemented as a bank of 2 parallel
 * second order filters, meaning its output is the sum of the causal and non causal filters of both
 * filters. The output is expected not to be allocated as it will be allocated internally.
 *
 * The output is allocated and written transposed, that is, with a height equivalent to the width
 * of the input and vice versa. This is done as a performance optimization. The blur pass will
 * blur the image horizontally and write it to the intermediate output transposed. Then the
 * vertical pass will execute the same horizontal blur shader, but since its input is transposed,
 * it will effectively do a vertical blur and write to the output transposed, effectively undoing
 * the transposition in the horizontal pass. This is done to improve spatial cache locality in the
 * shader and to avoid having two separate shaders for each blur pass. */
static void sum_causal_and_non_causal_results(Context &context,
                                              const Result &first_causal_input,
                                              const Result &first_non_causal_input,
                                              const Result &second_causal_input,
                                              const Result &second_non_causal_input,
                                              Result &output)
{
  if (context.use_gpu()) {
    sum_causal_and_non_causal_results_gpu(context,
                                          first_causal_input,
                                          first_non_causal_input,
                                          second_causal_input,
                                          second_non_causal_input,
                                          output);
  }
  else {
    sum_causal_and_non_causal_results_cpu(first_causal_input,
                                          first_non_causal_input,
                                          second_causal_input,
                                          second_non_causal_input,
                                          output);
  }
}

static void blur_pass_gpu(Context &context,
                          const Result &input,
                          Result &first_causal_result,
                          Result &first_non_causal_result,
                          Result &second_causal_result,
                          Result &second_non_causal_result,
                          const float sigma)
{
  gpu::Shader *shader = context.get_shader("compositor_van_vliet_gaussian_blur");
  GPU_shader_bind(shader);

  const VanVlietGaussianCoefficients &coefficients =
      context.cache_manager().van_vliet_gaussian_coefficients.get(context, sigma);

  GPU_shader_uniform_2fv(
      shader, "first_feedback_coefficients", float2(coefficients.first_feedback_coefficients()));
  GPU_shader_uniform_2fv(shader,
                         "first_causal_feedforward_coefficients",
                         float2(coefficients.first_causal_feedforward_coefficients()));
  GPU_shader_uniform_2fv(shader,
                         "first_non_causal_feedforward_coefficients",
                         float2(coefficients.first_non_causal_feedforward_coefficients()));
  GPU_shader_uniform_2fv(
      shader, "second_feedback_coefficients", float2(coefficients.second_feedback_coefficients()));
  GPU_shader_uniform_2fv(shader,
                         "second_causal_feedforward_coefficients",
                         float2(coefficients.second_causal_feedforward_coefficients()));
  GPU_shader_uniform_2fv(shader,
                         "second_non_causal_feedforward_coefficients",
                         float2(coefficients.second_non_causal_feedforward_coefficients()));
  GPU_shader_uniform_1f(shader,
                        "first_causal_boundary_coefficient",
                        float(coefficients.first_causal_boundary_coefficient()));
  GPU_shader_uniform_1f(shader,
                        "first_non_causal_boundary_coefficient",
                        float(coefficients.first_non_causal_boundary_coefficient()));
  GPU_shader_uniform_1f(shader,
                        "second_causal_boundary_coefficient",
                        float(coefficients.second_causal_boundary_coefficient()));
  GPU_shader_uniform_1f(shader,
                        "second_non_causal_boundary_coefficient",
                        float(coefficients.second_non_causal_boundary_coefficient()));

  input.bind_as_texture(shader, "input_tx");

  const Domain domain = input.domain();

  first_causal_result.allocate_texture(domain);
  first_causal_result.bind_as_image(shader, "first_causal_output_img");

  first_non_causal_result.allocate_texture(domain);
  first_non_causal_result.bind_as_image(shader, "first_non_causal_output_img");

  second_causal_result.allocate_texture(domain);
  second_causal_result.bind_as_image(shader, "second_causal_output_img");

  second_non_causal_result.allocate_texture(domain);
  second_non_causal_result.bind_as_image(shader, "second_non_causal_output_img");

  /* The second dispatch dimension is 4 dispatches, one for the first causal filter, one for the
   * first non causal filter, one for the second causal filter, and one for the second non causal
   * filter. */
  compute_dispatch_threads_at_least(shader, int2(domain.data_size.y, 4), int2(64, 4));

  GPU_shader_unbind();
  input.unbind_as_texture();
  first_causal_result.unbind_as_image();
  first_non_causal_result.unbind_as_image();
  second_causal_result.unbind_as_image();
  second_non_causal_result.unbind_as_image();
}

static void blur_pass_cpu(Context &context,
                          const Result &input,
                          Result &first_causal_output,
                          Result &first_non_causal_output,
                          Result &second_causal_output,
                          Result &second_non_causal_output,
                          const float sigma)
{
  const VanVlietGaussianCoefficients &coefficients =
      context.cache_manager().van_vliet_gaussian_coefficients.get(context, sigma);

  const auto make_filter =
      [](const double2 &feedforward, const double2 &feedback, const double boundary) {
        const float2 feedforward_fl = float2(feedforward);
        const float2 feedback_fl = float2(feedback);
        return blender_compositor_van_vliet_gaussian_blur_Filter{
            {feedforward_fl.x, feedforward_fl.y}, {feedback_fl.x, feedback_fl.y}, float(boundary)};
      };
  const blender_compositor_van_vliet_gaussian_blur_Filter filters[4] = {
      make_filter(coefficients.first_causal_feedforward_coefficients(),
                  coefficients.first_feedback_coefficients(),
                  coefficients.first_causal_boundary_coefficient()),
      make_filter(coefficients.first_non_causal_feedforward_coefficients(),
                  coefficients.first_feedback_coefficients(),
                  coefficients.first_non_causal_boundary_coefficient()),
      make_filter(coefficients.second_causal_feedforward_coefficients(),
                  coefficients.second_feedback_coefficients(),
                  coefficients.second_causal_boundary_coefficient()),
      make_filter(coefficients.second_non_causal_feedforward_coefficients(),
                  coefficients.second_feedback_coefficients(),
                  coefficients.second_non_causal_boundary_coefficient()),
  };

  const Domain domain = input.domain();
  float *outputs[4];
  int output_index = 0;
  for (Result *result : {&first_causal_output,
                         &first_non_causal_output,
                         &second_causal_output,
                         &second_non_causal_output})
  {
    result->allocate_texture(domain);
    outputs[output_index++] = blood_pixels_for_write(*result).data();
  }

  const Span<float> pixels = blood_pixels(input);
  const int64_t row_size = int64_t(domain.data_size.x) * 4;

  /* We decomposed the filter into two second order filters, so we actually run four filters per
   * row, storing the result of each separately. Causal filters have even numbers. */
  parallel_for(int2(1, domain.data_size.y), [&](const int2 invocation) {
    const int64_t start = invocation.y * row_size;
    for (int i = 0; i < 4; i++) {
      bld_van_vliet_gaussian_blur_row(
          &filters[i], i % 2 == 0, pixels.data() + start, row_size, outputs[i] + start, row_size);
    }
  });
}

static void blur_pass(Context &context, const Result &input, Result &output, const float sigma)
{
  Result first_causal_result = context.create_result(ResultType::Color);
  Result first_non_causal_result = context.create_result(ResultType::Color);
  Result second_causal_result = context.create_result(ResultType::Color);
  Result second_non_causal_result = context.create_result(ResultType::Color);

  if (context.use_gpu()) {
    blur_pass_gpu(context,
                  input,
                  first_causal_result,
                  first_non_causal_result,
                  second_causal_result,
                  second_non_causal_result,
                  sigma);
  }
  else {
    blur_pass_cpu(context,
                  input,
                  first_causal_result,
                  first_non_causal_result,
                  second_causal_result,
                  second_non_causal_result,
                  sigma);
  }

  sum_causal_and_non_causal_results(context,
                                    first_causal_result,
                                    first_non_causal_result,
                                    second_causal_result,
                                    second_non_causal_result,
                                    output);
}

/* Computes the inverse of compute_sigma_from_radius in recursive_gaussian_blur.cc, see that
 * function for more information. */
static float2 compute_radius_from_sigma(const float2 sigma)
{
  return sigma * 3.0f;
}

void van_vliet_gaussian_blur(Context &context,
                             const Result &input,
                             Result &output,
                             const float2 &sigma,
                             const bool extend_bounds)
{
  BLI_assert_msg(math::reduce_max(sigma) >= 32.0f,
                 "Van Vliet filter is less accurate for sigma values less than 32. Use Deriche "
                 "filter instead or direct convolution instead.");

  if (extend_bounds) {
    const int2 padding_size = int2(math::ceil(compute_radius_from_sigma(sigma)));
    Result padded_input = context.create_result(input.type());
    pad(context, input, padded_input, int2(padding_size.x, 0), PaddingMethod::Zero);

    Result horizontal_pass_result = context.create_result(input.type());
    blur_pass(context, padded_input, horizontal_pass_result, sigma.x);
    padded_input.reset();

    Result padded_horizontal_pass_result = context.create_result(input.type());
    pad(context,
        horizontal_pass_result,
        padded_horizontal_pass_result,
        int2(padding_size.y, 0),
        PaddingMethod::Zero);
    horizontal_pass_result.reset();

    blur_pass(context, padded_horizontal_pass_result, output, sigma.y);
  }
  else {
    Result horizontal_pass_result = context.create_result(input.type());
    blur_pass(context, input, horizontal_pass_result, sigma.x);
    blur_pass(context, horizontal_pass_result, output, sigma.y);
  }
}

}  // namespace blender::compositor
