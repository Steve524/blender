/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `deriche_gaussian_blur.blood`. */

#include "BLI_assert.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"

#include "GPU_shader.hh"

#include "COM_context.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "COM_algorithm_deriche_gaussian_blur.hh"
#include "COM_algorithm_pad.hh"
#include "COM_deriche_gaussian_coefficients.hh"

#include "pixels.hh"

namespace blender::compositor {

/* See sum_causal_and_non_causal_results. */
static void sum_causal_and_non_causal_results_gpu(Context &context,
                                                  const Result &causal_input,
                                                  const Result &non_causal_input,
                                                  Result &output)
{
  gpu::Shader *shader = context.get_shader("compositor_deriche_gaussian_blur_sum");
  GPU_shader_bind(shader);

  causal_input.bind_as_texture(shader, "causal_input_tx");
  non_causal_input.bind_as_texture(shader, "non_causal_input_tx");

  const Domain domain = causal_input.domain();
  const Domain transposed_domain = domain.transposed();
  output.allocate_texture(transposed_domain);
  output.bind_as_image(shader, "output_img");

  compute_dispatch_threads_at_least(shader, domain.data_size);

  GPU_shader_unbind();
  causal_input.unbind_as_texture();
  non_causal_input.unbind_as_texture();
  output.unbind_as_image();
}

/* See sum_causal_and_non_causal_results. */
static void sum_causal_and_non_causal_results_cpu(const Result &causal_input,
                                                  const Result &non_causal_input,
                                                  Result &output)
{
  const Domain domain = causal_input.domain();
  output.allocate_texture(domain.transposed());

  const Span<float> causal = blood_pixels(causal_input);
  const Span<float> non_causal = blood_pixels(non_causal_input);
  blood_parallel_rows(
      output, BLOOD_STRIP_GRAIN, [&](const int64_t first, MutableSpan<float> rows) {
        bld_deriche_gaussian_blur_sum(causal.data(),
                                      causal.size(),
                                      non_causal.data(),
                                      non_causal.size(),
                                      domain.data_size.x,
                                      domain.data_size.y,
                                      first,
                                      rows.data(),
                                      rows.size());
      });
}

/* Sum the causal and non causal outputs of the filter and write the sum to the output. This is
 * because the Deriche filter is a parallel interconnection filter, meaning its output is the sum
 * of its causal and non causal filters. The output is expected not to be allocated as it will be
 * allocated internally.
 *
 * The output is allocated and written transposed, that is, with a height equivalent to the width
 * of the input and vice versa. This is done as a performance optimization. The blur pass will
 * blur the image horizontally and write it to the intermediate output transposed. Then the
 * vertical pass will execute the same horizontal blur shader, but since its input is transposed,
 * it will effectively do a vertical blur and write to the output transposed, effectively undoing
 * the transposition in the horizontal pass. This is done to improve spatial cache locality in the
 * shader and to avoid having two separate shaders for each blur pass. */
static void sum_causal_and_non_causal_results(Context &context,
                                              const Result &causal_input,
                                              const Result &non_causal_input,
                                              Result &output)
{
  if (context.use_gpu()) {
    sum_causal_and_non_causal_results_gpu(context, causal_input, non_causal_input, output);
  }
  else {
    sum_causal_and_non_causal_results_cpu(causal_input, non_causal_input, output);
  }
}

static void blur_pass_gpu(Context &context,
                          const Result &input,
                          Result &causal_result,
                          Result &non_causal_result,
                          const float sigma)
{
  gpu::Shader *shader = context.get_shader("compositor_deriche_gaussian_blur");
  GPU_shader_bind(shader);

  const DericheGaussianCoefficients &coefficients =
      context.cache_manager().deriche_gaussian_coefficients.get(context, sigma);

  GPU_shader_uniform_4fv(shader,
                         "causal_feedforward_coefficients",
                         float4(coefficients.causal_feedforward_coefficients()));
  GPU_shader_uniform_4fv(shader,
                         "non_causal_feedforward_coefficients",
                         float4(coefficients.non_causal_feedforward_coefficients()));
  GPU_shader_uniform_4fv(
      shader, "feedback_coefficients", float4(coefficients.feedback_coefficients()));
  GPU_shader_uniform_1f(
      shader, "causal_boundary_coefficient", float(coefficients.causal_boundary_coefficient()));
  GPU_shader_uniform_1f(shader,
                        "non_causal_boundary_coefficient",
                        float(coefficients.non_causal_boundary_coefficient()));

  input.bind_as_texture(shader, "input_tx");

  const Domain domain = input.domain();
  causal_result.allocate_texture(domain);
  non_causal_result.allocate_texture(domain);
  causal_result.bind_as_image(shader, "causal_output_img");
  non_causal_result.bind_as_image(shader, "non_causal_output_img");

  /* The second dispatch dimension is two dispatches, one for the causal filter and one for the non
   * causal one. */
  compute_dispatch_threads_at_least(shader, int2(domain.data_size.y, 2), int2(128, 2));

  GPU_shader_unbind();
  input.unbind_as_texture();
  causal_result.unbind_as_image();
  non_causal_result.unbind_as_image();
}

static void blur_pass_cpu(Context &context,
                          const Result &input,
                          Result &causal_output,
                          Result &non_causal_output,
                          const float sigma)
{
  const DericheGaussianCoefficients &coefficients =
      context.cache_manager().deriche_gaussian_coefficients.get(context, sigma);

  const float4 causal_feedforward = float4(coefficients.causal_feedforward_coefficients());
  const float4 non_causal_feedforward = float4(coefficients.non_causal_feedforward_coefficients());
  const float4 feedback = float4(coefficients.feedback_coefficients());
  blender_compositor_deriche_gaussian_blur_Filter causal = {};
  blender_compositor_deriche_gaussian_blur_Filter non_causal = {};
  for (int i = 0; i < 4; i++) {
    causal.feedforward[i] = causal_feedforward[i];
    non_causal.feedforward[i] = non_causal_feedforward[i];
    causal.feedback[i] = non_causal.feedback[i] = feedback[i];
  }
  causal.boundary = float(coefficients.causal_boundary_coefficient());
  non_causal.boundary = float(coefficients.non_causal_boundary_coefficient());

  const Domain domain = input.domain();
  causal_output.allocate_texture(domain);
  non_causal_output.allocate_texture(domain);

  const Span<float> pixels = blood_pixels(input);
  const MutableSpan<float> causal_pixels = blood_pixels_for_write(causal_output);
  const MutableSpan<float> non_causal_pixels = blood_pixels_for_write(non_causal_output);
  const int64_t row_size = int64_t(domain.data_size.x) * 4;

  /* We run two filters per row, one for the causal filter and one for the non causal filter,
   * storing the result of each separately. */
  parallel_for(int2(1, domain.data_size.y), [&](const int2 invocation) {
    const int64_t start = invocation.y * row_size;
    const float *row = pixels.data() + start;
    bld_deriche_gaussian_blur_row(
        &causal, true, row, row_size, causal_pixels.data() + start, row_size);
    bld_deriche_gaussian_blur_row(
        &non_causal, false, row, row_size, non_causal_pixels.data() + start, row_size);
  });
}

static void blur_pass(Context &context, const Result &input, Result &output, const float sigma)
{
  Result causal_result = context.create_result(ResultType::Color);
  Result non_causal_result = context.create_result(ResultType::Color);

  if (context.use_gpu()) {
    blur_pass_gpu(context, input, causal_result, non_causal_result, sigma);
  }
  else {
    blur_pass_cpu(context, input, causal_result, non_causal_result, sigma);
  }

  sum_causal_and_non_causal_results(context, causal_result, non_causal_result, output);
}

/* Computes the inverse of compute_sigma_from_radius in recursive_gaussian_blur.cc, see that
 * function for more information. */
static float2 compute_radius_from_sigma(const float2 sigma)
{
  return sigma * 3.0f;
}

void deriche_gaussian_blur(Context &context,
                           const Result &input,
                           Result &output,
                           const float2 &sigma,
                           const bool extend_bounds)
{
  BLI_assert_msg(math::reduce_max(sigma) >= 3.0f,
                 "Deriche filter is slower and less accurate than direct convolution for sigma "
                 "values less 3. Use direct convolution blur instead.");
  BLI_assert_msg(math::reduce_max(sigma) < 32.0f,
                 "Deriche filter is not accurate nor numerically stable for sigma values larger "
                 "than 32. Use Van Vliet filter instead.");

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
