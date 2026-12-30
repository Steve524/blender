/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `jump_flooding.blood`. */

#include <limits>
#include <utility>

#include "BLI_assert.hh"
#include "BLI_math_base.hh"
#include "BLI_math_base_c.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"

#include "GPU_shader.hh"

#include "COM_context.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "COM_algorithm_jump_flooding.hh"

#include "pixels.hh"

namespace blender::compositor {

static void jump_flooding_pass_gpu(Context &context, Result &input, Result &output, int step_size)
{
  gpu::Shader *shader = context.get_shader("compositor_jump_flooding", ResultPrecision::Half);
  GPU_shader_bind(shader);

  GPU_shader_uniform_1i(shader, "step_size", step_size);

  input.bind_as_texture(shader, "input_tx");
  output.bind_as_image(shader, "output_img");

  compute_dispatch_threads_at_least(shader, input.domain().data_size);

  GPU_shader_unbind();
  input.unbind_as_texture();
  output.unbind_as_image();
}

static void jump_flooding_pass_cpu(Result &input, Result &output, int step_size)
{
  using Seed = blender_compositor_jump_flooding_Seed;
  static_assert(sizeof(Seed) == sizeof(int2));
  const int2 size = input.domain().data_size;
  const Seed *input_pixels = static_cast<const Seed *>(input.cpu_data().data());
  Seed *output_pixels = static_cast<Seed *>(output.cpu_data_for_write().data());
  parallel_for(int2(1, size.y), [&](const int2 invocation) {
    bld_jump_flooding_flood_row(input_pixels,
                                int64_t(size.x) * size.y,
                                size.y,
                                step_size,
                                invocation.y,
                                output_pixels + int64_t(invocation.y) * size.x,
                                size.x);
  });
}

static void jump_flooding_pass(Context &context, Result &input, Result &output, int step_size)
{
  if (context.use_gpu()) {
    jump_flooding_pass_gpu(context, input, output, step_size);
  }
  else {
    jump_flooding_pass_cpu(input, output, step_size);
  }
}

void jump_flooding(Context &context, Result &input, Result &output)
{
  BLI_assert(input.type() == ResultType::Int2);
  BLI_assert(output.type() == ResultType::Int2);

  /* First, run a jump flooding pass with a step size of 1. This initial pass is proposed by the
   * 1+FJA variant to improve accuracy. */
  Result initial_flooded_result = context.create_result(ResultType::Int2, ResultPrecision::Half);
  initial_flooded_result.allocate_texture(input.domain());
  jump_flooding_pass(context, input, initial_flooded_result, 1);

  /* We compute the result using a ping-pong buffer, so create an intermediate result. */
  Result *result_to_flood = &initial_flooded_result;
  Result intermediate_result = context.create_result(ResultType::Int2, ResultPrecision::Half);
  intermediate_result.allocate_texture(input.domain());
  Result *result_after_flooding = &intermediate_result;

  /* The algorithm starts with a step size that is half the size of the image. However, the
   * algorithm assumes a square image that is a power of two in width without loss of generality.
   * To generalize that, we use half the next power of two of the maximum dimension. */
  const int max_size = math::max(input.domain().data_size.x, input.domain().data_size.y);
  int step_size = power_of_2_max_i(max_size) / 2;

  /* Successively apply a jump flooding pass, halving the step size every time and swapping the
   * ping-pong buffers. */
  while (step_size != 0) {
    jump_flooding_pass(context, *result_to_flood, *result_after_flooding, step_size);
    std::swap(result_to_flood, result_after_flooding);
    step_size /= 2;
  }

  /* Notice that the output of the last pass is stored in result_to_flood due to the last swap. */
  output.share_data(*result_to_flood);
}

}  // namespace blender::compositor
