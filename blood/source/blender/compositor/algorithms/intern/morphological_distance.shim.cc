/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `morphological_distance.blood`. */

#include "BLI_math_base.hh"
#include "BLI_math_vector_types.hh"

#include "GPU_shader.hh"

#include "COM_context.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "COM_algorithm_morphological_distance.hh"

#include "pixels.hh"

namespace blender::compositor {

static const char *get_shader_name(const int distance)
{
  if (distance > 0) {
    return "compositor_morphological_distance_dilate";
  }
  return "compositor_morphological_distance_erode";
}

static void morphological_distance_gpu(Context &context,
                                       const Result &input,
                                       Result &output,
                                       const int distance)
{
  gpu::Shader *shader = context.get_shader(get_shader_name(distance));
  GPU_shader_bind(shader);

  /* Pass the absolute value of the distance. We have specialized shaders for each sign. */
  GPU_shader_uniform_1i(shader, "radius", math::abs(distance));

  input.bind_as_texture(shader, "input_tx");

  output.allocate_texture(input.domain());
  output.bind_as_image(shader, "output_img");

  compute_dispatch_threads_at_least(shader, input.domain().data_size);

  GPU_shader_unbind();
  output.unbind_as_image();
  input.unbind_as_texture();
}

static void morphological_distance_cpu(const Result &input, Result &output, const int distance)
{
  output.allocate_texture(input.domain());

  const int radius = math::abs(distance);
  const int2 size = input.domain().data_size;
  const Span<float> pixels = blood_pixels(input);
  const MutableSpan<float> output_pixels = blood_pixels_for_write(output);
  parallel_for(int2(1, size.y), [&](const int2 invocation) {
    bld_morphological_distance_filter_row(pixels.data(),
                                          pixels.size(),
                                          size.y,
                                          invocation.y,
                                          radius,
                                          distance > 0,
                                          output_pixels.data() + int64_t(invocation.y) * size.x,
                                          size.x);
  });
}

void morphological_distance(Context &context,
                            const Result &input,
                            Result &output,
                            const int distance)
{
  if (context.use_gpu()) {
    morphological_distance_gpu(context, input, output, distance);
  }
  else {
    morphological_distance_cpu(input, output, distance);
  }
}

}  // namespace blender::compositor
