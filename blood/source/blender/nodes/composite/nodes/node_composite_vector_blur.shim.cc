/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `node_composite_vector_blur.blood`: sockets, GPU code and registration. */

#include <cstdint>

#include "BLI_index_range.hh"
#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"

#include "GPU_compute.hh"
#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_storage_buffer.hh"
#include "GPU_vertex_buffer.hh"

#include "COM_node_operation.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "node_composite_util.hh"

#include "image.hh"

namespace blender::nodes::node_composite_vector_blur_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Color>("Image"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic);
  b.add_output<decl::Color>("Image"_ustr)
      .structure_type(StructureType::Dynamic)
      .align_with_previous();

  b.add_input<decl::Vector>("Speed"_ustr)
      .dimensions(4)
      .default_value({0.0f, 0.0f, 0.0f})
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_VELOCITY)
      .structure_type(StructureType::Dynamic);
  b.add_input<decl::Float>("Depth"_ustr, "Z"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .structure_type(StructureType::Dynamic);
  b.add_input<decl::Int>("Samples"_ustr)
      .default_value(32)
      .min(1)
      .max(256)
      .description("The number of samples used to approximate the motion blur");
  b.add_input<decl::Float>("Shutter"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .description("Time between shutter opening and closing in frames");
}

using namespace blender::compositor;

#define MOTION_BLUR_TILE_SIZE 32

/* Reduces each 32x32 block of velocity pixels into a single velocity whose magnitude is largest.
 * Each of the previous and next velocities are reduces independently. */
static Result compute_max_tile_velocity_cpu(Context &context, const Result &velocity_image)
{
  if (velocity_image.is_single_value()) {
    Result output = context.create_result(ResultType::Float4);
    output.allocate_single_value();
    output.set_single_value(velocity_image.get_single_value<float4>());
    return output;
  }

  const int2 velocity_size = velocity_image.domain().data_size;
  const int2 tiles_count = math::divide_ceil(velocity_size, int2(MOTION_BLUR_TILE_SIZE));
  Result output = context.create_result(ResultType::Float4);
  output.allocate_texture(Domain(tiles_count));

  const Span<float> velocity = blood_pixels(velocity_image);
  const BloodSize image_size = blood_size(velocity_size);
  const BloodSize tiles_size = blood_size(tiles_count);
  blood_parallel_rows(output, 1, [&](const int64_t y, MutableSpan<float> rows) {
    bld_node_vector_blur_tile_maximum(velocity.data(),
                                      velocity.size(),
                                      &image_size,
                                      &tiles_size,
                                      int(y),
                                      rows.data(),
                                      rows.size());
  });

  return output;
}

/* The max tile velocity image computes the maximum within 32x32 blocks, while the velocity can
 * in fact extend beyond such a small block. So we dilate the max blocks by taking the maximum
 * along the path of each of the max velocity tiles. */
static Result dilate_max_velocity_cpu(Context &context,
                                      const Result &max_tile_velocity,
                                      const float shutter_speed)
{
  if (max_tile_velocity.is_single_value()) {
    Result output = context.create_result(ResultType::Float4);
    output.allocate_single_value();
    output.set_single_value(max_tile_velocity.get_single_value<float4>() *
                            float4(float2(shutter_speed), float2(-shutter_speed)));
    return output;
  }

  const int2 size = max_tile_velocity.domain().data_size;
  Result output = context.create_result(ResultType::Float4);
  output.allocate_texture(Domain(size));

  const Span<float> maximum = blood_pixels(max_tile_velocity);
  MutableSpan<float> dilated = blood_pixels_for_write(output);
  dilated.fill(0.0f);
  const BloodSize image_size = blood_size(size);
  bld_node_vector_blur_dilate(
      maximum.data(), maximum.size(), &image_size, shutter_speed, dilated.data(), dilated.size());

  return output;
}

static void motion_blur_cpu(const Result &input_image,
                            const Result &input_depth,
                            const Result &input_velocity,
                            const Result &max_velocity,
                            Result &output,
                            const int samples_count,
                            const float shutter_speed)
{
  blender_nodes_composite_vector_blur_Blur options = {};
  options.size = blood_size(input_image.domain().data_size);
  options.tiles = blood_size(max_velocity);
  options.samples = samples_count;
  options.shutter = shutter_speed;
  options.single_depth = input_depth.is_single_value();
  options.single_velocity = input_velocity.is_single_value();

  const Span<float> color = blood_pixels(input_image);
  const Span<float> depth = blood_pixels(input_depth);
  const Span<float> velocity = blood_pixels(input_velocity);
  const Span<float> maximum = blood_pixels(max_velocity);
  blood_parallel_rows(output, 1, [&](const int64_t y, MutableSpan<float> rows) {
    bld_node_vector_blur_blur(color.data(),
                              color.size(),
                              depth.data(),
                              depth.size(),
                              velocity.data(),
                              velocity.size(),
                              maximum.data(),
                              maximum.size(),
                              &options,
                              int(y),
                              rows.data(),
                              rows.size());
  });
}

class VectorBlurOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    const Result &input = this->get_input("Image"_ustr);
    if (input.is_single_value()) {
      Result &output = this->get_result("Image"_ustr);
      output.share_data(input);
      return;
    }

    if (this->context().use_gpu()) {
      this->execute_gpu();
    }
    else {
      this->execute_cpu();
    }
  }

  void execute_gpu()
  {
    Result max_tile_velocity = this->compute_max_tile_velocity_gpu();
    gpu::StorageBuf *tile_indirection_buffer = this->dilate_max_velocity_gpu(max_tile_velocity);
    this->compute_motion_blur(max_tile_velocity, tile_indirection_buffer);
    GPU_storagebuf_free(tile_indirection_buffer);
  }

  /* Reduces each 32x32 block of velocity pixels into a single velocity whose magnitude is largest.
   * Each of the previous and next velocities are reduces independently. */
  Result compute_max_tile_velocity_gpu()
  {
    const Result &velocity = get_input("Speed"_ustr);
    if (velocity.is_single_value()) {
      Result output = this->context().create_result(ResultType::Float4);
      output.allocate_single_value();
      output.set_single_value(velocity.get_single_value<float4>());
      return output;
    }

    gpu::Shader *shader = context().get_shader("compositor_max_velocity");
    GPU_shader_bind(shader);

    GPU_shader_uniform_1b(shader, "is_initial_reduction", true);

    velocity.bind_as_texture(shader, "input_tx");

    Result output = context().create_result(ResultType::Float4);
    const int2 tiles_count = math::divide_ceil(velocity.domain().data_size, int2(32));
    output.allocate_texture(Domain(tiles_count));
    output.bind_as_image(shader, "output_img");

    GPU_compute_dispatch(shader, tiles_count.x, tiles_count.y, 1);

    GPU_shader_unbind();
    velocity.unbind_as_texture();
    output.unbind_as_image();

    return output;
  }

  /* The max tile velocity image computes the maximum within 32x32 blocks, while the velocity can
   * in fact extend beyond such a small block. So we dilate the max blocks by taking the maximum
   * along the path of each of the max velocity tiles. Since the shader uses custom max atomics,
   * the output will be an indirection buffer that points to a particular tile in the original max
   * tile velocity image. This is done as a form of performance optimization, see the shader for
   * more information. */
  gpu::StorageBuf *dilate_max_velocity_gpu(Result &max_tile_velocity)
  {
    gpu::Shader *shader = context().get_shader("compositor_motion_blur_max_velocity_dilate");
    GPU_shader_bind(shader);

    GPU_shader_uniform_1f(shader, "shutter_speed", this->get_shutter());

    gpu::Texture *max_tile_veloicty_texture = max_tile_velocity.bind_as_texture_or_single_value(
        shader, "input_tx");

    /* The shader assumes a maximum input size of 16k, and since the max tile velocity image is
     * composed of blocks of 32, we get 16k / 32 = 512. So the table is 512x512, but we store two
     * tables for the previous and next velocities, so we double that. */
    const int size = sizeof(uint32_t) * 512 * 512 * 2;
    gpu::StorageBuf *tile_indirection_buffer = GPU_storagebuf_create_ex(
        size, nullptr, GPU_USAGE_DEVICE_ONLY, __func__);
    GPU_storagebuf_clear_to_zero(tile_indirection_buffer);
    const int slot = GPU_shader_get_ssbo_binding(shader, "tile_indirection_buf");
    GPU_storagebuf_bind(tile_indirection_buffer, slot);

    compute_dispatch_threads_at_least(shader, max_tile_velocity.domain().data_size);

    GPU_shader_unbind();
    max_tile_velocity.unbind_as_texture_or_single_value(max_tile_veloicty_texture);
    GPU_storagebuf_unbind(tile_indirection_buffer);

    return tile_indirection_buffer;
  }

  void compute_motion_blur(Result &max_tile_velocity, gpu::StorageBuf *tile_indirection_buffer)
  {
    gpu::Shader *shader = context().get_shader("compositor_motion_blur");
    GPU_shader_bind(shader);

    GPU_shader_uniform_1i(shader, "samples_count", this->get_samples_count());
    GPU_shader_uniform_1f(shader, "shutter_speed", this->get_shutter());

    const Result &input = get_input("Image"_ustr);
    GPU_texture_extend_mode(input, GPU_SAMPLER_EXTEND_MODE_EXTEND);
    GPU_texture_filter_mode(input, true);
    input.bind_as_texture(shader, "input_tx");

    const Result &depth = get_input("Z"_ustr);
    if (!depth.is_single_value()) {
      GPU_texture_extend_mode(depth, GPU_SAMPLER_EXTEND_MODE_EXTEND);
      GPU_texture_filter_mode(depth, true);
    }
    gpu::Texture *depth_texture = depth.bind_as_texture_or_single_value(shader, "depth_tx");

    const Result &velocity = get_input("Speed"_ustr);
    if (!velocity.is_single_value()) {
      GPU_texture_extend_mode(velocity, GPU_SAMPLER_EXTEND_MODE_EXTEND);
      GPU_texture_filter_mode(velocity, true);
    }
    gpu::Texture *velocity_texture = velocity.bind_as_texture_or_single_value(shader,
                                                                              "velocity_tx");

    gpu::Texture *max_tile_velocity_texture = max_tile_velocity.bind_as_texture_or_single_value(
        shader, "max_velocity_tx");

    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
    const int slot = GPU_shader_get_ssbo_binding(shader, "tile_indirection_buf");
    GPU_storagebuf_bind(tile_indirection_buffer, slot);

    Result &output = get_result("Image"_ustr);
    const Domain domain = compute_domain();
    output.allocate_texture(domain);
    output.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, output.domain().data_size);

    GPU_shader_unbind();
    input.unbind_as_texture();
    depth.unbind_as_texture_or_single_value(depth_texture);
    velocity.unbind_as_texture_or_single_value(velocity_texture);
    max_tile_velocity.unbind_as_texture_or_single_value(max_tile_velocity_texture);
    output.unbind_as_image();
  }

  void execute_cpu()
  {
    const float shutter_speed = this->get_shutter();
    const int samples_count = this->get_samples_count();

    const Result &input_image = get_input("Image"_ustr);
    const Result &input_depth = get_input("Z"_ustr);
    const Result &input_velocity = get_input("Speed"_ustr);

    Result &output = get_result("Image"_ustr);
    const Domain domain = compute_domain();
    output.allocate_texture(domain);

    Result max_tile_velocity = compute_max_tile_velocity_cpu(this->context(), input_velocity);
    Result max_velocity = dilate_max_velocity_cpu(
        this->context(), max_tile_velocity, shutter_speed);
    max_tile_velocity.reset();
    motion_blur_cpu(input_image,
                    input_depth,
                    input_velocity,
                    max_velocity,
                    output,
                    samples_count,
                    shutter_speed);
  }

  int get_samples_count()
  {
    return math::clamp(this->get_input("Samples"_ustr).get_single_value_default<int>(), 1, 256);
  }

  float get_shutter()
  {
    /* Divide by two since the motion blur algorithm expects shutter per motion step and has two
     * motion steps, while the user inputs the entire shutter across all steps. */
    return math::max(0.0f, this->get_input("Shutter"_ustr).get_single_value_default<float>()) /
           2.0f;
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new VectorBlurOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  cmp_node_type_base(&ntype, "CompositorNodeVecBlur"_ustr, CMP_NODE_VECBLUR);
  ntype.ui_name = "Vector Blur";
  ntype.ui_description = "Uses the vector speed render pass to blur the image pixels in 2D";
  ntype.enum_name_legacy = "VECBLUR";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_composite_vector_blur_cc
