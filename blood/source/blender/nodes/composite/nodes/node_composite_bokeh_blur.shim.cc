/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `node_composite_bokeh_blur.blood`: sockets, GPU code and registration. */

#include "BLI_math_base.hh"
#include "BLI_math_vector_types.hh"

#include "COM_algorithm_pad.hh"
#include "COM_algorithm_parallel_reduction.hh"
#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "node_composite_util.hh"

#include "image.hh"

namespace blender::nodes::node_composite_bokeh_blur_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Color>("Image"_ustr)
      .default_value({0.8f, 0.8f, 0.8f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic);
  b.add_output<decl::Color>("Image"_ustr)
      .structure_type(StructureType::Dynamic)
      .align_with_previous();

  b.add_input<decl::Color>("Bokeh"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .compositor_realization_mode(CompositorInputRealizationMode::Transforms)
      .structure_type(StructureType::Dynamic);
  b.add_input<decl::Float>("Size"_ustr)
      .default_value(0.0f)
      .subtype(PROP_PIXEL)
      .min(0.0f)
      .structure_type(StructureType::Dynamic);
  b.add_input<decl::Float>("Mask"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .structure_type(StructureType::Dynamic);
  b.add_input<decl::Bool>("Extend Bounds"_ustr).default_value(false);
}

using namespace blender::compositor;

class BokehBlurOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    const Result &input = this->get_input("Image"_ustr);
    Result &output = this->get_result("Image"_ustr);
    if (this->is_identity()) {
      output.share_data(input);
      return;
    }

    const Result &size = this->get_input("Size"_ustr);
    const Result &mask = this->get_input("Mask"_ustr);
    if (this->get_extend_bounds()) {
      Result padded_input = this->context().create_result(ResultType::Color);
      Result padded_size = this->context().create_result(ResultType::Float);
      Result padded_mask = this->context().create_result(ResultType::Float);

      const int2 padding_size = int2(this->compute_extended_boundary_size(size));

      pad(this->context(), input, padded_input, padding_size, PaddingMethod::Zero);
      pad(this->context(), size, padded_size, padding_size, PaddingMethod::Extend);
      pad(this->context(), mask, padded_mask, padding_size, PaddingMethod::Extend);

      this->execute_blur(padded_input, padded_size, padded_mask);
    }
    else {
      this->execute_blur(input, size, mask);
    }
  }

  /* Computes the number of pixels that the image should be extended by if Extend Bounds is
   * enabled. */
  int compute_extended_boundary_size(const Result &size)
  {
    BLI_assert(this->get_extend_bounds());

    /* For constant sized blur, the extension should just be the blur radius. */
    if (size.is_single_value()) {
      return this->get_blur_radius();
    }

    /* For variable sized blur, the extension should be the bokeh search radius. */
    return this->compute_variable_size_search_radius();
  }

  void execute_blur(const Result &input, const Result &size, const Result &mask)
  {
    if (size.is_single_value()) {
      this->execute_constant_size(input, mask);
    }
    else {
      this->execute_variable_size(input, size, mask);
    }
  }

  void execute_constant_size(const Result &input, const Result &mask)
  {
    if (this->context().use_gpu()) {
      this->execute_constant_size_gpu(input, mask);
    }
    else {
      this->execute_constant_size_cpu(input, mask);
    }
  }

  void execute_constant_size_gpu(const Result &input, const Result &mask)
  {
    gpu::Shader *shader = context().get_shader("compositor_bokeh_blur");
    GPU_shader_bind(shader);

    GPU_shader_uniform_1i(shader, "radius", this->get_blur_radius());

    input.bind_as_texture(shader, "input_tx");

    const Result &input_weights = this->get_input("Bokeh"_ustr);
    gpu::Texture *input_weights_texture = input_weights.bind_as_texture_or_single_value(
        shader, "weights_tx");

    gpu::Texture *mask_texture = mask.bind_as_texture_or_single_value(shader, "mask_tx");

    const Domain domain = input.domain();
    Result &output_image = this->get_result("Image"_ustr);
    output_image.allocate_texture(domain);
    output_image.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    GPU_shader_unbind();
    output_image.unbind_as_image();
    input.unbind_as_texture();
    input_weights.unbind_as_texture_or_single_value(input_weights_texture);
    mask.unbind_as_texture_or_single_value(mask_texture);
  }

  void execute_constant_size_cpu(const Result &input, const Result &mask_image)
  {
    const int radius = this->get_blur_radius();

    const Domain domain = input.domain();
    Result &output = this->get_result("Image"_ustr);
    output.allocate_texture(domain);

    Result blur_kernel = this->compute_blur_kernel(radius);

    const BloodSize size = blood_size(domain.data_size);
    const Span<float> colors = blood_pixels(input);
    const Span<float> mask = blood_pixels(mask_image);
    const Span<float> kernel = blood_pixels(blur_kernel);
    blood_parallel_rows(output, 1, [&](const int64_t first, MutableSpan<float> rows) {
      bld_node_bokeh_blur_constant(colors.data(),
                                   colors.size(),
                                   &size,
                                   mask.data(),
                                   mask.size(),
                                   kernel.data(),
                                   kernel.size(),
                                   radius,
                                   first,
                                   rows.data(),
                                   rows.size());
    });
  }

  void execute_variable_size(const Result &input, const Result &size, const Result &mask)
  {
    if (this->context().use_gpu()) {
      this->execute_variable_size_gpu(input, size, mask);
    }
    else {
      this->execute_variable_size_cpu(input, size, mask);
    }
  }

  void execute_variable_size_gpu(const Result &input, const Result &size, const Result &mask)
  {
    const int search_radius = this->compute_variable_size_search_radius();

    gpu::Shader *shader = this->context().get_shader("compositor_bokeh_blur_variable_size");
    GPU_shader_bind(shader);

    GPU_shader_uniform_1i(shader, "search_radius", search_radius);
    GPU_shader_uniform_1f(shader, "pixel_size", math::average(input.domain().pixel_size));

    input.bind_as_texture(shader, "input_tx");

    const Result &input_weights = this->get_input("Bokeh"_ustr);
    gpu::Texture *input_weights_texture = input_weights.bind_as_texture_or_single_value(
        shader, "weights_tx");

    size.bind_as_texture(shader, "size_tx");

    gpu::Texture *mask_texture = mask.bind_as_texture_or_single_value(shader, "mask_tx");

    const Domain domain = input.domain();
    Result &output_image = this->get_result("Image"_ustr);
    output_image.allocate_texture(domain);
    output_image.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    GPU_shader_unbind();
    output_image.unbind_as_image();
    input.unbind_as_texture();
    input_weights.unbind_as_texture_or_single_value(input_weights_texture);
    size.unbind_as_texture();
    mask.unbind_as_texture_or_single_value(mask_texture);
  }

  void execute_variable_size_cpu(const Result &input,
                                 const Result &size_input,
                                 const Result &mask_image)
  {
    const Result &weights_image = this->get_input("Bokeh"_ustr);

    const Domain domain = input.domain();
    Result &output = this->get_result("Image"_ustr);
    output.allocate_texture(domain);

    blender_nodes_composite_bokeh_blur_Variable options = {};
    options.size = blood_size(domain.data_size);
    options.weights_size = blood_size(weights_image);
    options.search_radius = this->compute_variable_size_search_radius();
    options.size_scale = math::average(domain.pixel_size);
    options.has_center = true;

    const Span<float> colors = blood_pixels(input);
    const Span<float> sizes = blood_pixels(size_input);
    const Span<float> mask = blood_pixels(mask_image);
    const Span<float> weights = blood_pixels(weights_image);
    blood_parallel_rows(output, 1, [&](const int64_t first, MutableSpan<float> rows) {
      bld_node_bokeh_blur_variable(&options,
                                   colors.data(),
                                   colors.size(),
                                   sizes.data(),
                                   sizes.size(),
                                   mask.data(),
                                   mask.size(),
                                   weights.data(),
                                   weights.size(),
                                   first,
                                   rows.data(),
                                   rows.size());
    });
  }

  /* Compute a blur kernel from the bokeh result by interpolating it to the size of the kernel. */
  Result compute_blur_kernel(const int radius)
  {
    const Result &bokeh = this->get_input("Bokeh"_ustr);

    Result kernel = this->context().create_result(ResultType::Color);
    kernel.allocate_texture(int2(radius * 2 + 1));

    const BloodSize size = blood_size(kernel);
    const BloodSize bokeh_size = blood_size(bokeh);
    const Span<float> colors = blood_pixels(bokeh);
    blood_parallel_rows(kernel, 1, [&](const int64_t first, MutableSpan<float> rows) {
      bld_node_bokeh_blur_kernel(
          colors.data(), colors.size(), &bokeh_size, &size, first, rows.data(), rows.size());
    });

    return kernel;
  }

  int compute_variable_size_search_radius()
  {
    const float pixel_size = math::average(this->get_input("Image"_ustr).domain().pixel_size);
    const float size = maximum_float(this->context(), this->get_input("Size"_ustr));
    return math::max(0, int(size * pixel_size));
  }

  int get_blur_radius()
  {
    const float pixel_size = math::average(this->get_input("Image"_ustr).domain().pixel_size);
    const float size = this->get_input("Size"_ustr).get_single_value_default<float>();
    return math::max(0, int(size * pixel_size));
  }

  bool is_identity()
  {
    const Result &input = this->get_input("Image"_ustr);
    if (input.is_single_value()) {
      return true;
    }

    const Result &size = this->get_input("Size"_ustr);
    if (size.is_single_value() && this->get_blur_radius() == 0) {
      return true;
    }

    const Result &mask = this->get_input("Mask"_ustr);
    if (mask.is_single_value() && mask.get_single_value<float>() == 0.0) {
      return true;
    }

    return false;
  }

  bool get_extend_bounds()
  {
    return this->get_input("Extend Bounds"_ustr).get_single_value_default<bool>();
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new BokehBlurOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  cmp_node_type_base(&ntype, "CompositorNodeBokehBlur"_ustr, CMP_NODE_BOKEHBLUR);
  ntype.ui_name = "Bokeh Blur";
  ntype.ui_description =
      "Generate a bokeh type blur similar to Defocus. Unlike defocus an in-focus region is "
      "defined in the compositor";
  ntype.enum_name_legacy = "BOKEHBLUR";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;
  ntype.default_width = bke::NodeWidth::_160;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_composite_bokeh_blur_cc
