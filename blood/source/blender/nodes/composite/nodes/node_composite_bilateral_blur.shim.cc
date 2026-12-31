/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `node_composite_bilateral_blur.blood`: sockets, GPU code and registration. */

#include "BLI_math_base.hh"

#include "GPU_shader.hh"

#include "COM_algorithm_symmetric_separable_blur.hh"
#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "node_composite_util.hh"

#include "image.hh"

namespace blender::nodes::node_composite_bilateral_blur_cc {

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

  b.add_input<decl::Color>("Determinator"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .structure_type(StructureType::Dynamic);
  b.add_input<decl::Int>("Size"_ustr)
      .default_value(0)
      .subtype(PROP_PIXEL)
      .min(0)
      .description("The size of the blur in pixels");
  b.add_input<decl::Float>("Threshold"_ustr)
      .default_value(0.1f)
      .min(0.0f)
      .description(
          "Pixels are considered in the blur area if the average difference between their "
          "determinator and the determinator of the center pixel is less than this threshold");
}

using namespace blender::compositor;

class BilateralBlurOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    const Result &input_image = this->get_input("Image"_ustr);
    Result &output_image = this->get_result("Image"_ustr);
    if (input_image.is_single_value() || this->get_blur_radius() == 0 ||
        this->get_threshold() == 0.0f)
    {
      output_image.share_data(input_image);
      return;
    }

    /* If the determinator is a single value, then the node essentially becomes a box blur. */
    const Result &determinator_image = get_input("Determinator"_ustr);
    if (determinator_image.is_single_value()) {
      symmetric_separable_blur(this->context(),
                               input_image,
                               output_image,
                               float2(this->get_blur_radius()),
                               math::FilterKernel::Box);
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
    gpu::Shader *shader = context().get_shader("compositor_bilateral_blur");
    GPU_shader_bind(shader);

    GPU_shader_uniform_1i(shader, "radius", get_blur_radius());
    GPU_shader_uniform_1f(shader, "threshold", get_threshold());

    const Result &input_image = get_input("Image"_ustr);
    input_image.bind_as_texture(shader, "input_tx");

    const Result &determinator_image = get_input("Determinator"_ustr);
    determinator_image.bind_as_texture(shader, "determinator_tx");

    const Domain domain = compute_domain();
    Result &output_image = get_result("Image"_ustr);
    output_image.allocate_texture(domain);
    output_image.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    GPU_shader_unbind();
    output_image.unbind_as_image();
    input_image.unbind_as_texture();
    determinator_image.unbind_as_texture();
  }

  void execute_cpu()
  {
    const Result &input = get_input("Image"_ustr);

    Result &output = get_result("Image"_ustr);
    output.allocate_texture(compute_domain());

    const int radius = this->get_blur_radius();
    const float threshold = this->get_threshold();
    const Span<float> guide = blood_pixels(this->get_input("Determinator"_ustr));
    const BloodSize size = blood_size(input);
    const Span<float> pixels = blood_pixels(input);
    blood_parallel_rows(output, 1, [&](const int64_t y, MutableSpan<float> rows) {
      bld_node_bilateral_blur(pixels.data(),
                              pixels.size(),
                              guide.data(),
                              guide.size(),
                              &size,
                              radius,
                              threshold,
                              int(y),
                              rows.data(),
                              rows.size());
    });
  }

  int get_blur_radius()
  {
    const float pixel_size = math::average(this->get_input("Image"_ustr).domain().pixel_size);
    const int size = this->get_input("Size"_ustr).get_single_value_default<int>();
    return math::max(0, int(size * pixel_size));
  }

  float get_threshold()
  {
    return math::max(0.0f, this->get_input("Threshold"_ustr).get_single_value_default<float>());
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new BilateralBlurOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  cmp_node_type_base(&ntype, "CompositorNodeBilateralblur"_ustr, CMP_NODE_BILATERALBLUR);
  ntype.ui_name = "Bilateral Blur";
  ntype.ui_description = "Adaptively blur image, while retaining sharp edges";
  ntype.enum_name_legacy = "BILATERALBLUR";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_composite_bilateral_blur_cc
