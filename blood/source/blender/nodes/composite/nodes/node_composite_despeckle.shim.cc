/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `node_composite_despeckle.blood`: sockets, GPU code and registration. */

#include "BLI_math_base.hh"
#include "BLI_math_matrix_types.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"

#include "GPU_shader.hh"

#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "node_composite_util.hh"

#include "image.hh"

namespace blender::nodes::node_composite_despeckle_cc {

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

  b.add_input<decl::Float>("Factor"_ustr, "Fac"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .structure_type(StructureType::Dynamic);
  b.add_input<decl::Float>("Color Threshold"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .description(
          "Pixels are despeckled only if their color difference from the average color of their "
          "neighbors exceeds this threshold");
  b.add_input<decl::Float>("Neighbor Threshold"_ustr)
      .default_value(0.5f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(1.0f)
      .description(
          "Pixels are despeckled only if the number of pixels in their neighborhood that are "
          "different exceed this ratio threshold relative to the total number of neighbors. "
          "Neighbors are considered different if they exceed the color threshold input");
}

using namespace blender::compositor;

class DespeckleOperation : public NodeOperation {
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
    gpu::Shader *shader = context().get_shader("compositor_despeckle");
    GPU_shader_bind(shader);

    GPU_shader_uniform_1f(shader, "color_threshold", get_color_threshold());
    GPU_shader_uniform_1f(shader, "neighbor_threshold", get_neighbor_threshold());

    const Result &input_image = get_input("Image"_ustr);
    input_image.bind_as_texture(shader, "input_tx");

    const Result &factor_image = get_input("Fac"_ustr);
    gpu::Texture *factor_texture = factor_image.bind_as_texture_or_single_value(shader,
                                                                                "factor_tx");

    const Domain domain = compute_domain();
    Result &output_image = get_result("Image"_ustr);
    output_image.allocate_texture(domain);
    output_image.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    GPU_shader_unbind();
    output_image.unbind_as_image();
    input_image.unbind_as_texture();
    factor_image.unbind_as_texture_or_single_value(factor_texture);
  }

  void execute_cpu()
  {
    const Result &input = get_input("Image"_ustr);

    Result &output = get_result("Image"_ustr);
    output.allocate_texture(compute_domain());

    const float color_threshold = this->get_color_threshold();
    const float neighbor_threshold = this->get_neighbor_threshold();
    const Span<float> factors = blood_pixels(this->get_input("Fac"_ustr));
    const BloodSize size = blood_size(input);
    const Span<float> pixels = blood_pixels(input);
    blood_parallel_rows(output, 1, [&](const int64_t y, MutableSpan<float> rows) {
      bld_node_despeckle(pixels.data(),
                         pixels.size(),
                         factors.data(),
                         factors.size(),
                         &size,
                         color_threshold,
                         neighbor_threshold,
                         int(y),
                         rows.data(),
                         rows.size());
    });
  }

  float get_color_threshold()
  {
    return math::max(0.0f,
                     this->get_input("Color Threshold"_ustr).get_single_value_default<float>());
  }

  float get_neighbor_threshold()
  {
    return math::clamp(
        this->get_input("Neighbor Threshold"_ustr).get_single_value_default<float>(), 0.0f, 1.0f);
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new DespeckleOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  cmp_node_type_base(&ntype, "CompositorNodeDespeckle"_ustr, CMP_NODE_DESPECKLE);
  ntype.ui_name = "Despeckle";
  ntype.ui_description =
      "Smooth areas of an image in which noise is noticeable, while leaving complex areas "
      "untouched";
  ntype.enum_name_legacy = "DESPECKLE";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.flag |= NODE_PREVIEW;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_composite_despeckle_cc
