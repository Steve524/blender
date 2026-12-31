/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `node_composite_filter.blood`: sockets, GPU code and registration. */

#include "BLI_math_matrix_types.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"

#include "BKE_node_runtime.hh"

#include "RNA_types.hh"

#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "node_composite_util.hh"

#include "image.hh"

namespace blender::nodes::node_composite_filter_cc {

static const EnumPropertyItem type_items[] = {
    {CMP_NODE_FILTER_SOFT, "SOFTEN", 0, N_("Soften"), ""},
    {CMP_NODE_FILTER_SHARP_BOX,
     "SHARPEN",
     0,
     N_("Box Sharpen"),
     N_("An aggressive sharpening filter")},
    {CMP_NODE_FILTER_SHARP_DIAMOND,
     "SHARPEN_DIAMOND",
     0,
     N_("Diamond Sharpen"),
     N_("A moderate sharpening filter")},
    {CMP_NODE_FILTER_LAPLACE, "LAPLACE", 0, N_("Laplace"), ""},
    {CMP_NODE_FILTER_SOBEL, "SOBEL", 0, N_("Sobel"), ""},
    {CMP_NODE_FILTER_PREWITT, "PREWITT", 0, N_("Prewitt"), ""},
    {CMP_NODE_FILTER_KIRSCH, "KIRSCH", 0, N_("Kirsch"), ""},
    {CMP_NODE_FILTER_SHADOW, "SHADOW", 0, N_("Shadow"), ""},
};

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
  b.add_input<decl::Menu>("Type"_ustr)
      .default_value(CMP_NODE_FILTER_SOFT)
      .static_items(type_items)
      .optional_label();
}

class SocketSearchOp {
 public:
  CMPNodeFilterMethod filter_type = CMP_NODE_FILTER_SOFT;
  void operator()(LinkSearchOpParams &params)
  {
    bNode &node = params.add_node("CompositorNodeFilter"_ustr);
    bNodeSocket &type_socket = *bke::node_find_socket(node, SOCK_IN, "Type"_ustr);
    type_socket.default_value_typed<bNodeSocketValueMenu>()->value = this->filter_type;
    params.update_and_connect_available_socket(node, "Image"_ustr);
  }
};

static void gather_link_searches(GatherLinkSearchOpParams &params)
{
  const eNodeSocketDatatype from_socket_type = params.other_socket().type;
  if (!params.node_tree().typeinfo->validate_link(from_socket_type, SOCK_RGBA)) {
    return;
  }

  params.add_item(IFACE_("Soften"), SocketSearchOp{CMP_NODE_FILTER_SOFT});
  params.add_item(IFACE_("Box Sharpen"), SocketSearchOp{CMP_NODE_FILTER_SHARP_BOX});
  params.add_item(IFACE_("Laplace"), SocketSearchOp{CMP_NODE_FILTER_LAPLACE});
  params.add_item(IFACE_("Sobel"), SocketSearchOp{CMP_NODE_FILTER_SOBEL});
  params.add_item(IFACE_("Prewitt"), SocketSearchOp{CMP_NODE_FILTER_PREWITT});
  params.add_item(IFACE_("Kirsch"), SocketSearchOp{CMP_NODE_FILTER_KIRSCH});
  params.add_item(IFACE_("Shadow"), SocketSearchOp{CMP_NODE_FILTER_SHADOW});
  params.add_item(IFACE_("Diamond Sharpen"), SocketSearchOp{CMP_NODE_FILTER_SHARP_DIAMOND});
}

using namespace blender::compositor;

class FilterOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    const Result &input_image = this->get_input("Image"_ustr);
    if (input_image.is_single_value()) {
      Result &output_image = this->get_result("Image"_ustr);
      output_image.share_data(input_image);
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
    gpu::Shader *shader = context().get_shader(get_shader_name());
    GPU_shader_bind(shader);

    GPU_shader_uniform_mat3_as_mat4(shader, "convolution_kernel", get_filter_kernel().ptr());

    const Result &input_image = get_input("Image"_ustr);
    input_image.bind_as_texture(shader, "input_tx");

    const Result &factor = get_input("Fac"_ustr);
    gpu::Texture *factor_texture = factor.bind_as_texture_or_single_value(shader, "factor_tx");

    const Domain domain = compute_domain();

    Result &output_image = get_result("Image"_ustr);
    output_image.allocate_texture(domain);
    output_image.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    input_image.unbind_as_texture();
    factor.unbind_as_texture_or_single_value(factor_texture);
    output_image.unbind_as_image();
    GPU_shader_unbind();
  }

  const char *get_shader_name()
  {
    if (this->is_edge_filter()) {
      return "compositor_filter_edge";
    }
    return "compositor_filter";
  }

  blender_nodes_composite_filter_Kernel get_kernel()
  {
    blender_nodes_composite_filter_Kernel kernel = {};
    bld_node_filter_kernel(this->get_type(), &kernel);
    return kernel;
  }

  void execute_cpu()
  {
    const Result &input = get_input("Image"_ustr);

    Result &output = get_result("Image"_ustr);
    output.allocate_texture(compute_domain());

    const int type = this->get_type();
    const Span<float> factors = blood_pixels(this->get_input("Fac"_ustr));
    const BloodSize size = blood_size(input);
    const Span<float> pixels = blood_pixels(input);
    blood_parallel_rows(output, 1, [&](const int64_t y, MutableSpan<float> rows) {
      bld_node_filter(pixels.data(),
                      pixels.size(),
                      factors.data(),
                      factors.size(),
                      &size,
                      type,
                      int(y),
                      rows.data(),
                      rows.size());
    });
  }

  bool is_edge_filter()
  {
    return this->get_kernel().is_edge;
  }

  float3x3 get_filter_kernel()
  {
    return float3x3(this->get_kernel().weights);
  }

  CMPNodeFilterMethod get_type()
  {
    return CMPNodeFilterMethod(
        this->get_input("Type"_ustr).get_single_value_default<MenuValue>().value);
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new FilterOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  cmp_node_type_base(&ntype, "CompositorNodeFilter"_ustr, CMP_NODE_FILTER);
  ntype.ui_name = "Filter";
  ntype.ui_description = "Apply common image enhancement filters";
  ntype.enum_name_legacy = "FILTER";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.flag |= NODE_PREVIEW;
  ntype.get_compositor_operation = get_compositor_operation;
  ntype.gather_link_search_ops = gather_link_searches;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_composite_filter_cc
