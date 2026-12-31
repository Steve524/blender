/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `node_composite_blur.blood`: sockets, GPU code and registration. */

#include "BLI_assert.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"

#include "RNA_types.hh"

#include "UI_interface_layout.hh"

#include "GPU_shader.hh"

#include "COM_algorithm_downsampled_gaussian_blur.hh"
#include "COM_algorithm_pad.hh"
#include "COM_algorithm_parallel_reduction.hh"
#include "COM_algorithm_symmetric_separable_blur.hh"
#include "COM_node_operation.hh"
#include "COM_symmetric_blur_weights.hh"
#include "COM_utilities.hh"

#include "node_composite_util.hh"

#include "image.hh"

namespace blender::nodes::node_composite_blur_cc {

static const EnumPropertyItem type_items[] = {
    {CMP_NODE_BLUR_TYPE_BOX, "FLAT", 0, N_("Flat"), N_("Applies a box blur filter")},
    {CMP_NODE_BLUR_TYPE_TENT, "TENT", 0, N_("Tent"), N_("Applies a triangle blur filter")},
    {CMP_NODE_BLUR_TYPE_QUAD, "QUAD", 0, N_("Quadratic"), N_("Applies a quadratic blur filter")},
    {CMP_NODE_BLUR_TYPE_CUBIC, "CUBIC", 0, N_("Cubic"), N_("Applies a cubic blur filter")},
    {CMP_NODE_BLUR_TYPE_GAUSS, "GAUSS", 0, N_("Gaussian"), N_("Applies a Gaussian blur")},
    {CMP_NODE_BLUR_TYPE_FAST_GAUSS,
     "FAST_GAUSS",
     0,
     N_("Fast Gaussian"),
     N_("Applies a Gaussian blur using downsampling for large radii")},
    {CMP_NODE_BLUR_TYPE_CATROM,
     "CATROM",
     0,
     N_("Catrom"),
     N_("Applies a cubic Catmull-Rom filter")},
    {CMP_NODE_BLUR_TYPE_MITCH,
     "MITCH",
     0,
     N_("Mitch"),
     N_("Applies a cubic Mitchell-Netravali filter")},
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

  b.add_input<decl::Vector>("Size"_ustr)
      .dimensions(2)
      .default_value({0.0f, 0.0f})
      .subtype(PROP_PIXEL)
      .min(0.0f)
      .structure_type(StructureType::Dynamic);
  b.add_input<decl::Menu>("Type"_ustr)
      .default_value(CMP_NODE_BLUR_TYPE_FAST_GAUSS)
      .static_items(type_items)
      .optional_label();
  b.add_input<decl::Bool>("Extend Bounds"_ustr).default_value(false);
  b.add_input<decl::Bool>("Separable"_ustr)
      .default_value(true)
      .description(
          "Use faster approximation by blurring along the horizontal and vertical directions "
          "independently");
}

static void node_init(bNodeTree * /*ntree*/, bNode *node)
{
  /* Unused, but allocated for forward compatibility. */
  NodeBlurData *data = MEM_new<NodeBlurData>(__func__);
  node->storage = data;
}

static math::FilterKernel blur_type_to_kernel(CMPNodeBlurType type)
{
  switch (type) {
    case CMP_NODE_BLUR_TYPE_BOX:
      return math::FilterKernel::Box;
    case CMP_NODE_BLUR_TYPE_TENT:
      return math::FilterKernel::Tent;
    case CMP_NODE_BLUR_TYPE_QUAD:
      return math::FilterKernel::Quad;
    case CMP_NODE_BLUR_TYPE_CUBIC:
      return math::FilterKernel::Cubic;
    case CMP_NODE_BLUR_TYPE_CATROM:
      return math::FilterKernel::Catrom;
    case CMP_NODE_BLUR_TYPE_GAUSS:
      return math::FilterKernel::Gauss;
    case CMP_NODE_BLUR_TYPE_MITCH:
      return math::FilterKernel::Mitch;
    case CMP_NODE_BLUR_TYPE_FAST_GAUSS:
      return math::FilterKernel::Gauss;
  }

  BLI_assert_unreachable();
  return math::FilterKernel::Box;
}

using namespace blender::compositor;

class BlurOperation : public NodeOperation {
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
    if (!size.is_single_value()) {
      this->execute_variable_size(input, size, output);
      return;
    }

    if (this->get_type() == CMP_NODE_BLUR_TYPE_FAST_GAUSS) {
      downsampled_gaussian_blur(
          this->context(), input, output, this->get_blur_size(), this->get_extend_bounds());
    }
    else if (use_separable_filter()) {
      symmetric_separable_blur(this->context(),
                               input,
                               output,
                               this->get_blur_size(),
                               blur_type_to_kernel(this->get_type()),
                               this->get_extend_bounds());
    }
    else {
      this->execute_constant_size(input, output);
    }
  }

  void execute_constant_size(const Result &input, Result &output)
  {
    if (this->get_extend_bounds()) {
      Result padded_input = this->context().create_result(input.type());

      const int2 padding_size = int2(math::ceil(this->get_blur_size()));

      pad(this->context(), input, padded_input, padding_size, PaddingMethod::Zero);

      if (this->context().use_gpu()) {
        this->execute_constant_size_gpu(padded_input, output);
      }
      else {
        this->execute_constant_size_cpu(padded_input, output);
      }
    }
    else {
      if (this->context().use_gpu()) {
        this->execute_constant_size_gpu(input, output);
      }
      else {
        this->execute_constant_size_cpu(input, output);
      }
    }
  }

  void execute_constant_size_gpu(const Result &input, Result &output)
  {
    gpu::Shader *shader = context().get_shader("compositor_symmetric_blur");
    GPU_shader_bind(shader);

    input.bind_as_texture(shader, "input_tx");

    const float2 blur_radius = this->get_blur_size();

    const Result &weights = context().cache_manager().symmetric_blur_weights.get(
        context(), blur_type_to_kernel(this->get_type()), blur_radius);
    weights.bind_as_texture(shader, "weights_tx");

    const Domain domain = input.domain();
    output.allocate_texture(domain);
    output.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    GPU_shader_unbind();
    output.unbind_as_image();
    input.unbind_as_texture();
    weights.unbind_as_texture();
  }

  void execute_constant_size_cpu(const Result &input, Result &output)
  {
    const Result &weights = this->context().cache_manager().symmetric_blur_weights.get(
        this->context(), blur_type_to_kernel(this->get_type()), this->get_blur_size());
    output.allocate_texture(input.domain());

    const Span<float> pixels = blood_pixels(input);
    const Span<float> weight_values = blood_pixels(weights);
    const BloodSize size = blood_size(input);
    const BloodSize weights_size = blood_size(weights);
    blood_parallel_rows(output, 1, [&](const int64_t y, MutableSpan<float> rows) {
      bld_node_blur_constant(pixels.data(),
                             pixels.size(),
                             &size,
                             weight_values.data(),
                             weight_values.size(),
                             &weights_size,
                             int(y),
                             rows.data(),
                             rows.size());
    });
  }

  void execute_variable_size(const Result &input, const Result &size, Result &output)
  {
    if (this->get_extend_bounds()) {
      Result padded_input = this->context().create_result(input.type());
      Result padded_size = this->context().create_result(ResultType::Float2);

      const int2 padding_size = int2(math::ceil(this->compute_maximum_blur_size()));

      pad(this->context(), input, padded_input, padding_size, PaddingMethod::Zero);
      pad(this->context(), size, padded_size, padding_size, PaddingMethod::Extend);

      if (this->context().use_gpu()) {
        this->execute_variable_size_gpu(padded_input, padded_size, output);
      }
      else {
        this->execute_variable_size_cpu(padded_input, padded_size, output);
      }
    }
    else {
      if (this->context().use_gpu()) {
        this->execute_variable_size_gpu(input, size, output);
      }
      else {
        this->execute_variable_size_cpu(input, size, output);
      }
    }
  }

  void execute_variable_size_gpu(const Result &input, const Result &size_input, Result &output)
  {
    const float2 pixel_size = input.domain().pixel_size;
    const float2 blur_radius = this->compute_maximum_blur_size() * pixel_size;
    const Result &weights = context().cache_manager().symmetric_blur_weights.get(
        context(), blur_type_to_kernel(this->get_type()), blur_radius);

    gpu::Shader *shader = context().get_shader("compositor_symmetric_blur_variable_size");
    GPU_shader_bind(shader);

    GPU_shader_uniform_2fv(shader, "pixel_size", pixel_size);

    input.bind_as_texture(shader, "input_tx");
    weights.bind_as_texture(shader, "weights_tx");
    size_input.bind_as_texture(shader, "size_tx");

    const Domain domain = input.domain();
    output.allocate_texture(domain);
    output.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    GPU_shader_unbind();
    output.unbind_as_image();
    input.unbind_as_texture();
    weights.unbind_as_texture();
    size_input.unbind_as_texture();
  }

  void execute_variable_size_cpu(const Result &input, const Result &size_input, Result &output)
  {
    const float2 pixel_size = input.domain().pixel_size;
    const float2 blur_radius = this->compute_maximum_blur_size() * pixel_size;

    const Result &weights = this->context().cache_manager().symmetric_blur_weights.get(
        this->context(), blur_type_to_kernel(this->get_type()), blur_radius);
    output.allocate_texture(input.domain());

    const Span<float> pixels = blood_pixels(input);
    const Span<float> sizes = blood_pixels(size_input);
    const Span<float> weight_values = blood_pixels(weights);
    const BloodSize size = blood_size(input);
    const BloodSize weights_size = blood_size(weights);
    blood_parallel_rows(output, 1, [&](const int64_t y, MutableSpan<float> rows) {
      bld_node_blur_variable(pixels.data(),
                             pixels.size(),
                             &size,
                             sizes.data(),
                             sizes.size(),
                             pixel_size,
                             2,
                             weight_values.data(),
                             weight_values.size(),
                             &weights_size,
                             int(y),
                             rows.data(),
                             rows.size());
    });
  }

  float2 compute_maximum_blur_size()
  {
    return math::max(float2(0.0f), maximum_float2(this->context(), this->get_input("Size"_ustr)));
  }

  bool is_identity()
  {
    const Result &input = this->get_input("Image"_ustr);
    if (input.is_single_value()) {
      return true;
    }

    const Result &size = this->get_input("Size"_ustr);
    if (!size.is_single_value()) {
      return false;
    }

    if (this->get_blur_size() == float2(0.0)) {
      return true;
    }

    return false;
  }

  /* The blur node can operate with different filter types, evaluated on the normalized distance to
   * the center of the filter. Some of those filters are separable and can be computed as such. If
   * the Separable input is true, then the filter is always computed as separable even if it is not
   * in fact separable, in which case, the used filter is a cheaper approximation to the actual
   * filter. Otherwise, the filter is computed as separable if it is in fact separable and as a
   * normal 2D filter otherwise. */
  bool use_separable_filter()
  {
    if (this->get_separable()) {
      return true;
    }

    /* Only Gaussian filters are separable. The rest is not. */
    switch (this->get_type()) {
      case CMP_NODE_BLUR_TYPE_GAUSS:
      case CMP_NODE_BLUR_TYPE_FAST_GAUSS:
        return true;
      default:
        return false;
    }
  }

  float2 get_blur_size()
  {
    BLI_assert(this->get_input("Size"_ustr).is_single_value());
    const float2 size = this->get_input("Size"_ustr).get_single_value<float2>();
    const float2 pixel_size = this->get_input("Image"_ustr).domain().pixel_size;
    return math::max(float2(0.0f), size * pixel_size);
  }

  bool get_separable()
  {
    return this->get_input("Separable"_ustr).get_single_value_default<bool>();
  }

  bool get_extend_bounds()
  {
    return this->get_input("Extend Bounds"_ustr).get_single_value_default<bool>();
  }

  CMPNodeBlurType get_type()
  {
    return CMPNodeBlurType(
        this->get_input("Type"_ustr).get_single_value_default<MenuValue>().value);
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new BlurOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  cmp_node_type_base(&ntype, "CompositorNodeBlur"_ustr, CMP_NODE_BLUR);
  ntype.ui_name = "Blur";
  ntype.ui_description = "Blur an image, using several blur modes";
  ntype.enum_name_legacy = "BLUR";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.flag |= NODE_PREVIEW;
  ntype.initfunc = node_init;
  bke::node_type_storage(ntype,
                         "NodeBlurData",
                         node_free_standard_storage<NodeBlurData>,
                         node_copy_standard_storage<NodeBlurData>);
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_composite_blur_cc
