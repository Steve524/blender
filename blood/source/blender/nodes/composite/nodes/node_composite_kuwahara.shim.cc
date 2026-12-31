/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `node_composite_kuwahara.blood`: sockets, GPU code and registration. */

#include <limits>

#include "BLI_math_base.hh"
#include "BLI_math_matrix_types.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"

#include "RNA_types.hh"

#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "COM_algorithm_summed_area_table.hh"
#include "COM_algorithm_symmetric_separable_blur.hh"

#include "node_composite_util.hh"

#include "image.hh"

namespace blender::nodes::node_composite_kuwahara_cc {

static const EnumPropertyItem type_items[] = {
    {CMP_NODE_KUWAHARA_CLASSIC,
     "CLASSIC",
     0,
     N_("Classic"),
     N_("Fast but less accurate variation")},
    {CMP_NODE_KUWAHARA_ANISOTROPIC,
     "ANISOTROPIC",
     0,
     N_("Anisotropic"),
     N_("Accurate but slower variation")},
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

  b.add_input<decl::Float>("Size"_ustr)
      .default_value(6.0f)
      .subtype(PROP_PIXEL)
      .min(0.0f)
      .description("The size of the filter in pixels")
      .structure_type(StructureType::Dynamic);
  b.add_input<decl::Menu>("Type"_ustr)
      .default_value(CMP_NODE_KUWAHARA_ANISOTROPIC)
      .static_items(type_items)
      .optional_label();

  b.add_input<decl::Int>("Uniformity"_ustr)
      .default_value(4)
      .subtype(PROP_PIXEL)
      .min(0)
      .usage_by_single_menu(CMP_NODE_KUWAHARA_ANISOTROPIC)
      .description(
          "Controls the uniformity of the direction of the filter. Higher values produces more "
          "uniform directions");
  b.add_input<decl::Float>("Sharpness"_ustr)
      .default_value(1.0f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(1.0f)
      .usage_by_single_menu(CMP_NODE_KUWAHARA_ANISOTROPIC)
      .description(
          "Controls the sharpness of the filter. 0 means completely smooth while 1 means "
          "completely sharp");
  b.add_input<decl::Float>("Eccentricity"_ustr)
      .default_value(1.0f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(2.0f)
      .usage_by_single_menu(CMP_NODE_KUWAHARA_ANISOTROPIC)
      .description(
          "Controls how directional the filter is. 0 means the filter is completely "
          "omnidirectional while 2 means it is maximally directed along the edges of the image");
  b.add_input<decl::Bool>("High Precision"_ustr)
      .default_value(false)
      .usage_by_single_menu(CMP_NODE_KUWAHARA_CLASSIC)
      .description(
          "Uses a more precise but slower method. Use if the output contains undesirable noise.");
}

static void node_init(bNodeTree * /*ntree*/, bNode *node)
{
  /* Unused, kept for forward compatibility. */
  NodeKuwaharaData *data = MEM_new<NodeKuwaharaData>(__func__);
  node->storage = data;
}

using namespace blender::compositor;

class ConvertKuwaharaOperation : public NodeOperation {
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

    if (this->get_type() == CMP_NODE_KUWAHARA_ANISOTROPIC) {
      execute_anisotropic();
    }
    else {
      execute_classic();
    }
  }

  void execute_classic()
  {
    /* For high radii, we accelerate the filter using a summed area table, making the filter
     * execute in constant time as opposed to having quadratic complexity. Except if high precision
     * is enabled, since summed area tables are less precise. */
    const Result &size_input = get_input("Size"_ustr);
    if (!this->get_high_precision() &&
        (!size_input.is_single_value() || size_input.get_single_value<float>() > 5.0f))
    {
      this->execute_classic_summed_area_table();
    }
    else {
      this->execute_classic_convolution();
    }
  }

  void execute_classic_convolution()
  {
    if (this->context().use_gpu()) {
      this->execute_classic_convolution_gpu();
    }
    else {
      this->execute_classic_convolution_cpu();
    }
  }

  void execute_classic_convolution_gpu()
  {
    gpu::Shader *shader = context().get_shader(get_classic_convolution_shader_name());
    GPU_shader_bind(shader);

    const Result &input_image = get_input("Image"_ustr);
    input_image.bind_as_texture(shader, "input_tx");

    const float pixel_size = math::average(input_image.domain().pixel_size);
    GPU_shader_uniform_1f(shader, "pixel_size", pixel_size);

    const Result &size_input = get_input("Size"_ustr);
    if (size_input.is_single_value()) {
      GPU_shader_uniform_1i(shader, "size", int(size_input.get_single_value<float>()));
    }
    else {
      size_input.bind_as_texture(shader, "size_tx");
    }

    const Domain domain = compute_domain();
    Result &output_image = get_result("Image"_ustr);
    output_image.allocate_texture(domain);
    output_image.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    input_image.unbind_as_texture();
    output_image.unbind_as_image();
    GPU_shader_unbind();
  }

  const char *get_classic_convolution_shader_name()
  {
    if (is_constant_size()) {
      return "compositor_kuwahara_classic_convolution_constant_size";
    }
    return "compositor_kuwahara_classic_convolution_variable_size";
  }

  void execute_classic_convolution_cpu()
  {
    const Domain domain = this->compute_domain();
    Result &output = this->get_result("Image"_ustr);
    output.allocate_texture(domain);

    const Result &input = this->get_input("Image"_ustr);
    const Span<float> pixels = blood_pixels(input);
    const Span<float> sizes = blood_pixels(this->get_input("Size"_ustr));
    const float pixel_size = math::average(input.domain().pixel_size);
    const BloodSize image_size = blood_size(domain.data_size);
    blood_parallel_rows(output, 1, [&](const int64_t y, MutableSpan<float> rows) {
      bld_node_kuwahara_classic(pixels.data(),
                                pixels.size(),
                                sizes.data(),
                                sizes.size(),
                                pixel_size,
                                &image_size,
                                int(y),
                                rows.data(),
                                rows.size());
    });
  }

  void execute_classic_summed_area_table()
  {
    Result table = this->context().create_result(ResultType::Color, ResultPrecision::Full);
    summed_area_table(this->context(), this->get_input("Image"_ustr), table);

    Result squared_table = this->context().create_result(ResultType::Color, ResultPrecision::Full);
    summed_area_table(this->context(),
                      this->get_input("Image"_ustr),
                      squared_table,
                      SummedAreaTableOperation::Square);

    if (this->context().use_gpu()) {
      this->execute_classic_summed_area_table_gpu(table, squared_table);
    }
    else {
      this->execute_classic_summed_area_table_cpu(table, squared_table);
    }
  }

  void execute_classic_summed_area_table_gpu(const Result &table, const Result &squared_table)
  {
    gpu::Shader *shader = context().get_shader(get_classic_summed_area_table_shader_name());
    GPU_shader_bind(shader);

    const float pixel_size = math::average(this->get_input("Image"_ustr).domain().pixel_size);
    GPU_shader_uniform_1f(shader, "pixel_size", pixel_size);

    const Result &size_input = get_input("Size"_ustr);
    if (size_input.is_single_value()) {
      GPU_shader_uniform_1i(shader, "size", int(size_input.get_single_value<float>()));
    }
    else {
      size_input.bind_as_texture(shader, "size_tx");
    }

    table.bind_as_texture(shader, "table_tx");
    squared_table.bind_as_texture(shader, "squared_table_tx");

    const Domain domain = compute_domain();
    Result &output_image = get_result("Image"_ustr);
    output_image.allocate_texture(domain);
    output_image.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    table.unbind_as_texture();
    squared_table.unbind_as_texture();
    output_image.unbind_as_image();
    GPU_shader_unbind();
  }

  const char *get_classic_summed_area_table_shader_name()
  {
    if (is_constant_size()) {
      return "compositor_kuwahara_classic_summed_area_table_constant_size";
    }
    return "compositor_kuwahara_classic_summed_area_table_variable_size";
  }

  void execute_classic_summed_area_table_cpu(const Result &table, const Result &squared_table)
  {
    const Domain domain = this->compute_domain();
    Result &output = this->get_result("Image"_ustr);
    output.allocate_texture(domain);

    const Span<float> sums = blood_pixels(table);
    const Span<float> squared_sums = blood_pixels(squared_table);
    const Span<float> sizes = blood_pixels(this->get_input("Size"_ustr));
    const float pixel_size = math::average(this->get_input("Image"_ustr).domain().pixel_size);
    const BloodSize image_size = blood_size(domain.data_size);
    blood_parallel_rows(output, 1, [&](const int64_t y, MutableSpan<float> rows) {
      bld_node_kuwahara_classic_table(sums.data(),
                                      sums.size(),
                                      squared_sums.data(),
                                      squared_sums.size(),
                                      sizes.data(),
                                      sizes.size(),
                                      pixel_size,
                                      &image_size,
                                      int(y),
                                      rows.data(),
                                      rows.size());
    });
  }

  /* An implementation of the Anisotropic Kuwahara filter described in the paper:
   *
   *   Kyprianidis, Jan Eric, Henry Kang, and Jurgen Dollner. "Image and video abstraction by
   *   anisotropic Kuwahara filtering." 2009.
   */
  void execute_anisotropic()
  {
    Result structure_tensor = compute_structure_tensor();
    Result smoothed_structure_tensor = context().create_result(ResultType::Float4);
    symmetric_separable_blur(
        context(), structure_tensor, smoothed_structure_tensor, float2(this->get_uniformity()));
    structure_tensor.reset();

    if (this->context().use_gpu()) {
      this->execute_anisotropic_gpu(smoothed_structure_tensor);
    }
    else {
      this->execute_anisotropic_cpu(smoothed_structure_tensor);
    }
  }

  void execute_anisotropic_gpu(const Result &structure_tensor)
  {
    gpu::Shader *shader = context().get_shader(get_anisotropic_shader_name());
    GPU_shader_bind(shader);

    const Result &input = this->get_input("Image"_ustr);
    const float pixel_size = math::average(input.domain().pixel_size);
    GPU_shader_uniform_1f(shader, "pixel_size", pixel_size);

    GPU_shader_uniform_1f(shader, "eccentricity", this->compute_eccentricity());
    GPU_shader_uniform_1f(shader, "sharpness", this->compute_sharpness());

    input.bind_as_texture(shader, "input_tx");

    const Result &size_input = get_input("Size"_ustr);
    if (size_input.is_single_value()) {
      GPU_shader_uniform_1f(shader, "size", size_input.get_single_value<float>());
    }
    else {
      size_input.bind_as_texture(shader, "size_tx");
    }

    structure_tensor.bind_as_texture(shader, "structure_tensor_tx");

    const Domain domain = compute_domain();
    Result &output_image = get_result("Image"_ustr);
    output_image.allocate_texture(domain);
    output_image.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    input.unbind_as_texture();
    structure_tensor.unbind_as_texture();
    output_image.unbind_as_image();
    GPU_shader_unbind();
  }

  const char *get_anisotropic_shader_name()
  {
    if (is_constant_size()) {
      return "compositor_kuwahara_anisotropic_constant_size";
    }
    return "compositor_kuwahara_anisotropic_variable_size";
  }

  void execute_anisotropic_cpu(const Result &structure_tensor)
  {
    const Result &input = this->get_input("Image"_ustr);
    const Domain domain = this->compute_domain();
    Result &output = this->get_result("Image"_ustr);
    output.allocate_texture(domain);

    blender_nodes_composite_kuwahara_Anisotropic options = {};
    options.size = blood_size(domain.data_size);
    options.pixel_size = math::average(input.domain().pixel_size);
    options.eccentricity = this->compute_eccentricity();
    options.sharpness = this->compute_sharpness();

    const Span<float> pixels = blood_pixels(input);
    const Span<float> tensors = blood_pixels(structure_tensor);
    const Span<float> sizes = blood_pixels(this->get_input("Size"_ustr));
    blood_parallel_rows(output, 1, [&](const int64_t y, MutableSpan<float> rows) {
      bld_node_kuwahara_anisotropic(pixels.data(),
                                    pixels.size(),
                                    tensors.data(),
                                    tensors.size(),
                                    sizes.data(),
                                    sizes.size(),
                                    &options,
                                    int(y),
                                    rows.data(),
                                    rows.size());
    });
  }

  Result compute_structure_tensor()
  {
    if (this->context().use_gpu()) {
      return this->compute_structure_tensor_gpu();
    }
    return this->compute_structure_tensor_cpu();
  }

  Result compute_structure_tensor_gpu()
  {
    gpu::Shader *shader = context().get_shader(
        "compositor_kuwahara_anisotropic_compute_structure_tensor");
    GPU_shader_bind(shader);

    const Result &input = get_input("Image"_ustr);
    input.bind_as_texture(shader, "input_tx");

    const Domain domain = compute_domain();
    Result structure_tensor = context().create_result(ResultType::Float4);
    structure_tensor.allocate_texture(domain);
    structure_tensor.bind_as_image(shader, "structure_tensor_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    input.unbind_as_texture();
    structure_tensor.unbind_as_image();
    GPU_shader_unbind();

    return structure_tensor;
  }

  Result compute_structure_tensor_cpu()
  {
    const Result &input = this->get_input("Image"_ustr);

    const Domain domain = this->compute_domain();
    Result structure_tensor_image = context().create_result(ResultType::Float4);
    structure_tensor_image.allocate_texture(domain);

    const Span<float> pixels = blood_pixels(input);
    const BloodSize image_size = blood_size(domain.data_size);
    blood_parallel_rows(structure_tensor_image, 1, [&](const int64_t y, MutableSpan<float> rows) {
      bld_node_kuwahara_structure_tensor(
          pixels.data(), pixels.size(), &image_size, int(y), rows.data(), rows.size());
    });

    return structure_tensor_image;
  }

  bool is_constant_size()
  {
    return get_input("Size"_ustr).is_single_value();
  }

  /* The sharpness controls the sharpness of the transitions between the kuwahara sectors, which
   * is controlled by the weighting function pow(standard_deviation, -sharpness) as can be seen
   * in the shader. The transition is completely smooth when the sharpness is zero and completely
   * sharp when it is infinity. But realistically, the sharpness doesn't change much beyond the
   * value of 16 due to its exponential nature, so we just assume a maximum sharpness of 16.
   *
   * The stored sharpness is in the range [0, 1], so we multiply by 16 to get it in the range
   * [0, 16], however, we also square it before multiplication to slow down the rate of change
   * near zero to counter its exponential nature for more intuitive user control. */
  float compute_sharpness()
  {
    const float sharpness_factor = this->get_sharpness();
    return sharpness_factor * sharpness_factor * 16.0f;
  }

  /* The eccentricity controls how much the image anisotropy affects the eccentricity of the
   * kuwahara sectors, which is controlled by the following factor that gets multiplied to the
   * radius to get the ellipse width and divides the radius to get the ellipse height:
   *
   *   (eccentricity + anisotropy) / eccentricity
   *
   * Since the anisotropy is in the [0, 1] range, the factor tends to 1 as the eccentricity tends
   * to infinity and tends to infinity when the eccentricity tends to zero. The stored
   * eccentricity is in the range [0, 2], we map that to the range [infinity, 0.5] by taking the
   * reciprocal, satisfying the aforementioned limits. The upper limit doubles the computed
   * default eccentricity, which users can use to enhance the directionality of the filter.
   * Instead of actual infinity, we just use an eccentricity of 1 / 0.01 since the result is very
   * similar to that of infinity. */
  float compute_eccentricity()
  {
    return 1.0f / math::max(0.01f, this->get_eccentricity());
  }

  int get_high_precision()
  {
    return this->get_input("High Precision"_ustr).get_single_value_default<bool>();
  }

  int get_uniformity()
  {
    const float pixel_size = math::average(this->get_input("Image"_ustr).domain().pixel_size);
    const int size = this->get_input("Uniformity"_ustr).get_single_value_default<int>();
    return math::max(0, int(size * pixel_size));
  }

  float get_sharpness()
  {
    return math::clamp(
        this->get_input("Sharpness"_ustr).get_single_value_default<float>(), 0.0f, 1.0f);
  }

  float get_eccentricity()
  {
    return math::clamp(
        this->get_input("Eccentricity"_ustr).get_single_value_default<float>(), 0.0f, 2.0f);
  }

  CMPNodeKuwahara get_type()
  {
    return CMPNodeKuwahara(
        this->get_input("Type"_ustr).get_single_value_default<MenuValue>().value);
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new ConvertKuwaharaOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  cmp_node_type_base(&ntype, "CompositorNodeKuwahara"_ustr, CMP_NODE_KUWAHARA);
  ntype.ui_name = "Kuwahara";
  ntype.ui_description =
      "Apply smoothing filter that preserves edges, for stylized and painterly effects";
  ntype.enum_name_legacy = "KUWAHARA";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.initfunc = node_init;
  bke::node_type_storage(ntype,
                         "NodeKuwaharaData",
                         node_free_standard_storage<NodeKuwaharaData>,
                         node_copy_standard_storage<NodeKuwaharaData>);
  ntype.get_compositor_operation = get_compositor_operation;
  ntype.default_width = bke::NodeWidth::_160;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_composite_kuwahara_cc
