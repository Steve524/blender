/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `node_composite_lens_distortion.blood`: sockets, GPU code and registration. */

#include "BLI_math_base.hh"
#include "BLI_math_base_c.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_noise.hh"

#include "RNA_types.hh"

#include "GPU_shader.hh"
#include "GPU_texture.hh"

#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "node_composite_util.hh"

#include "image.hh"

/* Distortion can't be exactly -1.0 as it will cause infinite pincushion distortion. */
#define MINIMUM_DISTORTION -0.999f
/* Arbitrary scaling factor for the dispersion input in horizontal distortion mode. */
#define HORIZONTAL_DISPERSION_SCALE 5.0f
/* Arbitrary scaling factor for the dispersion input in radial distortion mode. */
#define RADIAL_DISPERSION_SCALE 4.0f
/* Arbitrary scaling factor for the distortion input. */
#define DISTORTION_SCALE 4.0f

namespace blender::nodes::node_composite_lens_distortion_cc {

static const EnumPropertyItem type_items[] = {
    {CMP_NODE_LENS_DISTORTION_RADIAL,
     "RADIAL",
     0,
     N_("Radial"),
     N_("Radially distorts the image to create a barrel or a Pincushion distortion")},
    {CMP_NODE_LENS_DISTORTION_HORIZONTAL,
     "HORIZONTAL",
     0,
     N_("Horizontal"),
     N_("Horizontally distorts the image to create a channel/color shifting effect")},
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

  b.add_input<decl::Menu>("Type"_ustr)
      .default_value(CMP_NODE_LENS_DISTORTION_RADIAL)
      .static_items(type_items)
      .optional_label();
  b.add_input<decl::Float>("Distortion"_ustr)
      .default_value(0.0f)
      .subtype(PROP_FACTOR)
      .min(MINIMUM_DISTORTION)
      .max(1.0f)
      .usage_by_single_menu(CMP_NODE_LENS_DISTORTION_RADIAL)
      .description(
          "The amount of distortion. 0 means no distortion, -1 means full Pincushion distortion, "
          "and 1 means full Barrel distortion");
  b.add_input<decl::Float>("Dispersion"_ustr)
      .default_value(0.0f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(1.0f)
      .description("The amount of chromatic aberration to add to the distortion");
  b.add_input<decl::Bool>("Jitter"_ustr)
      .default_value(false)
      .usage_by_single_menu(CMP_NODE_LENS_DISTORTION_RADIAL)
      .description(
          "Introduces jitter while doing distortion, which can be faster but can produce grainy "
          "or noisy results");
  b.add_input<decl::Bool>("Fit"_ustr)
      .default_value(false)
      .usage_by_single_menu(CMP_NODE_LENS_DISTORTION_RADIAL)
      .description(
          "Scales the image such that it fits entirely in the frame, leaving no empty spaces at "
          "the corners");
}

static void node_init(bNodeTree * /*ntree*/, bNode *node)
{
  /* Unused, kept for forward compatibility. */
  NodeLensDist *data = MEM_new<NodeLensDist>(__func__);
  node->storage = data;
}

using namespace blender::compositor;

/* --------------------------------------------------------------------
 * Screen Lens Distortion
 */

class LensDistortionOperation : public NodeOperation {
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

    switch (this->get_type()) {
      case CMP_NODE_LENS_DISTORTION_RADIAL:
        this->execute_radial_distortion();
        return;
      case CMP_NODE_LENS_DISTORTION_HORIZONTAL:
        this->execute_horizontal_distortion();
        return;
    }

    output.share_data(input);
  }

  void execute_horizontal_distortion()
  {
    if (this->context().use_gpu()) {
      this->execute_horizontal_distortion_gpu();
    }
    else {
      this->execute_horizontal_distortion_cpu();
    }
  }

  void execute_horizontal_distortion_gpu()
  {
    gpu::Shader *shader = context().get_shader("compositor_lens_distortion_horizontal");
    GPU_shader_bind(shader);

    const Result &input_image = get_input("Image"_ustr);
    GPU_texture_filter_mode(input_image, true);
    GPU_texture_extend_mode(input_image, GPU_SAMPLER_EXTEND_MODE_CLAMP_TO_BORDER);
    input_image.bind_as_texture(shader, "input_tx");

    const Domain domain = compute_domain();

    const float dispersion = (get_dispersion() * HORIZONTAL_DISPERSION_SCALE) / domain.data_size.x;
    GPU_shader_uniform_1f(shader, "dispersion", dispersion);

    Result &output_image = get_result("Image"_ustr);
    output_image.allocate_texture(domain);
    output_image.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    input_image.unbind_as_texture();
    output_image.unbind_as_image();
    GPU_shader_unbind();
  }

  void execute_horizontal_distortion_cpu()
  {
    const Domain domain = compute_domain();
    const float dispersion = (get_dispersion() * HORIZONTAL_DISPERSION_SCALE) / domain.data_size.x;

    Result &output = get_result("Image"_ustr);
    output.allocate_texture(domain);

    const BloodSize size = blood_size(domain.data_size);
    const Span<float> colors = blood_pixels(get_input("Image"_ustr));
    blood_parallel_rows(output, 1, [&](const int64_t first, MutableSpan<float> rows) {
      bld_node_lens_distortion_horizontal(
          colors.data(), colors.size(), &size, dispersion, first, rows.data(), rows.size());
    });
  }

  void execute_radial_distortion()
  {
    if (this->context().use_gpu()) {
      this->execute_radial_distortion_gpu();
    }
    else {
      this->execute_radial_distortion_cpu();
    }
  }

  void execute_radial_distortion_gpu()
  {
    gpu::Shader *shader = context().get_shader(get_radial_distortion_shader());
    GPU_shader_bind(shader);

    const Result &input_image = get_input("Image"_ustr);
    GPU_texture_filter_mode(input_image, true);
    GPU_texture_extend_mode(input_image, GPU_SAMPLER_EXTEND_MODE_CLAMP_TO_BORDER);
    input_image.bind_as_texture(shader, "input_tx");

    const Domain domain = compute_domain();

    const float3 chromatic_distortion = compute_chromatic_distortion();
    GPU_shader_uniform_3fv(shader, "chromatic_distortion", chromatic_distortion);

    GPU_shader_uniform_1f(shader, "scale", compute_scale());

    Result &output_image = get_result("Image"_ustr);
    output_image.allocate_texture(domain);
    output_image.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    input_image.unbind_as_texture();
    output_image.unbind_as_image();
    GPU_shader_unbind();
  }

  const char *get_radial_distortion_shader()
  {
    if (get_use_jitter()) {
      return "compositor_lens_distortion_radial_jitter";
    }
    return "compositor_lens_distortion_radial";
  }

  void execute_radial_distortion_cpu()
  {
    const float scale = this->compute_scale();
    const bool use_jitter = this->get_use_jitter();
    const float3 chromatic_distortion = this->compute_chromatic_distortion();

    const Domain domain = compute_domain();
    Result &output = get_result("Image"_ustr);
    output.allocate_texture(domain);

    const BloodSize size = blood_size(domain.data_size);
    const Span<float> colors = blood_pixels(get_input("Image"_ustr));
    blood_parallel_rows(output, 1, [&](const int64_t first, MutableSpan<float> rows) {
      bld_node_lens_distortion_radial(colors.data(),
                                      colors.size(),
                                      &size,
                                      chromatic_distortion,
                                      3,
                                      scale,
                                      use_jitter,
                                      first,
                                      rows.data(),
                                      rows.size());
    });
  }

  float get_distortion()
  {
    const Result &input = get_input("Distortion"_ustr);
    return clamp_f(input.get_single_value_default<float>(), MINIMUM_DISTORTION, 1.0f);
  }

  float get_dispersion()
  {
    const Result &input = get_input("Dispersion"_ustr);
    return clamp_f(input.get_single_value_default<float>(), 0.0f, 1.0f);
  }

  /* Get the distortion amount for each channel. The green channel has a distortion amount that
   * matches that specified in the node inputs, while the red and blue channels have higher and
   * lower distortion amounts respectively based on the dispersion value. */
  float3 compute_chromatic_distortion()
  {
    const float green_distortion = get_distortion();
    const float dispersion = get_dispersion() / RADIAL_DISPERSION_SCALE;
    const float red_distortion = clamp_f(green_distortion + dispersion, MINIMUM_DISTORTION, 1.0f);
    const float blue_distortion = clamp_f(green_distortion - dispersion, MINIMUM_DISTORTION, 1.0f);
    return float3(red_distortion, green_distortion, blue_distortion) * DISTORTION_SCALE;
  }

  /* The distortion model will distort the image in such a way that the result will no longer
   * fit the domain of the original image, so we scale the image to account for that. If get_is_fit
   * is false, then the scaling factor will be such that the furthest pixels horizontally and
   * vertically are at the boundary of the image. Otherwise, if get_is_fit is true, the scaling
   * factor will be such that the furthest pixels diagonally are at the corner of the image. */
  float compute_scale()
  {
    const float3 distortion = compute_chromatic_distortion() / DISTORTION_SCALE;
    const float maximum_distortion = std::max({distortion[0], distortion[1], distortion[2]});

    if (get_is_fit() && (maximum_distortion > 0.0f)) {
      return 1.0f / (1.0f + 2.0f * maximum_distortion);
    }
    return 1.0f / (1.0f + maximum_distortion);
  }

  CMPNodeLensDistortionType get_type()
  {
    return CMPNodeLensDistortionType(
        this->get_input("Type"_ustr).get_single_value_default<MenuValue>().value);
  }

  bool get_use_jitter()
  {
    return this->get_input("Jitter"_ustr).get_single_value_default<bool>();
  }

  bool get_is_fit()
  {
    return this->get_input("Fit"_ustr).get_single_value_default<bool>();
  }

  /* Returns true if the operation does nothing and the input can be passed through. */
  bool is_identity()
  {
    /* The input is a single value and the operation does nothing. */
    if (this->get_input("Image"_ustr).is_single_value()) {
      return true;
    }

    /* Projector have zero dispersion and does nothing. */
    if (this->get_type() == CMP_NODE_LENS_DISTORTION_HORIZONTAL) {
      return this->get_dispersion() == 0.0f;
    }

    /* Both distortion and dispersion are zero and the operation does nothing. Jittering has an
     * effect regardless, so its gets an exemption. */
    if (!this->get_use_jitter() && this->get_distortion() == 0.0f &&
        this->get_dispersion() == 0.0f)
    {
      return true;
    }

    return false;
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new LensDistortionOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  cmp_node_type_base(&ntype, "CompositorNodeLensdist"_ustr, CMP_NODE_LENSDIST);
  ntype.ui_name = "Lens Distortion";
  ntype.ui_description = "Simulate distortion and dispersion from camera lenses";
  ntype.enum_name_legacy = "LENSDIST";
  ntype.nclass = NODE_CLASS_DISTORT;
  ntype.declare = node_declare;
  ntype.initfunc = node_init;
  bke::node_type_storage(ntype,
                         "NodeLensDist",
                         node_free_standard_storage<NodeLensDist>,
                         node_copy_standard_storage<NodeLensDist>);
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_composite_lens_distortion_cc
