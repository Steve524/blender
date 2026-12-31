/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `node_composite_displace.blood`: sockets, GPU code and registration. */

#include "MEM_guardedalloc.h"

#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_utildefines.hh"

#include "DNA_node_types.h"

#include "RNA_enum_types.hh"

#include "GPU_shader.hh"
#include "GPU_texture.hh"

#include "BKE_node.hh"

#include "COM_domain.hh"
#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "BLI_math_vector_c.hh"
#include "node_composite_util.hh"

#include "image.hh"

namespace blender::nodes::node_composite_displace_cc {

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

  b.add_input<decl::Vector>("Displacement"_ustr)
      .subtype(PROP_PIXEL)
      .dimensions(2)
      .default_value({0.0f, 0.0f})
      .structure_type(StructureType::Dynamic);

  PanelDeclarationBuilder &sampling_panel = b.add_panel("Sampling"_ustr).default_closed(true);
  sampling_panel.add_input<decl::Menu>("Interpolation"_ustr)
      .default_value(CMP_NODE_INTERPOLATION_BILINEAR)
      .static_items(rna_enum_node_compositor_interpolation_items)
      .description("Interpolation method")
      .optional_label();
  sampling_panel.add_input<decl::Menu>("Extension X"_ustr)
      .default_value(CMP_NODE_EXTENSION_MODE_CLIP)
      .static_items(rna_enum_node_compositor_extension_items)
      .description("The extension mode applied to the X axis")
      .optional_label();
  sampling_panel.add_input<decl::Menu>("Extension Y"_ustr)
      .default_value(CMP_NODE_EXTENSION_MODE_CLIP)
      .static_items(rna_enum_node_compositor_extension_items)
      .description("The extension mode applied to the Y axis")
      .optional_label();
}

static void node_init(bNodeTree * /*ntree*/, bNode *node)
{
  /* Unused, kept for forward compatibility. */
  NodeDisplaceData *data = MEM_new<NodeDisplaceData>(__func__);
  node->storage = data;
}

using namespace blender::compositor;

class DisplaceOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    const Result &input = this->get_input("Image"_ustr);
    Result &output = this->get_result("Image"_ustr);
    if (input.is_single_value()) {
      output.share_data(input);
      return;
    }

    const Result &displacement = this->get_input("Displacement"_ustr);
    if (displacement.is_single_value()) {
      output.share_data(input);
      output.transform(math::from_location<float3x3>(displacement.get_single_value<float2>() *
                                                     input.domain().pixel_size));
      output.get_realization_options().interpolation = this->get_interpolation();
      output.get_realization_options().extension_x = this->get_extension_mode_x();
      output.get_realization_options().extension_y = this->get_extension_mode_y();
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
    const Interpolation interpolation = this->get_interpolation();
    gpu::Shader *shader = this->context().get_shader(this->get_shader_name(interpolation));
    GPU_shader_bind(shader);

    const Result &input_image = this->get_input("Image"_ustr);
    GPU_shader_uniform_2fv(shader, "pixel_size", input_image.domain().pixel_size);

    if (interpolation == Interpolation::Anisotropic) {
      GPU_texture_anisotropic_filter(input_image, true);
      GPU_texture_mipmap_mode(input_image, true, true);
    }
    else {
      const bool use_bilinear = ELEM(
          interpolation, Interpolation::Bilinear, Interpolation::Bicubic);
      GPU_texture_filter_mode(input_image, use_bilinear);
    }

    const Extension extension_x = this->get_extension_mode_x();
    const Extension extension_y = this->get_extension_mode_y();
    GPU_texture_extend_mode_x(input_image, map_extension_mode_to_extend_mode(extension_x));
    GPU_texture_extend_mode_y(input_image, map_extension_mode_to_extend_mode(extension_y));
    input_image.bind_as_texture(shader, "input_tx");

    const Result &displacement = this->get_input("Displacement"_ustr);
    displacement.bind_as_texture(shader, "displacement_tx");

    const Domain domain = this->compute_domain();
    Result &output_image = this->get_result("Image"_ustr);
    output_image.allocate_texture(domain);
    output_image.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    input_image.unbind_as_texture();
    displacement.unbind_as_texture();
    output_image.unbind_as_image();
    GPU_shader_unbind();
  }

  void execute_cpu()
  {
    const Result &image = this->get_input("Image"_ustr);
    const Result &displacement = this->get_input("Displacement"_ustr);

    Result &output = this->get_result("Image"_ustr);
    output.allocate_texture(this->compute_domain());

    blender_nodes_composite_displace_Displace options = {};
    options.size = blood_size(output);
    options.image_size = blood_size(image);
    copy_v2_v2(options.pixel_size, image.domain().pixel_size);
    options.mode = blood_sample_mode(
        this->get_interpolation(), this->get_extension_mode_x(), this->get_extension_mode_y());

    const Span<float> pixels = blood_pixels(image);
    const Span<float> offsets = blood_pixels(displacement);
    blood_parallel_rows(output, 1, [&](const int64_t y, MutableSpan<float> rows) {
      bld_node_displace(pixels.data(),
                        pixels.size(),
                        offsets.data(),
                        offsets.size(),
                        &options,
                        int(y),
                        rows.data(),
                        rows.size());
    });
  }

  const char *get_shader_name(const Interpolation &interpolation) const
  {
    switch (interpolation) {
      case Interpolation::Anisotropic:
        return "compositor_displace_anisotropic";
      case Interpolation::Bicubic:
        return "compositor_displace_bicubic";
      case Interpolation::Bilinear:
      case Interpolation::Nearest:
        return "compositor_displace";
    }

    return "compositor_displace";
  }

  Interpolation get_interpolation()
  {
    const CMPNodeInterpolation interpolation = static_cast<CMPNodeInterpolation>(
        this->get_input("Interpolation"_ustr).get_single_value_default<MenuValue>().value);
    switch (interpolation) {
      case CMP_NODE_INTERPOLATION_NEAREST:
        return Interpolation::Nearest;
      case CMP_NODE_INTERPOLATION_BILINEAR:
        return Interpolation::Bilinear;
      case CMP_NODE_INTERPOLATION_BICUBIC:
        return Interpolation::Bicubic;
      case CMP_NODE_INTERPOLATION_ANISOTROPIC:
        return Interpolation::Anisotropic;
    }

    return Interpolation::Nearest;
  }

  Extension get_extension_mode_x()
  {
    const CMPExtensionMode extension_x = static_cast<CMPExtensionMode>(
        this->get_input("Extension X"_ustr).get_single_value_default<MenuValue>().value);
    switch (extension_x) {
      case CMP_NODE_EXTENSION_MODE_CLIP:
        return Extension::Clip;
      case CMP_NODE_EXTENSION_MODE_REPEAT:
        return Extension::Repeat;
      case CMP_NODE_EXTENSION_MODE_EXTEND:
        return Extension::Extend;
    }

    return Extension::Clip;
  }

  Extension get_extension_mode_y()
  {
    const CMPExtensionMode extension_y = static_cast<CMPExtensionMode>(
        this->get_input("Extension Y"_ustr).get_single_value_default<MenuValue>().value);
    switch (extension_y) {
      case CMP_NODE_EXTENSION_MODE_CLIP:
        return Extension::Clip;
      case CMP_NODE_EXTENSION_MODE_REPEAT:
        return Extension::Repeat;
      case CMP_NODE_EXTENSION_MODE_EXTEND:
        return Extension::Extend;
    }

    return Extension::Clip;
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new DisplaceOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  cmp_node_type_base(&ntype, "CompositorNodeDisplace"_ustr, CMP_NODE_DISPLACE);
  ntype.ui_name = "Displace";
  ntype.ui_description = "Displace pixel position using an offset vector";
  ntype.enum_name_legacy = "DISPLACE";
  ntype.nclass = NODE_CLASS_DISTORT;
  ntype.declare = node_declare;
  ntype.initfunc = node_init;
  bke::node_type_storage(ntype,
                         "NodeDisplaceData",
                         node_free_standard_storage<NodeDisplaceData>,
                         node_copy_standard_storage<NodeDisplaceData>);
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_composite_displace_cc
