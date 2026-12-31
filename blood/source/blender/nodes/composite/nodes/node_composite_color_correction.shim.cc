/* SPDX-FileCopyrightText: 2006 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `node_composite_color_correction.blood`. */

#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"

#include "FN_multi_function_builder.hh"

#include "NOD_multi_function.hh"

#include "IMB_colormanagement.hh"

#include "GPU_material.hh"

#include "COM_result.hh"

#include "node_composite_util.hh"

#include "inputs.hh"

namespace blender::nodes::node_composite_color_correction_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.is_function_node();
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Color>("Image"_ustr).default_value({1.0f, 1.0f, 1.0f, 1.0f}).hide_value();
  b.add_output<decl::Color>("Image"_ustr).align_with_previous();

  b.add_input<decl::Float>("Mask"_ustr).default_value(1.0f).min(0.0f).max(1.0f);

  PanelDeclarationBuilder &master_panel = b.add_panel("Master"_ustr).default_closed(true);
  master_panel.add_input<decl::Float>("Saturation"_ustr, "Master Saturation"_ustr)
      .default_value(1.0f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(4.0f)
      .description("Controls the saturation of the entire image");
  master_panel.add_input<decl::Float>("Contrast"_ustr, "Master Contrast"_ustr)
      .default_value(1.0f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(4.0f)
      .description("Controls the contrast of the entire image");
  master_panel.add_input<decl::Float>("Gamma"_ustr, "Master Gamma"_ustr)
      .default_value(1.0f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(4.0f)
      .description("Controls the gamma of the entire image");
  master_panel.add_input<decl::Float>("Gain"_ustr, "Master Gain"_ustr)
      .default_value(1.0f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(4.0f)
      .description("Controls the gain of the entire image");
  master_panel.add_input<decl::Float>("Offset"_ustr, "Master Offset"_ustr)
      .default_value(0.0f)
      .subtype(PROP_FACTOR)
      .min(-1.0f)
      .max(1.0f)
      .description("Controls the offset of the entire image");

  PanelDeclarationBuilder &highlights_panel = b.add_panel("Highlights"_ustr).default_closed(true);
  highlights_panel.add_input<decl::Float>("Saturation"_ustr, "Highlights Saturation"_ustr)
      .default_value(1.0f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(4.0f)
      .description("Controls the saturation of the highlights");
  highlights_panel.add_input<decl::Float>("Contrast"_ustr, "Highlights Contrast"_ustr)
      .default_value(1.0f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(4.0f)
      .description("Controls the contrast of the highlights");
  highlights_panel.add_input<decl::Float>("Gamma"_ustr, "Highlights Gamma"_ustr)
      .default_value(1.0f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(4.0f)
      .description("Controls the gamma of the highlights");
  highlights_panel.add_input<decl::Float>("Gain"_ustr, "Highlights Gain"_ustr)
      .default_value(1.0f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(4.0f)
      .description("Controls the gain of the highlights");
  highlights_panel.add_input<decl::Float>("Offset"_ustr, "Highlights Offset"_ustr)
      .default_value(0.0f)
      .subtype(PROP_FACTOR)
      .min(-1.0f)
      .max(1.0f)
      .description("Controls the offset of the highlights");

  PanelDeclarationBuilder &midtones_panel = b.add_panel("Midtones"_ustr).default_closed(true);
  midtones_panel.add_input<decl::Float>("Saturation"_ustr, "Midtones Saturation"_ustr)
      .default_value(1.0f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(4.0f)
      .description("Controls the saturation of the midtones");
  midtones_panel.add_input<decl::Float>("Contrast"_ustr, "Midtones Contrast"_ustr)
      .default_value(1.0f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(4.0f)
      .description("Controls the contrast of the midtones");
  midtones_panel.add_input<decl::Float>("Gamma"_ustr, "Midtones Gamma"_ustr)
      .default_value(1.0f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(4.0f)
      .description("Controls the gamma of the midtones");
  midtones_panel.add_input<decl::Float>("Gain"_ustr, "Midtones Gain"_ustr)
      .default_value(1.0f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(4.0f)
      .description("Controls the gain of the midtones");
  midtones_panel.add_input<decl::Float>("Offset"_ustr, "Midtones Offset"_ustr)
      .default_value(0.0f)
      .subtype(PROP_FACTOR)
      .min(-1.0f)
      .max(1.0f)
      .description("Controls the offset of the midtones");

  PanelDeclarationBuilder &shadows_panel = b.add_panel("Shadows"_ustr).default_closed(true);
  shadows_panel.add_input<decl::Float>("Saturation"_ustr, "Shadows Saturation"_ustr)
      .default_value(1.0f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(4.0f)
      .description("Controls the saturation of the shadows");
  shadows_panel.add_input<decl::Float>("Contrast"_ustr, "Shadows Contrast"_ustr)
      .default_value(1.0f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(4.0f)
      .description("Controls the contrast of the shadows");
  shadows_panel.add_input<decl::Float>("Gamma"_ustr, "Shadows Gamma"_ustr)
      .default_value(1.0f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(4.0f)
      .description("Controls the gamma of the shadows");
  shadows_panel.add_input<decl::Float>("Gain"_ustr, "Shadows Gain"_ustr)
      .default_value(1.0f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(4.0f)
      .description("Controls the gain of the shadows");
  shadows_panel.add_input<decl::Float>("Offset"_ustr, "Shadows Offset"_ustr)
      .default_value(0.0f)
      .subtype(PROP_FACTOR)
      .min(-1.0f)
      .max(1.0f)
      .description("Controls the offset of the shadows");

  PanelDeclarationBuilder &tonal_range_panel =
      b.add_panel("Tonal Range"_ustr).default_closed(true);
  tonal_range_panel.add_input<decl::Float>("Midtones Start"_ustr)
      .default_value(0.2f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(1.0f)
      .description(
          "Specifies the luminance at which the midtones of the image start and the shadows end");
  tonal_range_panel.add_input<decl::Float>("Midtones End"_ustr)
      .default_value(0.7f)
      .subtype(PROP_FACTOR)
      .min(0.0f)
      .max(1.0f)
      .description(
          "Specifies the luminance at which the midtones of the image end and the highlights "
          "start");

  PanelDeclarationBuilder &tone_range_panel = b.add_panel("Channels"_ustr).default_closed(true);
  tone_range_panel.add_input<decl::Bool>("Red"_ustr, "Apply On Red"_ustr)
      .default_value(true)
      .description("If true, the correction will be applied on the red channel");
  tone_range_panel.add_input<decl::Bool>("Green"_ustr, "Apply On Green"_ustr)
      .default_value(true)
      .description("If true, the correction will be applied on the green channel");
  tone_range_panel.add_input<decl::Bool>("Blue"_ustr, "Apply On Blue"_ustr)
      .default_value(true)
      .description("If true, the correction will be applied on the blue channel");
}

using namespace blender::compositor;

static int node_gpu_material(GPUMaterial *material,
                             bNode *node,
                             bNodeExecData * /*execdata*/,
                             GPUNodeStack *inputs,
                             GPUNodeStack *outputs)
{
  float luminance_coefficients[3];
  IMB_colormanagement_get_luminance_coefficients(luminance_coefficients);

  return GPU_node_graph_stack_link(GPU_material_node_graph(*material),
                                   node,
                                   "node_composite_color_correction",
                                   inputs,
                                   outputs,
                                   {GPU_constant(float3(luminance_coefficients))});
}

using compositor::Color;

class ColorCorrectionFunction : public mf::MultiFunction {
 private:
  /* The color and mask, 5 settings for 4 tones, the range of the midtones, and the channels. */
  static constexpr int FLOATS_NUM = 1 + 4 * 5 + 2;
  static constexpr int BOOLS_NUM = 3;

  float3 luminance_coefficients_;

 public:
  ColorCorrectionFunction(const float3 &luminance_coefficients)
      : luminance_coefficients_(luminance_coefficients)
  {
    static const mf::Signature signature = []() {
      mf::Signature signature;
      mf::SignatureBuilder builder{"Color Correction", signature};
      builder.single_input<Color>("Color");
      for ([[maybe_unused]] const int i : IndexRange(FLOATS_NUM)) {
        builder.single_input<float>("Value");
      }
      for ([[maybe_unused]] const int i : IndexRange(BOOLS_NUM)) {
        builder.single_input<bool>("Apply");
      }
      builder.single_output<Color>("Result");
      return signature;
    }();
    this->set_signature(&signature);
  }

  void call(const IndexMask &mask, mf::Params params, mf::Context /*context*/) const override
  {
    const VArray<Color> color = params.readonly_single_input<Color>(0);
    Array<VArray<float>, FLOATS_NUM> floats(FLOATS_NUM);
    for (const int i : floats.index_range()) {
      floats[i] = params.readonly_single_input<float>(1 + i);
    }
    Array<VArray<bool>, BOOLS_NUM> bools(BOOLS_NUM);
    for (const int i : bools.index_range()) {
      bools[i] = params.readonly_single_input<bool>(1 + FLOATS_NUM + i);
    }
    MutableSpan<Color> result = params.uninitialized_single_output<Color>(1 + FLOATS_NUM +
                                                                          BOOLS_NUM);

    BloodInputs inputs;
    blood_foreach_chunk(mask, result, [&](const IndexMask &chunk, float *colors) {
      inputs.clear();
      inputs.add(color, chunk);
      for (const VArray<float> &varray : floats) {
        inputs.add(varray, chunk);
      }
      for (const VArray<bool> &varray : bools) {
        inputs.add(varray, chunk);
      }
      bld_node_color_correction(inputs.values().data(),
                                inputs.values().size(),
                                inputs.inputs().data(),
                                inputs.inputs().size(),
                                luminance_coefficients_.x,
                                luminance_coefficients_.y,
                                luminance_coefficients_.z,
                                colors,
                                chunk.size() * 4);
    });
  }
};

static void node_build_multi_function(nodes::NodeMultiFunctionBuilder &builder)
{
  float3 luminance_coefficients;
  IMB_colormanagement_get_luminance_coefficients(luminance_coefficients);
  builder.construct_and_set_matching_fn<ColorCorrectionFunction>(luminance_coefficients);
}

static void node_register()
{
  static bke::bNodeType ntype;

  cmp_node_type_base(&ntype, "CompositorNodeColorCorrection"_ustr, CMP_NODE_COLORCORRECTION);
  ntype.ui_name = "Color Correction";
  ntype.ui_description =
      "Adjust the color of an image, separately in several tonal ranges (highlights, midtones and "
      "shadows)";
  ntype.enum_name_legacy = "COLORCORRECTION";
  ntype.nclass = NODE_CLASS_OP_COLOR;
  ntype.declare = node_declare;
  ntype.gpu_fn = node_gpu_material;
  ntype.build_multi_function = node_build_multi_function;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_composite_color_correction_cc
