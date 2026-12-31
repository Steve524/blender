/* SPDX-FileCopyrightText: 2006 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `node_composite_color_balance.blood`. */

#include "BLI_math_base.hh"
#include "BLI_math_color.hh"
#include "BLI_math_matrix_types.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"

#include "BKE_node.hh"
#include "BKE_node_runtime.hh"

#include "NOD_multi_function.hh"

#include "RNA_access.hh"

#include "UI_interface.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "GPU_material.hh"

#include "IMB_colormanagement.hh"

#include "COM_result.hh"

#include "node_composite_util.hh"

#include "inputs.hh"

namespace blender::nodes::node_composite_color_balance_cc {

static const EnumPropertyItem type_items[] = {
    {CMP_NODE_COLOR_BALANCE_LGG, "LIFT_GAMMA_GAIN", 0, N_("Lift/Gamma/Gain"), ""},
    {CMP_NODE_COLOR_BALANCE_ASC_CDL,
     "OFFSET_POWER_SLOPE",
     0,
     N_("Offset/Power/Slope (ASC-CDL)"),
     N_("ASC-CDL standard color correction")},
    {CMP_NODE_COLOR_BALANCE_WHITEPOINT,
     "WHITEPOINT",
     0,
     N_("White Point"),
     N_("Chromatic adaption from a different white point")},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.is_function_node();
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Color>("Image"_ustr).default_value({1.0f, 1.0f, 1.0f, 1.0f}).hide_value();
  b.add_output<decl::Color>("Image"_ustr).align_with_previous();

  b.add_input<decl::Float>("Factor"_ustr, "Fac"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR);

  b.add_input<decl::Menu>("Type"_ustr)
      .default_value(CMP_NODE_COLOR_BALANCE_LGG)
      .static_items(type_items)
      .optional_label();

  b.add_input<decl::Float>("Lift"_ustr, "Base Lift"_ustr)
      .default_value(0.0f)
      .min(-1.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .usage_by_menu("Type"_ustr, CMP_NODE_COLOR_BALANCE_LGG)
      .description("Correction for shadows");
  b.add_input<decl::Color>("Lift"_ustr, "Color Lift"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .usage_by_menu("Type"_ustr, CMP_NODE_COLOR_BALANCE_LGG)
      .description("Correction for shadows");
  b.add_input<decl::Float>("Gamma"_ustr, "Base Gamma"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(2.0f)
      .subtype(PROP_FACTOR)
      .usage_by_menu("Type"_ustr, CMP_NODE_COLOR_BALANCE_LGG)
      .description("Correction for midtones");
  b.add_input<decl::Color>("Gamma"_ustr, "Color Gamma"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .usage_by_menu("Type"_ustr, CMP_NODE_COLOR_BALANCE_LGG)
      .description("Correction for midtones");
  b.add_input<decl::Float>("Gain"_ustr, "Base Gain"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(2.0f)
      .subtype(PROP_FACTOR)
      .usage_by_menu("Type"_ustr, CMP_NODE_COLOR_BALANCE_LGG)
      .description("Correction for highlights");
  b.add_input<decl::Color>("Gain"_ustr, "Color Gain"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .usage_by_menu("Type"_ustr, CMP_NODE_COLOR_BALANCE_LGG)
      .description("Correction for highlights");

  b.add_input<decl::Float>("Offset"_ustr, "Base Offset"_ustr)
      .default_value(0.0f)
      .min(-1.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .usage_by_menu("Type"_ustr, CMP_NODE_COLOR_BALANCE_ASC_CDL)
      .description("Correction for shadows");
  b.add_input<decl::Color>("Offset"_ustr, "Color Offset"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .usage_by_menu("Type"_ustr, CMP_NODE_COLOR_BALANCE_ASC_CDL)
      .description("Correction for shadows");
  b.add_input<decl::Float>("Power"_ustr, "Base Power"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(2.0f)
      .subtype(PROP_FACTOR)
      .usage_by_menu("Type"_ustr, CMP_NODE_COLOR_BALANCE_ASC_CDL)
      .description("Correction for midtones");
  b.add_input<decl::Color>("Power"_ustr, "Color Power"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .usage_by_menu("Type"_ustr, CMP_NODE_COLOR_BALANCE_ASC_CDL)
      .description("Correction for midtones");
  b.add_input<decl::Float>("Slope"_ustr, "Base Slope"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(2.0f)
      .subtype(PROP_FACTOR)
      .usage_by_menu("Type"_ustr, CMP_NODE_COLOR_BALANCE_ASC_CDL)
      .description("Correction for highlights");
  b.add_input<decl::Color>("Slope"_ustr, "Color Slope"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .usage_by_menu("Type"_ustr, CMP_NODE_COLOR_BALANCE_ASC_CDL)
      .description("Correction for highlights");

  PanelDeclarationBuilder &input_panel = b.add_panel("Input"_ustr);
  input_panel.add_input<decl::Float>("Temperature"_ustr, "Input Temperature"_ustr)
      .default_value(6500.0f)
      .subtype(PROP_COLOR_TEMPERATURE)
      .min(1800.0f)
      .max(100000.0f)
      .usage_by_menu("Type"_ustr, CMP_NODE_COLOR_BALANCE_WHITEPOINT)
      .description("Color temperature of the input's white point");
  input_panel.add_input<decl::Float>("Tint"_ustr, "Input Tint"_ustr)
      .default_value(10.0f)
      .subtype(PROP_FACTOR)
      .min(-150.0f)
      .max(150.0f)
      .usage_by_menu("Type"_ustr, CMP_NODE_COLOR_BALANCE_WHITEPOINT)
      .description("Color tint of the input's white point (the default of 10 matches daylight)");
  input_panel.add_layout([](ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr) {
    ui::Layout &split = layout.split(0.2f, false);
    template_crypto_picker(&split, ptr, "input_whitepoint", ICON_EYEDROPPER);
  });

  PanelDeclarationBuilder &output_panel = b.add_panel("Output"_ustr);
  output_panel.add_input<decl::Float>("Temperature"_ustr, "Output Temperature"_ustr)
      .default_value(6500.0f)
      .subtype(PROP_COLOR_TEMPERATURE)
      .min(1800.0f)
      .max(100000.0f)
      .usage_by_menu("Type"_ustr, CMP_NODE_COLOR_BALANCE_WHITEPOINT)
      .description("Color temperature of the output's white point");
  output_panel.add_input<decl::Float>("Tint"_ustr, "Output Tint"_ustr)
      .default_value(10.0f)
      .subtype(PROP_FACTOR)
      .min(-150.0f)
      .max(150.0f)
      .usage_by_menu("Type"_ustr, CMP_NODE_COLOR_BALANCE_WHITEPOINT)
      .description("Color tint of the output's white point (the default of 10 matches daylight)");
  output_panel.add_layout([](ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr) {
    ui::Layout &split = layout.split(0.2f, false);
    template_crypto_picker(&split, ptr, "output_whitepoint", ICON_EYEDROPPER);
  });
}

static float3x3 get_white_point_matrix(const float input_temperature,
                                       const float input_tint,
                                       const float output_temperature,
                                       const float output_tint)
{
  const float3x3 scene_to_xyz = IMB_colormanagement_get_scene_linear_to_xyz();
  const float3x3 xyz_to_scene = IMB_colormanagement_get_xyz_to_scene_linear();
  const float3 input = math::whitepoint_from_temp_tint(input_temperature, input_tint);
  const float3 output = math::whitepoint_from_temp_tint(output_temperature, output_tint);
  const float3x3 adaption = math::chromatic_adaption_matrix(input, output);
  return xyz_to_scene * adaption * scene_to_xyz;
}

static int node_gpu_material(GPUMaterial *material,
                             bNode *node,
                             bNodeExecData * /*execdata*/,
                             GPUNodeStack *inputs,
                             GPUNodeStack *outputs)
{
  const bNodeSocket &type = *node->input_by_identifier("Type"_ustr);
  const bool is_white_point = !type.is_directly_linked() &&
                              type.default_value_typed<bNodeSocketValueMenu>()->value ==
                                  CMP_NODE_COLOR_BALANCE_WHITEPOINT;

  const bNodeSocket &input_temperature = *node->input_by_identifier("Input Temperature"_ustr);
  const bNodeSocket &input_tint = *node->input_by_identifier("Input Tint"_ustr);
  const bNodeSocket &output_temperature = *node->input_by_identifier("Output Temperature"_ustr);
  const bNodeSocket &output_tint = *node->input_by_identifier("Output Tint"_ustr);

  /* As an optimization for white point balancing, if all inputs are constant, compute the white
   * point matrix on the host and pass it to the shader. */
  if (is_white_point && !input_temperature.is_directly_linked() &&
      !input_tint.is_directly_linked() && !output_temperature.is_directly_linked() &&
      !output_tint.is_directly_linked())
  {
    const float4x4 white_point_matrix = float4x4(get_white_point_matrix(
        input_temperature.default_value_typed<bNodeSocketValueFloat>()->value,
        input_tint.default_value_typed<bNodeSocketValueFloat>()->value,
        output_temperature.default_value_typed<bNodeSocketValueFloat>()->value,
        output_tint.default_value_typed<bNodeSocketValueFloat>()->value));

    return GPU_node_graph_stack_link(GPU_material_node_graph(*material),
                                     node,
                                     "node_composite_color_balance_white_point_constant",
                                     inputs,
                                     outputs,
                                     {GPU_uniform(white_point_matrix)});
  }

  const float4x4 scene_to_xyz = float4x4(IMB_colormanagement_get_scene_linear_to_xyz());
  const float4x4 xyz_to_scene = float4x4(IMB_colormanagement_get_xyz_to_scene_linear());
  return GPU_node_graph_stack_link(GPU_material_node_graph(*material),
                                   node,
                                   "node_composite_color_balance",
                                   inputs,
                                   outputs,
                                   {GPU_uniform(scene_to_xyz), GPU_uniform(xyz_to_scene)});
}

using compositor::Color;

class ColorBalanceFunction : public mf::MultiFunction {
 public:
  ColorBalanceFunction()
  {
    static const mf::Signature signature = []() {
      mf::Signature signature;
      mf::SignatureBuilder builder{"Color Balance", signature};
      builder.single_input<Color>("Color");
      builder.single_input<float>("Factor");
      builder.single_input<MenuValue>("Type");

      builder.single_input<float>("Base Lift");
      builder.single_input<Color>("Color Lift");
      builder.single_input<float>("Base Gamma");
      builder.single_input<Color>("Color Gamma");
      builder.single_input<float>("Base Gain");
      builder.single_input<Color>("Color Gain");

      builder.single_input<float>("Base Offset");
      builder.single_input<Color>("Color Offset");
      builder.single_input<float>("Base Power");
      builder.single_input<Color>("Color Power");
      builder.single_input<float>("Base Slope");
      builder.single_input<Color>("Color Slope");

      builder.single_input<float>("Input Temperature");
      builder.single_input<float>("Input Tint");
      builder.single_input<float>("Output Temperature");
      builder.single_input<float>("Output Tint");

      builder.single_output<Color>("Result");
      return signature;
    }();
    this->set_signature(&signature);
  }

  void call(const IndexMask &mask, mf::Params params, mf::Context /*context*/) const override
  {
    const VArray<Color> color_array = params.readonly_single_input<Color>(0, "Color");
    const VArray<float> factor_array = params.readonly_single_input<float>(1, "Factor");
    const VArray<MenuValue> type_array = params.readonly_single_input<MenuValue>(2, "Type");

    const VArray<float> base_lift_array = params.readonly_single_input<float>(3, "Base Lift");
    const VArray<Color> color_lift_array = params.readonly_single_input<Color>(4, "Color Lift");
    const VArray<float> base_gamma_array = params.readonly_single_input<float>(5, "Base Gamma");
    const VArray<Color> color_gamma_array = params.readonly_single_input<Color>(6, "Color Gamma");
    const VArray<float> base_gain_array = params.readonly_single_input<float>(7, "Base Gain");
    const VArray<Color> color_gain_array = params.readonly_single_input<Color>(8, "Color Gain");

    const VArray<float> base_offset_array = params.readonly_single_input<float>(9, "Base Offset");
    const VArray<Color> color_offset_array = params.readonly_single_input<Color>(10,
                                                                                 "Color Offset");
    const VArray<float> base_power_array = params.readonly_single_input<float>(11, "Base Power");
    const VArray<Color> color_power_array = params.readonly_single_input<Color>(12, "Color Power");
    const VArray<float> base_slope_array = params.readonly_single_input<float>(13, "Base Slope");
    const VArray<Color> color_slope_array = params.readonly_single_input<Color>(14, "Color Slope");

    const VArray<float> input_temperature_array = params.readonly_single_input<float>(
        15, "Input Temperature");
    const VArray<float> input_tint_array = params.readonly_single_input<float>(16, "Input Tint");
    const VArray<float> output_temperature_array = params.readonly_single_input<float>(
        17, "Output Temperature");
    const VArray<float> output_tint_array = params.readonly_single_input<float>(18, "Output Tint");

    MutableSpan<Color> result = params.uninitialized_single_output<Color>(19, "Result");

    /* The matrix for white points is calculated once when that is possible, and only when it is
     * used. */
    const std::optional<MenuValue> type_single = type_array.get_if_single();
    const bool has_single_matrix = input_temperature_array.is_single() &&
                                   input_tint_array.is_single() &&
                                   output_temperature_array.is_single() &&
                                   output_tint_array.is_single();
    const auto get_matrix = [&](const int64_t i) {
      return get_white_point_matrix(input_temperature_array[i],
                                    input_tint_array[i],
                                    output_temperature_array[i],
                                    output_tint_array[i]);
    };
    const bool use_matrix = !type_single.has_value() ||
                            type_single->value == CMP_NODE_COLOR_BALANCE_WHITEPOINT;
    float3x3 single_matrix = float3x3::zero();
    if (use_matrix && has_single_matrix && !mask.is_empty()) {
      single_matrix = get_matrix(mask.first());
    }

    BloodInputs inputs;
    std::array<float3x3, BLOOD_CHUNK_SIZE> matrices;
    blood_foreach_chunk(mask, result, [&](const IndexMask &chunk, float *colors) {
      inputs.clear();
      inputs.add(color_array, chunk);
      inputs.add(factor_array, chunk);
      inputs.add(type_array, chunk);
      inputs.add(base_lift_array, chunk);
      inputs.add(color_lift_array, chunk);
      inputs.add(base_gamma_array, chunk);
      inputs.add(color_gamma_array, chunk);
      inputs.add(base_gain_array, chunk);
      inputs.add(color_gain_array, chunk);
      inputs.add(base_offset_array, chunk);
      inputs.add(color_offset_array, chunk);
      inputs.add(base_power_array, chunk);
      inputs.add(color_power_array, chunk);
      inputs.add(base_slope_array, chunk);
      inputs.add(color_slope_array, chunk);
      if (!use_matrix || has_single_matrix) {
        inputs.add(Span(single_matrix.base_ptr(), 9), 9, true);
      }
      else {
        chunk.foreach_index([&](const int64_t i, const int64_t pos) {
          matrices[pos] = type_array[i].value == CMP_NODE_COLOR_BALANCE_WHITEPOINT ?
                              get_matrix(i) :
                              float3x3::zero();
        });
        inputs.add(Span(matrices[0].base_ptr(), chunk.size() * 9), 9, false);
      }
      bld_node_color_balance(inputs.values().data(),
                             inputs.values().size(),
                             inputs.inputs().data(),
                             inputs.inputs().size(),
                             colors,
                             chunk.size() * 4);
    });
  }
};

static void node_build_multi_function(nodes::NodeMultiFunctionBuilder &builder)
{
  const static ColorBalanceFunction function;
  builder.set_matching_fn(function);
}

static void node_register()
{
  static bke::bNodeType ntype;

  cmp_node_type_base(&ntype, "CompositorNodeColorBalance"_ustr, CMP_NODE_COLORBALANCE);
  ntype.ui_name = "Color Balance";
  ntype.ui_description = "Adjust color and values";
  ntype.enum_name_legacy = "COLORBALANCE";
  ntype.nclass = NODE_CLASS_OP_COLOR;
  ntype.declare = node_declare;
  ntype.gpu_fn = node_gpu_material;
  ntype.build_multi_function = node_build_multi_function;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_composite_color_balance_cc
