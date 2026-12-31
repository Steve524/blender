/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `node_composite_defocus.blood`: sockets, GPU code and registration. */

#include "BLI_math_base.hh"
#include "BLI_math_vector_types.hh"

#include "DNA_camera_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"

#include "BKE_camera.h"
#include "BKE_scene.hh"

#include "RNA_access.hh"

#include "UI_interface.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "COM_algorithm_morphological_blur.hh"
#include "COM_bokeh_kernel.hh"
#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "node_composite_util.hh"

#include "image.hh"

namespace blender::nodes::node_composite_defocus_cc {

NODE_STORAGE_FUNCS(NodeDefocus)

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Color>("Image"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .structure_type(StructureType::Dynamic);
  b.add_input<decl::Float>("Z"_ustr).default_value(1.0f).min(0.0f).max(1.0f).structure_type(
      StructureType::Dynamic);
  b.add_output<decl::Color>("Image"_ustr).structure_type(StructureType::Dynamic);
}

static void node_init(bNodeTree * /*ntree*/, bNode *node)
{
  /* defocus node */
  NodeDefocus *nbd = MEM_new<NodeDefocus>(__func__);
  nbd->bktype = 0;
  nbd->rotation = 0.0f;
  nbd->fstop = 128.0f;
  nbd->maxblur = 16;
  nbd->scale = 1.0f;
  nbd->no_zbuf = 1;
  node->storage = nbd;
}

static void node_draw_buttons(ui::Layout &layout, bContext *C, PointerRNA *ptr)
{

  {
    ui::Layout &col = layout.column(false);
    col.label(IFACE_("Bokeh Type:"), ICON_NONE);
    col.prop(ptr, "bokeh", ui::ITEM_R_SPLIT_EMPTY_NAME, "", ICON_NONE);
    col.prop(ptr, "angle", ui::ITEM_R_SPLIT_EMPTY_NAME, std::nullopt, ICON_NONE);
  }

  {
    ui::Layout &col = layout.column(false);
    col.active_set(RNA_boolean_get(ptr, "use_zbuffer") == true);
    col.prop(ptr, "f_stop", ui::ITEM_R_SPLIT_EMPTY_NAME, std::nullopt, ICON_NONE);
  }

  layout.prop(ptr, "blur_max", ui::ITEM_R_SPLIT_EMPTY_NAME, std::nullopt, ICON_NONE);

  template_id(&layout, C, ptr, "scene", nullptr, nullptr, nullptr);

  {
    ui::Layout &col = layout.column(false);
    col.prop(ptr, "use_zbuffer", ui::ITEM_R_SPLIT_EMPTY_NAME, std::nullopt, ICON_NONE);
    ui::Layout &sub = col.column(false);
    sub.active_set(RNA_boolean_get(ptr, "use_zbuffer") == false);
    sub.prop(ptr, "z_scale", ui::ITEM_R_SPLIT_EMPTY_NAME, std::nullopt, ICON_NONE);
  }
}

using namespace blender::compositor;

class DefocusOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    const Result &input = this->get_input("Image"_ustr);
    Result &output = this->get_result("Image"_ustr);
    if (input.is_single_value() || node_storage(node()).maxblur < 1.0f) {
      output.share_data(input);
      return;
    }

    Result radius = compute_defocus_radius();

    const int maximum_defocus_radius = math::ceil(compute_maximum_defocus_radius());

    /* The special zero value indicate a circle, in which case, the roundness should be set to
     * 1, and the number of sides can be anything and is arbitrarily set to 3. */
    const bool is_circle = node_storage(node()).bktype == 0;
    const int2 kernel_size = int2(maximum_defocus_radius * 2 + 1);
    const int sides = is_circle ? 3 : node_storage(node()).bktype;
    const float rotation = node_storage(node()).rotation;
    const float roundness = is_circle ? 1.0f : 0.0f;
    const Result &bokeh_kernel = context().cache_manager().bokeh_kernels.get(
        context(), kernel_size, sides, rotation, roundness, 0.0f, 0.0f);

    if (this->context().use_gpu()) {
      this->execute_gpu(input, radius, bokeh_kernel, output, maximum_defocus_radius);
    }
    else {
      this->execute_cpu(input, radius, bokeh_kernel, output, maximum_defocus_radius);
    }
  }

  void execute_gpu(const Result &input,
                   const Result &radius,
                   const Result &bokeh_kernel,
                   Result &output,
                   const int search_radius)
  {
    gpu::Shader *shader = context().get_shader("compositor_defocus_blur");
    GPU_shader_bind(shader);

    GPU_shader_uniform_1i(shader, "search_radius", search_radius);

    input.bind_as_texture(shader, "input_tx");

    gpu::Texture *radius_texture = radius.bind_as_texture_or_single_value(shader, "radius_tx");

    GPU_texture_filter_mode(bokeh_kernel, true);
    bokeh_kernel.bind_as_texture(shader, "weights_tx");

    const Domain domain = compute_domain();
    output.allocate_texture(domain);
    output.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    GPU_shader_unbind();
    input.unbind_as_texture();
    radius.unbind_as_texture_or_single_value(radius_texture);
    bokeh_kernel.unbind_as_texture();
    output.unbind_as_image();
  }

  void execute_cpu(const Result &input,
                   const Result &radius,
                   const Result &bokeh_kernel,
                   Result &output,
                   const int search_radius)
  {
    const Domain domain = compute_domain();
    output.allocate_texture(domain);

    /* The same blur as in the Bokeh Blur node, without a mask. */
    blender_nodes_composite_bokeh_blur_Variable options = {};
    options.size = blood_size(domain.data_size);
    options.weights_size = blood_size(bokeh_kernel);
    options.search_radius = search_radius;
    options.size_scale = 1.0f;
    options.has_center = false;

    const Span<float> colors = blood_pixels(input);
    const Span<float> sizes = blood_pixels(radius);
    const float mask = 1.0f;
    const Span<float> weights = blood_pixels(bokeh_kernel);
    blood_parallel_rows(output, 1, [&](const int64_t first, MutableSpan<float> rows) {
      bld_node_bokeh_blur_variable(&options,
                                   colors.data(),
                                   colors.size(),
                                   sizes.data(),
                                   sizes.size(),
                                   &mask,
                                   1,
                                   weights.data(),
                                   weights.size(),
                                   first,
                                   rows.data(),
                                   rows.size());
    });
  }

  Result compute_defocus_radius()
  {
    if (node_storage(node()).no_zbuf) {
      return compute_defocus_radius_from_scale();
    }
    return compute_defocus_radius_from_depth();
  }

  Result compute_defocus_radius_from_scale()
  {
    const Result &input_depth = get_input("Z"_ustr);
    if (this->context().use_gpu() && !input_depth.is_single_value()) {
      return compute_defocus_radius_from_scale_gpu();
    }
    return compute_defocus_radius_from_scale_cpu();
  }

  Result compute_defocus_radius_from_scale_gpu()
  {
    gpu::Shader *shader = context().get_shader("compositor_defocus_radius_from_scale");
    GPU_shader_bind(shader);

    GPU_shader_uniform_1f(shader, "scale", node_storage(node()).scale);
    GPU_shader_uniform_1f(shader, "max_radius", node_storage(node()).maxblur);

    const Result &input_depth = get_input("Z"_ustr);
    input_depth.bind_as_texture(shader, "radius_tx");

    Result output_radius = context().create_result(ResultType::Float);
    const Domain domain = input_depth.domain();
    output_radius.allocate_texture(domain);
    output_radius.bind_as_image(shader, "radius_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    GPU_shader_unbind();
    input_depth.unbind_as_texture();
    output_radius.unbind_as_image();

    return output_radius;
  }

  Result compute_defocus_radius_from_scale_cpu()
  {
    const float scale = node_storage(node()).scale;
    const float max_radius = node_storage(node()).maxblur;

    const Result &input_depth = get_input("Z"_ustr);

    Result output_radius = context().create_result(ResultType::Float);

    if (input_depth.is_single_value()) {
      output_radius.allocate_single_value();
      const float depth = input_depth.get_single_value<float>();
      float radius = 0.0f;
      bld_node_defocus_radius_from_scale(scale, max_radius, &depth, 1, &radius, 1);
      output_radius.set_single_value(radius);
      return output_radius;
    }

    output_radius.allocate_texture(input_depth.domain());
    const Span<float> depth = blood_pixels(input_depth);
    const int64_t width = input_depth.domain().data_size.x;
    blood_parallel_rows(output_radius, 1, [&](const int64_t first, MutableSpan<float> rows) {
      bld_node_defocus_radius_from_scale(
          scale, max_radius, depth.data() + first * width, rows.size(), rows.data(), rows.size());
    });

    return output_radius;
  }

  Result compute_defocus_radius_from_depth()
  {
    const Result &input_depth = get_input("Z"_ustr);
    Result output_radius = context().create_result(ResultType::Float);
    if (this->context().use_gpu() && !input_depth.is_single_value()) {
      compute_defocus_radius_from_depth_gpu(output_radius);
    }
    else {
      compute_defocus_radius_from_depth_cpu(output_radius);
    }

    if (output_radius.is_single_value()) {
      return output_radius;
    }

    /* We apply a dilate morphological operator on the radius computed from depth, the operator
     * radius is the maximum possible defocus radius. This is done such that objects in
     * focus---that is, objects whose defocus radius is small---are not affected by nearby out of
     * focus objects, hence the use of erosion. */
    const float morphological_radius = compute_maximum_defocus_radius();
    Result eroded_radius = context().create_result(ResultType::Float);
    morphological_blur(context(), output_radius, eroded_radius, float2(morphological_radius));

    return eroded_radius;
  }

  void compute_defocus_radius_from_depth_gpu(Result &output_radius)
  {
    gpu::Shader *shader = context().get_shader("compositor_defocus_radius_from_depth");
    GPU_shader_bind(shader);

    const float distance_to_image_of_focus = compute_distance_to_image_of_focus();
    GPU_shader_uniform_1f(shader, "f_stop", get_f_stop());
    GPU_shader_uniform_1f(shader, "focal_length", get_focal_length());
    GPU_shader_uniform_1f(shader, "max_radius", node_storage(node()).maxblur);
    GPU_shader_uniform_1f(shader, "pixels_per_meter", compute_pixels_per_meter());
    GPU_shader_uniform_1f(shader, "distance_to_image_of_focus", distance_to_image_of_focus);

    const Result &input_depth = get_input("Z"_ustr);
    input_depth.bind_as_texture(shader, "depth_tx");

    const Domain domain = input_depth.domain();
    output_radius.allocate_texture(domain);
    output_radius.bind_as_image(shader, "radius_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    GPU_shader_unbind();
    input_depth.unbind_as_texture();
    output_radius.unbind_as_image();
  }

  void compute_defocus_radius_from_depth_cpu(Result &output_radius)
  {
    blender_nodes_composite_defocus_Lens lens = {};
    lens.f_stop = this->get_f_stop();
    lens.focal_length = this->get_focal_length();
    lens.max_radius = node_storage(this->node()).maxblur;
    lens.pixels_per_meter = this->compute_pixels_per_meter();
    lens.distance_to_image_of_focus = this->compute_distance_to_image_of_focus();

    const Result &input_depth = get_input("Z"_ustr);

    if (input_depth.is_single_value()) {
      output_radius.allocate_single_value();
      const float depth = input_depth.get_single_value<float>();
      float radius = 0.0f;
      bld_node_defocus_radius_from_depth(&lens, &depth, 1, &radius, 1);
      output_radius.set_single_value(radius);
      return;
    }

    output_radius.allocate_texture(input_depth.domain());
    const Span<float> depth = blood_pixels(input_depth);
    const int64_t width = input_depth.domain().data_size.x;
    blood_parallel_rows(output_radius, 1, [&](const int64_t first, MutableSpan<float> rows) {
      bld_node_defocus_radius_from_depth(
          &lens, depth.data() + first * width, rows.size(), rows.data(), rows.size());
    });
  }

  /* Computes the maximum possible defocus radius in pixels. */
  float compute_maximum_defocus_radius()
  {
    if (node_storage(node()).no_zbuf) {
      return node_storage(node()).maxblur;
    }

    const float maximum_diameter = compute_maximum_diameter_of_circle_of_confusion();
    const float pixels_per_meter = compute_pixels_per_meter();
    const float radius = (maximum_diameter / 2.0f) * pixels_per_meter;
    return math::min(radius, node_storage(node()).maxblur);
  }

  /* Computes the diameter of the circle of confusion at infinity. This computes the limit in
   * figure (5) of the paper:
   *
   *   Potmesil, Michael, and Indranil Chakravarty. "A lens and aperture camera model for synthetic
   *   image generation." ACM SIGGRAPH Computer Graphics 15.3 (1981): 297-305.
   *
   * Notice that the diameter is asymmetric around the focus point, and we are computing the
   * limiting diameter at infinity, while another limiting diameter exist at zero distance from the
   * lens. This is a limitation of the implementation, as it assumes far defocusing only. */
  float compute_maximum_diameter_of_circle_of_confusion()
  {
    const float f_stop = get_f_stop();
    const float focal_length = get_focal_length();
    const float distance_to_image_of_focus = compute_distance_to_image_of_focus();
    return math::abs((distance_to_image_of_focus / (f_stop * focal_length)) -
                     (focal_length / f_stop));
  }

  /* Computes the distance in meters to the image of the focus point across a lens of the specified
   * focal length. This computes `Vp` in equation (7) of the paper:
   *
   *   Potmesil, Michael, and Indranil Chakravarty. "A lens and aperture camera model for synthetic
   *   image generation." ACM SIGGRAPH Computer Graphics 15.3 (1981): 297-305. */
  float compute_distance_to_image_of_focus()
  {
    const float focal_length = get_focal_length();
    const float focus_distance = compute_focus_distance();
    return (focal_length * focus_distance) / (focus_distance - focal_length);
  }

  /* Returns the focal length in meters. Fall back to 50 mm in case of an invalid camera. Ensure a
   * minimum of 1e-6. */
  float get_focal_length()
  {
    const Camera *camera = get_camera();
    return camera ? math::max(1e-6f, camera->lens / 1000.0f) : 50.0f / 1000.0f;
  }

  /* Computes the distance to the point that is completely in focus. Default to 10 meters for null
   * camera. */
  float compute_focus_distance()
  {
    const Object *camera_object = get_camera_object();
    if (!camera_object) {
      return 10.0f;
    }
    return BKE_camera_object_dof_distance(camera_object);
  }

  /* Computes the number of pixels per meter of the sensor size. This is essentially the resolution
   * over the sensor size, using the sensor fit axis. Fall back to DEFAULT_SENSOR_WIDTH in case of
   * an invalid camera. Note that the stored sensor size is in millimeter, so convert to meters. */
  float compute_pixels_per_meter()
  {
    const int2 size = compute_domain().data_size;
    const Camera *camera = get_camera();
    const float default_value = size.x / (DEFAULT_SENSOR_WIDTH / 1000.0f);
    if (!camera) {
      return default_value;
    }

    switch (camera->sensor_fit) {
      case CAMERA_SENSOR_FIT_HOR:
        return size.x / (camera->sensor_x / 1000.0f);
      case CAMERA_SENSOR_FIT_VERT:
        return size.y / (camera->sensor_y / 1000.0f);
      case CAMERA_SENSOR_FIT_AUTO: {
        return size.x > size.y ? size.x / (camera->sensor_x / 1000.0f) :
                                 size.y / (camera->sensor_y / 1000.0f);
      }
      default:
        break;
    }

    return default_value;
  }

  /* Returns the f-stop number. Fall back to 1e-3 for zero f-stop. */
  float get_f_stop()
  {
    return math::max(1e-3f, node_storage(node()).fstop);
  }

  const Camera *get_camera()
  {
    const Object *camera_object = get_camera_object();
    if (!camera_object || camera_object->type != OB_CAMERA) {
      return nullptr;
    }

    return reinterpret_cast<Camera *>(camera_object->data);
  }

  const Object *get_camera_object()
  {
    Object *marker_camera = BKE_scene_camera_switch_find(this->get_scene(),
                                                         this->context().get_frame_number());
    return marker_camera ? marker_camera : this->get_scene()->camera;
  }

  const Scene *get_scene()
  {
    return node().id ? reinterpret_cast<Scene *>(node().id) : &context().get_scene();
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new DefocusOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  cmp_node_type_base(&ntype, "CompositorNodeDefocus"_ustr, CMP_NODE_DEFOCUS);
  ntype.ui_name = "Defocus";
  ntype.ui_description = "Apply depth of field in 2D, using a Z depth map or mask";
  ntype.enum_name_legacy = "DEFOCUS";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.draw_buttons = node_draw_buttons;
  ntype.initfunc = node_init;
  bke::node_type_storage(ntype,
                         "NodeDefocus",
                         node_free_standard_storage<NodeDefocus>,
                         node_copy_standard_storage<NodeDefocus>);
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_composite_defocus_cc
