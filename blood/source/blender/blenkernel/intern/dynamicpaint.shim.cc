/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup bke
 *
 * C++ side of the `dynamicpaint*.blood` files: settings, meshes, caches, memory, threading, and the
 * searches in trees, textures and force fields.
 */

#include "MEM_guardedalloc.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>

#include "BLI_array.hh"
#include "BLI_assert.hh"
#include "BLI_fileops.hh"
#include "BLI_kdtree_new.hh"
#include "BLI_listbase.hh"
#include "BLI_math_color_c.hh"
#include "BLI_math_geom_c.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_mutex.hh"
#include "BLI_path_utils.hh"
#include "BLI_string.hh"
#include "BLI_string_utf8.hh"
#include "BLI_string_utils.hh"
#include "BLI_task.hh"
#include "BLI_threads.hh"
#include "BLI_utildefines.hh"

#include "BLT_translation.hh"

#include "DNA_dynamicpaint_types.h"
#include "DNA_mesh_types.h"
#include "DNA_meshdata_types.h"
#include "DNA_modifier_types.h"
#include "DNA_object_force_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"
#include "DNA_texture_types.h"

#include "BKE_armature.hh"
#include "BKE_bvhutils.hh" /* bvh tree */
#include "BKE_collision.h"
#include "BKE_colorband.hh"
#include "BKE_constraint.h"
#include "BKE_customdata.hh"
#include "BKE_deform.hh"
#include "BKE_dynamicpaint.h"
#include "BKE_effect.h"
#include "BKE_image.hh"
#include "BKE_image_format.hh"
#include "BKE_lib_id.hh"
#include "BKE_main.hh"
#include "BKE_material.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_mapping.hh"
#include "BKE_mesh_runtime.hh"
#include "BKE_modifier.hh"
#include "BKE_object.hh"
#include "BKE_particle.h"
#include "BKE_pointcache.h"
#include "BKE_scene.hh"

#include "DEG_depsgraph.hh"
#include "DEG_depsgraph_query.hh"

/* for image output */
#include "IMB_imbuf.hh"
#include "IMB_imbuf_types.hh"

#include "RE_texture.h"

#include "CLG_log.h"

#include "blender_blood.h"

namespace blender {

/* could enable at some point but for now there are far too many conversions */
#ifdef __GNUC__
// #  pragma GCC diagnostic ignored "-Wdouble-promotion"
#endif

static CLG_LogRef LOG = {"object.dynamicpaint"};

/* subframe_updateObject() flags */
#define SUBFRAME_RECURSION OBJECT_MODIFIER_UPDATE_SUBFRAME_RECURSION_DEFAULT
/* #surface_getBrushFlags() return values. */
#define BRUSH_USES_VELOCITY (1 << 0)
/* paint effect default movement per frame in global units */
#define EFF_MOVEMENT_PER_FRAME 0.05f
/* initial wave time factor */
#define WAVE_TIME_FAC (1.0f / 24.0f)
#define CANVAS_REL_SIZE 5.0f
/** Stored in ModifierData.runtime. */
struct DynamicPaintRuntime {
  Mesh *canvas_mesh = nullptr;
  Mesh *brush_mesh = nullptr;
  /**
   * Multiple threads may access `brush_mesh` so locking is needed
   * to ensure access is thread safe, see: #143958.
   */
  Mutex brush_mutex;
};

/***************************** Internal Structs ***************************/

struct Bounds2D {
  float min[2], max[2];
};

struct Bounds3D {
  float min[3], max[3];
  bool valid;
};

struct DynamicPaintVolumeGrid {
  int dim[3];
  /** whole grid bounds */
  Bounds3D grid_bounds;

  /** (x*y*z) precalculated grid cell bounds */
  Bounds3D *bounds;
  /** (x*y*z) t_index begin id */
  int *s_pos;
  /** (x*y*z) number of t_index points */
  int *s_num;
  /** actual surface point index, access: (s_pos + s_num) */
  int *t_index;
};

struct Vec3f {
  float v[3];
};

struct BakeAdjPoint {
  /** vector pointing towards this neighbor */
  float dir[3];
  /** distance to */
  float dist;
};

/** Surface data used while processing a frame */
struct PaintBakeNormal {
  /** current pixel world-space inverted normal */
  float invNorm[3];
  /** normal directional scale for displace mapping */
  float normal_scale;
};

/** Temp surface data used to process a frame */
struct PaintBakeData {
  /* point space data */
  PaintBakeNormal *bNormal;
  /** index to start reading point sample realCoord */
  int *s_pos;
  /** num of realCoord samples */
  int *s_num;
  /** current pixel center world-space coordinates for each sample ordered as (s_pos + s_num) */
  Vec3f *realCoord;
  Bounds3D mesh_bounds;
  float dim[3];

  /* adjacency info */
  /** current global neighbor distances and directions, if required */
  BakeAdjPoint *bNeighs;
  double average_dist;
  /* space partitioning */
  /** space partitioning grid to optimize brush checks */
  DynamicPaintVolumeGrid *grid;

  /* velocity and movement */
  /** speed vector in global space movement per frame, if required */
  Vec3f *velocity;
  Vec3f *prev_velocity;
  /**
   * Special temp data for post-p velocity based brushes like smudge
   * 3 float dir vec + 1 float str.
   */
  float *brush_velocity;
  /** copy of previous frame vertices. used to observe surface movement. */
  float (*prev_positions)[3];
  /** Previous frame object matrix. */
  float prev_obmat[4][4];
  /** flag to check if surface was cleared/reset -> have to redo velocity etc. */
  int clear;
};

/** UV Image sequence format point */
struct PaintUVPoint {
  /* Pixel / mesh data */
  /** Triangle index on domain evaluated mesh. */
  uint tri_index;
  uint pixel_index;
  /* vertex indexes */
  uint v1, v2, v3;

  /** If this pixel isn't uv mapped to any face, but its neighboring pixel is. */
  uint neighbor_pixel;
};

struct ImgSeqFormatData {
  PaintUVPoint *uv_p;
  Vec3f *barycentricWeights; /* b-weights for all pixel samples */
};

/* adjacency data flags */
#define ADJ_ON_MESH_EDGE (1 << 0)
#define ADJ_BORDER_PIXEL (1 << 1)

struct PaintAdjData {
  /** Array of neighboring point indexes, for single sample use (n_index + neigh_num). */
  int *n_target;
  /** Index to start reading n_target for each point. */
  int *n_index;
  /** Number of neighbors for each point. */
  int *n_num;
  /** Vertex adjacency flags. */
  int *flags;
  /** Size of n_target. */
  int total_targets;
  /** Indices of border pixels (only for texture paint). */
  int *border;
  /** Size of border. */
  int total_border;
};

/************************* Calling Blood ***************************/

namespace blood {

using Arrow = blender_dynamicpaint_Arrow;
using Bounds = blender_dynamicpaint_Bounds;
using Brush = blender_dynamicpaint_Brush;
using Finders = blender_dynamicpaint_Finders;
using Neighbor = blender_dynamicpaint_Neighbor;
using Paint = blender_dynamicpaint_PaintPoint;
using Rgba = blender_dynamicpaint_Rgba;
using Rgba8 = blender_dynamicpaint_Rgba8;
using Settings = blender_dynamicpaint_Surface;
using Tri = blender_dynamicpaint_Tri;
using UvPoint = blender_dynamicpaint_UvPoint;
using V2 = blender_geom_V2;
using V3 = blender_geom_V3;
using Wave = blender_dynamicpaint_WavePoint;

static_assert(sizeof(Bounds) == sizeof(Bounds3D));
static_assert(offsetof(Bounds, valid) == offsetof(Bounds3D, valid));
static_assert(sizeof(blender_dynamicpaint_Box2) == sizeof(Bounds2D));
static_assert(sizeof(Neighbor) == sizeof(BakeAdjPoint));
static_assert(sizeof(blender_dynamicpaint_PointNormal) == sizeof(PaintBakeNormal));
static_assert(sizeof(Paint) == sizeof(PaintPoint));
static_assert(offsetof(Paint, wetness) == offsetof(PaintPoint, wetness));
static_assert(offsetof(Paint, state) == offsetof(PaintPoint, state));
static_assert(offsetof(Paint, color) == offsetof(PaintPoint, color));
static_assert(sizeof(Wave) == sizeof(PaintWavePoint));
static_assert(offsetof(Wave, brush_isect) == offsetof(PaintWavePoint, brush_isect));
static_assert(offsetof(Wave, state) == offsetof(PaintWavePoint, state));
static_assert(sizeof(UvPoint) == sizeof(PaintUVPoint));
static_assert(offsetof(UvPoint, pixel) == offsetof(PaintUVPoint, pixel_index));
static_assert(offsetof(UvPoint, v1) == offsetof(PaintUVPoint, v1));
static_assert(offsetof(UvPoint, neighbor) == offsetof(PaintUVPoint, neighbor_pixel));

/** The same memory, as the type Blood uses for it. */
template<typename To, typename From> static To *as(From *data)
{
  static_assert(sizeof(From) % sizeof(To) == 0 || std::is_same_v<std::remove_const_t<From>, float>);
  return reinterpret_cast<To *>(data);
}

template<typename T> static uint64_t address(T *value)
{
  return uint64_t(reinterpret_cast<uintptr_t>(value));
}

static V3 vec3(const float v[3])
{
  return {v[0], v[1], v[2]};
}

static Settings settings(const DynamicPaintSurface &surface)
{
  Settings s = {};
  s.kind = surface.type;
  s.format = surface.format;
  s.flags = surface.flags;
  s.dry_speed = surface.dry_speed;
  s.diss_speed = surface.diss_speed;
  s.color_dry_threshold = surface.color_dry_threshold;
  s.depth_clamp = surface.depth_clamp;
  s.displaces = surface.disp_type == MOD_DPAINT_DISP_DISPLACE;
  s.color_spread_speed = surface.color_spread_speed;
  s.drip_vel = surface.drip_vel;
  s.drip_acc = surface.drip_acc;
  s.influence_scale = surface.influence_scale;
  s.wave_spring = surface.wave_spring;
  return s;
}

static Brush settings(const DynamicPaintBrushSettings &brush)
{
  Brush b = {};
  b.flags = brush.flags;
  b.collision = brush.collision;
  b.falloff = brush.proximity_falloff;
  b.wave_type = brush.wave_type;
  b.ray_dir = brush.ray_dir;
  b.color = {brush.r, brush.g, brush.b};
  b.alpha = brush.alpha;
  b.wetness = brush.wetness;
  b.wave_factor = brush.wave_factor;
  b.wave_clamp = brush.wave_clamp;
  b.max_velocity = brush.max_velocity;
  b.paint_ramp = address(brush.paint_ramp);
  b.vel_ramp = address(brush.vel_ramp);
  return b;
}

/** The points of a surface. Only the array for its type has items. */
struct Points {
  MutableSpan<Paint> paint;
  MutableSpan<float> values;
  MutableSpan<Wave> waves;

  Points(const DynamicPaintSurface &surface)
  {
    void *data = surface.data->type_data;
    const int64_t num = surface.data->total_points;
    switch (surface.type) {
      case MOD_DPAINT_SURFACE_T_PAINT:
        paint = {static_cast<Paint *>(data), num};
        break;
      case MOD_DPAINT_SURFACE_T_DISPLACE:
      case MOD_DPAINT_SURFACE_T_WEIGHT:
        values = {static_cast<float *>(data), num};
        break;
      case MOD_DPAINT_SURFACE_T_WAVE:
        waves = {static_cast<Wave *>(data), num};
        break;
    }
  }
};

/** The neighbors of all points. Empty without adjacency data. */
struct Neighbors {
  Span<int> index;
  Span<int> num;
  Span<int> target;
  Span<int> flags;
  Span<Neighbor> places;

  Neighbors(const PaintSurfaceData &data)
  {
    if (const PaintAdjData *adj = data.adj_data) {
      index = {adj->n_index, data.total_points};
      num = {adj->n_num, data.total_points};
      target = {adj->n_target, adj->total_targets};
      flags = {adj->flags, data.total_points};
      if (data.bData && data.bData->bNeighs) {
        places = {as<const Neighbor>(data.bData->bNeighs), adj->total_targets};
      }
    }
  }
};

/** An array that may not exist. */
template<typename T> static MutableSpan<T> span_or_empty(T *data, const int64_t num)
{
  return data ? MutableSpan<T>(data, num) : MutableSpan<T>();
}

/** Split work over threads when there are more than `limit` items. */
static void parallel(const int64_t num,
                     const int64_t limit,
                     const int64_t grain_size,
                     const FunctionRef<void(IndexRange range)> fn)
{
  if (num > limit) {
    threading::parallel_for(IndexRange(num), grain_size, fn);
  }
  else if (num > 0) {
    fn(IndexRange(num));
  }
}
}  // namespace blood

#define PTR_SIZE(span) (span).data(), size_t((span).size())
#define ADJACENCY(n) PTR_SIZE((n).index), PTR_SIZE((n).num), PTR_SIZE((n).target)

/************************* Runtime evaluation store ***************************/

void dynamicPaint_Modifier_free_runtime(DynamicPaintRuntime *runtime_data)
{
  if (runtime_data == nullptr) {
    return;
  }
  if (runtime_data->canvas_mesh) {
    BKE_id_free(nullptr, runtime_data->canvas_mesh);
  }
  {
    std::lock_guard lock(runtime_data->brush_mutex);
    if (runtime_data->brush_mesh) {
      BKE_id_free(nullptr, runtime_data->brush_mesh);
    }
  }
  MEM_delete(runtime_data);
}

static DynamicPaintRuntime *dynamicPaint_Modifier_runtime_ensure(DynamicPaintModifierData *pmd)
{
  if (pmd->modifier.runtime == nullptr) {
    pmd->modifier.runtime = MEM_new<DynamicPaintRuntime>("dynamic paint runtime");
  }
  return static_cast<DynamicPaintRuntime *>(pmd->modifier.runtime);
}

static Mesh *dynamicPaint_canvas_mesh_get(DynamicPaintCanvasSettings *canvas)
{
  if (canvas->pmd->modifier.runtime == nullptr) {
    return nullptr;
  }
  DynamicPaintRuntime *runtime_data = static_cast<DynamicPaintRuntime *>(
      canvas->pmd->modifier.runtime);
  return runtime_data->canvas_mesh;
}

/***************************** General Utils ******************************/

/* Set canvas error string to display at the bake report */
static bool setError(DynamicPaintCanvasSettings *canvas, const char *string)
{
  /* Add error to canvas ui info label */
  STRNCPY(canvas->error, string);
  CLOG_STR_ERROR(&LOG, string);
  return false;
}

/* Get number of surface points for cached types */
static int dynamicPaint_surfaceNumOfPoints(DynamicPaintSurface *surface)
{
  if (surface->format == MOD_DPAINT_SURFACE_F_PTEX) {
    return 0; /* Not supported at the moment. */
  }
  if (surface->format == MOD_DPAINT_SURFACE_F_VERTEX) {
    const Mesh *canvas_mesh = dynamicPaint_canvas_mesh_get(surface->canvas);
    return (canvas_mesh) ? canvas_mesh->verts_num : 0;
  }

  return 0;
}

DynamicPaintSurface *get_activeSurface(DynamicPaintCanvasSettings *canvas)
{
  return static_cast<DynamicPaintSurface *>(BLI_findlink(&canvas->surfaces, canvas->active_sur));
}

bool dynamicPaint_outputLayerExists(DynamicPaintSurface *surface, Object *ob, int output)
{
  using namespace blender::bke;
  const char *name;

  if (output == 0) {
    name = surface->output_name;
  }
  else if (output == 1) {
    name = surface->output_name2;
  }
  else {
    return false;
  }

  if (surface->format == MOD_DPAINT_SURFACE_F_VERTEX) {
    if (surface->type == MOD_DPAINT_SURFACE_T_PAINT) {
      Mesh *mesh = id_cast<Mesh *>(ob->data);
      const AttributeAccessor attributes = mesh->attributes();
      const std::optional<AttributeMetaData> meta_data = attributes.lookup_meta_data(name);
      return meta_data == AttributeMetaData{AttrDomain::Corner, AttrType::ColorByte};
    }
    if (surface->type == MOD_DPAINT_SURFACE_T_WEIGHT) {
      return (BKE_object_defgroup_name_index(ob, name) != -1);
    }
  }

  return false;
}

static bool surface_duplicateOutputExists(DynamicPaintSurface *t_surface, const StringRefNull name)
{
  DynamicPaintSurface *surface = static_cast<DynamicPaintSurface *>(
      t_surface->canvas->surfaces.first());

  for (; surface; surface = surface->next) {
    if (surface != t_surface && surface->type == t_surface->type &&
        surface->format == t_surface->format)
    {
      if ((surface->output_name[0] != '\0' && !BLI_path_cmp(name.c_str(), surface->output_name)) ||
          (surface->output_name2[0] != '\0' && !BLI_path_cmp(name.c_str(), surface->output_name2)))
      {
        return true;
      }
    }
  }
  return false;
}

static void surface_setUniqueOutputName(DynamicPaintSurface *surface, char *basename, int output)
{
  auto is_unique_fn = [&](const StringRefNull check_name) {
    return surface_duplicateOutputExists(surface, check_name);
  };

  char name[64];
  STRNCPY(name, basename); /* in case basename is surface->name use a copy */
  if (output == 0) {
    BLI_uniquename_cb(is_unique_fn, name, '.', surface->output_name);
  }
  else if (output == 1) {
    BLI_uniquename_cb(is_unique_fn, name, '.', surface->output_name2);
  }
}

static bool surface_duplicateNameExists(DynamicPaintSurface *t_surface, const StringRefNull name)
{
  DynamicPaintSurface *surface = static_cast<DynamicPaintSurface *>(
      t_surface->canvas->surfaces.first());

  for (; surface; surface = surface->next) {
    if (surface != t_surface && STREQ(name.c_str(), surface->name)) {
      return true;
    }
  }
  return false;
}

void dynamicPaintSurface_setUniqueName(DynamicPaintSurface *surface, const char *basename)
{
  char name[64];
  STRNCPY_UTF8(name, basename); /* in case basename is surface->name use a copy */
  BLI_uniquename_cb(
      [&](const StringRefNull check_name) {
        return surface_duplicateNameExists(surface, check_name);
      },
      name,
      '.',
      surface->name);
}

void dynamicPaintSurface_updateType(DynamicPaintSurface *surface)
{
  const char *name_prefix = "";
  const char *name_suffix_1 = "";
  const char *name_suffix_2 = "";

  if (surface->format == MOD_DPAINT_SURFACE_F_IMAGESEQ) {
    surface->output_name[0] = '\0';
    surface->output_name2[0] = '\0';
    surface->flags |= MOD_DPAINT_ANTIALIAS;
    surface->depth_clamp = 1.0f;
  }
  else {
    name_prefix = "dp_";
    surface->flags &= ~MOD_DPAINT_ANTIALIAS;
    surface->depth_clamp = 0.0f;
  }

  if (surface->type == MOD_DPAINT_SURFACE_T_PAINT) {
    name_suffix_1 = "paintmap";
    name_suffix_2 = "wetmap";
  }
  else if (surface->type == MOD_DPAINT_SURFACE_T_DISPLACE) {
    name_suffix_1 = name_suffix_2 = "displace";
  }
  else if (surface->type == MOD_DPAINT_SURFACE_T_WEIGHT) {
    name_suffix_1 = name_suffix_2 = "weight";
  }
  else if (surface->type == MOD_DPAINT_SURFACE_T_WAVE) {
    name_suffix_1 = name_suffix_2 = "wave";
  }

  SNPRINTF(surface->output_name, "%s%s", name_prefix, name_suffix_1);
  SNPRINTF(surface->output_name2, "%s%s", name_prefix, name_suffix_2);
  const bool output_name_equal = STREQ(surface->output_name, surface->output_name2);

  surface_setUniqueOutputName(surface, surface->output_name, 0);
  if (!output_name_equal) {
    surface_setUniqueOutputName(surface, surface->output_name2, 1);
  }
}

static int surface_totalSamples(DynamicPaintSurface *surface)
{
  if (surface->format == MOD_DPAINT_SURFACE_F_IMAGESEQ && surface->flags & MOD_DPAINT_ANTIALIAS) {
    return (surface->data->total_points * 5);
  }
  if (surface->format == MOD_DPAINT_SURFACE_F_VERTEX && surface->flags & MOD_DPAINT_ANTIALIAS &&
      surface->data->adj_data)
  {
    return (surface->data->total_points + surface->data->adj_data->total_targets);
  }

  return surface->data->total_points;
}

static void scene_setSubframe(Scene *scene, float subframe)
{
  /* Dynamic paint sub-frames must be done on previous frame. */
  scene->r.cfra -= 1;
  scene->r.subframe = subframe;
}

static int surface_getBrushFlags(DynamicPaintSurface *surface, Depsgraph *depsgraph)
{
  uint numobjects;
  Object **objects = BKE_collision_objects_create(
      depsgraph, nullptr, surface->brush_group, &numobjects, eModifierType_DynamicPaint);

  int flags = 0;

  for (int i = 0; i < numobjects; i++) {
    Object *brushObj = objects[i];

    ModifierData *md = BKE_modifiers_findby_type(brushObj, eModifierType_DynamicPaint);
    if (md && md->mode & (eModifierMode_Realtime | eModifierMode_Render)) {
      DynamicPaintModifierData *pmd2 = reinterpret_cast<DynamicPaintModifierData *>(md);

      if (pmd2->brush) {
        DynamicPaintBrushSettings *brush = pmd2->brush;

        if (brush->flags & MOD_DPAINT_USES_VELOCITY) {
          flags |= BRUSH_USES_VELOCITY;
        }
      }
    }
  }

  BKE_collision_objects_free(objects);

  return flags;
}

static float getSurfaceDimension(PaintSurfaceData *sData)
{
  Bounds3D *mb = &sData->bData->mesh_bounds;
  return std::max(
      {(mb->max[0] - mb->min[0]), (mb->max[1] - mb->min[1]), (mb->max[2] - mb->min[2])});
}

static void freeGrid(PaintSurfaceData *data)
{
  PaintBakeData *bData = data->bData;
  DynamicPaintVolumeGrid *grid = bData->grid;

  if (grid->bounds) {
    MEM_delete(grid->bounds);
  }
  if (grid->s_pos) {
    MEM_delete(grid->s_pos);
  }
  if (grid->s_num) {
    MEM_delete(grid->s_num);
  }
  if (grid->t_index) {
    MEM_delete(grid->t_index);
  }

  MEM_delete(bData->grid);
  bData->grid = nullptr;
}

static void surfaceGenerateGrid(DynamicPaintSurface *surface)
{
  PaintSurfaceData *sData = surface->data;
  PaintBakeData *bData = sData->bData;
  const int64_t total_points = sData->total_points;

  if (bData->grid) {
    freeGrid(sData);
  }
  /* An image surface has no points when no face is inside the image. */
  if (total_points < 1) {
    zero_v3(bData->dim);
    return;
  }

  const Span<int> s_pos(bData->s_pos, total_points);
  const Span<blood::V3> coords(blood::as<blood::V3>(bData->realCoord),
                               surface_totalSamples(surface));

  blood::Bounds bounds = {};
  bld_dynamicpaint_bounds_of(PTR_SIZE(s_pos.take_front(1)), PTR_SIZE(coords), &bounds);
  bounds = threading::parallel_reduce(
      s_pos.index_range(),
      1024,
      bounds,
      [&](const IndexRange range, blood::Bounds init) {
        bld_dynamicpaint_bounds_of(PTR_SIZE(s_pos.slice(range)), PTR_SIZE(coords), &init);
        return init;
      },
      [](blood::Bounds a, const blood::Bounds &b) {
        bld_dynamicpaint_bounds_join(&b, &a);
        return a;
      });

  blood::V3 dim = {};
  blender_dynamicpaint_GridSize size = {};
  const bool use_grid = bld_dynamicpaint_grid_size(&bounds, sData->total_points, &dim, &size);
  copy_v3_v3(bData->dim, &dim.x);
  if (!use_grid) {
    return;
  }
  const int64_t grid_cells = int64_t(size.x) * size.y * size.z;

  DynamicPaintVolumeGrid *grid = MEM_new_zeroed<DynamicPaintVolumeGrid>(__func__);
  bData->grid = grid;
  memcpy(&grid->grid_bounds, &bounds, sizeof(bounds));
  copy_v3_v3_int(grid->dim, &size.x);
  grid->bounds = MEM_new_array_zeroed<Bounds3D>(grid_cells, "Surface Grid Bounds");
  grid->s_pos = MEM_new_array_zeroed<int>(grid_cells, "Surface Grid Position");
  grid->s_num = MEM_new_array_zeroed<int>(grid_cells, "Surface Grid Points");
  grid->t_index = MEM_new_array_zeroed<int>(total_points, "Surface Grid Target Ids");
  if (!grid->bounds || !grid->s_pos || !grid->s_num || !grid->t_index) {
    setError(surface->canvas, N_("Not enough free memory"));
    freeGrid(sData);
    return;
  }

  /* Find the cell of each point. Every task counts for itself, so use few of them. */
  Array<int> cells(total_points);
  MutableSpan<int> counts(grid->s_num, grid_cells);
  Mutex counts_mutex;
  blood::parallel(total_points, 1000, std::max<int64_t>(4096, grid_cells), [&](IndexRange range) {
    Array<int> range_counts(grid_cells, 0);
    bld_dynamicpaint_grid_cells(range.start(),
                                PTR_SIZE(s_pos),
                                PTR_SIZE(coords),
                                &bounds.min,
                                &dim,
                                &size,
                                PTR_SIZE(cells.as_mutable_span().slice(range)),
                                PTR_SIZE(range_counts));
    std::lock_guard lock(counts_mutex);
    for (const int64_t i : counts.index_range()) {
      counts[i] += range_counts[i];
    }
  });

  Array<int> temp(grid_cells, 0);
  bld_dynamicpaint_grid_sort(PTR_SIZE(cells),
                             PTR_SIZE(counts),
                             grid->s_pos,
                             grid_cells,
                             PTR_SIZE(temp),
                             grid->t_index,
                             total_points);

  blood::parallel(size.x, (grid_cells > 1000) ? 1 : size.x, 1, [&](const IndexRange range) {
    for (const int64_t x : range) {
      bld_dynamicpaint_grid_cell_bounds(int(x),
                                        &bounds.min,
                                        &dim,
                                        &size,
                                        blood::as<blood::Bounds>(grid->bounds),
                                        grid_cells);
    }
  });
}

/***************************** Freeing data ******************************/

void dynamicPaint_freeBrush(DynamicPaintModifierData *pmd)
{
  if (pmd->brush) {
    if (pmd->brush->paint_ramp) {
      MEM_delete(pmd->brush->paint_ramp);
    }
    if (pmd->brush->vel_ramp) {
      MEM_delete(pmd->brush->vel_ramp);
    }

    MEM_delete(pmd->brush);
    pmd->brush = nullptr;
  }
}

static void dynamicPaint_freeAdjData(PaintSurfaceData *data)
{
  if (data->adj_data) {
    if (data->adj_data->n_index) {
      MEM_delete(data->adj_data->n_index);
    }
    if (data->adj_data->n_num) {
      MEM_delete(data->adj_data->n_num);
    }
    if (data->adj_data->n_target) {
      MEM_delete(data->adj_data->n_target);
    }
    if (data->adj_data->flags) {
      MEM_delete(data->adj_data->flags);
    }
    if (data->adj_data->border) {
      MEM_delete(data->adj_data->border);
    }
    MEM_delete(data->adj_data);
    data->adj_data = nullptr;
  }
}

static void free_bakeData(PaintSurfaceData *data)
{
  PaintBakeData *bData = data->bData;
  if (bData) {
    if (bData->bNormal) {
      MEM_delete(bData->bNormal);
    }
    if (bData->s_pos) {
      MEM_delete(bData->s_pos);
    }
    if (bData->s_num) {
      MEM_delete(bData->s_num);
    }
    if (bData->realCoord) {
      MEM_delete(bData->realCoord);
    }
    if (bData->bNeighs) {
      MEM_delete(bData->bNeighs);
    }
    if (bData->grid) {
      freeGrid(data);
    }
    if (bData->prev_positions) {
      MEM_delete(bData->prev_positions);
    }
    if (bData->velocity) {
      MEM_delete(bData->velocity);
    }
    if (bData->prev_velocity) {
      MEM_delete(bData->prev_velocity);
    }

    MEM_delete(data->bData);
    data->bData = nullptr;
  }
}

/* free surface data if it's not used anymore */
static void surface_freeUnusedData(DynamicPaintSurface *surface)
{
  if (!surface->data) {
    return;
  }

  /* Free bake-data if not active or surface is baked. */
  if (!(surface->flags & MOD_DPAINT_ACTIVE) ||
      (surface->pointcache && surface->pointcache->flag & PTCACHE_BAKED))
  {
    free_bakeData(surface->data);
  }
}

void dynamicPaint_freeSurfaceData(DynamicPaintSurface *surface)
{
  PaintSurfaceData *data = surface->data;
  if (!data) {
    return;
  }

  if (data->format_data) {
    /* format specific free */
    if (surface->format == MOD_DPAINT_SURFACE_F_IMAGESEQ) {
      ImgSeqFormatData *format_data = data->format_data;
      if (format_data->uv_p) {
        MEM_delete(format_data->uv_p);
      }
      if (format_data->barycentricWeights) {
        MEM_delete(format_data->barycentricWeights);
      }
    }
    MEM_delete(data->format_data);
  }
  /* type data */
  if (data->type_data) {
    switch (surface->type) {
      case MOD_DPAINT_SURFACE_T_PAINT:
        MEM_delete(static_cast<PaintPoint *>(data->type_data));
        break;
      case MOD_DPAINT_SURFACE_T_DISPLACE:
      case MOD_DPAINT_SURFACE_T_WEIGHT:
        MEM_delete(static_cast<float *>(data->type_data));
        break;
      case MOD_DPAINT_SURFACE_T_WAVE:
        MEM_delete(static_cast<PaintWavePoint *>(data->type_data));
        break;
    }
  }
  dynamicPaint_freeAdjData(data);
  /* bake data */
  free_bakeData(data);

  MEM_delete(surface->data);
  surface->data = nullptr;
}

void dynamicPaint_freeSurface(const DynamicPaintModifierData *pmd, DynamicPaintSurface *surface)
{
  /* point cache */
  if ((pmd->modifier.flag & eModifierFlag_SharedCaches) == 0) {
    BKE_ptcache_free_list(&(surface->ptcaches));
  }
  surface->pointcache = nullptr;

  MEM_SAFE_DELETE(surface->effector_weights);

  BLI_remlink(&(surface->canvas->surfaces), surface);
  dynamicPaint_freeSurfaceData(surface);
  MEM_delete(surface);
}

void dynamicPaint_freeCanvas(DynamicPaintModifierData *pmd)
{
  if (pmd->canvas) {
    /* Free surface data */
    DynamicPaintSurface *surface = pmd->canvas->surfaces.first();
    DynamicPaintSurface *next_surface = nullptr;

    while (surface) {
      next_surface = surface->next;
      dynamicPaint_freeSurface(pmd, surface);
      surface = next_surface;
    }

    MEM_delete(pmd->canvas);
    pmd->canvas = nullptr;
  }
}

void dynamicPaint_Modifier_free(DynamicPaintModifierData *pmd)
{
  if (pmd == nullptr) {
    return;
  }
  dynamicPaint_freeCanvas(pmd);
  dynamicPaint_freeBrush(pmd);
  dynamicPaint_Modifier_free_runtime(static_cast<DynamicPaintRuntime *>(pmd->modifier.runtime));
}

/***************************** Initialize and reset ******************************/

DynamicPaintSurface *dynamicPaint_createNewSurface(DynamicPaintCanvasSettings *canvas,
                                                   Scene *scene)
{
  DynamicPaintSurface *surface = MEM_new<DynamicPaintSurface>(__func__);
  if (!surface) {
    return nullptr;
  }

  surface->canvas = canvas;
  surface->format = MOD_DPAINT_SURFACE_F_VERTEX;
  surface->type = MOD_DPAINT_SURFACE_T_PAINT;

  /* cache */
  surface->pointcache = BKE_ptcache_add(&(surface->ptcaches));
  surface->pointcache->flag |= PTCACHE_DISK_CACHE;
  surface->pointcache->step = 1;

  /* Set initial values */
  surface->flags = MOD_DPAINT_ANTIALIAS | MOD_DPAINT_MULALPHA | MOD_DPAINT_DRY_LOG |
                   MOD_DPAINT_DISSOLVE_LOG | MOD_DPAINT_ACTIVE | MOD_DPAINT_OUT1 |
                   MOD_DPAINT_USE_DRYING;
  surface->effect = eDynamicPaint_EffectFlags{};
  surface->effect_ui = 1;

  surface->diss_speed = 250;
  surface->dry_speed = 500;
  surface->color_dry_threshold = 1.0f;
  surface->depth_clamp = 0.0f;
  surface->disp_factor = 1.0f;
  surface->disp_type = MOD_DPAINT_DISP_DISPLACE;
  surface->image_fileformat = MOD_DPAINT_IMGFORMAT_PNG;

  surface->influence_scale = 1.0f;
  surface->radius_scale = 1.0f;

  surface->init_color[0] = 1.0f;
  surface->init_color[1] = 1.0f;
  surface->init_color[2] = 1.0f;
  surface->init_color[3] = 1.0f;

  surface->image_resolution = 256;
  surface->substeps = 0;

  if (scene) {
    surface->start_frame = scene->r.sfra;
    surface->end_frame = scene->r.efra;
  }
  else {
    surface->start_frame = 1;
    surface->end_frame = 250;
  }

  surface->spread_speed = 1.0f;
  surface->color_spread_speed = 1.0f;
  surface->shrink_speed = 1.0f;

  surface->wave_damping = 0.04f;
  surface->wave_speed = 1.0f;
  surface->wave_timescale = 1.0f;
  surface->wave_spring = 0.20f;
  surface->wave_smoothness = 1.0f;

  BKE_modifier_path_init(surface->image_output_path, "cache_dynamicpaint");

  /* Using ID_BRUSH i18n context, as we have no physics/dynamic-paint one for now. */
  dynamicPaintSurface_setUniqueName(surface, CTX_DATA_(BLT_I18NCONTEXT_ID_BRUSH, "Surface"));

  surface->effector_weights = BKE_effector_add_weights(nullptr);

  dynamicPaintSurface_updateType(surface);

  BLI_addtail(&canvas->surfaces, surface);

  return surface;
}

bool dynamicPaint_createType(DynamicPaintModifierData *pmd, int type, Scene *scene)
{
  if (pmd) {
    if (type == MOD_DYNAMICPAINT_TYPE_CANVAS) {
      DynamicPaintCanvasSettings *canvas;
      if (pmd->canvas) {
        dynamicPaint_freeCanvas(pmd);
      }

      canvas = pmd->canvas = MEM_new<DynamicPaintCanvasSettings>(__func__);
      if (!canvas) {
        return false;
      }
      canvas->pmd = pmd;

      /* Create one surface */
      if (!dynamicPaint_createNewSurface(canvas, scene)) {
        return false;
      }
    }
    else if (type == MOD_DYNAMICPAINT_TYPE_BRUSH) {
      DynamicPaintBrushSettings *brush;
      if (pmd->brush) {
        dynamicPaint_freeBrush(pmd);
      }

      brush = pmd->brush = MEM_new<DynamicPaintBrushSettings>(__func__);
      if (!brush) {
        return false;
      }
      brush->pmd = pmd;

      brush->psys = nullptr;

      brush->flags = MOD_DPAINT_ABS_ALPHA | MOD_DPAINT_RAMP_ALPHA;
      brush->collision = MOD_DPAINT_COL_VOLUME;

      brush->r = 0.15f;
      brush->g = 0.4f;
      brush->b = 0.8f;
      brush->alpha = 1.0f;
      brush->wetness = 1.0f;

      brush->paint_distance = 1.0f;
      brush->proximity_falloff = MOD_DPAINT_PRFALL_SMOOTH;

      brush->particle_radius = 0.2f;
      brush->particle_smooth = 0.05f;

      brush->wave_type = MOD_DPAINT_WAVEB_CHANGE;
      brush->wave_factor = 1.0f;
      brush->wave_clamp = 0.0f;
      brush->smudge_strength = 0.3f;
      brush->max_velocity = 1.0f;

      /* Paint proximity falloff color-ramp. */
      {
        CBData *ramp;

        brush->paint_ramp = BKE_colorband_add(false);
        if (!brush->paint_ramp) {
          return false;
        }
        ramp = brush->paint_ramp->data;
        /* Add default smooth-falloff ramp. */
        ramp[0].r = ramp[0].g = ramp[0].b = ramp[0].a = 1.0f;
        ramp[0].pos = 0.0f;
        ramp[1].r = ramp[1].g = ramp[1].b = ramp[1].pos = 1.0f;
        ramp[1].a = 0.0f;
        pmd->brush->paint_ramp->tot = 2;
      }

      /* Brush velocity ramp. */
      {
        CBData *ramp;

        brush->vel_ramp = BKE_colorband_add(false);
        if (!brush->vel_ramp) {
          return false;
        }
        ramp = brush->vel_ramp->data;
        ramp[0].r = ramp[0].g = ramp[0].b = ramp[0].a = ramp[0].pos = 0.0f;
        ramp[1].r = ramp[1].g = ramp[1].b = ramp[1].a = ramp[1].pos = 1.0f;
        brush->paint_ramp->tot = 2;
      }
    }
  }
  else {
    return false;
  }

  return true;
}

void dynamicPaint_Modifier_copy(const DynamicPaintModifierData *pmd,
                                DynamicPaintModifierData *tpmd,
                                int flag)
{
  /* Init modifier */
  tpmd->type = pmd->type;
  if (pmd->canvas) {
    dynamicPaint_createType(tpmd, MOD_DYNAMICPAINT_TYPE_CANVAS, nullptr);
  }
  if (pmd->brush) {
    dynamicPaint_createType(tpmd, MOD_DYNAMICPAINT_TYPE_BRUSH, nullptr);
  }

  /* Copy data */
  if (tpmd->canvas) {
    DynamicPaintSurface *surface;
    tpmd->canvas->pmd = tpmd;
    /* free default surface */
    if (tpmd->canvas->surfaces.first()) {
      dynamicPaint_freeSurface(tpmd, tpmd->canvas->surfaces.first());
    }

    tpmd->canvas->active_sur = pmd->canvas->active_sur;

    /* copy existing surfaces */
    for (surface = pmd->canvas->surfaces.first(); surface; surface = surface->next) {
      DynamicPaintSurface *t_surface = dynamicPaint_createNewSurface(tpmd->canvas, nullptr);
      if (flag & LIB_ID_COPY_SET_COPIED_ON_WRITE) {
        /* TODO(sergey): Consider passing some tips to the surface
         * creation to avoid this allocate-and-free cache behavior. */
        BKE_ptcache_free_list(&t_surface->ptcaches);
        tpmd->modifier.flag |= eModifierFlag_SharedCaches;
        t_surface->ptcaches = surface->ptcaches;
        t_surface->pointcache = surface->pointcache;
      }

      /* surface settings */
      t_surface->brush_group = surface->brush_group;
      MEM_delete(t_surface->effector_weights);
      t_surface->effector_weights = static_cast<EffectorWeights *>(
          MEM_dupalloc(surface->effector_weights));

      STRNCPY(t_surface->name, surface->name);
      t_surface->format = surface->format;
      t_surface->type = surface->type;
      t_surface->disp_type = surface->disp_type;
      t_surface->image_fileformat = surface->image_fileformat;
      t_surface->effect_ui = surface->effect_ui;
      t_surface->init_color_type = surface->init_color_type;
      t_surface->flags = surface->flags;
      t_surface->effect = surface->effect;

      t_surface->image_resolution = surface->image_resolution;
      t_surface->substeps = surface->substeps;
      t_surface->start_frame = surface->start_frame;
      t_surface->end_frame = surface->end_frame;

      copy_v4_v4(t_surface->init_color, surface->init_color);
      t_surface->init_texture = surface->init_texture;
      STRNCPY(t_surface->init_layername, surface->init_layername);

      t_surface->dry_speed = surface->dry_speed;
      t_surface->diss_speed = surface->diss_speed;
      t_surface->color_dry_threshold = surface->color_dry_threshold;
      t_surface->depth_clamp = surface->depth_clamp;
      t_surface->disp_factor = surface->disp_factor;

      t_surface->spread_speed = surface->spread_speed;
      t_surface->color_spread_speed = surface->color_spread_speed;
      t_surface->shrink_speed = surface->shrink_speed;
      t_surface->drip_vel = surface->drip_vel;
      t_surface->drip_acc = surface->drip_acc;

      t_surface->influence_scale = surface->influence_scale;
      t_surface->radius_scale = surface->radius_scale;

      t_surface->wave_damping = surface->wave_damping;
      t_surface->wave_speed = surface->wave_speed;
      t_surface->wave_timescale = surface->wave_timescale;
      t_surface->wave_spring = surface->wave_spring;
      t_surface->wave_smoothness = surface->wave_smoothness;

      STRNCPY(t_surface->uvlayer_name, surface->uvlayer_name);
      STRNCPY(t_surface->image_output_path, surface->image_output_path);
      STRNCPY(t_surface->output_name, surface->output_name);
      STRNCPY(t_surface->output_name2, surface->output_name2);
    }
  }
  if (tpmd->brush) {
    DynamicPaintBrushSettings *brush = pmd->brush, *t_brush = tpmd->brush;
    t_brush->pmd = tpmd;

    t_brush->flags = brush->flags;
    t_brush->collision = brush->collision;

    t_brush->r = brush->r;
    t_brush->g = brush->g;
    t_brush->b = brush->b;
    t_brush->alpha = brush->alpha;
    t_brush->wetness = brush->wetness;

    t_brush->particle_radius = brush->particle_radius;
    t_brush->particle_smooth = brush->particle_smooth;
    t_brush->paint_distance = brush->paint_distance;

    /* NOTE: This is dangerous, as it will generate invalid data in case we are copying between
     * different objects. Extra external code has to be called to ensure proper remapping of
     * that pointer. See e.g. `BKE_object_copy_particlesystems` or `BKE_object_copy_modifier`. */
    t_brush->psys = brush->psys;

    MEM_SAFE_DELETE(t_brush->paint_ramp);
    t_brush->paint_ramp = BKE_colorband_copy_or_null(brush->paint_ramp);
    MEM_SAFE_DELETE(t_brush->vel_ramp);
    t_brush->vel_ramp = BKE_colorband_copy_or_null(brush->vel_ramp);

    t_brush->proximity_falloff = brush->proximity_falloff;
    t_brush->wave_type = brush->wave_type;
    t_brush->ray_dir = brush->ray_dir;

    t_brush->wave_factor = brush->wave_factor;
    t_brush->wave_clamp = brush->wave_clamp;
    t_brush->max_velocity = brush->max_velocity;
    t_brush->smudge_strength = brush->smudge_strength;
  }
}

/* allocates surface data depending on surface type */
static void dynamicPaint_allocateSurfaceType(DynamicPaintSurface *surface)
{
  PaintSurfaceData *sData = surface->data;

  switch (surface->type) {
    case MOD_DPAINT_SURFACE_T_PAINT:
      sData->type_data = MEM_new_array_zeroed<PaintPoint>(sData->total_points,
                                                          "DynamicPaintSurface Data");
      break;
    case MOD_DPAINT_SURFACE_T_DISPLACE:
      sData->type_data = MEM_new_array_zeroed<float>(sData->total_points,
                                                     "DynamicPaintSurface DepthData");
      break;
    case MOD_DPAINT_SURFACE_T_WEIGHT:
      sData->type_data = MEM_new_array_zeroed<float>(sData->total_points,
                                                     "DynamicPaintSurface WeightData");
      break;
    case MOD_DPAINT_SURFACE_T_WAVE:
      sData->type_data = MEM_new_array_zeroed<PaintWavePoint>(sData->total_points,
                                                              "DynamicPaintSurface WaveData");
      break;
  }

  if (sData->type_data == nullptr) {
    setError(surface->canvas, N_("Not enough free memory"));
  }
}

static bool surface_usesAdjDistance(DynamicPaintSurface *surface)
{
  return ((surface->type == MOD_DPAINT_SURFACE_T_PAINT && surface->effect) ||
          (surface->type == MOD_DPAINT_SURFACE_T_WAVE));
}

static bool surface_usesAdjData(DynamicPaintSurface *surface)
{
  return (surface_usesAdjDistance(surface) || (surface->format == MOD_DPAINT_SURFACE_F_VERTEX &&
                                               surface->flags & MOD_DPAINT_ANTIALIAS));
}

/* initialize surface adjacency data */
static void dynamicPaint_initAdjacencyData(DynamicPaintSurface *surface, const bool force_init)
{
  PaintSurfaceData *sData = surface->data;
  Mesh *mesh = dynamicPaint_canvas_mesh_get(surface->canvas);
  PaintAdjData *ad;
  int *temp_data;
  int neigh_points = 0;

  if (!force_init && !surface_usesAdjData(surface)) {
    return;
  }

  if (surface->format == MOD_DPAINT_SURFACE_F_VERTEX) {
    /* For vertex format, neighbors are connected by edges */
    neigh_points = 2 * mesh->edges_num;
  }
  else if (surface->format == MOD_DPAINT_SURFACE_F_IMAGESEQ) {
    neigh_points = sData->total_points * 8;
  }

  if (!neigh_points) {
    return;
  }

  /* allocate memory */
  ad = sData->adj_data = MEM_new_zeroed<PaintAdjData>(__func__);
  if (!ad) {
    return;
  }
  ad->n_index = MEM_new_array_zeroed<int>(sData->total_points, "Surface Adj Index");
  ad->n_num = MEM_new_array_zeroed<int>(sData->total_points, "Surface Adj Counts");
  temp_data = MEM_new_array_zeroed<int>(sData->total_points, "Temp Adj Data");
  ad->n_target = MEM_new_array_zeroed<int>(neigh_points, "Surface Adj Targets");
  ad->flags = MEM_new_array_zeroed<int>(sData->total_points, "Surface Adj Flags");
  ad->total_targets = neigh_points;
  ad->border = nullptr;
  ad->total_border = 0;

  /* in case of allocation error, free memory */
  if (!ad->n_index || !ad->n_num || !ad->n_target || !temp_data) {
    dynamicPaint_freeAdjData(sData);
    if (temp_data) {
      MEM_delete(temp_data);
    }
    setError(surface->canvas, N_("Not enough free memory"));
    return;
  }

  if (surface->format == MOD_DPAINT_SURFACE_F_VERTEX) {
    /* For vertex format, count every vertex that is connected by an edge */
    const Span<int2> edges = mesh->edges();
    bld_dynamicpaint_adjacency_from_edges(blood::as<const blender_dynamicpaint_Edge>(edges.data()),
                                          edges.size(),
                                          PTR_SIZE(mesh->corner_verts()),
                                          ad->n_index,
                                          sData->total_points,
                                          ad->n_num,
                                          sData->total_points,
                                          ad->n_target,
                                          neigh_points,
                                          ad->flags,
                                          sData->total_points,
                                          temp_data,
                                          sData->total_points);
  }
  else if (surface->format == MOD_DPAINT_SURFACE_F_IMAGESEQ) {
    /* for image sequences, only allocate memory.
     * bake initialization takes care of rest */
  }

  MEM_delete(temp_data);
}

struct TextureLookup {
  Tex *tex;
  ImagePool *pool;
};

static void sample_texture(const TextureLookup *data, const blood::V2 *uv, blood::Rgba *r_color)
{
  TexResult texres = {0};
  float co[3] = {uv->x, uv->y, 0.0f};
  multitex_ext_safe(data->tex, co, &texres, data->pool, true, false);
  r_color->rgb = blood::vec3(texres.trgba);
  r_color->a = texres.tin;
}

static void dynamicPaint_setInitialColor(const Scene * /*scene*/, DynamicPaintSurface *surface)
{
  PaintSurfaceData *sData = surface->data;
  PaintPoint *pPoint = static_cast<PaintPoint *>(sData->type_data);
  Mesh *mesh = dynamicPaint_canvas_mesh_get(surface->canvas);
  const bke::AttributeAccessor attributes = mesh->attributes();

  if (surface->type != MOD_DPAINT_SURFACE_T_PAINT) {
    return;
  }

  if (surface->init_color_type == MOD_DPAINT_INITIAL_NONE) {
    return;
  }

  MutableSpan<blood::Paint> points = blood::Points(*surface).paint;
  const int samples_num = (surface->flags & MOD_DPAINT_ANTIALIAS) ? 5 : 1;
  Span<blood::UvPoint> uv_points;
  Span<blood::V3> weights;
  if (const ImgSeqFormatData *f_data = sData->format_data) {
    uv_points = {blood::as<const blood::UvPoint>(f_data->uv_p), points.size()};
    weights = {blood::as<const blood::V3>(f_data->barycentricWeights),
               points.size() * samples_num};
  }

  /* Single color */
  if (surface->init_color_type == MOD_DPAINT_INITIAL_COLOR) {
    /* apply color to every surface point */
    for (int i = 0; i < sData->total_points; i++) {
      copy_v4_v4(pPoint[i].color, surface->init_color);
    }
  }
  /* UV mapped texture */
  else if (surface->init_color_type == MOD_DPAINT_INITIAL_TEXTURE) {
    Tex *tex = surface->init_texture;

    const Span<int> corner_verts = mesh->corner_verts();
    const Span<int3> corner_tris = mesh->corner_tris();

    if (!tex) {
      return;
    }

    /* get uv map */
    const StringRef uvname = mesh->uv_map_names().contains(surface->init_layername) ?
                                 surface->init_layername :
                                 mesh->active_uv_map_name();
    const VArraySpan uv_map = *attributes.lookup<float2>(uvname, bke::AttrDomain::Corner);

    if (uv_map.is_empty()) {
      return;
    }
    const Span<blood::Tri> tris = corner_tris.cast<blood::Tri>();
    const Span<blood::V2> uvs = Span<float2>(uv_map).cast<blood::V2>();

    /* For vertex surface loop through `corner_tris` and find UV color
     * that provides highest alpha. */
    if (surface->format == MOD_DPAINT_SURFACE_F_VERTEX) {
      ImagePool *pool = BKE_image_pool_new();
      const TextureLookup lookup = {tex, pool};
      Array<blood::Rgba> samples(corner_tris.size() * 3);
      blood::parallel(corner_tris.size(), 1000, 256, [&](const IndexRange range) {
        const IndexRange corners(range.start() * 3, range.size() * 3);
        bld_dynamicpaint_sample_corners(range.start(),
                                        PTR_SIZE(tris),
                                        PTR_SIZE(uvs),
                                        blood::address(sample_texture),
                                        blood::address(&lookup),
                                        PTR_SIZE(samples.as_mutable_span().slice(corners)));
      });
      BKE_image_pool_free(pool);
      bld_dynamicpaint_color_from_samples(
          PTR_SIZE(tris), PTR_SIZE(corner_verts), PTR_SIZE(samples), PTR_SIZE(points));
    }
    else if (surface->format == MOD_DPAINT_SURFACE_F_IMAGESEQ) {
      const TextureLookup lookup = {tex, nullptr};
      blood::parallel(points.size(), 1000, 256, [&](const IndexRange range) {
        bld_dynamicpaint_sample_pixels(range.start(),
                                       PTR_SIZE(tris),
                                       PTR_SIZE(uvs),
                                       PTR_SIZE(uv_points),
                                       PTR_SIZE(weights),
                                       samples_num,
                                       blood::address(sample_texture),
                                       blood::address(&lookup),
                                       PTR_SIZE(points.slice(range)));
      });
    }
  }
  /* vertex color layer */
  else if (surface->init_color_type == MOD_DPAINT_INITIAL_VERTEXCOLOR) {

    /* For vertex surface, just copy colors from #MLoopCol. */
    if (surface->format == MOD_DPAINT_SURFACE_F_VERTEX) {
      const Span<int> corner_verts = mesh->corner_verts();
      const VArraySpan col = *attributes.lookup<ColorGeometry4b>(surface->init_layername,
                                                                 bke::AttrDomain::Corner);
      if (col.is_empty()) {
        return;
      }

      bld_dynamicpaint_color_from_corners(PTR_SIZE(corner_verts),
                                          blood::as<const blood::Rgba8>(&*col.begin()),
                                          col.size(),
                                          PTR_SIZE(points));
    }
    else if (surface->format == MOD_DPAINT_SURFACE_F_IMAGESEQ) {
      const Span<int3> corner_tris = mesh->corner_tris();
      const VArraySpan col = *attributes.lookup<ColorGeometry4b>(surface->init_layername,
                                                                 bke::AttrDomain::Corner);
      if (col.is_empty()) {
        return;
      }

      blood::parallel(points.size(), 1000, 1024, [&](const IndexRange range) {
        bld_dynamicpaint_color_pixels(range.start(),
                                      blood::as<const blood::Tri>(corner_tris.data()),
                                      corner_tris.size(),
                                      blood::as<const blood::Rgba8>(&*col.begin()),
                                      col.size(),
                                      PTR_SIZE(uv_points),
                                      PTR_SIZE(weights),
                                      samples_num,
                                      PTR_SIZE(points.slice(range)));
      });
    }
  }
}

void dynamicPaint_clearSurface(const Scene *scene, DynamicPaintSurface *surface)
{
  PaintSurfaceData *sData = surface->data;
  if (sData && sData->type_data) {
    uint data_size;

    if (surface->type == MOD_DPAINT_SURFACE_T_PAINT) {
      data_size = sizeof(PaintPoint);
    }
    else if (surface->type == MOD_DPAINT_SURFACE_T_WAVE) {
      data_size = sizeof(PaintWavePoint);
    }
    else {
      data_size = sizeof(float);
    }

    memset(sData->type_data, 0, data_size * sData->total_points);

    /* set initial color */
    if (surface->type == MOD_DPAINT_SURFACE_T_PAINT) {
      dynamicPaint_setInitialColor(scene, surface);
    }

    if (sData->bData) {
      sData->bData->clear = 1;
    }
  }
}

bool dynamicPaint_resetSurface(const Scene *scene, DynamicPaintSurface *surface)
{
  int numOfPoints = dynamicPaint_surfaceNumOfPoints(surface);
  /* free existing data */
  if (surface->data) {
    dynamicPaint_freeSurfaceData(surface);
  }

  /* don't reallocate for image sequence types. they get handled only on bake */
  if (surface->format == MOD_DPAINT_SURFACE_F_IMAGESEQ) {
    return true;
  }
  if (numOfPoints < 1) {
    return false;
  }

  /* allocate memory */
  surface->data = MEM_new_zeroed<PaintSurfaceData>(__func__);
  if (!surface->data) {
    return false;
  }

  /* allocate data depending on surface type and format */
  surface->data->total_points = numOfPoints;
  dynamicPaint_allocateSurfaceType(surface);
  dynamicPaint_initAdjacencyData(surface, false);

  /* set initial color */
  if (surface->type == MOD_DPAINT_SURFACE_T_PAINT) {
    dynamicPaint_setInitialColor(scene, surface);
  }

  return true;
}

/* make sure allocated surface size matches current requirements */
static bool dynamicPaint_checkSurfaceData(const Scene *scene, DynamicPaintSurface *surface)
{
  if (!surface->data || (dynamicPaint_surfaceNumOfPoints(surface) != surface->data->total_points))
  {
    return dynamicPaint_resetSurface(scene, surface);
  }
  return true;
}

/***************************** Modifier processing ******************************/

/** Apply displacing vertex surface to the evaluated-mesh. */
static void dynamicPaint_applySurfaceDisplace(DynamicPaintSurface *surface, Mesh *result)
{
  PaintSurfaceData *sData = surface->data;

  if (!sData || surface->format != MOD_DPAINT_SURFACE_F_VERTEX) {
    return;
  }

  /* displace paint */
  if (surface->type == MOD_DPAINT_SURFACE_T_DISPLACE) {
    MutableSpan<blood::V3> positions = result->vert_positions_for_write().cast<blood::V3>();
    const Span<blood::V3> normals = result->vert_normals().cast<blood::V3>();
    const Span<float> values = blood::Points(*surface).values;
    blood::parallel(sData->total_points, 10000, 4096, [&](const IndexRange range) {
      bld_dynamicpaint_displace(PTR_SIZE(values.slice(range)),
                                surface->disp_factor,
                                PTR_SIZE(normals.slice(range)),
                                PTR_SIZE(positions.slice(range)));
    });
  }
}

/**
 * Apply canvas data to the object evaluated-mesh.
 */
static Mesh *dynamicPaint_Modifier_apply(DynamicPaintModifierData *pmd, Object *ob, Mesh *mesh)
{
  using namespace blender::bke;
  Mesh *result = BKE_mesh_copy_for_eval(*mesh);

  if (pmd->canvas && !(pmd->canvas->flags & MOD_DPAINT_BAKING) &&
      pmd->type == MOD_DYNAMICPAINT_TYPE_CANVAS)
  {

    DynamicPaintSurface *surface;

    /* loop through surfaces */
    for (surface = pmd->canvas->surfaces.first(); surface; surface = surface->next) {
      PaintSurfaceData *sData = surface->data;

      if (surface->format != MOD_DPAINT_SURFACE_F_IMAGESEQ && sData) {
        if (!(surface->flags & MOD_DPAINT_ACTIVE)) {
          continue;
        }

        /* process vertex surface previews */
        if (surface->format == MOD_DPAINT_SURFACE_F_VERTEX) {

          /* vertex color paint */
          if (surface->type == MOD_DPAINT_SURFACE_T_PAINT) {
            const Span<int> corner_verts = result->corner_verts();
            const Span<blood::Paint> points = blood::Points(*surface).paint;

            /* paint is stored on dry and wet layers, so mix final color first */
            Array<blood::Rgba> colors(points.size());
            blood::parallel(points.size(), 1000, 1024, [&](const IndexRange range) {
              bld_dynamicpaint_blend_layers(PTR_SIZE(points.slice(range)),
                                            PTR_SIZE(colors.as_mutable_span().slice(range)));
            });

            MutableAttributeAccessor attributes = result->attributes_for_write();

            /* paint layer */
            SpanAttributeWriter<ColorGeometry4b> mloopcol;
            if (attributes.lookup_meta_data(surface->output_name) ==
                AttributeMetaData{AttrDomain::Corner, AttrType::ColorByte})
            {
              mloopcol = attributes.lookup_for_write_span<ColorGeometry4b>(surface->output_name);
            }
            /* if output layer is lost from a constructive modifier, re-add it */
            if (!mloopcol && dynamicPaint_outputLayerExists(surface, ob, 0)) {
              mloopcol = attributes.lookup_or_add_for_write_span<ColorGeometry4b>(
                  surface->output_name, AttrDomain::Corner);
            }

            SpanAttributeWriter<ColorGeometry4b> mloopcol_wet;
            if (attributes.lookup_meta_data(surface->output_name2) ==
                AttributeMetaData{AttrDomain::Corner, AttrType::ColorByte})
            {
              mloopcol_wet = attributes.lookup_for_write_span<ColorGeometry4b>(
                  surface->output_name2);
            }
            /* if output layer is lost from a constructive modifier, re-add it */
            if (!mloopcol_wet && dynamicPaint_outputLayerExists(surface, ob, 1)) {
              mloopcol_wet = attributes.lookup_or_add_for_write_span<ColorGeometry4b>(
                  surface->output_name2, AttrDomain::Corner);
            }

            if (mloopcol || mloopcol_wet) {
              MutableSpan<blood::Rgba8> dry = mloopcol.span.cast<blood::Rgba8>();
              MutableSpan<blood::Rgba8> wet = mloopcol_wet.span.cast<blood::Rgba8>();
              blood::parallel(corner_verts.size(), 4000, 4096, [&](const IndexRange range) {
                const Span<int> verts = corner_verts.slice(range);
                if (!dry.is_empty()) {
                  bld_dynamicpaint_corner_colors(
                      PTR_SIZE(verts), PTR_SIZE(colors), PTR_SIZE(dry.slice(range)));
                }
                if (!wet.is_empty()) {
                  bld_dynamicpaint_corner_wetness(
                      PTR_SIZE(verts), PTR_SIZE(points), PTR_SIZE(wet.slice(range)));
                }
              });

              mloopcol.finish();
              mloopcol_wet.finish();
            }
          }
          /* vertex group paint */
          else if (surface->type == MOD_DPAINT_SURFACE_T_WEIGHT) {
            int defgrp_index = BKE_object_defgroup_name_index(ob, surface->output_name);
            float *weight = static_cast<float *>(sData->type_data);

            /* apply weights into a vertex group, if doesn't exists add a new layer */
            MutableSpan<MDeformVert> dverts = result->deform_verts_for_write();
            if (defgrp_index != -1) {
              for (int i = 0; i < sData->total_points; i++) {
                MDeformVert *dv = &dverts[i];
                MDeformWeight *def_weight = BKE_defvert_find_index(dv, defgrp_index);

                /* skip if weight value is 0 and no existing weight is found */
                if ((def_weight != nullptr) || (weight[i] != 0.0f)) {
                  /* if not found, add a weight for it */
                  if (def_weight == nullptr) {
                    def_weight = BKE_defvert_ensure_index(dv, defgrp_index);
                  }

                  /* set weight value */
                  def_weight->weight = weight[i];
                }
              }
            }
          }
          /* wave simulation */
          else if (surface->type == MOD_DPAINT_SURFACE_T_WAVE) {
            MutableSpan<blood::V3> positions =
                result->vert_positions_for_write().cast<blood::V3>();
            const Span<blood::V3> normals = result->vert_normals().cast<blood::V3>();
            const Span<blood::Wave> points = blood::Points(*surface).waves;
            blood::parallel(points.size(), 1000, 4096, [&](const IndexRange range) {
              bld_dynamicpaint_displace_waves(PTR_SIZE(points.slice(range)),
                                              PTR_SIZE(normals.slice(range)),
                                              PTR_SIZE(positions.slice(range)));
            });
            result->tag_positions_changed();
          }

          /* displace */
          if (surface->type == MOD_DPAINT_SURFACE_T_DISPLACE) {
            dynamicPaint_applySurfaceDisplace(surface, result);
            result->tag_positions_changed();
          }
        }
      }
    }
  }
  /* make a copy of mesh to use as brush data */
  else if (pmd->brush && pmd->type == MOD_DYNAMICPAINT_TYPE_BRUSH) {
    DynamicPaintRuntime *runtime_data = dynamicPaint_Modifier_runtime_ensure(pmd);
    BLI_assert(runtime_data != nullptr);
    std::lock_guard lock(runtime_data->brush_mutex);
    if (runtime_data->brush_mesh != nullptr) {
      BKE_id_free(nullptr, runtime_data->brush_mesh);
    }
    runtime_data->brush_mesh = BKE_mesh_copy_for_eval(*result);
  }

  return result;
}

void dynamicPaint_cacheUpdateFrames(DynamicPaintSurface *surface)
{
  if (surface->pointcache) {
    surface->pointcache->startframe = surface->start_frame;
    surface->pointcache->endframe = surface->end_frame;
  }
}

static void canvas_copyMesh(DynamicPaintCanvasSettings *canvas, Mesh *mesh)
{
  DynamicPaintRuntime *runtime = dynamicPaint_Modifier_runtime_ensure(canvas->pmd);
  if (runtime->canvas_mesh != nullptr) {
    BKE_id_free(nullptr, runtime->canvas_mesh);
  }

  runtime->canvas_mesh = BKE_mesh_copy_for_eval(*mesh);
}

/*
 * Updates evaluated-mesh copy and processes dynamic paint step / caches.
 */
static void dynamicPaint_frameUpdate(
    DynamicPaintModifierData *pmd, Depsgraph *depsgraph, Scene *scene, Object *ob, Mesh *mesh)
{
  if (pmd->canvas) {
    DynamicPaintCanvasSettings *canvas = pmd->canvas;
    DynamicPaintSurface *surface = canvas->surfaces.first();

    /* update evaluated-mesh copy */
    canvas_copyMesh(canvas, mesh);

    /* in case image sequence baking, stop here */
    if (canvas->flags & MOD_DPAINT_BAKING) {
      return;
    }

    /* loop through surfaces */
    for (; surface; surface = surface->next) {
      int current_frame = scene->r.cfra;
      bool no_surface_data;

      /* free bake data if not required anymore */
      surface_freeUnusedData(surface);

      /* image sequences are handled by bake operator */
      if ((surface->format == MOD_DPAINT_SURFACE_F_IMAGESEQ) ||
          !(surface->flags & MOD_DPAINT_ACTIVE))
      {
        continue;
      }

      /* make sure surface is valid */
      no_surface_data = surface->data == nullptr;
      if (!dynamicPaint_checkSurfaceData(scene, surface)) {
        continue;
      }

      /* limit frame range */
      CLAMP(current_frame, surface->start_frame, surface->end_frame);

      if (no_surface_data || current_frame != surface->current_frame ||
          scene->r.cfra == surface->start_frame)
      {
        PointCache *cache = surface->pointcache;
        PTCacheID pid;
        surface->current_frame = current_frame;

        /* read point cache */
        BKE_ptcache_id_from_dynamicpaint(&pid, ob, surface);
        pid.cache->startframe = surface->start_frame;
        pid.cache->endframe = surface->end_frame;
        BKE_ptcache_id_time(&pid, scene, float(scene->r.cfra), nullptr, nullptr, nullptr);

        /* reset non-baked cache at first frame */
        if (scene->r.cfra == surface->start_frame && !(cache->flag & PTCACHE_BAKED)) {
          cache->flag |= PTCACHE_REDO_NEEDED;
          BKE_ptcache_id_reset(scene, &pid, PTCACHE_RESET_OUTDATED);
          cache->flag &= ~PTCACHE_REDO_NEEDED;
        }

        /* try to read from cache */
        bool can_simulate = (scene->r.cfra == current_frame) && !(cache->flag & PTCACHE_BAKED);

        if (BKE_ptcache_read(&pid, float(scene->r.cfra), can_simulate)) {
          BKE_ptcache_validate(cache, scene->r.cfra);
        }
        /* if read failed and we're on surface range do recalculate */
        else if (can_simulate) {
          /* calculate surface frame */
          canvas->flags |= MOD_DPAINT_BAKING;
          dynamicPaint_calculateFrame(surface, depsgraph, scene, ob, current_frame);
          canvas->flags &= ~MOD_DPAINT_BAKING;

          /* restore canvas mesh if required */
          if (surface->type == MOD_DPAINT_SURFACE_T_DISPLACE &&
              surface->flags & MOD_DPAINT_DISP_INCREMENTAL && surface->next)
          {
            canvas_copyMesh(canvas, mesh);
          }

          BKE_ptcache_validate(cache, surface->current_frame);
          BKE_ptcache_write(&pid, surface->current_frame);
        }
      }
    }
  }
}

Mesh *dynamicPaint_Modifier_do(
    DynamicPaintModifierData *pmd, Depsgraph *depsgraph, Scene *scene, Object *ob, Mesh *mesh)
{
  /* Update canvas data for a new frame */
  dynamicPaint_frameUpdate(pmd, depsgraph, scene, ob, mesh);

  /* Return output mesh */
  return dynamicPaint_Modifier_apply(pmd, ob, mesh);
}

/* -------------------------------------------------------------------- */
/** \name Image Sequence / UV Image Surface Calls
 * \{ */

/* Makes the adjacency data symmetric, except for border pixels.
 * I.e. if A is neighbor of B, B is neighbor of A. */
static bool dynamicPaint_symmetrizeAdjData(PaintAdjData *ed, int active_points)
{
  int *new_n_index = MEM_new_array_zeroed<int>(active_points, "Surface Adj Index");
  int *new_n_num = MEM_new_array_zeroed<int>(active_points, "Surface Adj Counts");

  if (new_n_num && new_n_index) {
    const int old_num = ed->total_targets;
    const int total_targets = bld_dynamicpaint_symmetric_count(ed->n_index,
                                                               active_points,
                                                               ed->n_num,
                                                               active_points,
                                                               ed->n_target,
                                                               old_num,
                                                               ed->flags,
                                                               active_points,
                                                               new_n_num,
                                                               active_points);

    /* Allocate a new target map */
    int *new_n_target = MEM_new_array_zeroed<int>(total_targets, "Surface Adj Targets");

    if (new_n_target) {
      bld_dynamicpaint_symmetric_fill(ed->n_index,
                                      active_points,
                                      ed->n_num,
                                      active_points,
                                      ed->n_target,
                                      old_num,
                                      ed->flags,
                                      active_points,
                                      new_n_index,
                                      active_points,
                                      new_n_num,
                                      active_points,
                                      new_n_target,
                                      total_targets);

      /* Swap maps */
      MEM_delete(ed->n_target);
      ed->n_target = new_n_target;

      MEM_delete(ed->n_index);
      ed->n_index = new_n_index;

      MEM_delete(ed->n_num);
      ed->n_num = new_n_num;

      ed->total_targets = total_targets;
      return true;
    }
  }

  if (new_n_index) {
    MEM_delete(new_n_index);
  }
  if (new_n_num) {
    MEM_delete(new_n_num);
  }

  return false;
}

int dynamicPaint_createUVSurface(Scene *scene,
                                 DynamicPaintSurface *surface,
                                 float *progress,
                                 bool *do_update)
{
  /* Anti-alias jitter point relative coords. */
  const int aa_samples = (surface->flags & MOD_DPAINT_ANTIALIAS) ? 5 : 1;
  uint32_t active_points = 0;
  bool error = false;

  PaintSurfaceData *sData;
  DynamicPaintCanvasSettings *canvas = surface->canvas;
  Mesh *mesh = dynamicPaint_canvas_mesh_get(canvas);

  PaintUVPoint *tempPoints = nullptr;
  Vec3f *tempWeights = nullptr;
  VArraySpan<float2> uv_map;

  Bounds2D *faceBB = nullptr;
  int *final_index;

  *progress = 0.0f;
  *do_update = true;

  if (!mesh) {
    return setError(canvas, N_("Canvas mesh not updated"));
  }
  if (surface->format != MOD_DPAINT_SURFACE_F_IMAGESEQ) {
    return setError(canvas, N_("Cannot bake non-'image sequence' formats"));
  }

  const Span<int> corner_verts = mesh->corner_verts();
  const Span<int3> corner_tris = mesh->corner_tris();

  /* get uv map */
  const VectorSet<StringRefNull> uv_map_names = mesh->uv_map_names();
  if (!uv_map_names.is_empty()) {
    const StringRef uvname = uv_map_names.contains(surface->uvlayer_name) ?
                                 surface->uvlayer_name :
                                 mesh->active_uv_map_name();
    const bke::AttributeAccessor attributes = mesh->attributes();
    uv_map = *attributes.lookup<float2>(uvname, bke::AttrDomain::Corner);
  }

  /* Check for validity */
  if (uv_map.is_empty()) {
    return setError(canvas, N_("No UV data on canvas"));
  }
  if (surface->image_resolution < 16 || surface->image_resolution > 8192) {
    return setError(canvas, N_("Invalid resolution"));
  }

  const int w = surface->image_resolution;
  const int h = w;

  /*
   * Start generating the surface
   */
  CLOG_DEBUG(
      &LOG, "Preparing UV surface of %ix%i pixels and %i tris.", w, h, int(corner_tris.size()));

  /* Init data struct */
  if (surface->data) {
    dynamicPaint_freeSurfaceData(surface);
  }
  sData = surface->data = MEM_new_zeroed<PaintSurfaceData>(__func__);
  if (!surface->data) {
    return setError(canvas, N_("Not enough free memory"));
  }

  tempPoints = MEM_new_array_zeroed<PaintUVPoint>(size_t(w) * size_t(h), "Temp PaintUVPoint");
  if (!tempPoints) {
    error = true;
  }

  final_index = MEM_new_array_zeroed<int>(size_t(w) * size_t(h), "Temp UV Final Indexes");
  if (!final_index) {
    error = true;
  }

  tempWeights = MEM_new_array_uninitialized<Vec3f>(size_t(w) * size_t(h) * size_t(aa_samples),
                                                   "Temp bWeights");
  if (!tempWeights) {
    error = true;
  }

  /*
   * Generate a temporary bounding box array for UV faces to optimize
   * the pixel-inside-a-face search.
   */
  if (!error) {
    faceBB = MEM_new_array_uninitialized<Bounds2D>(size_t(corner_tris.size()), "MPCanvasFaceBB");
    if (!faceBB) {
      error = true;
    }
  }

  *progress = 0.01f;
  *do_update = true;

  if (!error) {
    const Span<blood::Tri> tris = corner_tris.cast<blood::Tri>();
    const Span<blood::V2> uvs = Span<float2>(uv_map).cast<blood::V2>();
    MutableSpan<blender_dynamicpaint_Box2> boxes(
        blood::as<blender_dynamicpaint_Box2>(faceBB), tris.size());
    MutableSpan<blood::UvPoint> pixels(blood::as<blood::UvPoint>(tempPoints), int64_t(w) * h);
    MutableSpan<blood::V3> weights(blood::as<blood::V3>(tempWeights), pixels.size() * aa_samples);
    MutableSpan<int> ids(final_index, pixels.size());
    bld_dynamicpaint_uv_bounds(PTR_SIZE(tris), PTR_SIZE(uvs), PTR_SIZE(boxes));

    *progress = 0.02f;
    *do_update = true;

    /* Loop through every pixel and check if pixel is uv-mapped on a canvas face. */
    const auto pixels_of = [&](const IndexRange rows) {
      return IndexRange(rows.start() * w, rows.size() * w);
    };
    const auto weights_of = [&](const IndexRange rows) {
      return weights.slice(rows.start() * w * aa_samples, rows.size() * w * aa_samples);
    };
    blood::parallel(h, (tris.size() > 1000) ? 1 : 64, 1, [&](const IndexRange rows) {
      bld_dynamicpaint_find_pixels(rows.start(),
                                   w,
                                   PTR_SIZE(tris),
                                   PTR_SIZE(corner_verts),
                                   PTR_SIZE(uvs),
                                   PTR_SIZE(boxes),
                                   aa_samples,
                                   PTR_SIZE(pixels.slice(pixels_of(rows))),
                                   PTR_SIZE(weights_of(rows)));
    });

    *progress = 0.04f;
    *do_update = true;

    /*
     * Now loop through every pixel that was left without index
     * and find if they have neighboring pixels that have an index.
     * If so use that face as pixel surface.
     * (To avoid seams on uv island edges)
     */
    blood::parallel(h, 64, 16, [&](const IndexRange rows) {
      bld_dynamicpaint_find_near_pixels(
          rows.start(), w, PTR_SIZE(pixels), PTR_SIZE(ids.slice(pixels_of(rows))));
    });
    blood::parallel(h, 64, 16, [&](const IndexRange rows) {
      const uint32_t num = bld_dynamicpaint_extend_pixels(rows.start(),
                                                          w,
                                                          PTR_SIZE(tris),
                                                          PTR_SIZE(corner_verts),
                                                          PTR_SIZE(uvs),
                                                          PTR_SIZE(ids.slice(pixels_of(rows))),
                                                          aa_samples,
                                                          PTR_SIZE(pixels),
                                                          PTR_SIZE(weights_of(rows)));
      std::atomic_ref(active_points).fetch_add(num);
    });

    *progress = 0.06f;
    *do_update = true;

    /* Generate surface adjacency data. */
    {
      /* Create a temporary array of final indexes (before unassigned
       * pixels have been dropped) */
      bld_dynamicpaint_number_pixels(PTR_SIZE(pixels), PTR_SIZE(ids));
      /* allocate memory */
      sData->total_points = w * h;
      dynamicPaint_initAdjacencyData(surface, true);

      if (sData->adj_data) {
        PaintAdjData *ed = sData->adj_data;
        MeshElemMap *vert_to_tri_map;
        int *vert_to_tri_map_mem;

        BKE_mesh_vert_corner_tri_map_create(&vert_to_tri_map,
                                            &vert_to_tri_map_mem,
                                            mesh->verts_num,
                                            corner_tris.data(),
                                            corner_tris.size(),
                                            corner_verts.data(),
                                            mesh->corners_num);

        Array<int> vert_first(mesh->verts_num);
        Array<int> vert_num(mesh->verts_num);
        for (const int i : vert_first.index_range()) {
          vert_num[i] = vert_to_tri_map[i].count;
          vert_first[i] = vert_num[i] ? int(vert_to_tri_map[i].indices - vert_to_tri_map_mem) : 0;
        }

        const int total_border = bld_dynamicpaint_pixel_adjacency(PTR_SIZE(pixels),
                                                                  w,
                                                                  PTR_SIZE(tris),
                                                                  PTR_SIZE(corner_verts),
                                                                  PTR_SIZE(uvs),
                                                                  PTR_SIZE(vert_first),
                                                                  PTR_SIZE(vert_num),
                                                                  vert_to_tri_map_mem,
                                                                  tris.size() * 3,
                                                                  PTR_SIZE(ids),
                                                                  ed->n_index,
                                                                  pixels.size(),
                                                                  ed->n_num,
                                                                  pixels.size(),
                                                                  ed->n_target,
                                                                  ed->total_targets,
                                                                  ed->flags,
                                                                  pixels.size());

        MEM_delete(vert_to_tri_map);
        MEM_delete(vert_to_tri_map_mem);

        /* Make neighbors symmetric */
        if (!dynamicPaint_symmetrizeAdjData(ed, active_points)) {
          error = true;
        }

        /* Create a list of border pixels */
        ed->border = MEM_new_array_zeroed<int>(total_border, "Border Pixel Index");

        if (ed->border) {
          ed->total_border = total_border;

          bld_dynamicpaint_border_pixels(ed->flags, active_points, ed->border, total_border);
        }
      }
    }

    *progress = 0.08f;
    *do_update = true;

    /* Create final surface data without inactive points */
    ImgSeqFormatData *f_data = MEM_new_zeroed<ImgSeqFormatData>(__func__);
    if (f_data) {
      f_data->uv_p = MEM_new_array_zeroed<PaintUVPoint>(active_points, "PaintUVPoint");
      f_data->barycentricWeights = MEM_new_array_zeroed<Vec3f>(active_points * size_t(aa_samples),
                                                               "PaintUVPoint");

      if (!f_data->uv_p || !f_data->barycentricWeights) {
        error = true;
      }
    }
    else {
      error = true;
    }

    /* in case of allocation error, free everything */
    if (error) {
      if (f_data) {
        if (f_data->uv_p) {
          MEM_delete(f_data->uv_p);
        }
        if (f_data->barycentricWeights) {
          MEM_delete(f_data->barycentricWeights);
        }
        MEM_delete(f_data);
      }
      sData->total_points = 0;
    }
    else {
      sData->total_points = int(active_points);
      sData->format_data = f_data;

      bld_dynamicpaint_pack_pixels(PTR_SIZE(pixels),
                                   PTR_SIZE(weights),
                                   aa_samples,
                                   blood::as<blood::UvPoint>(f_data->uv_p),
                                   active_points,
                                   blood::as<blood::V3>(f_data->barycentricWeights),
                                   int64_t(active_points) * aa_samples);
    }
  }
  if (error == 1) {
    setError(canvas, N_("Not enough free memory"));
  }

  if (faceBB) {
    MEM_delete(faceBB);
  }
  if (tempPoints) {
    MEM_delete(tempPoints);
  }
  if (tempWeights) {
    MEM_delete(tempWeights);
  }
  if (final_index) {
    MEM_delete(final_index);
  }

  /* Init surface type data */
  if (!error) {
    dynamicPaint_allocateSurfaceType(surface);

    dynamicPaint_setInitialColor(scene, surface);
  }

  *progress = 0.09f;
  *do_update = true;

  return (error == 0);
}

/*
 * Outputs an image file from uv surface data.
 */
void dynamicPaint_outputSurfaceImage(DynamicPaintSurface *surface,
                                     const char *filepath,
                                     short output_layer)
{
  ImBuf *ibuf = nullptr;
  PaintSurfaceData *sData = surface->data;
  /* OpenEXR or PNG */
  int format = (surface->image_fileformat & MOD_DPAINT_IMGFORMAT_OPENEXR) ? R_IMF_IMTYPE_OPENEXR :
                                                                            R_IMF_IMTYPE_PNG;
  char output_file[FILE_MAX];

  if (!sData->type_data) {
    setError(surface->canvas, N_("Image save failed: invalid surface"));
    return;
  }
  STRNCPY(output_file, filepath);
  BKE_image_path_ext_from_imtype_ensure(output_file, format);

  /* Validate output file path */
  BLI_path_abs(output_file, BKE_main_blendfile_path_from_global());
  BLI_file_ensure_parent_dir_exists(output_file);

  /* Init image buffer */
  ibuf = IMB_allocImBuf(
      surface->image_resolution, surface->image_resolution, ImBufFlags::FloatData);
  if (ibuf == nullptr) {
    setError(surface->canvas, N_("Image save failed: not enough free memory"));
    return;
  }

  const blood::Settings settings = blood::settings(*surface);
  const blood::Points points(*surface);
  const Span<blood::UvPoint> uv_points(
      blood::as<const blood::UvPoint>(sData->format_data->uv_p), sData->total_points);
  MutableSpan<blood::Rgba> image(reinterpret_cast<blood::Rgba *>(ibuf->float_data_for_write()),
                                 int64_t(ibuf->x) * ibuf->y);
  blood::parallel(sData->total_points, 10000, 4096, [&](const IndexRange range) {
    const Span<blood::UvPoint> uv = uv_points.slice(range);
    switch (surface->type) {
      case MOD_DPAINT_SURFACE_T_PAINT:
        if (output_layer == 0) {
          bld_dynamicpaint_image_paint(
              &settings, PTR_SIZE(uv), PTR_SIZE(points.paint.slice(range)), PTR_SIZE(image));
        }
        else if (output_layer == 1) {
          bld_dynamicpaint_image_wetness(
              PTR_SIZE(uv), PTR_SIZE(points.paint.slice(range)), PTR_SIZE(image));
        }
        break;
      case MOD_DPAINT_SURFACE_T_DISPLACE:
        if (output_layer == 0) {
          bld_dynamicpaint_image_displace(
              &settings, PTR_SIZE(uv), PTR_SIZE(points.values.slice(range)), PTR_SIZE(image));
        }
        break;
      case MOD_DPAINT_SURFACE_T_WAVE:
        if (output_layer == 0) {
          bld_dynamicpaint_image_waves(
              &settings, PTR_SIZE(uv), PTR_SIZE(points.waves.slice(range)), PTR_SIZE(image));
        }
        break;
      default:
        BLI_assert(0);
        break;
    }
  });

  /* Set output format, PNG in case EXR isn't supported. */
  if (format == R_IMF_IMTYPE_OPENEXR) { /* OpenEXR 32-bit float */
    ibuf->ftype = IMB_FTYPE_OPENEXR;
    ibuf->foptions.flag = R_IMF_EXR_CODEC_ZIP;
  }
  else {
    ibuf->ftype = IMB_FTYPE_PNG;
  }

  /* Save image */
  IMB_save_image(ibuf, output_file, ImBufFlags::FloatData);
  IMB_freeImBuf(ibuf);
}

/** \} */

/***************************** Brush Painting Calls ******************************/

/** What Blood calls to search in trees and to read color ramps. */
namespace blood {

/* The generated header does not have the types that only callbacks use. These match the ones in
 * `dynamicpaint_brush.blood`. */

struct Hit {
  V3 at;
  float distance;
  int index;
};

struct Ray {
  V3 origin;
  V3 direction;
  float length;
};

using Near = KDTree<float3>::Nearest;
static_assert(sizeof(Near) == 8 && offsetof(Near, index) == 0 && offsetof(Near, distance_sq) == 4);

static bool cast_ray(const bke::bvh::Tree *tree,
                     const Ray *ray,
                     Hit *r_hit)
{
  const std::optional<bke::bvh::RayHit> hit = tree->ray_intersect(
      bke::bvh::Ray(float3(&ray->origin.x), float3(&ray->direction.x), ray->length));
  if (!hit) {
    return false;
  }
  r_hit->at = vec3(hit->normal);
  r_hit->distance = hit->distance;
  r_hit->index = hit->index;
  return true;
}

static bool closest_point(const bke::bvh::Tree *tree,
                          const V3 *co,
                          const float radius,
                          Hit *r_hit)
{
  const std::optional<bke::bvh::ClosestPointResult> nearest = tree->closest_point(float3(&co->x),
                                                                                  radius);
  if (!nearest) {
    return false;
  }
  r_hit->at = vec3(nearest->position);
  r_hit->index = int(nearest->index);
  return true;
}

/** Every task has its own, because of the vector. */
struct ParticleSearch {
  const KDTree<float3> &tree;
  Vector<KDTree<float3>::Nearest> found;
};

static void nearest_particle(ParticleSearch *search,
                             const V3 *co,
                             Near *r_near)
{
  r_near->index = search->tree.find_nearest(
      float3(&co->x), std::numeric_limits<float>::max(), &r_near->distance_sq);
}

static uint64_t particles_in_radius(ParticleSearch *search,
                                    const V3 *co,
                                    const float radius,
                                    uint64_t *r_first)
{
  search->found.clear();
  search->tree.find_in_radius(float3(&co->x), radius, search->found);
  *r_first = address(search->found.data());
  return search->found.size();
}

static bool evaluate_ramp(const ColorBand *ramp, const float at, Rgba *r_color)
{
  return BKE_colorband_evaluate(ramp, at, &r_color->rgb.x);
}

static Finders finders(const void *tree)
{
  Finders f = {};
  f.tree = address(tree);
  f.cast = address(cast_ray);
  f.closest = address(closest_point);
  f.nearest = address(nearest_particle);
  f.in_radius = address(particles_in_radius);
  f.ramp = address(evaluate_ramp);
  return f;
}

/** The samples of the points, for this frame. */
struct Samples {
  Span<int> s_pos;
  Span<int> s_num;
  Span<V3> coords;
  Span<blender_dynamicpaint_PointNormal> normals;
  Span<V3> velocity;
  MutableSpan<Arrow> flow;

  Samples(DynamicPaintSurface &surface)
  {
    const PaintBakeData &bake = *surface.data->bData;
    const int64_t num = surface.data->total_points;
    s_pos = {bake.s_pos, num};
    s_num = {bake.s_num, num};
    coords = {as<const V3>(bake.realCoord), surface_totalSamples(&surface)};
    normals = {as<const blender_dynamicpaint_PointNormal>(bake.bNormal), num};
    velocity = span_or_empty(as<V3>(bake.velocity), num);
    flow = span_or_empty(reinterpret_cast<Arrow *>(bake.brush_velocity), num);
  }
};

/** Calls `fn` with the points in each grid cell that the brush can reach. */
static void foreach_point_in_reach(const DynamicPaintVolumeGrid &grid,
                                   const int collision,
                                   const Bounds &brush,
                                   const float dist,
                                   const FunctionRef<void(Span<int> points)> fn)
{
  const int64_t cells_num = int64_t(grid.dim[0]) * grid.dim[1] * grid.dim[2];
  Array<int> cells(cells_num);
  const int found = bld_dynamicpaint_cells_in_reach(collision,
                                                    as<const Bounds>(&grid.grid_bounds),
                                                    as<const Bounds>(grid.bounds),
                                                    cells_num,
                                                    grid.s_num,
                                                    cells_num,
                                                    &brush,
                                                    dist,
                                                    PTR_SIZE(cells));
  for (const int cell : cells.as_span().take_front(found)) {
    const Span<int> points(grid.t_index + grid.s_pos[cell], grid.s_num[cell]);
    parallel(points.size(), 250, 64, [&](const IndexRange range) { fn(points.slice(range)); });
  }
}
}  // namespace blood

static void dynamicPaint_brushMeshCalculateVelocity(Depsgraph *depsgraph,
                                                    Scene *scene,
                                                    Object *ob,
                                                    DynamicPaintBrushSettings *brush,
                                                    Vec3f **brushVel,
                                                    float timescale)
{
  float prev_obmat[4][4];
  Mesh *mesh_p, *mesh_c;
  int numOfVerts_p, numOfVerts_c;

  float cur_sfra = scene->r.subframe;
  int cur_fra = scene->r.cfra;
  float prev_sfra = cur_sfra - timescale;
  int prev_fra = cur_fra;

  if (prev_sfra < 0.0f) {
    prev_sfra += 1.0f;
    prev_fra = cur_fra - 1;
  }

  /* previous frame mesh */
  scene->r.cfra = prev_fra;
  scene->r.subframe = prev_sfra;

  BKE_object_modifier_update_subframe(depsgraph,
                                      scene,
                                      ob,
                                      true,
                                      SUBFRAME_RECURSION,
                                      BKE_scene_ctime_get(scene),
                                      eModifierType_DynamicPaint);

  {
    auto *runtime_data = static_cast<DynamicPaintRuntime *>(brush->pmd->modifier.runtime);
    if (!runtime_data) {
      return;
    }
    std::lock_guard lock(runtime_data->brush_mutex);
    mesh_p = BKE_mesh_copy_for_eval(*runtime_data->brush_mesh);
  }
  numOfVerts_p = mesh_p->verts_num;

  Span<blood::V3> positions_p = mesh_p->vert_positions().cast<blood::V3>();
  copy_m4_m4(prev_obmat, ob->object_to_world().ptr());

  /* current frame mesh */
  scene->r.cfra = cur_fra;
  scene->r.subframe = cur_sfra;

  BKE_object_modifier_update_subframe(depsgraph,
                                      scene,
                                      ob,
                                      true,
                                      SUBFRAME_RECURSION,
                                      BKE_scene_ctime_get(scene),
                                      eModifierType_DynamicPaint);
  auto *runtime_data = static_cast<DynamicPaintRuntime *>(brush->pmd->modifier.runtime);
  if (!runtime_data) {
    return;
  }
  std::lock_guard lock(runtime_data->brush_mutex);
  mesh_c = runtime_data->brush_mesh;

  numOfVerts_c = mesh_c->verts_num;
  const Span<blood::V3> positions_c = mesh_c->vert_positions().cast<blood::V3>();

  (*brushVel) = MEM_new_array_uninitialized<Vec3f>(size_t(numOfVerts_c),
                                                   "Dynamic Paint brush velocity");
  if (!(*brushVel)) {
    return;
  }

  /* If mesh is constructive -> num of verts has changed,
   * only use current frame evaluated-mesh. */
  if (numOfVerts_p != numOfVerts_c) {
    positions_p = positions_c;
  }

  /* calculate speed */
  MutableSpan<blood::V3> velocity(blood::as<blood::V3>(*brushVel), numOfVerts_c);
  blood::parallel(numOfVerts_c, 10000, 4096, [&](const IndexRange range) {
    bld_dynamicpaint_brush_velocity(
        reinterpret_cast<const blender_dynamicpaint_M4 *>(prev_obmat),
        reinterpret_cast<const blender_dynamicpaint_M4 *>(ob->object_to_world().ptr()),
        PTR_SIZE(positions_p),
        PTR_SIZE(positions_c),
        range.start(),
        timescale,
        PTR_SIZE(velocity.slice(range)));
  });

  BKE_id_free(nullptr, mesh_p);
}

/* calculate velocity for object center point */
static void dynamicPaint_brushObjectCalculateVelocity(
    Depsgraph *depsgraph, Scene *scene, Object *ob, Vec3f *brushVel, float timescale)
{
  float prev_obmat[4][4];
  float cur_loc[3] = {0.0f}, prev_loc[3] = {0.0f};

  float cur_sfra = scene->r.subframe;
  int cur_fra = scene->r.cfra;
  float prev_sfra = cur_sfra - timescale;
  int prev_fra = cur_fra;

  if (prev_sfra < 0.0f) {
    prev_sfra += 1.0f;
    prev_fra = cur_fra - 1;
  }

  /* previous frame mesh */
  scene->r.cfra = prev_fra;
  scene->r.subframe = prev_sfra;
  BKE_object_modifier_update_subframe(depsgraph,
                                      scene,
                                      ob,
                                      false,
                                      SUBFRAME_RECURSION,
                                      BKE_scene_ctime_get(scene),
                                      eModifierType_DynamicPaint);
  copy_m4_m4(prev_obmat, ob->object_to_world().ptr());

  /* current frame mesh */
  scene->r.cfra = cur_fra;
  scene->r.subframe = cur_sfra;
  BKE_object_modifier_update_subframe(depsgraph,
                                      scene,
                                      ob,
                                      false,
                                      SUBFRAME_RECURSION,
                                      BKE_scene_ctime_get(scene),
                                      eModifierType_DynamicPaint);

  /* calculate speed */
  mul_m4_v3(prev_obmat, prev_loc);
  mul_m4_v3(ob->object_to_world().ptr(), cur_loc);

  sub_v3_v3v3(brushVel->v, cur_loc, prev_loc);
  mul_v3_fl(brushVel->v, 1.0f / timescale);
}

static bool dynamicPaint_paintMesh(Depsgraph *depsgraph,
                                   DynamicPaintSurface *surface,
                                   DynamicPaintBrushSettings *brush,
                                   Object *brushOb,
                                   Scene *scene,
                                   float timescale)
{
  PaintSurfaceData *sData = surface->data;
  PaintBakeData *bData = sData->bData;
  Mesh *mesh = nullptr;
  Vec3f *brushVelocity = nullptr;

  if (brush->flags & MOD_DPAINT_USES_VELOCITY) {
    dynamicPaint_brushMeshCalculateVelocity(
        depsgraph, scene, brushOb, brush, &brushVelocity, timescale);
  }

  auto *runtime_data = static_cast<DynamicPaintRuntime *>(brush->pmd->modifier.runtime);
  if (!runtime_data) {
    return false;
  }
  std::lock_guard lock(runtime_data->brush_mutex);
  const Mesh *brush_mesh = runtime_data->brush_mesh;
  if (brush_mesh == nullptr) {
    return false;
  }

  {
    const float brush_radius = brush->paint_distance * surface->radius_scale;
    DynamicPaintVolumeGrid *grid = bData->grid;

    mesh = BKE_mesh_copy_for_eval(*brush_mesh);
    MutableSpan<blood::V3> positions = mesh->vert_positions_for_write().cast<blood::V3>();
    const Span<int> corner_verts = mesh->corner_verts();
    const Span<blood::Tri> corner_tris = mesh->corner_tris().cast<blood::Tri>();
    /* for proximity project calculate average normal */
    const bool use_normal = brush->flags & MOD_DPAINT_PROX_PROJECT &&
                            brush->collision != MOD_DPAINT_COL_VOLUME;
    const Span<blood::V3> vert_normals = use_normal ? mesh->vert_normals().cast<blood::V3>() :
                                                      Span<blood::V3>();

    /* Transform collider vertices to global space
     * (Faster than transforming per surface point
     * coordinates and normals to object space) */
    blender_dynamicpaint_Painting painting = {};
    painting.timescale = timescale;
    painting.radius = brush_radius;
    blood::Bounds mesh_bb = {};
    bld_dynamicpaint_place_brush(
        reinterpret_cast<const blender_dynamicpaint_M4 *>(brushOb->object_to_world().ptr()),
        PTR_SIZE(vert_normals),
        PTR_SIZE(positions),
        &mesh_bb,
        &painting.direction);

    mesh->tag_positions_changed();

    /* Build a bvh tree from transformed vertices, but only if it is needed. */
    if (grid && mesh->faces_num != 0) {
      const blood::Settings settings = blood::settings(*surface);
      const blood::Brush brush_settings = blood::settings(*brush);
      const blood::Samples samples(*surface);
      const blood::Points points(*surface);
      const Span<blood::V3> velocity = blood::span_or_empty(blood::as<blood::V3>(brushVelocity),
                                                            positions.size());
      blood::foreach_point_in_reach(
          *grid, brush->collision, mesh_bb, brush_radius, [&](const Span<int> ids) {
            const blood::Finders finders = blood::finders(&mesh->bvh_tris());
            bld_dynamicpaint_paint_mesh(PTR_SIZE(ids),
                                        &settings,
                                        &brush_settings,
                                        &painting,
                                        &finders,
                                        PTR_SIZE(positions),
                                        PTR_SIZE(corner_verts),
                                        PTR_SIZE(corner_tris),
                                        PTR_SIZE(velocity),
                                        PTR_SIZE(samples.s_pos),
                                        PTR_SIZE(samples.s_num),
                                        PTR_SIZE(samples.coords),
                                        PTR_SIZE(samples.normals),
                                        PTR_SIZE(samples.velocity),
                                        PTR_SIZE(points.paint),
                                        PTR_SIZE(points.values),
                                        PTR_SIZE(points.waves),
                                        PTR_SIZE(samples.flow));
          });
    }
    BKE_id_free(nullptr, mesh);
  }

  /* free brush velocity data */
  if (brushVelocity) {
    MEM_delete(brushVelocity);
  }

  return true;
}

/*
 * Paint a particle system to the surface
 */
static bool dynamicPaint_paintParticles(DynamicPaintSurface *surface,
                                        ParticleSystem *psys,
                                        DynamicPaintBrushSettings *brush,
                                        float timescale)
{
  ParticleSettings *part = psys->part;
  PaintSurfaceData *sData = surface->data;
  PaintBakeData *bData = sData->bData;
  DynamicPaintVolumeGrid *grid = bData->grid;

  const float solidradius = surface->radius_scale * ((brush->flags & MOD_DPAINT_PART_RAD) ?
                                                         part->size :
                                                         brush->particle_radius);
  const float smooth = brush->particle_smooth * surface->radius_scale;
  const float range = solidradius + smooth;

  /* There is no grid when the canvas has no size. */
  if (psys->totpart < 1 || !grid) {
    return true;
  }

  /* The valid particles, indexed by particle. */
  Array<blender_dynamicpaint_Particle> particles(psys->totpart);
  Array<float3> positions(psys->totpart);
  for (const int64_t i : particles.index_range()) {
    const ParticleData &pa = psys->particles[i];
    blender_dynamicpaint_Particle &particle = particles[i];
    particle = {};
    particle.co = blood::vec3(pa.state.co);
    particle.velocity = blood::vec3(pa.state.vel);
    particle.size = pa.size;
    particle.active = !((pa.alive == PARS_UNBORN && (part->flag & PART_UNBORN) == 0) ||
                        (pa.alive == PARS_DEAD && (part->flag & PART_DIED) == 0) ||
                        (pa.flag & PARS_UNEXIST));
    positions[i] = pa.state.co;
  }

  /* make sure particles are close enough to canvas */
  Array<int> particle_indices(psys->totpart);
  blood::Bounds part_bb = {};
  int invalid_particles = 0;
  const int particles_num = bld_dynamicpaint_gather_particles(
      PTR_SIZE(particles),
      blood::as<const blood::Bounds>(&grid->grid_bounds),
      range,
      PTR_SIZE(particle_indices),
      &part_bb,
      &invalid_particles);
  if (invalid_particles) {
    CLOG_WARN(&LOG, "Invalid particle(s) found!");
  }

  /* If no suitable particles were found, exit */
  if (particles_num < 1) {
    return true;
  }

  const KDTree<float3> tree(positions, particle_indices.as_span().take_front(particles_num));

  blender_dynamicpaint_Spray spray = {};
  spray.timescale = timescale;
  spray.radius = solidradius;
  spray.smooth = smooth;
  spray.timestep = 0.04f * part->timetweak;
  spray.random_size = part->randsize > 0.0f;
  const blood::Settings settings = blood::settings(*surface);
  const blood::Brush brush_settings = blood::settings(*brush);
  const blood::Samples samples(*surface);
  const blood::Points points(*surface);
  /* only continue if particle bb is close enough to canvas bb */
  blood::foreach_point_in_reach(
      *grid, MOD_DPAINT_COL_DIST, part_bb, range, [&](const Span<int> ids) {
        blood::ParticleSearch search{tree, {}};
        const blood::Finders finders = blood::finders(&search);
        bld_dynamicpaint_paint_particles(PTR_SIZE(ids),
                                         &settings,
                                         &brush_settings,
                                         &spray,
                                         &finders,
                                         PTR_SIZE(particles),
                                         PTR_SIZE(samples.s_pos),
                                         PTR_SIZE(samples.coords),
                                         PTR_SIZE(samples.normals),
                                         PTR_SIZE(samples.velocity),
                                         PTR_SIZE(points.paint),
                                         PTR_SIZE(points.values),
                                         PTR_SIZE(points.waves),
                                         PTR_SIZE(samples.flow));
      });

  return true;
}

/* paint a single point of defined proximity radius to the surface */
static bool dynamicPaint_paintSinglePoint(
    Depsgraph *depsgraph,
    DynamicPaintSurface *surface,
    const float *pointCoord,
    DynamicPaintBrushSettings *brush,
    Object *brushOb,
    Scene *scene,
    float timescale)
{
  PaintSurfaceData *sData = surface->data;
  float brush_radius = brush->paint_distance * surface->radius_scale;
  Vec3f brushVel = {};

  if (brush->flags & MOD_DPAINT_USES_VELOCITY) {
    dynamicPaint_brushObjectCalculateVelocity(depsgraph, scene, brushOb, &brushVel, timescale);
  }

  auto *runtime_data = static_cast<DynamicPaintRuntime *>(brush->pmd->modifier.runtime);
  std::lock_guard lock(runtime_data->brush_mutex);

  /*
   * Loop through every surface point
   */
  blender_dynamicpaint_Painting painting = {};
  painting.timescale = timescale;
  painting.radius = brush_radius;
  painting.direction = blood::vec3(brushVel.v);
  const blood::V3 center = blood::vec3(pointCoord);
  const blood::Settings settings = blood::settings(*surface);
  const blood::Brush brush_settings = blood::settings(*brush);
  const blood::Finders finders = blood::finders(nullptr);
  const blood::Samples samples(*surface);
  const blood::Points points(*surface);
  blood::parallel(sData->total_points, 1000, 1024, [&](const IndexRange range) {
    bld_dynamicpaint_paint_near(range.start(),
                                range.one_after_last(),
                                &settings,
                                &brush_settings,
                                &painting,
                                &center,
                                &finders,
                                PTR_SIZE(samples.s_pos),
                                PTR_SIZE(samples.coords),
                                PTR_SIZE(samples.normals),
                                PTR_SIZE(samples.velocity),
                                PTR_SIZE(points.paint),
                                PTR_SIZE(points.values),
                                PTR_SIZE(points.waves),
                                PTR_SIZE(samples.flow));
  });

  return true;
}

/***************************** Dynamic Paint Step / Baking ******************************/

/*
 * Calculate current frame distances and directions for adjacency data
 */

static void dynamicPaint_prepareAdjacencyData(DynamicPaintSurface *surface, const bool force_init)
{
  PaintSurfaceData *sData = surface->data;
  PaintBakeData *bData = sData->bData;
  BakeAdjPoint *bNeighs;
  PaintAdjData *adj_data = sData->adj_data;

  if ((!surface_usesAdjDistance(surface) && !force_init) || !sData->adj_data) {
    return;
  }

  if (bData->bNeighs) {
    MEM_delete(bData->bNeighs);
  }
  bNeighs = bData->bNeighs = MEM_new_array_uninitialized<BakeAdjPoint>(
      size_t(sData->adj_data->total_targets), "PaintEffectBake");
  if (!bNeighs) {
    return;
  }

  const blood::Neighbors neighbors(*sData);
  const blood::Samples samples(*surface);
  blood::parallel(sData->total_points, 1000, 1024, [&](const IndexRange range) {
    bld_dynamicpaint_measure_neighbors(range.start(),
                                       range.one_after_last(),
                                       ADJACENCY(neighbors),
                                       PTR_SIZE(samples.s_pos),
                                       PTR_SIZE(samples.coords),
                                       blood::as<blood::Neighbor>(bNeighs),
                                       adj_data->total_targets);
  });

  /* calculate average values (single thread). */
  bData->average_dist = bld_dynamicpaint_total_distance(
      PTR_SIZE(neighbors.index), PTR_SIZE(neighbors.num), PTR_SIZE(neighbors.places));
  bData->average_dist /= adj_data->total_targets;
}

static void dynamicPaint_doSmudge(DynamicPaintSurface *surface,
                                  DynamicPaintBrushSettings *brush,
                                  float timescale)
{
  PaintSurfaceData *sData = surface->data;
  PaintBakeData *bData = sData->bData;

  if (!sData->adj_data) {
    return;
  }

  const blood::Neighbors neighbors(*sData);
  const blood::Samples samples(*surface);
  bld_dynamicpaint_smudge(ADJACENCY(neighbors),
                          PTR_SIZE(neighbors.flags),
                          PTR_SIZE(neighbors.places),
                          PTR_SIZE(samples.flow),
                          bData->average_dist,
                          brush->smudge_strength,
                          timescale,
                          PTR_SIZE(blood::Points(*surface).paint));
}

/** Locks for `bld_dynamicpaint_drip`, one bit for each point. */
static void lock_point(uint8_t *locks, const uint64_t point)
{
  /* Sort of spin-lock, but only for given point.
   * Since the odds a same point is modified at the same time by several threads is very low,
   * this is much more efficient than a global spin lock. */
  const uint8_t bit = 1 << (point & 7);
  while (std::atomic_ref(locks[point / 8]).fetch_or(bit) & bit) {
    /* pass */
  }
}

static void unlock_point(uint8_t *locks, const uint64_t point)
{
  const uint8_t bit = 1 << (point & 7);
  std::atomic_ref(locks[point / 8]).fetch_and(uint8_t(~bit));
}

/*
 * Prepare data required by effects for current frame.
 * Returns number of steps required
 */
static int dynamicPaint_prepareEffectStep(Depsgraph *depsgraph,
                                          DynamicPaintSurface *surface,
                                          Scene *scene,
                                          Object *ob,
                                          float **force,
                                          float timescale)
{
  float shrink_speed = 0.0f, spread_speed = 0.0f;
  PaintSurfaceData *sData = surface->data;
  PaintBakeData *bData = sData->bData;

  /* Init force data if required */
  if (surface->effect & MOD_DPAINT_EFFECT_DO_DRIP) {
    ListBaseT<EffectorCache> *effectors = BKE_effectors_create(
        depsgraph, ob, nullptr, surface->effector_weights, false);

    /* allocate memory for force data (dir vector + strength) */
    *force = MEM_new_array_uninitialized<float>(4 * size_t(sData->total_points),
                                                "PaintEffectForces");

    if (*force) {
      blood::Arrow *arrows = reinterpret_cast<blood::Arrow *>(*force);
      const blood::Settings settings = blood::settings(*surface);
      const blood::Samples samples(*surface);
      const Span<blood::V3> prev_velocity = blood::span_or_empty(
          blood::as<blood::V3>(bData->prev_velocity), sData->total_points);
      blender_dynamicpaint_Drip drip = {};
      drip.gravity = blood::vec3(scene->physics_settings.gravity);
      /* also divide by 10 to about match default gravity
       * with default force strength (1.0). */
      drip.gravity_scale = surface->effector_weights->global_gravity *
                           surface->effector_weights->weight[0] / 10.0f;
      drip.has_gravity = scene->physics_settings.flag & PHYS_GLOBAL_GRAVITY;

      blood::parallel(sData->total_points, 1000, 256, [&](const IndexRange range) {
        for (const int64_t i : range) {
          /* apply force fields */
          float forc[3] = {0};
          if (effectors) {
            float vel[3] = {0};
            EffectedPoint epoint;
            pd_point_from_loc(
                scene, bData->realCoord[bData->s_pos[i]].v, vel, int(i), &epoint);
            epoint.vel_to_sec = 1.0f;
            BKE_effectors_apply(
                effectors, nullptr, surface->effector_weights, &epoint, forc, nullptr, nullptr);
          }
          arrows[i] = {blood::vec3(forc), 0.0f};
        }
        const auto part = [&](const Span<blood::V3> all) {
          return all.is_empty() ? all : all.slice(range);
        };
        bld_dynamicpaint_add_forces(&settings,
                                    &drip,
                                    PTR_SIZE(part(samples.velocity)),
                                    PTR_SIZE(part(prev_velocity)),
                                    arrows + range.start(),
                                    range.size());
      });
    }
    BKE_effectors_free(effectors);
  }

  /* Get number of required steps using average point distance
   * so that just a few ultra close pixels won't increase sub-steps to max. */

  /* Adjust number of required sub-step by fastest active effect. */
  if (surface->effect & MOD_DPAINT_EFFECT_DO_SPREAD) {
    spread_speed = surface->spread_speed;
  }
  if (surface->effect & MOD_DPAINT_EFFECT_DO_SHRINK) {
    shrink_speed = surface->shrink_speed;
  }

  const Span<blood::Arrow> forces = blood::span_or_empty(reinterpret_cast<blood::Arrow *>(*force),
                                                         sData->total_points);
  return bld_dynamicpaint_effect_steps(PTR_SIZE(forces),
                                       spread_speed,
                                       shrink_speed,
                                       bData->average_dist,
                                       getSurfaceDimension(sData),
                                       timescale);
}

/**
 * Processes active effect step.
 */
static void dynamicPaint_doEffectStep(
    DynamicPaintSurface *surface,
    /* Cannot be const, because it is assigned to non-const variable.
     * NOLINTNEXTLINE: readability-non-const-parameter. */
    float *force,
    PaintPoint *prevPoint,
    float timescale,
    float steps)
{
  PaintSurfaceData *sData = surface->data;

  const float distance_scale = getSurfaceDimension(sData) / CANVAS_REL_SIZE;
  timescale /= steps;

  if (!sData->adj_data) {
    return;
  }

  const blood::Neighbors neighbors(*sData);
  MutableSpan<blood::Paint> points = blood::Points(*surface).paint;
  const Span<blood::Paint> prev_points(blood::as<blood::Paint>(prevPoint), points.size());

  /*
   * Spread Effect
   */
  if (surface->effect & MOD_DPAINT_EFFECT_DO_SPREAD) {
    const float eff_scale = distance_scale * EFF_MOVEMENT_PER_FRAME * surface->spread_speed *
                            timescale;

    /* Copy current surface to the previous points array to read unmodified values */
    memcpy(prevPoint, sData->type_data, sData->total_points * sizeof(PaintPoint));

    blood::parallel(points.size(), 1000, 512, [&](const IndexRange range) {
      bld_dynamicpaint_spread(range.start(),
                              range.one_after_last(),
                              ADJACENCY(neighbors),
                              PTR_SIZE(neighbors.flags),
                              PTR_SIZE(neighbors.places),
                              PTR_SIZE(prev_points),
                              eff_scale,
                              surface->color_spread_speed,
                              PTR_SIZE(points));
    });
  }

  /*
   * Shrink Effect
   */
  if (surface->effect & MOD_DPAINT_EFFECT_DO_SHRINK) {
    const float eff_scale = distance_scale * EFF_MOVEMENT_PER_FRAME * surface->shrink_speed *
                            timescale;

    /* Copy current surface to the previous points array to read unmodified values */
    memcpy(prevPoint, sData->type_data, sData->total_points * sizeof(PaintPoint));

    blood::parallel(points.size(), 1000, 512, [&](const IndexRange range) {
      bld_dynamicpaint_shrink(range.start(),
                              range.one_after_last(),
                              ADJACENCY(neighbors),
                              PTR_SIZE(neighbors.flags),
                              PTR_SIZE(neighbors.places),
                              PTR_SIZE(prev_points),
                              eff_scale,
                              PTR_SIZE(points));
    });
  }

  /*
   * Drip Effect
   */
  if (surface->effect & MOD_DPAINT_EFFECT_DO_DRIP && force) {
    const float eff_scale = distance_scale * EFF_MOVEMENT_PER_FRAME * timescale / 2.0f;

    /* Same as #BLI_bitmask, but handled atomically as 'ePoint' locks. */
    const size_t point_locks_size = (sData->total_points / 8) + 1;
    uint8_t *point_locks = MEM_new_array_zeroed<uint8_t>(point_locks_size, __func__);

    /* Copy current surface to the previous points array to read unmodified values */
    memcpy(prevPoint, sData->type_data, sData->total_points * sizeof(PaintPoint));

    const Span<blood::Arrow> forces(reinterpret_cast<const blood::Arrow *>(force), points.size());
    blender_dynamicpaint_LockFns locks = {};
    locks.lock = blood::address(lock_point);
    locks.unlock = blood::address(unlock_point);
    locks.locks = blood::address(point_locks);
    blood::parallel(points.size(), 1000, 256, [&](const IndexRange range) {
      bld_dynamicpaint_drip(range.start(),
                            range.one_after_last(),
                            ADJACENCY(neighbors),
                            PTR_SIZE(neighbors.flags),
                            PTR_SIZE(neighbors.places),
                            PTR_SIZE(prev_points),
                            PTR_SIZE(forces),
                            eff_scale,
                            &locks,
                            points.data());
    });

    MEM_delete(point_locks);
  }
}

static void dynamicPaint_doBorderStep(DynamicPaintSurface *surface)
{
  PaintSurfaceData *sData = surface->data;

  if (!sData->adj_data || !sData->adj_data->border) {
    return;
  }

  /* Don't use prevPoint, relying on the condition that neighbors are never border pixels. */
  const Span<int> border(sData->adj_data->border, sData->adj_data->total_border);
  const blood::Neighbors neighbors(*sData);
  MutableSpan<blood::Paint> points = blood::Points(*surface).paint;
  blood::parallel(border.size(), 1000, 512, [&](const IndexRange range) {
    bld_dynamicpaint_fill_border(
        PTR_SIZE(border.slice(range)), ADJACENCY(neighbors), PTR_SIZE(points));
  });
}

static void dynamicPaint_doWaveStep(DynamicPaintSurface *surface, float timescale)
{
  PaintSurfaceData *sData = surface->data;
  int steps, ss;
  float dt, min_dist, damp_factor;
  const float wave_speed = surface->wave_speed;
  const float wave_max_slope = (surface->wave_smoothness >= 0.01f) ?
                                   (0.5f / surface->wave_smoothness) :
                                   0.0f;
  const float canvas_size = getSurfaceDimension(sData);
  const float wave_scale = CANVAS_REL_SIZE / canvas_size;

  /* allocate memory */
  PaintWavePoint *prevPoint = MEM_new_array_uninitialized<PaintWavePoint>(
      size_t(sData->total_points), __func__);
  if (!prevPoint) {
    return;
  }

  /* calculate average neigh distance (single thread) */
  const blood::Neighbors neighbors(*sData);
  double average_dist = bld_dynamicpaint_total_distance(
      PTR_SIZE(neighbors.index), PTR_SIZE(neighbors.num), PTR_SIZE(neighbors.places));
  average_dist *= double(wave_scale) / sData->adj_data->total_targets;

  /* determine number of required steps */
  steps = int(ceil(double(WAVE_TIME_FAC * timescale * surface->wave_timescale) /
                   (average_dist / double(wave_speed) / 3)));
  CLAMP(steps, 1, 20);
  timescale /= steps;

  /* apply simulation values for final timescale */
  dt = WAVE_TIME_FAC * timescale * surface->wave_timescale;
  min_dist = wave_speed * dt * 1.5f;
  damp_factor = pow((1.0f - surface->wave_damping), timescale * surface->wave_timescale);

  const blood::Settings settings = blood::settings(*surface);
  MutableSpan<blood::Wave> points = blood::Points(*surface).waves;
  const Span<blood::Wave> prev_points(blood::as<blood::Wave>(prevPoint), points.size());
  blender_dynamicpaint_Wave wave = {};
  wave.speed = wave_speed;
  wave.scale = wave_scale;
  wave.max_slope = wave_max_slope;
  wave.dt = dt;
  wave.min_dist = min_dist;
  wave.damping = damp_factor;

  for (ss = 0; ss < steps; ss++) {
    /* copy previous frame data */
    memcpy(prevPoint, sData->type_data, sData->total_points * sizeof(PaintWavePoint));

    wave.last = (ss == steps - 1);
    blood::parallel(points.size(), 1000, 1024, [&](const IndexRange range) {
      bld_dynamicpaint_wave_step(range.start(),
                                 range.one_after_last(),
                                 &settings,
                                 &wave,
                                 ADJACENCY(neighbors),
                                 PTR_SIZE(neighbors.flags),
                                 PTR_SIZE(neighbors.places),
                                 PTR_SIZE(prev_points),
                                 PTR_SIZE(points));
    });
  }

  MEM_delete(prevPoint);
}

/* Do dissolve and fading effects */
static bool dynamic_paint_surface_needs_dry_dissolve(DynamicPaintSurface *surface)
{
  return (((surface->type == MOD_DPAINT_SURFACE_T_PAINT) &&
           (surface->flags & (MOD_DPAINT_USE_DRYING | MOD_DPAINT_DISSOLVE))) ||
          (ELEM(surface->type, MOD_DPAINT_SURFACE_T_DISPLACE, MOD_DPAINT_SURFACE_T_WEIGHT) &&
           (surface->flags & MOD_DPAINT_DISSOLVE)));
}

static bool dynamicPaint_surfaceHasMoved(DynamicPaintSurface *surface, Object *ob)
{
  PaintSurfaceData *sData = surface->data;
  PaintBakeData *bData = sData->bData;
  Mesh *mesh = dynamicPaint_canvas_mesh_get(surface->canvas);
  const Span<float3> positions = mesh->vert_positions();

  if (!bData->prev_positions) {
    return true;
  }

  return bld_dynamicpaint_has_moved(
      reinterpret_cast<const blender_dynamicpaint_M4 *>(bData->prev_obmat),
      reinterpret_cast<const blender_dynamicpaint_M4 *>(ob->object_to_world().ptr()),
      reinterpret_cast<const blood::V3 *>(bData->prev_positions),
      positions.size(),
      blood::as<const blood::V3>(positions.data()),
      positions.size());
}

static bool dynamicPaint_generateBakeData(DynamicPaintSurface *surface,
                                          Depsgraph *depsgraph,
                                          Object *ob)
{
  PaintSurfaceData *sData = surface->data;
  PaintBakeData *bData = sData->bData;
  Mesh *mesh = dynamicPaint_canvas_mesh_get(surface->canvas);
  bool new_bdata = false;
  const bool do_velocity_data = ((surface->effect & MOD_DPAINT_EFFECT_DO_DRIP) ||
                                 (surface_getBrushFlags(surface, depsgraph) &
                                  BRUSH_USES_VELOCITY));
  const bool do_accel_data = (surface->effect & MOD_DPAINT_EFFECT_DO_DRIP) != 0;

  int canvasNumOfVerts = mesh->verts_num;
  const Span<float3> positions = mesh->vert_positions();
  Vec3f *canvas_verts;

  if (bData) {
    const bool surface_moved = dynamicPaint_surfaceHasMoved(surface, ob);

    /* Get previous speed for acceleration. */
    if (do_accel_data && bData->prev_velocity && bData->velocity) {
      memcpy(bData->prev_velocity, bData->velocity, sData->total_points * sizeof(Vec3f));
    }

    /* reset speed vectors */
    if (do_velocity_data && bData->velocity && (bData->clear || !surface_moved)) {
      memset(bData->velocity, 0, sData->total_points * sizeof(Vec3f));
    }

    /* if previous data exists and mesh hasn't moved, no need to recalc */
    if (!surface_moved) {
      return true;
    }
  }

  canvas_verts = MEM_new_array_uninitialized<Vec3f>(size_t(canvasNumOfVerts),
                                                    "Dynamic Paint transformed canvas verts");
  if (!canvas_verts) {
    return false;
  }

  /* allocate memory if required */
  if (!bData) {
    sData->bData = bData = MEM_new_zeroed<PaintBakeData>("Dynamic Paint bake data");
    if (!bData) {
      if (canvas_verts) {
        MEM_delete(canvas_verts);
      }
      return false;
    }

    /* Init bdata */
    bData->bNormal = MEM_new_array_uninitialized<PaintBakeNormal>(size_t(sData->total_points),
                                                                  "Dynamic Paint step data");
    bData->s_pos = MEM_new_array_uninitialized<int>(size_t(sData->total_points),
                                                    "Dynamic Paint bData s_pos");
    bData->s_num = MEM_new_array_uninitialized<int>(size_t(sData->total_points),
                                                    "Dynamic Paint bData s_num");
    bData->realCoord = MEM_new_array_uninitialized<Vec3f>(size_t(surface_totalSamples(surface)),
                                                          "Dynamic Paint point coords");
    bData->prev_positions = MEM_new_array_uninitialized<float[3]>(
        size_t(canvasNumOfVerts), "Dynamic Paint bData prev_positions");

    /* if any allocation failed, free everything */
    if (!bData->bNormal || !bData->s_pos || !bData->s_num || !bData->realCoord || !canvas_verts) {
      if (bData->bNormal) {
        MEM_delete(bData->bNormal);
      }
      if (bData->s_pos) {
        MEM_delete(bData->s_pos);
      }
      if (bData->s_num) {
        MEM_delete(bData->s_num);
      }
      if (bData->realCoord) {
        MEM_delete(bData->realCoord);
      }
      if (canvas_verts) {
        MEM_delete(canvas_verts);
      }

      return setError(surface->canvas, N_("Not enough free memory"));
    }

    new_bdata = true;
  }

  if (do_velocity_data && !bData->velocity) {
    bData->velocity = MEM_new_array_zeroed<Vec3f>(sData->total_points, "Dynamic Paint velocity");
  }
  if (do_accel_data && !bData->prev_velocity) {
    bData->prev_velocity = MEM_new_array_uninitialized<Vec3f>(size_t(sData->total_points),
                                                              "Dynamic Paint prev velocity");
    /* copy previous vel */
    if (bData->prev_velocity && bData->velocity) {
      memcpy(bData->prev_velocity, bData->velocity, sData->total_points * sizeof(Vec3f));
    }
  }

  /*
   * Make a transformed copy of canvas evaluated-mesh vertices to avoid recalculation.
   */
  bData->mesh_bounds.valid = false;
  MutableSpan<blood::V3> world(blood::as<blood::V3>(canvas_verts), canvasNumOfVerts);
  bld_dynamicpaint_to_world(
      reinterpret_cast<const blender_dynamicpaint_M4 *>(ob->object_to_world().ptr()),
      blood::as<const blood::V3>(positions.data()),
      positions.size(),
      PTR_SIZE(world),
      blood::as<blood::Bounds>(&bData->mesh_bounds));

  /*
   * Prepare each surface point for a new step
   */
  const blood::Settings settings = blood::settings(*surface);
  blender_dynamicpaint_Placing placing = {};
  memcpy(&placing.mat, ob->object_to_world().ptr(), sizeof(placing.mat));
  placing.scale = blood::vec3(ob->scale);
  placing.has_adjacency = sData->adj_data != nullptr;
  placing.has_before = do_velocity_data && !new_bdata;
  placing.write_velocity = placing.has_before && !bData->clear;
  const Span<blood::V3> vert_normals = mesh->vert_normals().cast<blood::V3>();
  const blood::Neighbors neighbors(*sData);
  const int64_t total_points = sData->total_points;
  Span<blood::UvPoint> uv_points;
  Span<blood::V3> weights;
  if (surface->format == MOD_DPAINT_SURFACE_F_IMAGESEQ) {
    const ImgSeqFormatData *f_data = sData->format_data;
    uv_points = {blood::as<const blood::UvPoint>(f_data->uv_p), total_points};
    weights = {blood::as<const blood::V3>(f_data->barycentricWeights),
               surface_totalSamples(surface)};
  }
  MutableSpan<blood::V3> velocity = blood::span_or_empty(blood::as<blood::V3>(bData->velocity),
                                                         total_points);
  blood::parallel(total_points, 1000, 1024, [&](const IndexRange range) {
    bld_dynamicpaint_place_points(range.start(),
                                  range.one_after_last(),
                                  &settings,
                                  &placing,
                                  PTR_SIZE(world),
                                  PTR_SIZE(vert_normals),
                                  ADJACENCY(neighbors),
                                  PTR_SIZE(uv_points),
                                  PTR_SIZE(weights),
                                  bData->s_pos,
                                  total_points,
                                  bData->s_num,
                                  total_points,
                                  blood::as<blood::V3>(bData->realCoord),
                                  surface_totalSamples(surface),
                                  blood::as<blender_dynamicpaint_PointNormal>(bData->bNormal),
                                  total_points,
                                  PTR_SIZE(velocity));
  });

  MEM_delete(canvas_verts);

  /* generate surface space partitioning grid */
  surfaceGenerateGrid(surface);
  /* Calculate current frame adjacency point distances and global directions. */
  dynamicPaint_prepareAdjacencyData(surface, false);

  /* Copy current frame vertices to check against in next frame */
  copy_m4_m4(bData->prev_obmat, ob->object_to_world().ptr());
  memcpy(bData->prev_positions, positions.data(), canvasNumOfVerts * sizeof(float[3]));

  bData->clear = 0;

  return true;
}

/*
 * Do Dynamic Paint step. Paints scene brush objects of current state/frame to the surface.
 */
static int dynamicPaint_doStep(Depsgraph *depsgraph,
                               Scene *scene,
                               Object *ob,
                               DynamicPaintSurface *surface,
                               float timescale,
                               float subframe)
{
  PaintSurfaceData *sData = surface->data;
  PaintBakeData *bData = sData->bData;
  DynamicPaintCanvasSettings *canvas = surface->canvas;
  const bool for_render = (DEG_get_mode(depsgraph) == DAG_EVAL_RENDER);
  int ret = 1;

  if (sData->total_points < 1) {
    return 0;
  }

  if (dynamic_paint_surface_needs_dry_dissolve(surface)) {
    /* Do drying dissolve effects */
    const blood::Settings settings = blood::settings(*surface);
    const blood::Points points(*surface);
    blood::parallel(sData->total_points, 1000, 1024, [&](const IndexRange range) {
      if (surface->type == MOD_DPAINT_SURFACE_T_PAINT) {
        bld_dynamicpaint_dry(&settings, timescale, PTR_SIZE(points.paint.slice(range)));
      }
      else {
        bld_dynamicpaint_dissolve(&settings, timescale, PTR_SIZE(points.values.slice(range)));
      }
    });
  }

  /*
   * Loop through surface's target paint objects and do painting
   */
  {
    uint numobjects;
    Object **objects = BKE_collision_objects_create(
        depsgraph, nullptr, surface->brush_group, &numobjects, eModifierType_DynamicPaint);

    /* backup current scene frame */
    int scene_frame = scene->r.cfra;
    float scene_subframe = scene->r.subframe;

    for (int i = 0; i < numobjects; i++) {
      Object *brushObj = objects[i];

      /* check if target has an active dp modifier */
      ModifierData *md = BKE_modifiers_findby_type(brushObj, eModifierType_DynamicPaint);
      if (md && md->mode & (eModifierMode_Realtime | eModifierMode_Render)) {
        DynamicPaintModifierData *pmd2 = reinterpret_cast<DynamicPaintModifierData *>(md);
        /* make sure we're dealing with a brush */
        if (pmd2->brush && pmd2->type == MOD_DYNAMICPAINT_TYPE_BRUSH) {
          DynamicPaintBrushSettings *brush = pmd2->brush;

          /* calculate brush speed vectors if required */
          if (surface->type == MOD_DPAINT_SURFACE_T_PAINT && brush->flags & MOD_DPAINT_DO_SMUDGE) {
            bData->brush_velocity = MEM_new_array_zeroed<float>(4 * size_t(sData->total_points),
                                                                "Dynamic Paint brush velocity");
            /* init adjacency data if not already */
            if (!sData->adj_data) {
              dynamicPaint_initAdjacencyData(surface, true);
            }
            if (!bData->bNeighs) {
              dynamicPaint_prepareAdjacencyData(surface, true);
            }
          }

          /* update object data on this subframe */
          if (subframe) {
            scene_setSubframe(scene, subframe);
            BKE_object_modifier_update_subframe(depsgraph,
                                                scene,
                                                brushObj,
                                                true,
                                                SUBFRAME_RECURSION,
                                                BKE_scene_ctime_get(scene),
                                                eModifierType_DynamicPaint);
          }

          /* Apply brush on the surface depending on its collision type */
          if (brush->psys && brush->psys->part &&
              ELEM(brush->psys->part->type,
                   PART_EMITTER,
                   PART_FLUID,
                   PART_FLUID_FLIP,
                   PART_FLUID_SPRAY,
                   PART_FLUID_BUBBLE,
                   PART_FLUID_FOAM,
                   PART_FLUID_TRACER,
                   PART_FLUID_SPRAYFOAM,
                   PART_FLUID_SPRAYBUBBLE,
                   PART_FLUID_FOAMBUBBLE,
                   PART_FLUID_SPRAYFOAMBUBBLE) &&
              psys_check_enabled(brushObj, brush->psys, for_render))
          {
            /* Paint a particle system */
            dynamicPaint_paintParticles(surface, brush->psys, brush, timescale);
          }
          /* Object center distance: */
          if (brush->collision == MOD_DPAINT_COL_POINT && brushObj != ob) {
            dynamicPaint_paintSinglePoint(
                depsgraph, surface, brushObj->loc, brush, brushObj, scene, timescale);
          }
          /* Mesh volume/proximity: */
          else if (brushObj != ob) {
            dynamicPaint_paintMesh(depsgraph, surface, brush, brushObj, scene, timescale);
          }

          /* reset object to its original state */
          if (subframe) {
            scene->r.cfra = scene_frame;
            scene->r.subframe = scene_subframe;
            BKE_object_modifier_update_subframe(depsgraph,
                                                scene,
                                                brushObj,
                                                true,
                                                SUBFRAME_RECURSION,
                                                BKE_scene_ctime_get(scene),
                                                eModifierType_DynamicPaint);
          }

          /* process special brush effects, like smudge */
          if (bData->brush_velocity) {
            if (surface->type == MOD_DPAINT_SURFACE_T_PAINT && brush->flags & MOD_DPAINT_DO_SMUDGE)
            {
              dynamicPaint_doSmudge(surface, brush, timescale);
            }
            MEM_delete(bData->brush_velocity);
            bData->brush_velocity = nullptr;
          }
        }
      }
    }

    BKE_collision_objects_free(objects);
  }

  /* surfaces operations that use adjacency data */
  if (sData->adj_data && bData->bNeighs) {
    /* wave type surface simulation step */
    if (surface->type == MOD_DPAINT_SURFACE_T_WAVE) {
      dynamicPaint_doWaveStep(surface, timescale);
    }

    /* paint surface effects */
    if (surface->effect && surface->type == MOD_DPAINT_SURFACE_T_PAINT) {
      int steps = 1, s;
      PaintPoint *prevPoint;
      float *force = nullptr;

      /* Allocate memory for surface previous points to read unchanged values from */
      prevPoint = MEM_new_array_uninitialized<PaintPoint>(size_t(sData->total_points),
                                                          "PaintSurfaceDataCopy");
      if (!prevPoint) {
        return setError(canvas, N_("Not enough free memory"));
      }

      /* Prepare effects and get number of required steps */
      steps = dynamicPaint_prepareEffectStep(depsgraph, surface, scene, ob, &force, timescale);
      for (s = 0; s < steps; s++) {
        dynamicPaint_doEffectStep(surface, force, prevPoint, timescale, float(steps));
      }

      /* Free temporary effect data */
      if (prevPoint) {
        MEM_delete(prevPoint);
      }
      if (force) {
        MEM_delete(force);
      }
    }

    /* paint island border pixels */
    if (surface->type == MOD_DPAINT_SURFACE_T_PAINT) {
      dynamicPaint_doBorderStep(surface);
    }
  }

  return ret;
}

int dynamicPaint_calculateFrame(
    DynamicPaintSurface *surface, Depsgraph *depsgraph, Scene *scene, Object *cObject, int frame)
{
  float timescale = 1.0f;

  /* Apply previous displace on evaluated-mesh if incremental surface. */
  if (surface->flags & MOD_DPAINT_DISP_INCREMENTAL) {
    dynamicPaint_applySurfaceDisplace(surface, dynamicPaint_canvas_mesh_get(surface->canvas));
  }

  /* update bake data */
  dynamicPaint_generateBakeData(surface, depsgraph, cObject);

  /* don't do substeps for first frame */
  if (surface->substeps && (frame != surface->start_frame)) {
    int st;
    timescale = 1.0f / (surface->substeps + 1);

    for (st = 1; st <= surface->substeps; st++) {
      float subframe = float(st) / (surface->substeps + 1);
      if (!dynamicPaint_doStep(depsgraph, scene, cObject, surface, timescale, subframe)) {
        return 0;
      }
    }
  }

  return dynamicPaint_doStep(depsgraph, scene, cObject, surface, timescale, 0.0f);
}

#undef PTR_SIZE
#undef ADJACENCY
}  // namespace blender
