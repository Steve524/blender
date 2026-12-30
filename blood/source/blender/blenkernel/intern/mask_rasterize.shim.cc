/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `mask_rasterize.blood`. */

#include "CLG_log.h"

#include "MEM_guardedalloc.h"

#include "DNA_mask_types.h"
#include "DNA_scene_types.h"
#include "DNA_vec_types.h"

#include "BLI_array.hh"
#include "BLI_delaunay_2d.hh"
#include "BLI_math_geom_c.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_memarena.hh"
#include "BLI_scanfill.hh"
#include "BLI_utildefines.hh"
#include "BLI_vector.hh"

#include "BLI_linklist.hh"
#include "BLI_listbase.hh"
#include "BLI_rect.hh"
#include "BLI_task_c.hh"

#include "BKE_mask.hh"

#include "blender_blood.h"

#include "BLI_strict_flags.hh" /* IWYU pragma: keep. Keep last. */

namespace blender {

/* this is rather and annoying hack, use define to isolate it.
 * problem is caused by scanfill removing edges on us. */
#define USE_SCANFILL_EDGE_WORKAROUND

#define SPLINE_RESOL_CAP_PER_PIXEL 2
#define SPLINE_RESOL_CAP_MIN 8
#define SPLINE_RESOL_CAP_MAX 64

#define SF_EDGE_IS_BOUNDARY 0xff
#define SF_KEYINDEX_TEMP_ID uint(-1)

#define TRI_VERT uint(-1)

/* for debugging add... */
#ifndef NDEBUG
// printf("%u %u %u %u\n", _t[0], _t[1], _t[2], _t[3]);
#  define FACE_ASSERT(face, vert_max) \
    { \
      uint *_t = face; \
      BLI_assert(_t[0] < vert_max); \
      BLI_assert(_t[1] < vert_max); \
      BLI_assert(_t[2] < vert_max); \
      BLI_assert(_t[3] < vert_max || _t[3] == TRI_VERT); \
      UNUSED_VARS_NDEBUG(vert_max); \
    } \
    (void)0
#else
/* do nothing */
#  define FACE_ASSERT(face, vert_max)
#endif

static CLG_LogRef LOG = {"mask.rasterize"};

static void rotate_point_v2(
    float r_p[2], const float p[2], const float cent[2], const float angle, const float asp[2])
{
  const float s = sinf(angle);
  const float c = cosf(angle);
  float p_new[2];

  /* translate point back to origin */
  r_p[0] = (p[0] - cent[0]) / asp[0];
  r_p[1] = (p[1] - cent[1]) / asp[1];

  /* rotate point */
  p_new[0] = ((r_p[0] * c) - (r_p[1] * s)) * asp[0];
  p_new[1] = ((r_p[0] * s) + (r_p[1] * c)) * asp[1];

  /* translate point back */
  r_p[0] = p_new[0] + cent[0];
  r_p[1] = p_new[1] + cent[1];
}

using BloodV2 = blender_geom_V2;
using BloodFace = blender_mask_rasterize_Face;
using BloodV3 = blender_geom_V3;
static_assert(sizeof(BloodV2) == sizeof(float[2]));
static_assert(sizeof(BloodV3) == sizeof(float[3]));
static_assert(sizeof(BloodFace) == sizeof(uint[4]));

BLI_INLINE uint clampis_uint(const uint v, const uint min, const uint max)
{
  return v < min ? min : (v > max ? max : v);
}

static ScanFillVert *scanfill_vert_add_v2_with_depth(ScanFillContext *sf_ctx,
                                                     const float co_xy[2],
                                                     const float co_z)
{
  const float co[3] = {co_xy[0], co_xy[1], co_z};
  return BLI_scanfill_vert_add(sf_ctx, co);
}

/* --------------------------------------------------------------------- */
/* local structs for mask rasterizing                                    */
/* --------------------------------------------------------------------- */

/**
 * A single #MaskRasterHandle contains multiple #MaskRasterLayer's,
 * each #MaskRasterLayer does its own lookup which contributes to
 * the final pixel with its own blending mode and the final pixel
 * is blended between these.
 *
 * \note internal use only.
 */
struct MaskRasterLayer {
  /* geometry */
  uint face_tot = 0;
  uint vert_tot = 0;
  uint (*face_array)[4] = nullptr;   /* access coords tri/quad */
  float (*face_coords)[3] = nullptr; /* xy, z 0-1 (1.0 == filled) */

  /* The faces of bucket `i` go from `bucket_offsets[i]` to `bucket_offsets[i + 1]`. */
  uint *bucket_offsets = nullptr;
  uint bucket_offsets_num = 0;
  uint *bucket_faces = nullptr;
  uint bucket_faces_num = 0;

  /* 2D bounds (to quickly skip bucket lookup), bucket size and blending options. */
  blender_mask_rasterize_Layer data = {};
};

using MaskRasterSplineInfo = blender_mask_rasterize_Spline;

/**
 * opaque local struct for mask pixel lookup, each MaskLayer needs one of these
 */
struct MaskRasterHandle {
  MaskRasterLayer *layers;
  uint layers_tot;

  /* 2d bounds (to quickly skip bucket lookup) */
  rctf bounds;
};

/**
 * Generate feather quads and caps for open (unfilled) splines.
 *
 * Shared by both scan-fill and CDT fill paths.
 */
static uint maskrasterize_layer_fill_open_spline_feather_quads(
    const MaskRasterSplineInfo *open_spline_ranges,
    uint open_spline_index,
    uint *face,
    const uint vert_num)
{
  UNUSED_VARS_NDEBUG(vert_num);
  /* A cyclic spline has two quads per point, others also have up to 64 for each cap. */
  size_t face_num = 0;
  for (uint i = 0; i < open_spline_index; i++) {
    const MaskRasterSplineInfo &spline = open_spline_ranges[i];
    face_num += spline.is_cyclic ? size_t(spline.vertex_total) * 2 :
                                   size_t(spline.vertex_total - 1) * 2 +
                                       spline.vertex_total_cap_head + spline.vertex_total_cap_tail;
  }
  return uint(bld_mask_rasterize_open_spline_faces(
      open_spline_ranges, open_spline_index, reinterpret_cast<BloodFace *>(face), face_num));
}

/* --------------------------------------------------------------------- */
/* alloc / free functions                                                */
/* --------------------------------------------------------------------- */

MaskRasterHandle *BKE_maskrasterize_handle_new()
{
  MaskRasterHandle *mr_handle;

  mr_handle = MEM_new<MaskRasterHandle>("MaskRasterHandle");

  return mr_handle;
}

void BKE_maskrasterize_handle_free(MaskRasterHandle *mr_handle)
{
  const uint layers_tot = mr_handle->layers_tot;
  MaskRasterLayer *layer = mr_handle->layers;

  for (uint i = 0; i < layers_tot; i++, layer++) {

    if (layer->face_array) {
      MEM_delete(layer->face_array);
    }

    if (layer->face_coords) {
      MEM_delete(layer->face_coords);
    }

    if (layer->bucket_offsets) {
      MEM_delete(layer->bucket_offsets);
    }

    if (layer->bucket_faces) {
      MEM_delete(layer->bucket_faces);
    }
  }

  MEM_delete(mr_handle->layers);
  MEM_delete(mr_handle);
}

static void maskrasterize_spline_differentiate_point_outset(float (*diff_feather_points)[2],
                                                            float (*diff_points)[2],
                                                            const uint tot_diff_point,
                                                            const float ofs,
                                                            const bool do_test)
{
  bld_mask_rasterize_outset(reinterpret_cast<BloodV2 *>(diff_feather_points),
                            tot_diff_point,
                            reinterpret_cast<const BloodV2 *>(diff_points),
                            tot_diff_point,
                            ofs,
                            do_test);
}

static void maskrasterize_layer_init_from_mask_layer(MaskRasterLayer *layer,
                                                     const MaskLayer *masklay)
{
  layer->data.alpha = masklay->alpha;
  layer->data.blend = masklay->blend;
  layer->data.invert = (masklay->blend_flag & MASK_BLENDFLAG_INVERT) != 0;
  layer->data.falloff = masklay->falloff;
}

static void layer_set_bounds(MaskRasterLayer *layer, const rctf &bounds)
{
  layer->data.xmin = bounds.xmin;
  layer->data.xmax = bounds.xmax;
  layer->data.ymin = bounds.ymin;
  layer->data.ymax = bounds.ymax;
}

static void layer_bucket_init_dummy(MaskRasterLayer *layer)
{
  layer->face_tot = 0;
  layer->vert_tot = 0;
  layer->face_coords = nullptr;
  layer->face_array = nullptr;
  layer->bucket_offsets = nullptr;
  layer->bucket_offsets_num = 0;
  layer->bucket_faces = nullptr;
  layer->bucket_faces_num = 0;

  layer->data.buckets_x = 0;
  layer->data.buckets_y = 0;
  layer->data.scalar_x = 0.0f;
  layer->data.scalar_y = 0.0f;
  layer_set_bounds(layer, {-1.0f, -1.0f, -1.0f, -1.0f});
}

static uint64_t layer_allocate_bucket_faces(const uint64_t userdata, const uint64_t count)
{
  MaskRasterLayer *layer = reinterpret_cast<MaskRasterLayer *>(userdata);
  layer->bucket_faces = MEM_new_array_zeroed<uint>(size_t(count) + 1, __func__);
  layer->bucket_faces_num = uint(count);
  return uint64_t(layer->bucket_faces);
}

static void layer_bucket_init(MaskRasterLayer *layer, const float pixel_size)
{
  bld_mask_rasterize_init_buckets(&layer->data, pixel_size);
  layer->bucket_offsets_num = layer->data.buckets_x * layer->data.buckets_y + 1;
  layer->bucket_offsets = MEM_new_array_zeroed<uint>(layer->bucket_offsets_num, __func__);
  bld_mask_rasterize_fill_buckets(&layer->data,
                                  reinterpret_cast<const BloodFace *>(layer->face_array),
                                  layer->face_tot,
                                  reinterpret_cast<const BloodV3 *>(layer->face_coords),
                                  layer->vert_tot,
                                  layer->bucket_offsets,
                                  layer->bucket_offsets_num,
                                  uint64_t(layer_allocate_bucket_faces),
                                  uint64_t(layer));
}

static void maskrasterize_layer_init_scanfill(MaskRasterHandle *mr_handle,
                                              MaskLayer *masklay,
                                              uint masklay_index,
                                              const rctf &default_bounds,
                                              const float pixel_size,
                                              const float asp_xy[2],
                                              const int width,
                                              const int height,
                                              const bool do_aspect_correct,
                                              const bool do_mask_aa,
                                              const bool do_feather,
                                              MemArena *sf_arena)
{
  const float zvec[3] = {0.0f, 0.0f, -1.0f};

  /* we need to store vertex ranges for open splines for filling */
  uint tot_splines;
  MaskRasterSplineInfo *open_spline_ranges;
  uint open_spline_index = 0;

  /* scanfill */
  ScanFillContext sf_ctx;
  ScanFillVert *sf_vert = nullptr;
  ScanFillVert *sf_vert_next = nullptr;
  ScanFillFace *sf_tri;

  uint vert_num = 0;
  uint tot_feather_quads = 0;

#ifdef USE_SCANFILL_EDGE_WORKAROUND
  uint tot_boundary_used = 0;
  uint tot_boundary_found = 0;
#endif

  tot_splines = uint(masklay->splines.count());
  open_spline_ranges = MEM_new_array_zeroed<MaskRasterSplineInfo>(tot_splines, __func__);

  BLI_scanfill_begin_arena(&sf_ctx, sf_arena);

  for (MaskSpline &spline : masklay->splines) {
    const bool is_cyclic = (spline.flag & MASK_SPLINE_CYCLIC) != 0;
    const bool is_fill = (spline.flag & MASK_SPLINE_NOFILL) == 0;

    float (*diff_points)[2];
    uint tot_diff_point;

    float (*diff_feather_points)[2];
    float (*diff_feather_points_flip)[2];
    uint tot_diff_feather_points;

    const uint resol_a = uint(BKE_mask_spline_resolution(&spline, width, height) / 4);
    const uint resol_b = BKE_mask_spline_feather_resolution(&spline, width, height) / 4;
    const uint resol = std::clamp(std::max(resol_a, resol_b), 4u, 512u);

    diff_points = BKE_mask_spline_differentiate_with_resolution(&spline, resol, &tot_diff_point);

    if (do_feather) {
      diff_feather_points = BKE_mask_spline_feather_differentiated_points_with_resolution(
          &spline, resol, false, &tot_diff_feather_points);
      BLI_assert(diff_feather_points);
    }
    else {
      tot_diff_feather_points = 0;
      diff_feather_points = nullptr;
    }

    if (tot_diff_point > 3) {
      ScanFillVert *sf_vert_prev;
      uint j;

      sf_ctx.poly_nr++;

      if (do_aspect_correct) {
        if (width != height) {
          const bool along_y = width > height;
          const float asp = along_y ? float(height) / float(width) : float(width) / float(height);
          bld_mask_rasterize_correct_aspect(
              reinterpret_cast<BloodV2 *>(diff_points), tot_diff_point, along_y, asp);
          if (tot_diff_feather_points) {
            bld_mask_rasterize_correct_aspect(reinterpret_cast<BloodV2 *>(diff_feather_points),
                                              tot_diff_feather_points,
                                              along_y,
                                              asp);
          }
        }
      }

      /* fake aa, using small feather */
      if (do_mask_aa == true) {
        if (do_feather == false) {
          tot_diff_feather_points = tot_diff_point;
          diff_feather_points = MEM_new_array_zeroed<float[2]>(tot_diff_feather_points, __func__);
          /* add single pixel feather */
          maskrasterize_spline_differentiate_point_outset(
              diff_feather_points, diff_points, tot_diff_point, pixel_size, false);
        }
        else {
          /* ensure single pixel feather, on any zero feather areas */
          maskrasterize_spline_differentiate_point_outset(
              diff_feather_points, diff_points, tot_diff_point, pixel_size, true);
        }
      }

      if (is_fill) {
        /* Apply intersections depending on fill settings. */
        if (spline.flag & MASK_SPLINE_NOINTERSECT) {
          BKE_mask_spline_feather_collapse_inner_loops(
              &spline, diff_feather_points, tot_diff_feather_points);
        }

        sf_vert_prev = scanfill_vert_add_v2_with_depth(&sf_ctx, diff_points[0], 0.0f);
        sf_vert_prev->tmp.u = vert_num;

        /* Absolute index of feather vert. */
        sf_vert_prev->keyindex = vert_num + tot_diff_point;

        vert_num++;

        for (j = 1; j < tot_diff_point; j++) {
          sf_vert = scanfill_vert_add_v2_with_depth(&sf_ctx, diff_points[j], 0.0f);
          sf_vert->tmp.u = vert_num;
          sf_vert->keyindex = vert_num + tot_diff_point; /* absolute index of feather vert */
          vert_num++;
        }

        sf_vert = sf_vert_prev;
        sf_vert_prev = sf_ctx.fillvertbase.last();

        for (j = 0; j < tot_diff_point; j++) {
          ScanFillEdge *sf_edge = BLI_scanfill_edge_add(&sf_ctx, sf_vert_prev, sf_vert);

#ifdef USE_SCANFILL_EDGE_WORKAROUND
          if (diff_feather_points) {
            sf_edge->tmp.c = SF_EDGE_IS_BOUNDARY;
            tot_boundary_used++;
          }
#else
          (void)sf_edge;
#endif
          sf_vert_prev = sf_vert;
          sf_vert = sf_vert->next;
        }

        if (diff_feather_points) {
          BLI_assert(tot_diff_feather_points == tot_diff_point);

          /* NOTE: only added for convenience, we don't in fact use these to scan-fill,
           * only to create feather faces after scan-fill. */
          for (j = 0; j < tot_diff_feather_points; j++) {
            sf_vert = scanfill_vert_add_v2_with_depth(&sf_ctx, diff_feather_points[j], 1.0f);
            sf_vert->keyindex = SF_KEYINDEX_TEMP_ID;
            vert_num++;
          }

          tot_feather_quads += tot_diff_point;
        }
      }
      else {
        /* unfilled spline */
        if (diff_feather_points) {

          if (spline.flag & MASK_SPLINE_NOINTERSECT) {
            diff_feather_points_flip = MEM_new_array_zeroed<float[2]>(tot_diff_feather_points,
                                                                      "diff_feather_points_flip");

            float co_diff[2];
            for (j = 0; j < tot_diff_point; j++) {
              sub_v2_v2v2(co_diff, diff_points[j], diff_feather_points[j]);
              add_v2_v2v2(diff_feather_points_flip[j], diff_points[j], co_diff);
            }

            BKE_mask_spline_feather_collapse_inner_loops(
                &spline, diff_feather_points, tot_diff_feather_points);
            BKE_mask_spline_feather_collapse_inner_loops(
                &spline, diff_feather_points_flip, tot_diff_feather_points);
          }
          else {
            diff_feather_points_flip = nullptr;
          }

          open_spline_ranges[open_spline_index].vertex_offset = vert_num;
          open_spline_ranges[open_spline_index].vertex_total = tot_diff_point;

          /* TODO: an alternate functions so we can avoid double vector copy! */
          for (j = 0; j < tot_diff_point; j++) {

            /* center vert */
            sf_vert = scanfill_vert_add_v2_with_depth(&sf_ctx, diff_points[j], 0.0f);
            sf_vert->tmp.u = vert_num;
            sf_vert->keyindex = SF_KEYINDEX_TEMP_ID;
            vert_num++;

            /* feather vert A */
            sf_vert = scanfill_vert_add_v2_with_depth(&sf_ctx, diff_feather_points[j], 1.0f);
            sf_vert->tmp.u = vert_num;
            sf_vert->keyindex = SF_KEYINDEX_TEMP_ID;
            vert_num++;

            /* feather vert B */
            if (diff_feather_points_flip) {
              sf_vert = scanfill_vert_add_v2_with_depth(
                  &sf_ctx, diff_feather_points_flip[j], 1.0f);
            }
            else {
              float co_diff[2];
              sub_v2_v2v2(co_diff, diff_points[j], diff_feather_points[j]);
              add_v2_v2v2(co_diff, diff_points[j], co_diff);
              sf_vert = scanfill_vert_add_v2_with_depth(&sf_ctx, co_diff, 1.0f);
            }

            sf_vert->tmp.u = vert_num;
            sf_vert->keyindex = SF_KEYINDEX_TEMP_ID;
            vert_num++;

            tot_feather_quads += 2;
          }

          if (!is_cyclic) {
            tot_feather_quads -= 2;
          }

          if (diff_feather_points_flip) {
            MEM_delete(diff_feather_points_flip);
            diff_feather_points_flip = nullptr;
          }

          /* cap ends */

          /* dummy init value */
          open_spline_ranges[open_spline_index].vertex_total_cap_head = 0;
          open_spline_ranges[open_spline_index].vertex_total_cap_tail = 0;

          if (!is_cyclic) {
            const float *fp_cent;
            const float *fp_turn;

            uint k;

            fp_cent = diff_points[0];
            fp_turn = diff_feather_points[0];

#define CALC_CAP_RESOL \
  clampis_uint(uint(len_v2v2(fp_cent, fp_turn) / (pixel_size * SPLINE_RESOL_CAP_PER_PIXEL)), \
               SPLINE_RESOL_CAP_MIN, \
               SPLINE_RESOL_CAP_MAX)

            {
              const uint vertex_total_cap = CALC_CAP_RESOL;

              for (k = 1; k < vertex_total_cap; k++) {
                const float angle = float(k) * (1.0f / float(vertex_total_cap)) * float(M_PI);
                float co_feather[2];
                rotate_point_v2(co_feather, fp_turn, fp_cent, angle, asp_xy);

                sf_vert = scanfill_vert_add_v2_with_depth(&sf_ctx, co_feather, 1.0f);
                sf_vert->tmp.u = vert_num;
                sf_vert->keyindex = SF_KEYINDEX_TEMP_ID;
                vert_num++;
              }
              tot_feather_quads += vertex_total_cap;

              open_spline_ranges[open_spline_index].vertex_total_cap_head = vertex_total_cap;
            }

            fp_cent = diff_points[tot_diff_point - 1];
            fp_turn = diff_feather_points[tot_diff_point - 1];

            {
              const uint vertex_total_cap = CALC_CAP_RESOL;

              for (k = 1; k < vertex_total_cap; k++) {
                const float angle = float(k) * (1.0f / float(vertex_total_cap)) * float(M_PI);
                float co_feather[2];
                rotate_point_v2(co_feather, fp_turn, fp_cent, -angle, asp_xy);

                sf_vert = scanfill_vert_add_v2_with_depth(&sf_ctx, co_feather, 1.0f);
                sf_vert->tmp.u = vert_num;
                sf_vert->keyindex = SF_KEYINDEX_TEMP_ID;
                vert_num++;
              }
              tot_feather_quads += vertex_total_cap;

              open_spline_ranges[open_spline_index].vertex_total_cap_tail = vertex_total_cap;
            }
          }

          open_spline_ranges[open_spline_index].is_cyclic = is_cyclic;
          open_spline_index++;

#undef CALC_CAP_RESOL
          /* end capping */
        }
      }
    }

    if (diff_points) {
      MEM_delete(diff_points);
    }

    if (diff_feather_points) {
      MEM_delete(diff_feather_points);
    }
  }

  {
    uint(*face_array)[4], *face;   /* access coords */
    float (*face_coords)[3], *cos; /* xy, z 0-1 (1.0 == filled) */
    uint sf_tri_tot;
    rctf bounds;
    uint face_index;
    int scanfill_flag = 0;

    bool is_isect = false;
    ListBaseT<ScanFillVert> isect_remvertbase = {nullptr, nullptr};
    ListBaseT<ScanFillEdge> isect_remedgebase = {nullptr, nullptr};

    /* now we have all the splines */
    face_coords = MEM_new_array_zeroed<float[3]>(vert_num, "maskrast_face_coords");

    /* init bounds */
    BLI_rctf_init_minmax(&bounds);

    /* coords */
    cos = reinterpret_cast<float *>(face_coords);
    for (sf_vert = sf_ctx.fillvertbase.first(); sf_vert; sf_vert = sf_vert_next) {
      sf_vert_next = sf_vert->next;
      copy_v3_v3(cos, sf_vert->co);

      /* remove so as not to interfere with fill (called after) */
      if (sf_vert->keyindex == SF_KEYINDEX_TEMP_ID) {
        BLI_remlink(&sf_ctx.fillvertbase, sf_vert);
      }

      /* bounds */
      BLI_rctf_do_minmax_v(&bounds, cos);

      cos += 3;
    }

    /* --- inefficient self-intersect case --- */
    /* if self intersections are found, its too tricky to attempt to map vertices
     * so just realloc and add entirely new vertices - the result of the self-intersect check.
     */
    if ((masklay->flag & MASK_LAYERFLAG_FILL_OVERLAP) &&
        (is_isect = BLI_scanfill_calc_self_isect(&sf_ctx, &isect_remvertbase, &isect_remedgebase)))
    {
      uint sf_vert_tot_isect = uint(sf_ctx.fillvertbase.count());
      uint i = vert_num;

      float (*new_face_coords)[3] = MEM_new_array_uninitialized<float[3]>(
          vert_num + sf_vert_tot_isect, __func__);
      memcpy(new_face_coords, face_coords, sizeof(float[3]) * vert_num);
      MEM_delete(face_coords);
      face_coords = new_face_coords;

      cos = (&face_coords[vert_num][0]);

      for (sf_vert = sf_ctx.fillvertbase.first(); sf_vert; sf_vert = sf_vert->next) {
        copy_v3_v3(cos, sf_vert->co);
        sf_vert->tmp.u = i++;
        cos += 3;
      }

      vert_num += sf_vert_tot_isect;

      /* we need to calc polys after self intersect */
      scanfill_flag |= BLI_SCANFILL_CALC_POLYS;
    }
    /* --- end inefficient code --- */

    /* main scan-fill */
    if ((masklay->flag & MASK_LAYERFLAG_FILL_DISCRETE) == 0) {
      scanfill_flag |= BLI_SCANFILL_CALC_HOLES;
    }

    /* Store an array of edges from `sf_ctx.filledgebase`
     * because filling may remove edges, see: #127692. */
    ScanFillEdge **sf_edge_array = nullptr;
    uint sf_edge_array_num = 0;
    if (tot_feather_quads) {
      const ListBaseT<ScanFillEdge> *lb_array[] = {&sf_ctx.filledgebase, &isect_remedgebase};
      for (int pass = 0; pass < 2; pass++) {
        for (ScanFillEdge &sf_edge : *lb_array[pass]) {
          if (sf_edge.tmp.c == SF_EDGE_IS_BOUNDARY) {
            sf_edge_array_num += 1;
          }
        }
      }

      if (sf_edge_array_num > 0) {
        sf_edge_array = MEM_new_array_uninitialized<ScanFillEdge *>(size_t(sf_edge_array_num),
                                                                    __func__);
        uint edge_index = 0;
        for (int pass = 0; pass < 2; pass++) {
          for (ScanFillEdge &sf_edge : *lb_array[pass]) {
            if (sf_edge.tmp.c == SF_EDGE_IS_BOUNDARY) {
              sf_edge_array[edge_index++] = &sf_edge;
            }
          }
        }
        BLI_assert(edge_index == sf_edge_array_num);
      }
    }

    sf_tri_tot = uint(BLI_scanfill_calc_ex(&sf_ctx, scanfill_flag, zvec));

    if (is_isect) {
      /* add removed data back, we only need edges for feather,
       * but add verts back so they get freed along with others */
      BLI_movelisttolist(&sf_ctx.fillvertbase, &isect_remvertbase);
      BLI_movelisttolist(&sf_ctx.filledgebase, &isect_remedgebase);
    }

    face_array = MEM_new_array_uninitialized<uint[4]>(
        size_t(sf_tri_tot) + size_t(tot_feather_quads), "maskrast_face_index");
    face_index = 0;

    /* faces */
    face = reinterpret_cast<uint *>(face_array);
    for (sf_tri = sf_ctx.fillfacebase.first(); sf_tri; sf_tri = sf_tri->next) {
      *(face++) = sf_tri->v3->tmp.u;
      *(face++) = sf_tri->v2->tmp.u;
      *(face++) = sf_tri->v1->tmp.u;
      *(face++) = TRI_VERT;
      face_index++;
      FACE_ASSERT(face - 4, vert_num);
    }

    /* start of feather faces... if we have this set,
     * 'face_index' is kept from loop above */

    BLI_assert(face_index == sf_tri_tot);
    UNUSED_VARS_NDEBUG(face_index);

    if (sf_edge_array) {
      BLI_assert(tot_feather_quads);
      for (uint i = 0; i < sf_edge_array_num; i++) {
        ScanFillEdge *sf_edge = sf_edge_array[i];
        BLI_assert(sf_edge->tmp.c == SF_EDGE_IS_BOUNDARY);
        *(face++) = sf_edge->v1->tmp.u;
        *(face++) = sf_edge->v2->tmp.u;
        *(face++) = sf_edge->v2->keyindex;
        *(face++) = sf_edge->v1->keyindex;
        face_index++;
        FACE_ASSERT(face - 4, vert_num);

#ifdef USE_SCANFILL_EDGE_WORKAROUND
        tot_boundary_found++;
#endif
      }
      MEM_delete(sf_edge_array);
    }

#ifdef USE_SCANFILL_EDGE_WORKAROUND
    if (tot_boundary_found != tot_boundary_used) {
      BLI_assert(tot_boundary_found < tot_boundary_used);
    }
#endif

    {
      const uint open_quad_num = maskrasterize_layer_fill_open_spline_feather_quads(
          open_spline_ranges, open_spline_index, face, vert_num);
      face += open_quad_num * 4;
      face_index += open_quad_num;
    }

    MEM_delete(open_spline_ranges);

#if 0
    fprintf(stderr,
            "%u %u (%u %u), %u\n",
            face_index,
            sf_tri_tot + tot_feather_quads,
            sf_tri_tot,
            tot_feather_quads,
            tot_boundary_used - tot_boundary_found);
#endif

#ifdef USE_SCANFILL_EDGE_WORKAROUND
    BLI_assert(face_index + (tot_boundary_used - tot_boundary_found) ==
               sf_tri_tot + tot_feather_quads);
#else
    BLI_assert(face_index == sf_tri_tot + tot_feather_quads);
#endif
    {
      MaskRasterLayer *layer = &mr_handle->layers[masklay_index];
      maskrasterize_layer_init_from_mask_layer(layer, masklay);

      if (BLI_rctf_isect(&default_bounds, &bounds, &bounds)) {
#ifdef USE_SCANFILL_EDGE_WORKAROUND
        layer->face_tot = (sf_tri_tot + tot_feather_quads) -
                          (tot_boundary_used - tot_boundary_found);
#else
        layer->face_tot = (sf_tri_tot + tot_feather_quads);
#endif
        layer->face_coords = face_coords;
        layer->face_array = face_array;
        layer->vert_tot = vert_num;
        layer_set_bounds(layer, bounds);

        layer_bucket_init(layer, pixel_size);

        BLI_rctf_union(&mr_handle->bounds, &bounds);
      }
      else {
        MEM_delete(face_coords);
        MEM_delete(face_array);

        layer_bucket_init_dummy(layer);
      }
    }

    // printf("tris %d, feather tris %d\n", sf_tri_tot, tot_feather_quads);
  }

  /* Add triangles. */
  BLI_scanfill_end_arena(&sf_ctx, sf_arena);
}

static void maskrasterize_layer_init_cdt(MaskRasterHandle *mr_handle,
                                         MaskLayer *masklay,
                                         uint masklay_index,
                                         const rctf &default_bounds,
                                         const float pixel_size,
                                         const float asp_xy[2],
                                         const int width,
                                         const int height,
                                         const bool do_aspect_correct,
                                         const bool do_mask_aa,
                                         const bool do_feather)
{
  /** Range of CDT input vertices belonging to one filled spline that has feather. */
  struct FeatherRange {
    int vert_start;
    int vert_count;
    int feather_offset;
  };

  /* we need to store vertex ranges for open splines for filling */
  uint tot_splines;
  MaskRasterSplineInfo *open_spline_ranges;
  uint open_spline_index = 0;

  uint tot_feather_quads = 0;

  tot_splines = uint(masklay->splines.count());
  open_spline_ranges = MEM_new_array_zeroed<MaskRasterSplineInfo>(tot_splines, __func__);

  /* CDT input buffers. */
  Vector<double2> cdt_verts;
  Vector<int> cdt_face_offsets;
  Vector<int> cdt_face_vert_indices;
  Vector<float2> feather_coords;
  Vector<FeatherRange> feather_ranges;

  /* Open-spline vert buffer (body + feather_a + feather_b interleaved, plus caps). */
  Vector<float3> open_spline_verts;

  /* First: collect CDT input + open-spline verts. */

  for (MaskSpline &spline : masklay->splines) {
    const bool is_cyclic = (spline.flag & MASK_SPLINE_CYCLIC) != 0;
    const bool is_fill = (spline.flag & MASK_SPLINE_NOFILL) == 0;

    float (*diff_points)[2];
    uint tot_diff_point;

    float (*diff_feather_points)[2];
    float (*diff_feather_points_flip)[2];
    uint tot_diff_feather_points;

    const uint resol_a = uint(BKE_mask_spline_resolution(&spline, width, height) / 4);
    const uint resol_b = BKE_mask_spline_feather_resolution(&spline, width, height) / 4;
    const uint resol = std::clamp(std::max(resol_a, resol_b), 4u, 512u);

    diff_points = BKE_mask_spline_differentiate_with_resolution(&spline, resol, &tot_diff_point);

    if (do_feather) {
      diff_feather_points = BKE_mask_spline_feather_differentiated_points_with_resolution(
          &spline, resol, false, &tot_diff_feather_points);
      BLI_assert(diff_feather_points);
    }
    else {
      tot_diff_feather_points = 0;
      diff_feather_points = nullptr;
    }

    if (tot_diff_point > 3) {
      uint j;

      if (do_aspect_correct) {
        if (width != height) {
          const bool along_y = width > height;
          const float asp = along_y ? float(height) / float(width) : float(width) / float(height);
          bld_mask_rasterize_correct_aspect(
              reinterpret_cast<BloodV2 *>(diff_points), tot_diff_point, along_y, asp);
          if (tot_diff_feather_points) {
            bld_mask_rasterize_correct_aspect(reinterpret_cast<BloodV2 *>(diff_feather_points),
                                              tot_diff_feather_points,
                                              along_y,
                                              asp);
          }
        }
      }

      /* fake aa, using small feather */
      if (do_mask_aa == true) {
        if (do_feather == false) {
          tot_diff_feather_points = tot_diff_point;
          diff_feather_points = MEM_new_array_zeroed<float[2]>(tot_diff_feather_points, __func__);
          /* add single pixel feather */
          maskrasterize_spline_differentiate_point_outset(
              diff_feather_points, diff_points, tot_diff_point, pixel_size, false);
        }
        else {
          /* ensure single pixel feather, on any zero feather areas */
          maskrasterize_spline_differentiate_point_outset(
              diff_feather_points, diff_points, tot_diff_point, pixel_size, true);
        }
      }

      if (is_fill) {
        /* Apply intersections depending on fill settings. */
        if (spline.flag & MASK_SPLINE_NOINTERSECT) {
          BKE_mask_spline_feather_collapse_inner_loops(
              &spline, diff_feather_points, tot_diff_feather_points);
        }

        /* Append body verts to CDT input. */
        int spline_vert_start = int(cdt_verts.size());
        for (j = 0; j < tot_diff_point; j++) {
          cdt_verts.append(double2(diff_points[j][0], diff_points[j][1]));
        }

        /* Polygon for CDT. */
        const int poly_num = int(tot_diff_point);
        cdt_face_offsets.append(int(cdt_face_vert_indices.size()));
        for (const int64_t i : IndexRange(int64_t(poly_num))) {
          cdt_face_vert_indices.append(int(spline_vert_start + i));
        }

        /* Feather: only when feather points exist. */
        if (diff_feather_points) {
          BLI_assert(tot_diff_feather_points == tot_diff_point);
          int feather_offset = int(feather_coords.size());
          for (j = 0; j < tot_diff_feather_points; j++) {
            feather_coords.append(float2(diff_feather_points[j][0], diff_feather_points[j][1]));
          }
          feather_ranges.append({spline_vert_start, int(tot_diff_point), feather_offset});
          tot_feather_quads += tot_diff_point;
        }
      }
      else {
        /* unfilled spline */
        if (diff_feather_points) {

          if (spline.flag & MASK_SPLINE_NOINTERSECT) {
            diff_feather_points_flip = MEM_new_array_zeroed<float[2]>(tot_diff_feather_points,
                                                                      "diff_feather_points_flip");

            float co_diff[2];
            for (j = 0; j < tot_diff_point; j++) {
              sub_v2_v2v2(co_diff, diff_points[j], diff_feather_points[j]);
              add_v2_v2v2(diff_feather_points_flip[j], diff_points[j], co_diff);
            }

            BKE_mask_spline_feather_collapse_inner_loops(
                &spline, diff_feather_points, tot_diff_feather_points);
            BKE_mask_spline_feather_collapse_inner_loops(
                &spline, diff_feather_points_flip, tot_diff_feather_points);
          }
          else {
            diff_feather_points_flip = nullptr;
          }

          uint open_spline_vert_start = uint(open_spline_verts.size());
          open_spline_ranges[open_spline_index].vertex_offset = open_spline_vert_start;
          open_spline_ranges[open_spline_index].vertex_total = tot_diff_point;

          for (j = 0; j < tot_diff_point; j++) {
            /* center vert */
            open_spline_verts.append(float3(diff_points[j][0], diff_points[j][1], 0.0f));

            /* feather vert A */
            open_spline_verts.append(
                float3(diff_feather_points[j][0], diff_feather_points[j][1], 1.0f));

            /* feather vert B */
            if (diff_feather_points_flip) {
              open_spline_verts.append(
                  float3(diff_feather_points_flip[j][0], diff_feather_points_flip[j][1], 1.0f));
            }
            else {
              float co_diff[2];
              sub_v2_v2v2(co_diff, diff_points[j], diff_feather_points[j]);
              add_v2_v2v2(co_diff, diff_points[j], co_diff);
              open_spline_verts.append(float3(co_diff[0], co_diff[1], 1.0f));
            }

            tot_feather_quads += 2;
          }

          if (!is_cyclic) {
            tot_feather_quads -= 2;
          }

          if (diff_feather_points_flip) {
            MEM_delete(diff_feather_points_flip);
            diff_feather_points_flip = nullptr;
          }

          /* cap ends */

          /* dummy init value */
          open_spline_ranges[open_spline_index].vertex_total_cap_head = 0;
          open_spline_ranges[open_spline_index].vertex_total_cap_tail = 0;

          if (!is_cyclic) {
            const float *fp_cent;
            const float *fp_turn;

            uint k;

            fp_cent = diff_points[0];
            fp_turn = diff_feather_points[0];

#define CALC_CAP_RESOL \
  clampis_uint(uint(len_v2v2(fp_cent, fp_turn) / (pixel_size * SPLINE_RESOL_CAP_PER_PIXEL)), \
               SPLINE_RESOL_CAP_MIN, \
               SPLINE_RESOL_CAP_MAX)

            {
              const uint vertex_total_cap = CALC_CAP_RESOL;

              for (k = 1; k < vertex_total_cap; k++) {
                const float angle = float(k) * (1.0f / float(vertex_total_cap)) * float(M_PI);
                float co_feather[2];
                rotate_point_v2(co_feather, fp_turn, fp_cent, angle, asp_xy);

                open_spline_verts.append(float3(co_feather[0], co_feather[1], 1.0f));
              }
              tot_feather_quads += vertex_total_cap;

              open_spline_ranges[open_spline_index].vertex_total_cap_head = vertex_total_cap;
            }

            fp_cent = diff_points[tot_diff_point - 1];
            fp_turn = diff_feather_points[tot_diff_point - 1];

            {
              const uint vertex_total_cap = CALC_CAP_RESOL;

              for (k = 1; k < vertex_total_cap; k++) {
                const float angle = float(k) * (1.0f / float(vertex_total_cap)) * float(M_PI);
                float co_feather[2];
                rotate_point_v2(co_feather, fp_turn, fp_cent, -angle, asp_xy);

                open_spline_verts.append(float3(co_feather[0], co_feather[1], 1.0f));
              }
              tot_feather_quads += vertex_total_cap;

              open_spline_ranges[open_spline_index].vertex_total_cap_tail = vertex_total_cap;
            }
          }

          open_spline_ranges[open_spline_index].is_cyclic = is_cyclic;
          open_spline_index++;

#undef CALC_CAP_RESOL
          /* end capping */
        }
      }
    }

    if (diff_points) {
      MEM_delete(diff_points);
    }

    if (diff_feather_points) {
      MEM_delete(diff_feather_points);
    }
  }

  cdt_face_offsets.append(int(cdt_face_vert_indices.size()));

  /* CDT filling call (if there is anything to fill). */

  uint cdt_tri_num = 0;
  const uint feather_vert_num = uint(feather_coords.size());
  const uint open_spline_vert_num = uint(open_spline_verts.size());
  uint cdt_vert_num = 0;

  meshintersect::CDT_result<double> result;

  if (!cdt_face_vert_indices.is_empty()) {
    const bool has_feather = !feather_ranges.is_empty();

    meshintersect::CDT_input<double> cdt_in;
    cdt_in.vert = cdt_verts.as_span();
    cdt_in.face_offsets = cdt_face_offsets.as_span();
    cdt_in.face_vert_indices = cdt_face_vert_indices.as_span();
    cdt_in.epsilon = 1e-8;
    cdt_in.needed_ids = has_feather ? CDT_ORIG_VERTS : CDT_NO_ORIG_IDS;

    CDT_output_type cdt_type = (masklay->flag & MASK_LAYERFLAG_FILL_DISCRETE) ?
                                   CDT_INSIDE :
                                   CDT_INSIDE_WITH_HOLES_NONZERO;

    result = meshintersect::delaunay_2d_calc(cdt_in, cdt_type);
    cdt_vert_num = uint(result.vert.size());
    cdt_tri_num = uint(result.face.size());
  }

  /* Second: build face_coords + face_array. */

  const uint face_num = cdt_tri_num + tot_feather_quads;
  const uint vert_num = cdt_vert_num + feather_vert_num + open_spline_vert_num;

  MaskRasterLayer *layer = &mr_handle->layers[masklay_index];
  maskrasterize_layer_init_from_mask_layer(layer, masklay);

  if (face_num == 0) {
    MEM_delete(open_spline_ranges);
    layer_bucket_init_dummy(layer);
  }
  else {
    uint(*face_array)[4], *face;
    float (*face_coords)[3];
    rctf bounds;
    uint face_index;

    face_coords = MEM_new_array_zeroed<float[3]>(vert_num, "maskrast_face_coords");

    /* CDT output verts `[0 .. cdt_vert_num - 1]`, all Z=0. */
    for (uint i = 0; i < cdt_vert_num; i++) {
      copy_v3_v3(face_coords[i],
                 float3(float(result.vert[int(i)][0]), float(result.vert[int(i)][1]), 0.0f));
    }

    /* Feather verts `[cdt_vert_num .. cdt_vert_num + feather_vert_num - 1]`, all Z=1. */
    for (uint k = 0; k < feather_vert_num; k++) {
      copy_v3_v3(face_coords[cdt_vert_num + k],
                 float3(feather_coords[int(k)][0], feather_coords[int(k)][1], 1.0f));
    }

    /* Open-spline verts `[cdt_vert_num + feather_vert_num .. vert_num - 1]`. */
    for (uint i = 0; i < open_spline_vert_num; i++) {
      copy_v3_v3(face_coords[cdt_vert_num + feather_vert_num + i], open_spline_verts[int(i)]);
    }

    /* Adjust open-spline offsets. */
    for (uint i = 0; i < open_spline_index; i++) {
      open_spline_ranges[i].vertex_offset += (cdt_vert_num + feather_vert_num);
    }

    /* Bounds. */
    BLI_rctf_init_minmax(&bounds);
    for (uint i = 0; i < vert_num; i++) {
      BLI_rctf_do_minmax_v(&bounds, face_coords[i]);
    }

    /* Allocate face array. */
    face_array = MEM_new_array_uninitialized<uint[4]>(size_t(face_num), "maskrast_face_index");
    face_index = 0;
    face = reinterpret_cast<uint *>(face_array);

    /* CDT triangles (CCW output, used directly without reversal). */
    for (uint i = 0; i < cdt_tri_num; i++) {
      const Vector<int> &tri = result.face[int(i)];
      BLI_assert(tri.size() == 3);
      *(face++) = uint(tri[0]);
      *(face++) = uint(tri[1]);
      *(face++) = uint(tri[2]);
      *(face++) = TRI_VERT;
      face_index++;
      FACE_ASSERT(face - 4, vert_num);
    }

    /* Feather quads from feather_ranges. */
    if (!feather_ranges.is_empty()) {
      /* Build input-to-output vert map. */
      Array<int> input_to_output(int(cdt_verts.size()), -1);
      for (int i = 0; i < int(result.vert.size()); i++) {
        for (uint32_t orig : result.vert_orig[i]) {
          if (orig < uint32_t(cdt_verts.size())) {
            input_to_output[int(orig)] = i;
          }
        }
      }

      for (const FeatherRange &range : feather_ranges) {
        for (int j = 0; j < range.vert_count; j++) {
          int j_next = (j + 1) % range.vert_count;
          int out_a = input_to_output[range.vert_start + j];
          int out_b = input_to_output[range.vert_start + j_next];

          BLI_assert(out_a != -1 && out_b != -1);

          *(face++) = uint(out_a);
          *(face++) = uint(out_b);
          *(face++) = cdt_vert_num + uint(range.feather_offset + j_next);
          *(face++) = cdt_vert_num + uint(range.feather_offset + j);
          face_index++;
          FACE_ASSERT(face - 4, vert_num);
        }
      }
    }

    {
      const uint open_quad_num = maskrasterize_layer_fill_open_spline_feather_quads(
          open_spline_ranges, open_spline_index, face, vert_num);
      face += open_quad_num * 4;
      face_index += open_quad_num;
    }

    MEM_delete(open_spline_ranges);

    BLI_assert(face_index == face_num);
    UNUSED_VARS_NDEBUG(face_index);

    if (BLI_rctf_isect(&default_bounds, &bounds, &bounds)) {
      layer->face_tot = face_num;
      layer->face_coords = face_coords;
      layer->face_array = face_array;
      layer->vert_tot = vert_num;
      layer_set_bounds(layer, bounds);

      layer_bucket_init(layer, pixel_size);

      BLI_rctf_union(&mr_handle->bounds, &bounds);
    }
    else {
      MEM_delete(face_coords);
      MEM_delete(face_array);

      layer_bucket_init_dummy(layer);
    }
  }
}

void BKE_maskrasterize_handle_init(MaskRasterHandle *mr_handle,
                                   Mask *mask,
                                   const int width,
                                   const int height,
                                   const bool do_aspect_correct,
                                   const bool do_mask_aa,
                                   const bool do_feather)
{
  const rctf default_bounds = {0.0f, 1.0f, 0.0f, 1.0f};
  const float pixel_size = 1.0f / float(min_ii(width, height));
  const float asp_xy[2] = {
      (do_aspect_correct && width > height) ? float(height) / float(width) : 1.0f,
      (do_aspect_correct && width < height) ? float(width) / float(height) : 1.0f};

  mr_handle->layers_tot = uint(mask->masklayers.count());
  mr_handle->layers = MEM_new_array<MaskRasterLayer>(mr_handle->layers_tot, "MaskRasterLayer");
  BLI_rctf_init_minmax(&mr_handle->bounds);

  /* Arena shared across scan-fill layers for efficiency. */
  MemArena *sf_arena = nullptr;

  uint masklay_index = 0;
  for (MaskLayer &masklay_iter : mask->masklayers) {
    MaskLayer *masklay = &masklay_iter;
    if (masklay->visibility_flag & MASK_HIDE_RENDER) {
      mr_handle->layers_tot--;
      continue;
    }

    if (masklay->fill_solver == MASK_FILL_SOLVER_CDT) {
      maskrasterize_layer_init_cdt(mr_handle,
                                   masklay,
                                   masklay_index,
                                   default_bounds,
                                   pixel_size,
                                   asp_xy,
                                   width,
                                   height,
                                   do_aspect_correct,
                                   do_mask_aa,
                                   do_feather);
    }
    else {
      if (sf_arena == nullptr) {
        sf_arena = BLI_memarena_new(BLI_SCANFILL_ARENA_SIZE, __func__);
      }
      maskrasterize_layer_init_scanfill(mr_handle,
                                        masklay,
                                        masklay_index,
                                        default_bounds,
                                        pixel_size,
                                        asp_xy,
                                        width,
                                        height,
                                        do_aspect_correct,
                                        do_mask_aa,
                                        do_feather,
                                        sf_arena);
    }

    masklay_index++;
  }

  if (sf_arena) {
    BLI_memarena_free(sf_arena);
  }
}

/* --------------------------------------------------------------------- */
/* functions that run inside the sampling thread (keep fast!)            */
/* --------------------------------------------------------------------- */

/* Blend all layers into a row of values that starts with zeros. */
static void maskrasterize_handle_sample_row(const MaskRasterHandle *mr_handle,
                                            const float x_scale,
                                            const float x_offset,
                                            const float y,
                                            const MutableSpan<float> values)
{
  /* can't do this because some layers may invert */
  /* if (BLI_rctf_isect_pt_v(&mr_handle->bounds, xy)) */

  for (uint i = 0; i < mr_handle->layers_tot; i++) {
    const MaskRasterLayer &layer = mr_handle->layers[i];
    if (layer.data.blend < MASK_BLEND_ADD || layer.data.blend > MASK_BLEND_MERGE_SUBTRACT) {
      /* The same as add. */
      CLOG_ERROR(&LOG, "unhandled blend type: %d", layer.data.blend);
      BLI_assert(0);
    }
    bld_mask_rasterize_blend_layer(&layer.data,
                                   reinterpret_cast<const BloodFace *>(layer.face_array),
                                   layer.face_tot,
                                   reinterpret_cast<const BloodV3 *>(layer.face_coords),
                                   layer.vert_tot,
                                   layer.bucket_offsets,
                                   layer.bucket_offsets_num,
                                   layer.bucket_faces,
                                   layer.bucket_faces_num,
                                   x_scale,
                                   x_offset,
                                   y,
                                   values.data(),
                                   size_t(values.size()));
  }
}

/* Single points stay in C++, because a call into Blood takes longer than most of these lookups.
 * This must give the same result as `blend_layer` in `mask_rasterize.blood`. */

static bool layer_isect_pt(const MaskRasterLayer *layer, const float xy[2])
{
  const rctf bounds = {layer->data.xmin, layer->data.xmax, layer->data.ymin, layer->data.ymax};
  return BLI_rctf_isect_pt_v(&bounds, xy);
}

static float maskrasterize_layer_z_depth_quad(
    const float pt[2], const float v1[3], const float v2[3], const float v3[3], const float v4[3])
{
  float w[4];
  barycentric_weights_v2_quad(v1, v2, v3, v4, pt, w);
  // return (v1[2] * w[0]) + (v2[2] * w[1]) + (v3[2] * w[2]) + (v4[2] * w[3]);
  return w[2] + w[3]; /* we can make this assumption for small speedup */
}

static float maskrasterize_layer_isect(const uint *face,
                                       float (*cos)[3],
                                       const float dist_orig,
                                       const float xy[2])
{
  /* we always cast from same place only need xy */
  if (face[3] == TRI_VERT) {
    /* --- tri --- */

    /* we know all tris are close for now */
    if (isect_point_tri_v2_cw(xy, cos[face[0]], cos[face[1]], cos[face[2]])) {
      return 0.0f;
    }
  }
  else {
    /* --- quad --- */

    /* not essential but avoids unneeded extra lookups */
    if ((cos[0][2] < dist_orig) || (cos[1][2] < dist_orig) || (cos[2][2] < dist_orig) ||
        (cos[3][2] < dist_orig))
    {

      /* quad check fails for bow-tie, so keep using 2 tri checks */
      // if (isect_point_quad_v2(xy, cos[face[0]], cos[face[1]], cos[face[2]], cos[face[3]]))
      if (isect_point_tri_v2(xy, cos[face[0]], cos[face[1]], cos[face[2]]) ||
          isect_point_tri_v2(xy, cos[face[0]], cos[face[2]], cos[face[3]]))
      {
        return maskrasterize_layer_z_depth_quad(
            xy, cos[face[0]], cos[face[1]], cos[face[2]], cos[face[3]]);
      }
    }
  }

  return 1.0f;
}

BLI_INLINE uint layer_bucket_index_from_xy(MaskRasterLayer *layer, const float xy[2])
{
  return uint((xy[0] - layer->data.xmin) * layer->data.scalar_x) +
         (uint((xy[1] - layer->data.ymin) * layer->data.scalar_y) * layer->data.buckets_x);
}

static float layer_bucket_depth_from_xy(MaskRasterLayer *layer, const float xy[2])
{
  uint index = layer_bucket_index_from_xy(layer, xy);
  const uint(*face_array)[4] = layer->face_array;
  float (*cos)[3] = layer->face_coords;
  float best_dist = 1.0f;
  for (uint i = layer->bucket_offsets[index]; i < layer->bucket_offsets[index + 1]; i++) {
    const float test_dist = maskrasterize_layer_isect(
        face_array[layer->bucket_faces[i]], cos, best_dist, xy);
    if (test_dist < best_dist) {
      best_dist = test_dist;
      /* comparing with 0.0f is OK here because triangles are always zero depth */
      if (best_dist == 0.0f) {
        /* bail early, we're as close as possible */
        return 0.0f;
      }
    }
  }
  return best_dist;
}

float BKE_maskrasterize_handle_sample(MaskRasterHandle *mr_handle, const float xy[2])
{
  /* can't do this because some layers may invert */
  /* if (BLI_rctf_isect_pt_v(&mr_handle->bounds, xy)) */

  const uint layers_tot = mr_handle->layers_tot;
  MaskRasterLayer *layer = mr_handle->layers;

  /* return value */
  float value = 0.0f;

  for (uint i = 0; i < layers_tot; i++, layer++) {
    float value_layer;

    /* also used as signal for unused layer (when render is disabled) */
    if (layer->data.alpha != 0.0f && layer_isect_pt(layer, xy)) {
      value_layer = 1.0f - layer_bucket_depth_from_xy(layer, xy);

      switch (layer->data.falloff) {
        case PROP_SMOOTH:
          /* ease - gives less hard lines for dilate/erode feather */
          value_layer = (3.0f * value_layer * value_layer -
                         2.0f * value_layer * value_layer * value_layer);
          break;
        case PROP_SPHERE:
          value_layer = sqrtf(2.0f * value_layer - value_layer * value_layer);
          break;
        case PROP_ROOT:
          value_layer = sqrtf(value_layer);
          break;
        case PROP_SHARP:
          value_layer = value_layer * value_layer;
          break;
        case PROP_INVSQUARE:
          value_layer = value_layer * (2.0f - value_layer);
          break;
        case PROP_LIN:
        default:
          /* nothing */
          break;
      }

      if (layer->data.blend != MASK_BLEND_REPLACE) {
        value_layer *= layer->data.alpha;
      }
    }
    else {
      value_layer = 0.0f;
    }

    if (layer->data.invert) {
      value_layer = 1.0f - value_layer;
    }

    switch (layer->data.blend) {
      case MASK_BLEND_MERGE_ADD:
        value += value_layer * (1.0f - value);
        break;
      case MASK_BLEND_MERGE_SUBTRACT:
        value -= value_layer * value;
        break;
      case MASK_BLEND_ADD:
        value += value_layer;
        break;
      case MASK_BLEND_SUBTRACT:
        value -= value_layer;
        break;
      case MASK_BLEND_LIGHTEN:
        value = max_ff(value, value_layer);
        break;
      case MASK_BLEND_DARKEN:
        value = min_ff(value, value_layer);
        break;
      case MASK_BLEND_MUL:
        value *= value_layer;
        break;
      case MASK_BLEND_REPLACE:
        value = (value * (1.0f - layer->data.alpha)) + (value_layer * layer->data.alpha);
        break;
      case MASK_BLEND_DIFFERENCE:
        value = fabsf(value - value_layer);
        break;
      default: /* same as add */
        CLOG_ERROR(&LOG, "unhandled blend type: %d", layer->data.blend);
        BLI_assert(0);
        value += value_layer;
        break;
    }

    /* clamp after applying each layer so we don't get
     * issues subtracting after accumulating over 1.0f */
    CLAMP(value, 0.0f, 1.0f);
  }

  return value;
}

struct MaskRasterizeBufferData {
  MaskRasterHandle *mr_handle;
  float x_inv, y_inv;
  float x_px_ofs, y_px_ofs;
  uint width;

  float *buffer;
};

static void maskrasterize_buffer_cb(void *__restrict userdata,
                                    const int y,
                                    const TaskParallelTLS *__restrict /*tls*/)
{
  MaskRasterizeBufferData *data = static_cast<MaskRasterizeBufferData *>(userdata);

  const MutableSpan<float> row(data->buffer + size_t(y) * data->width, data->width);
  row.fill(0.0f);
  maskrasterize_handle_sample_row(data->mr_handle,
                                  data->x_inv,
                                  data->x_px_ofs,
                                  (float(y) * data->y_inv) + data->y_px_ofs,
                                  row);
}

void BKE_maskrasterize_buffer(MaskRasterHandle *mr_handle,
                              const uint width,
                              const uint height,
                              /* Cannot be const, because it is assigned to non-const variable.
                               * NOLINTNEXTLINE: readability-non-const-parameter. */
                              float *buffer)
{
  const float x_inv = 1.0f / float(width);
  const float y_inv = 1.0f / float(height);

  MaskRasterizeBufferData data{};
  data.mr_handle = mr_handle;
  data.x_inv = x_inv;
  data.y_inv = y_inv;
  data.x_px_ofs = x_inv * 0.5f;
  data.y_px_ofs = y_inv * 0.5f;
  data.width = width;
  data.buffer = buffer;
  TaskParallelSettings settings;
  BLI_parallel_range_settings_defaults(&settings);
  settings.use_threading = (size_t(height) * width > 10000);
  BLI_task_parallel_range(0, int(height), &data, maskrasterize_buffer_cb, &settings);
}

}  // namespace blender
