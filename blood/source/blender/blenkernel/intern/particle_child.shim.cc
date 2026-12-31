/* SPDX-FileCopyrightText: Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `particle_child.blood`. Collects the settings of a child. */

#include <algorithm>
#include <cstddef>

#include "BLI_math_matrix_c.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_noise_c.hh"

#include "DNA_material_types.h"
#include "DNA_object_types.h"

#include "BKE_colortools.hh"
#include "BKE_particle.h"

#include "particle_private.h"

#include "blender_blood.h"

namespace blender {

using BloodVec = blender_vec3_V3;
using BloodMat = blender_vec3_M4;
using BloodQuat = blender_rotation_Quat;
using BloodKey = blender_particle_child_Key;
using BloodChild = blender_particle_child_Child;

static_assert(sizeof(ParticleCacheKey) == sizeof(BloodKey));
static_assert(offsetof(ParticleCacheKey, segments) == offsetof(BloodKey, segments));
static_assert(PART_KINK_NO == 0 && PART_KINK_CURL == 1 && PART_KINK_RADIAL == 2 &&
              PART_KINK_WAVE == 3 && PART_KINK_BRAID == 4 && PART_KINK_SPIRAL == 5);

static const BloodVec *vec3_ptr(const float v[3])
{
  return reinterpret_cast<const BloodVec *>(v);
}

static BloodVec *vec3_ptr(float v[3])
{
  return reinterpret_cast<BloodVec *>(v);
}

static const BloodQuat *quat_ptr(const float q[4])
{
  return reinterpret_cast<const BloodQuat *>(q);
}

/* -------------------------------------------------------------------- */
/* Functions called from Blood. */

struct GuideData {
  ParticleSimulationData *sim;
  ChildParticle *cpa;
};

static float noise_fn(float size, float x, float y, float z)
{
  return BLI_noise_generic_turbulence(size, x, y, z, 2, false, 2);
}

static BloodVec voronoi_fn(float x, float y, float z)
{
  float da[4] = {}, pa[12] = {};
  BLI_noise_voronoi(x, y, z, da, pa, 1.0f, 0);
  return {pa[0], pa[1], pa[2]};
}

static float curve_fn(uint64_t curve, float x)
{
  return BKE_curvemapping_evaluateF(reinterpret_cast<const CurveMapping *>(curve), 0, x);
}

static bool guide_fn(uint64_t userdata, BloodVec *co, BloodVec *vel, float time)
{
  const GuideData &data = *reinterpret_cast<const GuideData *>(userdata);
  const ParticleSystem *psys = data.sim->psys;
  ParticleKey state = {};
  copy_v3_v3(state.co, &co->x);
  copy_v3_v3(state.vel, &vel->x);
  const bool guided = do_guides(
      data.sim->depsgraph, psys->part, psys->effectors, &state, data.cpa->parent, time);
  copy_v3_v3(&co->x, state.co);
  copy_v3_v3(&vel->x, state.vel);
  return guided;
}

static blender_particle_child_Callbacks get_callbacks(const GuideData *guide)
{
  return {uint64_t(noise_fn),
          uint64_t(voronoi_fn),
          uint64_t(curve_fn),
          guide ? uint64_t(guide_fn) : 0,
          uint64_t(guide)};
}

/* -------------------------------------------------------------------- */
/* Settings. */

static blender_particle_child_Kink get_kink(float freq,
                                            float shape,
                                            float amplitude,
                                            float flat,
                                            short type,
                                            short axis,
                                            const float obmat[4][4],
                                            bool smooth_start)
{
  blender_particle_child_Kink kink = {};
  kink.kind = type;
  kink.axis = axis;
  kink.freq = freq;
  kink.shape = shape;
  kink.amplitude = amplitude;
  kink.flat = flat;
  kink.smooth_start = smooth_start;
  kink.use_mat = obmat != nullptr;
  if (obmat) {
    kink.mat = *reinterpret_cast<const BloodMat *>(obmat);
  }
  return kink;
}

static blender_particle_child_Clump get_clump(float clumpfac,
                                              float clumppow,
                                              float pa_clump,
                                              bool use_clump_noise,
                                              float clump_noise_size,
                                              const CurveMapping *clumpcurve)
{
  return {clumpfac,
          clumppow,
          pa_clump,
          use_clump_noise ? clump_noise_size : 0.0f,
          uint64_t(clumpcurve)};
}

static BloodChild get_child(ParticleSimulationData *sim,
                            const ParticleThreadContext *ctx,
                            const ChildParticle *cpa,
                            const ParticleTexture *ptex,
                            const float orco[3],
                            const float parent_orco[3],
                            const float mat[4][4])
{
  ParticleSystem *psys = sim->psys;
  const ParticleSettings *part = psys->part;
  const auto get_curve = [&](const int flag, const CurveMapping *thread, const CurveMapping *own) {
    return (part->child_flag & flag) ? (ctx ? thread : own) : nullptr;
  };

  BloodChild c = {};
  c.kink = get_kink(part->kink_freq * (ptex ? ptex->kink_freq : 1.0f),
                    part->kink_shape,
                    part->kink_amp * (ptex ? ptex->kink_amp : 1.0f),
                    part->kink_flat,
                    part->kink,
                    part->kink_axis,
                    sim->ob->object_to_world().ptr(),
                    part->childtype == PART_CHILD_FACES);
  c.kink_amp_clump = part->kink_amp_clump;
  c.clump = get_clump(
      part->clumpfac,
      part->clumppow,
      ptex ? ptex->clump : 1.0f,
      part->child_flag & PART_CHILD_USE_CLUMP_NOISE,
      part->clump_noise_size,
      get_curve(PART_CHILD_USE_CLUMP_CURVE, ctx ? ctx->clumpcurve : nullptr, part->clumpcurve));

  /* Interpolated children behave weird with twist. */
  c.use_twist = part->childtype == PART_CHILD_PARTICLES && part->twist != 0.0f;
  c.twist = part->twist * (ptex ? (ptex->twist - 0.5f) * 2.0f : 1.0f);
  c.twist_curve = uint64_t(
      get_curve(PART_CHILD_USE_TWIST_CURVE, ctx ? ctx->twistcurve : nullptr, part->twistcurve));
  c.twist_segments = ctx ? ctx->segments : part->draw_step;

  c.rough1 = part->rough1 * (ptex ? ptex->rough1 : 1.0f);
  c.rough1_size = part->rough1_size;
  c.rough_curve = uint64_t(
      get_curve(PART_CHILD_USE_ROUGH_CURVE, ctx ? ctx->roughcurve : nullptr, part->roughcurve));
  c.rough2 = part->rough2 * (ptex ? ptex->rough2 : 1.0f);
  c.rough2_size = part->rough2_size;
  c.rough2_threshold = part->rough2_thres;
  c.rough_end = part->rough_end * (ptex ? ptex->roughe : 1.0f);
  c.rough_end_shape = part->rough_end_shape;
  psys_frand_vec(psys, int(cpa - psys->child) + 27, &c.random.x);

  copy_v3_v3(&c.orco.x, orco);
  copy_v3_v3(&c.parent_orco.x, parent_orco);
  c.mat = *reinterpret_cast<const BloodMat *>(mat);
  return c;
}

/* -------------------------------------------------------------------- */
/* Public functions. */

void psys_apply_child_modifiers(ParticleThreadContext *ctx,
                                ListBaseT<ModifierData> * /*modifiers*/,
                                ChildParticle *cpa,
                                ParticleTexture *ptex,
                                const float orco[3],
                                float hairmat[4][4],
                                ParticleCacheKey *keys,
                                ParticleCacheKey *parent_keys,
                                const float parent_orco[3])
{
  ParticleSystem *psys = ctx->sim.psys;
  const ParticleSettings *part = psys->part;
  BloodChild child = get_child(&ctx->sim, ctx, cpa, ptex, orco, parent_orco, hairmat);

  blender_particle_child_Spiral spiral = {};
  spiral.segments = ctx->segments;
  spiral.length = ptex->length;
  if (part->kink == PART_KINK_SPIRAL) {
    const int seed = psys->child_seed + int(cpa - psys->child);
    spiral.extra = ctx->extra_segments;
    if (part->kink_axis_random > 0.0f) {
      spiral.axis_angle = part->kink_axis_random * (psys_frand(psys, 7112 + seed) * 2.0f - 1.0f) *
                          float(M_PI);
    }
    child.kink.amplitude = part->kink_amp *
                           (1.0f - part->kink_amp_random * psys_frand(psys, 93541 + seed)) *
                           ptex->kink_amp;
  }

  const GuideData guide = {&ctx->sim, cpa};
  const blender_particle_child_Callbacks callbacks = get_callbacks(
      (part->flag & PART_CHILD_EFFECT) ? &guide : nullptr);
  const Material *ma = (part->draw_col == PART_DRAW_COL_MAT) ? ctx->ma : nullptr;
  const BloodVec col = ma ? BloodVec{ma->r, ma->g, ma->b} : BloodVec{};
  bld_particle_child_path(&child,
                          &spiral,
                          &callbacks,
                          reinterpret_cast<BloodKey *>(keys),
                          ctx->segments + 1 + spiral.extra,
                          reinterpret_cast<const BloodKey *>(parent_keys),
                          ctx->segments + 1,
                          ma != nullptr,
                          &col);
}

void do_kink(ParticleKey *state,
             const float par_co[3],
             const float par_vel[3],
             const float par_rot[4],
             float time,
             float freq,
             float shape,
             float amplitude,
             float flat,
             short type,
             short axis,
             const float obmat[4][4],
             int smooth_start)
{
  const blender_particle_child_Kink kink = get_kink(
      freq, shape, amplitude, flat, type, axis, obmat, smooth_start);
  *vec3_ptr(state->co) = bld_particle_child_kink(
      &kink, vec3_ptr(state->co), vec3_ptr(par_co), vec3_ptr(par_vel), quat_ptr(par_rot), time);
}

float do_clump(ParticleKey *state,
               const float par_co[3],
               float time,
               const float orco_offset[3],
               float clumpfac,
               float clumppow,
               float pa_clump,
               bool use_clump_noise,
               float clump_noise_size,
               const CurveMapping *clumpcurve)
{
  const blender_particle_child_Clump clump = get_clump(
      clumpfac, clumppow, pa_clump, use_clump_noise, clump_noise_size, clumpcurve);
  const blender_particle_child_Callbacks callbacks = get_callbacks(nullptr);
  return bld_particle_child_clump(
      &clump, &callbacks, vec3_ptr(state->co), vec3_ptr(par_co), time, vec3_ptr(orco_offset));
}

void do_child_modifiers(const ParticleChildModifierContext *modifier_ctx,
                        float mat[4][4],
                        ParticleKey *state,
                        float t)
{
  ParticleSimulationData *sim = modifier_ctx->sim;
  const BloodChild child = get_child(sim,
                                     modifier_ctx->thread_ctx,
                                     modifier_ctx->cpa,
                                     modifier_ctx->ptex,
                                     modifier_ctx->orco,
                                     modifier_ctx->par_orco,
                                     mat);
  const GuideData guide = {sim, modifier_ctx->cpa};
  const blender_particle_child_Callbacks callbacks = get_callbacks(
      (sim->psys->part->flag & PART_CHILD_EFFECT) ? &guide : nullptr);
  const ParticleCacheKey *parents = modifier_ctx->parent_keys;
  bld_particle_child_modify(&child,
                            &callbacks,
                            reinterpret_cast<const BloodKey *>(parents),
                            /* At least two, the axis of the twist needs those. */
                            parents ? std::max(child.twist_segments, 1) + 1 : 0,
                            vec3_ptr(modifier_ctx->par_co),
                            vec3_ptr(modifier_ctx->par_vel),
                            quat_ptr(modifier_ctx->par_rot),
                            vec3_ptr(state->co),
                            vec3_ptr(state->vel),
                            t);
}

}  // namespace blender
