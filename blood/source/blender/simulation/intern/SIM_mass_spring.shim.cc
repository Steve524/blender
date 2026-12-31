/* SPDX-FileCopyrightText: 2004-2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `SIM_mass_spring.blood`.
 *
 * Runs the steps, since effectors and collisions are in C++. */

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "MEM_guardedalloc.h"

#include "DNA_cloth_types.h"
#include "DNA_modifier_types.h"
#include "DNA_object_force_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"

#include "BLI_array.hh"
#include "BLI_linklist.hh"
#include "BLI_math_base_c.hh"
#include "BLI_math_vector_types.hh"

#include "BKE_cloth.hh"
#include "BKE_collision.h"
#include "BKE_effect.h"

#include "DEG_depsgraph.hh"
#include "DEG_depsgraph_query.hh"

#include "implicit_blood.hh"

namespace blender {

using Vert = blender_mass_spring_Vert;
using HairVert = blender_mass_spring_HairVert;
using Settings = blender_mass_spring_Settings;
using Tri = blender_implicit_Tri;

static_assert(sizeof(ClothVertex) == sizeof(Vert));
static_assert(offsetof(ClothVertex, txold) == offsetof(Vert, txold));
static_assert(offsetof(ClothVertex, goal) == offsetof(Vert, goal));
static_assert(offsetof(ClothVertex, xrest) == offsetof(Vert, xrest));
static_assert(offsetof(ClothVertex, impulse_count) == offsetof(Vert, impulse_count));
static_assert(offsetof(ClothVertex, pressure_factor) == offsetof(Vert, pressure_factor));
static_assert(sizeof(ClothHairData) == sizeof(HairVert));
static_assert(offsetof(ClothHairData, rot) == offsetof(HairVert, rot));
static_assert(sizeof(int3) == sizeof(Tri));
/* `Spring`, `SPRING_FLAGS_OFFSET` and `Link` in `SIM_mass_spring.blood`. */
static_assert(sizeof(ClothSpring) == 80);
static_assert(offsetof(ClothSpring, pa) == 16);
static_assert(offsetof(ClothSpring, restlen) == 40);
static_assert(offsetof(ClothSpring, type) == 48);
static_assert(offsetof(ClothSpring, flags) == 52);
static_assert(offsetof(ClothSpring, target) == 68);
static_assert(offsetof(LinkNode, next) == 0 && offsetof(LinkNode, link) == sizeof(void *));

static Vert *verts_ptr(Cloth *cloth)
{
  return reinterpret_cast<Vert *>(cloth->verts);
}

/** Hair never uses triangles. */
static Span<Tri> get_tris(const ClothModifierData *clmd)
{
  const Cloth *cloth = clmd->clothObject;
  if (clmd->hairdata) {
    return {};
  }
  return {reinterpret_cast<const Tri *>(cloth->vert_tris), int64_t(cloth->primitive_num)};
}

static Settings get_settings(const ClothModifierData *clmd)
{
  const ClothSimSettings &parms = *clmd->sim_parms;
  const Cloth &cloth = *clmd->clothObject;
  Settings s;
  s.gravity = {0.0f, 0.0f, 0.0f};
  s.air_viscosity = parms.Cvi;
  s.time_scale = parms.time_scale;
  s.goal_spring = parms.goalspring;
  s.goal_friction = parms.goalfrict;
  s.avg_spring_len = parms.avg_spring_len;
  s.tension = parms.tension;
  s.compression = parms.compression;
  s.shear = parms.shear;
  s.bending = parms.bending;
  s.max_tension = parms.max_tension;
  s.max_compression = parms.max_compression;
  s.max_shear = parms.max_shear;
  s.max_bend = parms.max_bend;
  s.max_sewing = parms.max_sewing;
  s.tension_damp = parms.tension_damp;
  s.compression_damp = parms.compression_damp;
  s.shear_damp = parms.shear_damp;
  s.bending_damping = parms.bending_damping;
  s.internal_tension = parms.internal_tension;
  s.internal_compression = parms.internal_compression;
  s.max_internal_tension = parms.max_internal_tension;
  s.max_internal_compression = parms.max_internal_compression;
  s.uniform_pressure_force = parms.uniform_pressure_force;
  s.target_volume = parms.target_volume;
  s.pressure_factor = parms.pressure_factor;
  s.fluid_density = parms.fluid_density;
  s.initial_volume = cloth.initial_mesh_volume;
  s.average_acceleration = *vec3_ptr(cloth.average_acceleration);
  s.velocity_smooth = parms.velocity_smooth;
  s.density_target = parms.density_target;
  s.density_strength = parms.density_strength;
  s.voxel_cell_size = parms.voxel_cell_size;
  s.use_pressure_weights = parms.vgroup_pressure > 0;
  s.use_pinning = parms.vgroup_mass > 0;
  s.use_pressure = (parms.flags & CLOTH_SIMSETTINGS_FLAG_PRESSURE) != 0 && !clmd->hairdata;
  s.use_target_volume = (parms.flags & CLOTH_SIMSETTINGS_FLAG_PRESSURE_VOL) != 0;
  s.use_angular_bending = parms.bending_model == CLOTH_BENDING_ANGULAR;
  s.resist_compress = (parms.flags & CLOTH_SIMSETTINGS_FLAG_RESIST_SPRING_COMPRESS) != 0;
  return s;
}

int SIM_cloth_solver_init(Object * /*ob*/, ClothModifierData *clmd)
{
  Cloth *cloth = clmd->clothObject;
  cloth->implicit = reinterpret_cast<Implicit_Data *>(uintptr_t(
      bld_mass_spring_create(verts_ptr(cloth), cloth->mvert_num, uint64_t(cloth->springs))));
  return 1;
}

void SIM_mass_spring_set_implicit_vertex_mass(Implicit_Data *data, int index, float mass)
{
  SIM_mass_spring_set_vertex_mass(data, index, mass);
}

void SIM_cloth_solver_free(ClothModifierData *clmd)
{
  Cloth *cloth = clmd->clothObject;

  if (cloth->implicit) {
    SIM_mass_spring_solver_free(cloth->implicit);
    cloth->implicit = nullptr;
  }
}

void SIM_cloth_solver_set_positions(ClothModifierData *clmd)
{
  Cloth *cloth = clmd->clothObject;
  bld_mass_spring_set_positions(solver_handle(cloth->implicit),
                                verts_ptr(cloth),
                                cloth->mvert_num,
                                reinterpret_cast<const HairVert *>(clmd->hairdata),
                                clmd->hairdata ? cloth->mvert_num : 0);
}

void SIM_cloth_solver_set_volume(ClothModifierData *clmd)
{
  Cloth *cloth = clmd->clothObject;
  const Settings settings = get_settings(clmd);
  const Span<Tri> tris = get_tris(clmd);
  cloth->initial_mesh_volume = bld_mass_spring_rest_volume(
      &settings, verts_ptr(cloth), cloth->mvert_num, tris.data(), size_t(tris.size()));
}

/** External forces like wind. */
static void apply_effectors(Scene *scene,
                            ClothModifierData *clmd,
                            ListBaseT<EffectorCache> *effectors)
{
  Cloth *cloth = clmd->clothObject;
  const uint64_t solver = solver_handle(cloth->implicit);
  const int64_t verts_num = cloth->mvert_num;
  const Span<Tri> tris = get_tris(clmd);

  Array<float3> positions(verts_num);
  Array<float3> velocities(verts_num);
  bld_mass_spring_motion_state(solver,
                               reinterpret_cast<Vec3 *>(positions.data()),
                               size_t(verts_num),
                               reinterpret_cast<Vec3 *>(velocities.data()),
                               size_t(verts_num));

  /* Without faces all forces act on the vertices, like wind. */
  Array<float3> winds(verts_num, float3(0.0f));
  Array<float3> forces(tris.is_empty() ? 0 : verts_num, float3(0.0f));
  for (int i = 0; i < verts_num; i++) {
    EffectedPoint epoint;
    pd_point_from_loc(scene, positions[i], velocities[i], i, &epoint);
    BKE_effectors_apply(effectors,
                        nullptr,
                        clmd->sim_parms->effector_weights,
                        &epoint,
                        tris.is_empty() ? winds[i] : forces[i],
                        winds[i],
                        nullptr);
  }
  bld_mass_spring_effector_forces(solver,
                                  tris.data(),
                                  size_t(tris.size()),
                                  reinterpret_cast<const Vec3 *>(winds.data()),
                                  size_t(winds.size()),
                                  reinterpret_cast<const Vec3 *>(forces.data()),
                                  size_t(forces.size()));
}

static void solve_collisions(Depsgraph *depsgraph,
                             Object *ob,
                             ClothModifierData *clmd,
                             const Settings &settings,
                             const float step,
                             const float dt)
{
  Cloth *cloth = clmd->clothObject;
  const ClothSimSettings &parms = *clmd->sim_parms;
  const uint64_t solver = solver_handle(cloth->implicit);

  if (!(clmd->coll_parms->flags &
        (CLOTH_COLLSETTINGS_FLAG_ENABLED | CLOTH_COLLSETTINGS_FLAG_SELF)) ||
      !cloth->bvhtree)
  {
    return;
  }

  bld_mass_spring_begin_collisions(solver, verts_ptr(cloth), cloth->mvert_num, dt);
  if (cloth_bvh_collision(depsgraph, ob, clmd, step / parms.timescale, dt / parms.timescale)) {
    const float time_multiplier = 1.0f / (parms.dt * parms.timescale);
    bld_mass_spring_finish_collisions(
        solver, &settings, verts_ptr(cloth), cloth->mvert_num, time_multiplier);
  }
}

static void continuum_step(ClothModifierData *clmd, const Settings &settings)
{
  Cloth *cloth = clmd->clothObject;
  blender_hair_volume_GridGeometry grid{};
  bld_mass_spring_continuum_step(solver_handle(cloth->implicit),
                                 &settings,
                                 uint64_t(cloth->springs),
                                 uint64_t(static_cast<float (*)(float)>(logf)),
                                 &grid);
  /* Store basic grid info in the modifier data, zero if it isn't used. */
  std::copy_n(grid.res, 3, clmd->hair_grid_res);
  *reinterpret_cast<Vec3 *>(clmd->hair_grid_min) = grid.gmin;
  *reinterpret_cast<Vec3 *>(clmd->hair_grid_max) = grid.gmax;
  clmd->hair_grid_cellsize = grid.cellsize;
}

static void record_result(ClothSolverResult &sres,
                          const blender_implicit_SolverResult &result,
                          const float dt)
{
  const bool first = sres.status == 0;
  /* Error only makes sense for successful iterations. */
  if (result.status == SIM_SOLVER_SUCCESS) {
    sres.min_error = first ? result.error : min_ff(sres.min_error, result.error);
    sres.max_error = first ? result.error : max_ff(sres.max_error, result.error);
    sres.avg_error += result.error * dt;
  }
  sres.min_iterations = first ? result.iterations : min_ii(sres.min_iterations, result.iterations);
  sres.max_iterations = first ? result.iterations : max_ii(sres.max_iterations, result.iterations);
  sres.avg_iterations += float(result.iterations) * dt;
  sres.status |= result.status;
}

int SIM_cloth_solve(Depsgraph *depsgraph,
                    Object *ob,
                    float /*frame*/,
                    ClothModifierData *clmd,
                    ListBaseT<EffectorCache> *effectors)
{
  /* Hair currently is a cloth sim in disguise ...
   * Collision detection and volumetrics work differently then.
   * Bad design, TODO */
  Scene *scene = DEG_get_evaluated_scene(depsgraph);
  const ClothSimSettings &parms = *clmd->sim_parms;
  Cloth *cloth = clmd->clothObject;
  Vert *verts = verts_ptr(cloth);
  const size_t verts_num = cloth->mvert_num;
  const Span<Tri> tris = get_tris(clmd);
  const uint64_t solver = solver_handle(cloth->implicit);
  const float tf = parms.timescale;
  const float dt = parms.dt * parms.timescale;

  BKE_sim_debug_data_clear_category("collision");

  if (!clmd->solver_result) {
    clmd->solver_result = MEM_new_zeroed<ClothSolverResult>("cloth solver result");
  }
  *clmd->solver_result = {};

  /* Hydrostatic pressure gradient of the fluid inside the object is affected by acceleration. */
  const bool use_acceleration = (parms.flags & CLOTH_SIMSETTINGS_FLAG_PRESSURE) &&
                                (parms.fluid_density > 0);
  Vec3 *acceleration = reinterpret_cast<Vec3 *>(cloth->average_acceleration);
  if (!use_acceleration) {
    *acceleration = {0.0f, 0.0f, 0.0f};
  }

  Settings settings = get_settings(clmd);
  if (scene->physics_settings.flag & PHYS_GLOBAL_GRAVITY) {
    const float *g = scene->physics_settings.gravity;
    const float factor = 0.001f * parms.effector_weights->global_gravity;
    settings.gravity = {g[0] * factor, g[1] * factor, g[2] * factor};
  }

  if (settings.use_pinning) {
    bld_mass_spring_set_pinned_velocities(solver, &settings, verts, verts_num);
  }

  const blender_implicit_ParallelFns parallel_fns = solver_parallel_fns();
  const solver_parallel::SpringContext spring_context = {&settings, atan2f};
  const blender_mass_spring_SpringFns spring_fns = solver_parallel::spring_fns(spring_context);
  for (float step = 0.0f; step < tf; step += dt) {
    settings.average_acceleration = *acceleration;
    bld_mass_spring_begin_step(
        solver, &settings, verts, verts_num, tris.data(), size_t(tris.size()), step);
    if (effectors) {
      apply_effectors(scene, clmd, effectors);
    }
    const blender_implicit_SolverResult result = bld_mass_spring_solve_velocities(
        solver,
        &settings,
        uint64_t(cloth->springs),
        dt,
        &parallel_fns,
        &spring_fns,
        uint64_t(static_cast<float (*)(float, float)>(atan2f)));
    record_result(*clmd->solver_result, result, dt);

    solve_collisions(depsgraph, ob, clmd, settings, step, dt);

    if (clmd->hairdata) {
      continuum_step(clmd, settings);
    }
    if (use_acceleration) {
      bld_mass_spring_average_acceleration(solver, dt, powf(0.25f, dt), acceleration);
    }

    bld_mass_spring_finish_step(solver, &settings, verts, verts_num, dt, step + dt);
  }

  bld_mass_spring_get_result(solver, verts, verts_num);
  return 1;
}

}  // namespace blender
