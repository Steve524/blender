/* SPDX-FileCopyrightText: 2015-2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `hair_volume.blood`.
 *
 * `HairGrid` is a handle to the grid in Blood, never a real pointer. */

#include <algorithm>
#include <cmath>

#include "implicit_blood.hh"

namespace blender {

static uint64_t grid_handle(const HairGrid *grid)
{
  return uint64_t(uintptr_t(grid));
}

static void copy_result(float *r, const Vec3 &v)
{
  if (r) {
    r[0] = v.x;
    r[1] = v.y;
    r[2] = v.z;
  }
}

HairGrid *SIM_hair_volume_create_vertex_grid(float cellsize,
                                             const float gmin[3],
                                             const float gmax[3])
{
  return reinterpret_cast<HairGrid *>(
      uintptr_t(bld_hair_volume_create(cellsize, vec3_ptr(gmin), vec3_ptr(gmax))));
}

void SIM_hair_volume_free_vertex_grid(HairGrid *grid)
{
  if (grid) {
    bld_hair_volume_free(grid_handle(grid));
  }
}

void SIM_hair_volume_grid_geometry(
    HairGrid *grid, float *cellsize, int res[3], float gmin[3], float gmax[3])
{
  const blender_hair_volume_GridGeometry geometry = bld_hair_volume_geometry(grid_handle(grid));
  if (cellsize) {
    *cellsize = geometry.cellsize;
  }
  if (res) {
    std::copy_n(geometry.res, 3, res);
  }
  copy_result(gmin, geometry.gmin);
  copy_result(gmax, geometry.gmax);
}

void SIM_hair_volume_grid_clear(HairGrid *grid)
{
  bld_hair_volume_clear(grid_handle(grid));
}

void SIM_hair_volume_add_vertex(HairGrid *grid, const float x[3], const float v[3])
{
  bld_hair_volume_add_vertex(grid_handle(grid), vec3_ptr(x), vec3_ptr(v));
}

void SIM_hair_volume_add_segment(HairGrid *grid,
                                 const float /*x1*/[3],
                                 const float /*v1*/[3],
                                 const float x2[3],
                                 const float v2[3],
                                 const float x3[3],
                                 const float v3[3],
                                 const float /*x4*/[3],
                                 const float /*v4*/[3],
                                 const float /*dir1*/[3],
                                 const float /*dir2*/[3],
                                 const float /*dir3*/[3])
{
  bld_hair_volume_add_segment(
      grid_handle(grid), vec3_ptr(x2), vec3_ptr(v2), vec3_ptr(x3), vec3_ptr(v3));
}

void SIM_hair_volume_normalize_vertex_grid(HairGrid *grid)
{
  bld_hair_volume_normalize(grid_handle(grid));
}

bool SIM_hair_volume_solve_divergence(HairGrid *grid,
                                      float /*dt*/,
                                      float target_density,
                                      float target_strength)
{
  return bld_hair_volume_solve_divergence(grid_handle(grid),
                                          target_density,
                                          target_strength,
                                          uint64_t(static_cast<float (*)(float)>(logf)));
}

void SIM_hair_volume_grid_interpolate(HairGrid *grid,
                                      const float x[3],
                                      float *density,
                                      float velocity[3],
                                      float velocity_smooth[3],
                                      float density_gradient[3],
                                      float velocity_gradient[3][3])
{
  const blender_hair_volume_GridSample sample = bld_hair_volume_sample(grid_handle(grid),
                                                                       vec3_ptr(x));
  if (density) {
    *density = sample.density;
  }
  copy_result(velocity, sample.velocity);
  copy_result(velocity_smooth, sample.velocity_smooth);
  copy_result(density_gradient, sample.density_gradient);
  if (velocity_gradient) {
    /* XXX TODO: */
    std::fill_n(velocity_gradient[0], 9, 0.0f);
  }
}

void SIM_hair_volume_grid_velocity(
    HairGrid *grid, const float x[3], const float v[3], float fluid_factor, float r_v[3])
{
  copy_result(
      r_v,
      bld_hair_volume_fluid_velocity(grid_handle(grid), vec3_ptr(x), vec3_ptr(v), fluid_factor));
}

void SIM_hair_volume_vertex_grid_forces(HairGrid *grid,
                                        const float x[3],
                                        const float v[3],
                                        float smoothfac,
                                        float pressurefac,
                                        float minpressure,
                                        float f[3],
                                        float dfdx[3][3],
                                        float dfdv[3][3])
{
  const blender_hair_volume_GridForce force = bld_hair_volume_vertex_forces(
      grid_handle(grid), vec3_ptr(x), vec3_ptr(v), smoothfac, pressurefac, minpressure);
  copy_result(f, force.f);
  std::fill_n(dfdx[0], 9, 0.0f);
  copy_result(dfdv[0], force.dfdv.a);
  copy_result(dfdv[1], force.dfdv.b);
  copy_result(dfdv[2], force.dfdv.c);
}

}  // namespace blender
