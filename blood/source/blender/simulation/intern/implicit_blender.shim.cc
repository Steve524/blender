/* SPDX-FileCopyrightText: Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* C++ side of `implicit_blender.blood`.
 *
 * `Implicit_Data` is a handle to the solver in Blood, never a real pointer. */

#include <cmath>

#include "BLI_sys_types.hh"

#include "implicit_blood.hh"

namespace blender {

using Tri = blender_implicit_Tri;

static Vec3 vec3_at(const float *v)
{
  return {v[0], v[1], v[2]};
}

static Tri tri(const int v1, const int v2, const int v3)
{
  return {uint32_t(v1), uint32_t(v2), uint32_t(v3)};
}

/** The vectors of the three vertices of a triangle. */
static Mat3 tri_vectors(const float (*v)[3], const int v1, const int v2, const int v3)
{
  return {vec3_at(v[v1]), vec3_at(v[v2]), vec3_at(v[v3])};
}

/** See `bld_implicit_set_vector`. */
enum { POSITION = 0, VELOCITY = 1, NEW_POSITION = 2, NEW_VELOCITY = 3 };

static void get_vector(Implicit_Data *data, const int which, const int index, float r[3])
{
  const Vec3 v = bld_implicit_get_vector(solver_handle(data), which, index);
  r[0] = v.x;
  r[1] = v.y;
  r[2] = v.z;
}

/* -------------------------------------------------------------------- */
/** \name Solver
 * \{ */

Implicit_Data *SIM_mass_spring_solver_create(int numverts, int numsprings)
{
  return reinterpret_cast<Implicit_Data *>(uintptr_t(bld_implicit_create(numverts, numsprings)));
}

void SIM_mass_spring_solver_free(Implicit_Data *id)
{
  bld_implicit_free(solver_handle(id));
}

bool SIM_mass_spring_solve_velocities(Implicit_Data *data, float dt, ImplicitSolverResult *result)
{
  const blender_implicit_ParallelFns parallel_fns = solver_parallel_fns();
  const blender_implicit_SolverResult r = bld_implicit_solve_velocities(
      solver_handle(data), &parallel_fns, dt);
  result->status = r.status;
  result->iterations = r.iterations;
  result->error = r.error;
  return result->status == SIM_SOLVER_SUCCESS;
}

bool SIM_mass_spring_solve_positions(Implicit_Data *data, float dt)
{
  bld_implicit_solve_positions(solver_handle(data), dt);
  return true;
}

void SIM_mass_spring_apply_result(Implicit_Data *data)
{
  bld_implicit_apply_result(solver_handle(data));
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Motion State
 * \{ */

void SIM_mass_spring_set_vertex_mass(Implicit_Data *data, int index, float mass)
{
  bld_implicit_set_mass(solver_handle(data), index, mass);
}

void SIM_mass_spring_set_rest_transform(Implicit_Data *data, int index, float tfm[3][3])
{
  bld_implicit_set_rest_transform(solver_handle(data), index, mat3_ptr(tfm));
}

void SIM_mass_spring_set_motion_state(Implicit_Data *data,
                                      int index,
                                      const float x[3],
                                      const float v[3])
{
  bld_implicit_set_vector(solver_handle(data), POSITION, index, vec3_ptr(x));
  bld_implicit_set_vector(solver_handle(data), VELOCITY, index, vec3_ptr(v));
}

void SIM_mass_spring_set_position(Implicit_Data *data, int index, const float x[3])
{
  bld_implicit_set_vector(solver_handle(data), POSITION, index, vec3_ptr(x));
}

void SIM_mass_spring_set_velocity(Implicit_Data *data, int index, const float v[3])
{
  bld_implicit_set_vector(solver_handle(data), VELOCITY, index, vec3_ptr(v));
}

void SIM_mass_spring_get_motion_state(Implicit_Data *data, int index, float x[3], float v[3])
{
  if (x) {
    get_vector(data, POSITION, index, x);
  }
  if (v) {
    get_vector(data, VELOCITY, index, v);
  }
}

void SIM_mass_spring_get_position(Implicit_Data *data, int index, float x[3])
{
  get_vector(data, POSITION, index, x);
}

void SIM_mass_spring_get_velocity(Implicit_Data *data, int index, float v[3])
{
  get_vector(data, VELOCITY, index, v);
}

void SIM_mass_spring_get_new_position(Implicit_Data *data, int index, float x[3])
{
  get_vector(data, NEW_POSITION, index, x);
}

void SIM_mass_spring_set_new_position(Implicit_Data *data, int index, const float x[3])
{
  bld_implicit_set_vector(solver_handle(data), NEW_POSITION, index, vec3_ptr(x));
}

void SIM_mass_spring_get_new_velocity(Implicit_Data *data, int index, float v[3])
{
  get_vector(data, NEW_VELOCITY, index, v);
}

void SIM_mass_spring_set_new_velocity(Implicit_Data *data, int index, const float v[3])
{
  bld_implicit_set_vector(solver_handle(data), NEW_VELOCITY, index, vec3_ptr(v));
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Constraints
 * \{ */

void SIM_mass_spring_clear_constraints(Implicit_Data *data)
{
  bld_implicit_clear_constraints(solver_handle(data));
}

void SIM_mass_spring_add_constraint_ndof0(Implicit_Data *data, int index, const float dV[3])
{
  bld_implicit_add_constraint_ndof0(solver_handle(data), index, vec3_ptr(dV));
}

void SIM_mass_spring_add_constraint_ndof1(
    Implicit_Data *data, int index, const float c1[3], const float c2[3], const float dV[3])
{
  bld_implicit_add_constraint_ndof1(
      solver_handle(data), index, vec3_ptr(c1), vec3_ptr(c2), vec3_ptr(dV));
}

void SIM_mass_spring_add_constraint_ndof2(Implicit_Data *data,
                                          int index,
                                          const float c1[3],
                                          const float dV[3])
{
  bld_implicit_add_constraint_ndof2(solver_handle(data), index, vec3_ptr(c1), vec3_ptr(dV));
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Forces
 * \{ */

void SIM_mass_spring_clear_forces(Implicit_Data *data)
{
  bld_implicit_clear_forces(solver_handle(data));
}

void SIM_mass_spring_force_reference_frame(Implicit_Data *data,
                                           int index,
                                           const float acceleration[3],
                                           const float omega[3],
                                           const float domega_dt[3],
                                           float mass)
{
  bld_implicit_force_reference_frame(solver_handle(data),
                                     index,
                                     vec3_ptr(acceleration),
                                     vec3_ptr(omega),
                                     vec3_ptr(domega_dt),
                                     mass);
}

void SIM_mass_spring_force_gravity(Implicit_Data *data, int index, float mass, const float g[3])
{
  bld_implicit_force_gravity(solver_handle(data), index, mass, vec3_ptr(g));
}

void SIM_mass_spring_force_drag(Implicit_Data *data, float drag)
{
  bld_implicit_force_drag(solver_handle(data), drag);
}

void SIM_mass_spring_force_extern(
    Implicit_Data *data, int i, const float f[3], float dfdx[3][3], float dfdv[3][3])
{
  bld_implicit_force_extern(solver_handle(data), i, vec3_ptr(f), mat3_ptr(dfdx), mat3_ptr(dfdv));
}

void SIM_mass_spring_force_face_wind(
    Implicit_Data *data, int v1, int v2, int v3, const float (*winvec)[3])
{
  const Tri t = tri(v1, v2, v3);
  const Mat3 wind = tri_vectors(winvec, v1, v2, v3);
  bld_implicit_force_face_wind(solver_handle(data), &t, &wind);
}

void SIM_mass_spring_force_face_extern(
    Implicit_Data *data, int v1, int v2, int v3, const float (*forcevec)[3])
{
  const Tri t = tri(v1, v2, v3);
  const Mat3 forces = tri_vectors(forcevec, v1, v2, v3);
  bld_implicit_force_face_extern(solver_handle(data), &t, &forces);
}

float SIM_tri_tetra_volume_signed_6x(Implicit_Data *data, int v1, int v2, int v3)
{
  const Tri t = tri(v1, v2, v3);
  return bld_implicit_tri_volume_6x(solver_handle(data), &t);
}

float SIM_tri_area(Implicit_Data *data, int v1, int v2, int v3)
{
  const Tri t = tri(v1, v2, v3);
  return bld_implicit_tri_area(solver_handle(data), &t);
}

void SIM_mass_spring_force_pressure(Implicit_Data *data,
                                    int v1,
                                    int v2,
                                    int v3,
                                    float common_pressure,
                                    const float *vertex_pressure,
                                    const float weights[3])
{
  const Tri t = tri(v1, v2, v3);
  Vec3 pressure;
  if (vertex_pressure) {
    pressure = {vertex_pressure[v1], vertex_pressure[v2], vertex_pressure[v3]};
  }
  bld_implicit_force_pressure(solver_handle(data),
                              &t,
                              common_pressure,
                              vertex_pressure ? &pressure : nullptr,
                              vec3_ptr(weights));
}

void SIM_mass_spring_force_edge_wind(
    Implicit_Data *data, int v1, int v2, float radius1, float radius2, const float (*winvec)[3])
{
  bld_implicit_force_edge_wind(
      solver_handle(data), v1, v2, radius1, radius2, vec3_ptr(winvec[v1]), vec3_ptr(winvec[v2]));
}

void SIM_mass_spring_force_vertex_wind(Implicit_Data *data,
                                       int v,
                                       float /*radius*/,
                                       const float (*winvec)[3])
{
  bld_implicit_force_vertex_wind(solver_handle(data), v, vec3_ptr(winvec[v]));
}

bool SIM_mass_spring_force_spring_linear(Implicit_Data *data,
                                         int i,
                                         int j,
                                         float restlen,
                                         float stiffness_tension,
                                         float damping_tension,
                                         float stiffness_compression,
                                         float damping_compression,
                                         bool resist_compress,
                                         bool new_compress,
                                         float clamp_force)
{
  const blender_implicit_LinearSpring spring = {restlen,
                                                stiffness_tension,
                                                damping_tension,
                                                stiffness_compression,
                                                damping_compression,
                                                clamp_force,
                                                resist_compress,
                                                new_compress};
  return bld_implicit_force_spring_linear(solver_handle(data), i, j, &spring);
}

bool SIM_mass_spring_force_spring_bending(
    Implicit_Data *data, int i, int j, float restlen, float kb, float cb)
{
  return bld_implicit_force_spring_bending(solver_handle(data), i, j, restlen, kb, cb);
}

bool SIM_mass_spring_force_spring_angular(Implicit_Data *data,
                                          int i,
                                          int j,
                                          int *i_a,
                                          int *i_b,
                                          int len_a,
                                          int len_b,
                                          float restang,
                                          float stiffness,
                                          float damping)
{
  bld_implicit_force_spring_angular(solver_handle(data),
                                    i,
                                    j,
                                    uint64_t(i_a),
                                    len_a,
                                    uint64_t(i_b),
                                    len_b,
                                    restang,
                                    stiffness,
                                    damping,
                                    uint64_t(static_cast<float (*)(float, float)>(atan2f)));
  return true;
}

bool SIM_mass_spring_force_spring_bending_hair(Implicit_Data *data,
                                               int i,
                                               int j,
                                               int k,
                                               const float target[3],
                                               float stiffness,
                                               float damping)
{
  bld_implicit_force_spring_bending_hair(
      solver_handle(data), i, j, k, vec3_ptr(target), stiffness, damping);
  return true;
}

bool SIM_mass_spring_force_spring_goal(Implicit_Data *data,
                                       int i,
                                       const float goal_x[3],
                                       const float goal_v[3],
                                       float stiffness,
                                       float damping)
{
  return bld_implicit_force_spring_goal(
      solver_handle(data), i, vec3_ptr(goal_x), vec3_ptr(goal_v), stiffness, damping);
}

/** \} */

}  // namespace blender
