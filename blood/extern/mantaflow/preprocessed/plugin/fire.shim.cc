/* SPDX-FileCopyrightText: 2011 Tobias Pfaff, Nils Thuerey
 *
 * SPDX-License-Identifier: Apache-2.0 */

/** \file
 * The kernels are in fire.blood. This has the functions that call them, and the Python interface.
 */

#include "../kernel_shim.hh"

#include "general.h"
#include "grid.h"
#include "vectorbase.h"

using namespace std;

namespace Manta {

/** The kernel for grids that are used for more than one thing. The order of the steps matters
 * then. */
static void process_burn_shared(const blender_manta_Range &r,
                                Grid<Real> &fuel,
                                Grid<Real> &density,
                                Grid<Real> &react,
                                Grid<Real> *red,
                                Grid<Real> *green,
                                Grid<Real> *blue,
                                Grid<Real> *heat,
                                const blender_manta_fire_Burn &b)
{
  const IndexInt begin = r.begin, end = r.end;
  for (int k = r.along_z ? begin : 0; k < (r.along_z ? end : 1); k++) {
    for (int j = r.along_z ? r.border : begin; j < (r.along_z ? r.max_y : end); j++) {
      for (int i = r.border; i < r.max_x; i++) {
        const Real origFuel = fuel(i, j, k);
        const Real origSmoke = density(i, j, k);
        Real flame = 0.0f;
        fuel(i, j, k) -= b.rate * b.dt;
        if (fuel(i, j, k) < 0.0f)
          fuel(i, j, k) = 0.0f;
        if (origFuel > VECTOR_EPSILON) {
          react(i, j, k) *= fuel(i, j, k) / origFuel;
          flame = pow(react(i, j, k), 0.5f);
        }
        else {
          react(i, j, k) = 0.0f;
        }
        Real smokeEmit = (origFuel < 1.0f) ? (1.0 - origFuel) * 0.5f : 0.0f;
        smokeEmit = (smokeEmit + 0.5f) * (origFuel - fuel(i, j, k)) * 0.1f * b.smoke;
        density(i, j, k) += smokeEmit;
        if (heat && flame)
          (*heat)(i, j, k) = (1.0f - flame) * b.ignition + flame * b.max_heat;
        if (smokeEmit > VECTOR_EPSILON) {
          const float smokeFactor = density(i, j, k) / (origSmoke + smokeEmit);
          if (red)
            (*red)(i, j, k) = ((*red)(i, j, k) + b.color.x * smokeEmit) * smokeFactor;
          if (green)
            (*green)(i, j, k) = ((*green)(i, j, k) + b.color.y * smokeEmit) * smokeFactor;
          if (blue)
            (*blue)(i, j, k) = ((*blue)(i, j, k) + b.color.z * smokeEmit) * smokeFactor;
        }
      }
    }
  }
}

static void KnProcessBurn(Grid<Real> &fuel,
                          Grid<Real> &density,
                          Grid<Real> &react,
                          Grid<Real> *red,
                          Grid<Real> *green,
                          Grid<Real> *blue,
                          Grid<Real> *heat,
                          Real burningRate,
                          Real flameSmoke,
                          Real ignitionTemp,
                          Real maxTemp,
                          Real dt,
                          Vec3 flameSmokeColor)
{
  const bool is_shared = has_same_grid({&fuel, &density, &react, red, green, blue, heat});
  CellKernel("KnProcessBurn", fuel, 1, [&](const blender_manta_Range &r) {
    const blender_manta_fire_Burn burn = {
        burningRate, flameSmoke, ignitionTemp, maxTemp, dt, blood_vec(flameSmokeColor)};
    if (is_shared) {
      process_burn_shared(r, fuel, density, react, red, green, blue, heat, burn);
      return;
    }
    bld_fire_burn(&r,
                  GRID(fuel),
                  GRID(density),
                  GRID(react),
                  GRID_OR_NONE(red),
                  GRID_OR_NONE(green),
                  GRID_OR_NONE(blue),
                  GRID_OR_NONE(heat),
                  &burn);
  });
}

void processBurn(Grid<Real> &fuel,
                 Grid<Real> &density,
                 Grid<Real> &react,
                 Grid<Real> *red = nullptr,
                 Grid<Real> *green = nullptr,
                 Grid<Real> *blue = nullptr,
                 Grid<Real> *heat = nullptr,
                 Real burningRate = 0.75f,
                 Real flameSmoke = 1.0f,
                 Real ignitionTemp = 1.25f,
                 Real maxTemp = 1.75f,
                 Vec3 flameSmokeColor = Vec3(0.7f, 0.7f, 0.7f))
{
  Real dt = fuel.getParent()->getDt();
  KnProcessBurn(fuel,
                density,
                react,
                red,
                green,
                blue,
                heat,
                burningRate,
                flameSmoke,
                ignitionTemp,
                maxTemp,
                dt,
                flameSmokeColor);
}
static PyObject *_W_0(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "processBurn", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      Grid<Real> &fuel = *_args.getPtr<Grid<Real>>("fuel", 0, &_lock);
      Grid<Real> &density = *_args.getPtr<Grid<Real>>("density", 1, &_lock);
      Grid<Real> &react = *_args.getPtr<Grid<Real>>("react", 2, &_lock);
      Grid<Real> *red = _args.getPtrOpt<Grid<Real>>("red", 3, nullptr, &_lock);
      Grid<Real> *green = _args.getPtrOpt<Grid<Real>>("green", 4, nullptr, &_lock);
      Grid<Real> *blue = _args.getPtrOpt<Grid<Real>>("blue", 5, nullptr, &_lock);
      Grid<Real> *heat = _args.getPtrOpt<Grid<Real>>("heat", 6, nullptr, &_lock);
      Real burningRate = _args.getOpt<Real>("burningRate", 7, 0.75f, &_lock);
      Real flameSmoke = _args.getOpt<Real>("flameSmoke", 8, 1.0f, &_lock);
      Real ignitionTemp = _args.getOpt<Real>("ignitionTemp", 9, 1.25f, &_lock);
      Real maxTemp = _args.getOpt<Real>("maxTemp", 10, 1.75f, &_lock);
      Vec3 flameSmokeColor = _args.getOpt<Vec3>(
          "flameSmokeColor", 11, Vec3(0.7f, 0.7f, 0.7f), &_lock);
      _retval = getPyNone();
      processBurn(fuel,
                  density,
                  react,
                  red,
                  green,
                  blue,
                  heat,
                  burningRate,
                  flameSmoke,
                  ignitionTemp,
                  maxTemp,
                  flameSmokeColor);
      _args.check();
    }
    pbFinalizePlugin(parent, "processBurn", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("processBurn", e.what());
    return 0;
  }
}
static const Pb::Register _RP_processBurn("", "processBurn", _W_0);
extern "C" {
void PbRegister_processBurn()
{
  KEEP_UNUSED(_RP_processBurn);
}
}

static void KnUpdateFlame(const Grid<Real> &react, Grid<Real> &flame)
{
  const SeparateGrid<Real> from(&react, &flame);
  CellKernel("KnUpdateFlame", react, 1, [&](const blender_manta_Range &r) {
    bld_fire_update_flame(&r, GRID(*from), GRID(flame));
  });
}

void updateFlame(const Grid<Real> &react, Grid<Real> &flame)
{
  KnUpdateFlame(react, flame);
}
static PyObject *_W_1(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "updateFlame", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      const Grid<Real> &react = *_args.getPtr<Grid<Real>>("react", 0, &_lock);
      Grid<Real> &flame = *_args.getPtr<Grid<Real>>("flame", 1, &_lock);
      _retval = getPyNone();
      updateFlame(react, flame);
      _args.check();
    }
    pbFinalizePlugin(parent, "updateFlame", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("updateFlame", e.what());
    return 0;
  }
}
static const Pb::Register _RP_updateFlame("", "updateFlame", _W_1);
extern "C" {
void PbRegister_updateFlame()
{
  KEEP_UNUSED(_RP_updateFlame);
}
}

}  // namespace Manta
