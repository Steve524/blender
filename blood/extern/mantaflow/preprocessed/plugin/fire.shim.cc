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
  CellKernel("KnProcessBurn", fuel, 1, [&](const blender_manta_Range &r) {
    const blender_manta_fire_Burn burn = {
        burningRate, flameSmoke, ignitionTemp, maxTemp, dt, blood_vec(flameSmokeColor)};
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
  CellKernel("KnUpdateFlame", react, 1, [&](const blender_manta_Range &r) {
    bld_fire_update_flame(&r, GRID(react), GRID(flame));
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
