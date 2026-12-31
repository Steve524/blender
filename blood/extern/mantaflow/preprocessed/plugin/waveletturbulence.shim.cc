/* SPDX-FileCopyrightText: 2011 Tobias Pfaff, Nils Thuerey
 *
 * SPDX-License-Identifier: Apache-2.0 */

/** \file
 * The kernels are in waveletturbulence.blood. This has the functions that call them, and the
 * Python interface.
 */

#include "../kernel_shim.hh"

#include "commonkernels.h"
#include "noisefield.h"
#include "shapes.h"
#include "vectorbase.h"

using namespace std;

namespace Manta {

static void check_order(const int orderSpace)
{
  assertMsg(orderSpace == 1 || orderSpace == 2, "Unknown interpolation order " << orderSpace);
}

static void resize_grid(Grid<Real> &target,
                        const Grid<Real> &source,
                        const Vec3 &sourceFactor,
                        const Vec3 &off,
                        int orderSpace)
{
  CellKernel("knInterpolateGridTempl", target, 0, [&](const blender_manta_Range &r) {
    check_order(orderSpace);
    const blender_manta_Size size = blood_size(source);
    const blender_manta_Vec3 factor = blood_vec(sourceFactor), offset = blood_vec(off);
    bld_waveletturbulence_resize_real(&r,
                                      GRID(target),
                                      GRID_UNLESS_SAME(source, target),
                                      &size,
                                      &factor,
                                      &offset,
                                      orderSpace == 2);
  });
}

static void resize_grid(Grid<Vec3> &target,
                        const Grid<Vec3> &source,
                        const Vec3 &sourceFactor,
                        const Vec3 &off,
                        int orderSpace)
{
  CellKernel("knInterpolateGridTempl", target, 0, [&](const blender_manta_Range &r) {
    check_order(orderSpace);
    const blender_manta_Size size = blood_size(source);
    const blender_manta_Vec3 factor = blood_vec(sourceFactor), offset = blood_vec(off);
    bld_waveletturbulence_resize_vec3(&r,
                                      GRID(target),
                                      GRID_UNLESS_SAME(source, target),
                                      &size,
                                      &factor,
                                      &offset,
                                      orderSpace == 2);
  });
}

/** Gives access to the settings of a noise field, which are protected. */
struct NoiseAccess : public WaveletNoiseField {
  static blender_manta_waveletturbulence_Field field(const WaveletNoiseField &noise)
  {
    const auto time = &NoiseAccess::getTime;
    return {{noise.*(&NoiseAccess::mGsInvX),
             noise.*(&NoiseAccess::mGsInvY),
             noise.*(&NoiseAccess::mGsInvZ)},
            blood_vec(noise.*(&NoiseAccess::mSeedOffset)),
            (noise.*time)(),
            blood_vec(noise.mPosScale),
            blood_vec(noise.mPosOffset),
            noise.mValOffset,
            noise.mValScale,
            noise.mClamp,
            noise.mClampNeg,
            noise.mClampPos};
  }
};

/* The three tiles of the noise. */
#define TILES(noise) \
  const_cast<WaveletNoiseField &>(noise).data(), \
      size_t(NOISE_TILE_SIZE) * NOISE_TILE_SIZE * NOISE_TILE_SIZE * 3

//*****************************************************************************

// first some fairly generic interpolation functions for grids with multiple sizes

//! same as in grid.h , but takes an additional optional "desired" size
inline void calcGridSizeFactorMod(
    Vec3i s1, Vec3i s2, Vec3i optSize, Vec3 scale, Vec3 &sourceFactor, Vec3 &retOff)
{
  for (int c = 0; c < 3; c++) {
    if (optSize[c] > 0) {
      s2[c] = optSize[c];
    }
  }
  sourceFactor = calcGridSizeFactor(s1, s2) / scale;
  retOff = -retOff * sourceFactor + sourceFactor * 0.5;
}

void interpolateGrid(Grid<Real> &target,
                     const Grid<Real> &source,
                     Vec3 scale = Vec3(1.),
                     Vec3 offset = Vec3(0.),
                     Vec3i size = Vec3i(-1, -1, -1),
                     int orderSpace = 1)
{
  Vec3 sourceFactor(1.), off2 = offset;
  calcGridSizeFactorMod(source.getSize(), target.getSize(), size, scale, sourceFactor, off2);

  // a brief note on a mantaflow specialty: the target grid has to be the first argument here!
  // the parent fluidsolver object is taken from the first grid, and it determines the size of the
  // loop for the kernel call. as we're writing into target, it's important to loop exactly over
  // all cells of the target grid... (note, when calling the plugin in python, it doesnt matter
  // anymore).

  // sourceFactor offset necessary to shift eval points by half a small cell width
  resize_grid(target, source, sourceFactor, off2, orderSpace);
}
static PyObject *_W_0(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "interpolateGrid", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      Grid<Real> &target = *_args.getPtr<Grid<Real>>("target", 0, &_lock);
      const Grid<Real> &source = *_args.getPtr<Grid<Real>>("source", 1, &_lock);
      Vec3 scale = _args.getOpt<Vec3>("scale", 2, Vec3(1.), &_lock);
      Vec3 offset = _args.getOpt<Vec3>("offset", 3, Vec3(0.), &_lock);
      Vec3i size = _args.getOpt<Vec3i>("size", 4, Vec3i(-1, -1, -1), &_lock);
      int orderSpace = _args.getOpt<int>("orderSpace", 5, 1, &_lock);
      _retval = getPyNone();
      interpolateGrid(target, source, scale, offset, size, orderSpace);
      _args.check();
    }
    pbFinalizePlugin(parent, "interpolateGrid", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("interpolateGrid", e.what());
    return 0;
  }
}
static const Pb::Register _RP_interpolateGrid("", "interpolateGrid", _W_0);
extern "C" {
void PbRegister_interpolateGrid()
{
  KEEP_UNUSED(_RP_interpolateGrid);
}
}

void interpolateGridVec3(Grid<Vec3> &target,
                         const Grid<Vec3> &source,
                         Vec3 scale = Vec3(1.),
                         Vec3 offset = Vec3(0.),
                         Vec3i size = Vec3i(-1, -1, -1),
                         int orderSpace = 1)
{
  Vec3 sourceFactor(1.), off2 = offset;
  calcGridSizeFactorMod(source.getSize(), target.getSize(), size, scale, sourceFactor, off2);
  resize_grid(target, source, sourceFactor, off2, orderSpace);
}
static PyObject *_W_1(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "interpolateGridVec3", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      Grid<Vec3> &target = *_args.getPtr<Grid<Vec3>>("target", 0, &_lock);
      const Grid<Vec3> &source = *_args.getPtr<Grid<Vec3>>("source", 1, &_lock);
      Vec3 scale = _args.getOpt<Vec3>("scale", 2, Vec3(1.), &_lock);
      Vec3 offset = _args.getOpt<Vec3>("offset", 3, Vec3(0.), &_lock);
      Vec3i size = _args.getOpt<Vec3i>("size", 4, Vec3i(-1, -1, -1), &_lock);
      int orderSpace = _args.getOpt<int>("orderSpace", 5, 1, &_lock);
      _retval = getPyNone();
      interpolateGridVec3(target, source, scale, offset, size, orderSpace);
      _args.check();
    }
    pbFinalizePlugin(parent, "interpolateGridVec3", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("interpolateGridVec3", e.what());
    return 0;
  }
}
static const Pb::Register _RP_interpolateGridVec3("", "interpolateGridVec3", _W_1);
extern "C" {
void PbRegister_interpolateGridVec3()
{
  KEEP_UNUSED(_RP_interpolateGridVec3);
}
}

//! interpolate a mac velocity grid from one size to another size

static void KnInterpolateMACGrid(MACGrid &target,
                                 const MACGrid &source,
                                 const Vec3 &sourceFactor,
                                 const Vec3 &off,
                                 int orderSpace)
{
  CellKernel("KnInterpolateMACGrid", target, 0, [&](const blender_manta_Range &r) {
    check_order(orderSpace);
    const blender_manta_Size size = blood_size(source);
    const blender_manta_Vec3 factor = blood_vec(sourceFactor), offset = blood_vec(off);
    bld_waveletturbulence_resize_mac(&r,
                                     GRID(target),
                                     GRID_UNLESS_SAME(source, target),
                                     &size,
                                     &factor,
                                     &offset,
                                     orderSpace == 2);
  });
}

void interpolateMACGrid(MACGrid &target,
                        const MACGrid &source,
                        Vec3 scale = Vec3(1.),
                        Vec3 offset = Vec3(0.),
                        Vec3i size = Vec3i(-1, -1, -1),
                        int orderSpace = 1)
{
  Vec3 sourceFactor(1.), off2 = offset;
  calcGridSizeFactorMod(source.getSize(), target.getSize(), size, scale, sourceFactor, off2);
  KnInterpolateMACGrid(target, source, sourceFactor, off2, orderSpace);
}
static PyObject *_W_2(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "interpolateMACGrid", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      MACGrid &target = *_args.getPtr<MACGrid>("target", 0, &_lock);
      const MACGrid &source = *_args.getPtr<MACGrid>("source", 1, &_lock);
      Vec3 scale = _args.getOpt<Vec3>("scale", 2, Vec3(1.), &_lock);
      Vec3 offset = _args.getOpt<Vec3>("offset", 3, Vec3(0.), &_lock);
      Vec3i size = _args.getOpt<Vec3i>("size", 4, Vec3i(-1, -1, -1), &_lock);
      int orderSpace = _args.getOpt<int>("orderSpace", 5, 1, &_lock);
      _retval = getPyNone();
      interpolateMACGrid(target, source, scale, offset, size, orderSpace);
      _args.check();
    }
    pbFinalizePlugin(parent, "interpolateMACGrid", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("interpolateMACGrid", e.what());
    return 0;
  }
}
static const Pb::Register _RP_interpolateMACGrid("", "interpolateMACGrid", _W_2);
extern "C" {
void PbRegister_interpolateMACGrid()
{
  KEEP_UNUSED(_RP_interpolateMACGrid);
}
}

//*****************************************************************************

//! Apply vector noise to grid, this is a simplified version - no position scaling or UVs

static void knApplySimpleNoiseVec3(const FlagGrid &flags,
                                   Grid<Vec3> &target,
                                   const WaveletNoiseField &noise,
                                   Real scale,
                                   const Grid<Real> *weight)
{
  CellKernel("knApplySimpleNoiseVec3", flags, 0, [&](const blender_manta_Range &r) {
    const blender_manta_waveletturbulence_Field field = NoiseAccess::field(noise);
    bld_waveletturbulence_add_simple_vec3(
        &r, GRID(flags), GRID(target), TILES(noise), &field, scale, GRID_OR_NONE(weight));
  });
}

void applySimpleNoiseVec3(const FlagGrid &flags,
                          Grid<Vec3> &target,
                          const WaveletNoiseField &noise,
                          Real scale = 1.0,
                          const Grid<Real> *weight = nullptr)
{
  // note - passing a MAC grid here is slightly inaccurate, we should evaluate each component
  // separately
  knApplySimpleNoiseVec3(flags, target, noise, scale, weight);
}
static PyObject *_W_3(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "applySimpleNoiseVec3", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      const FlagGrid &flags = *_args.getPtr<FlagGrid>("flags", 0, &_lock);
      Grid<Vec3> &target = *_args.getPtr<Grid<Vec3>>("target", 1, &_lock);
      const WaveletNoiseField &noise = *_args.getPtr<WaveletNoiseField>("noise", 2, &_lock);
      Real scale = _args.getOpt<Real>("scale", 3, 1.0, &_lock);
      const Grid<Real> *weight = _args.getPtrOpt<Grid<Real>>("weight", 4, nullptr, &_lock);
      _retval = getPyNone();
      applySimpleNoiseVec3(flags, target, noise, scale, weight);
      _args.check();
    }
    pbFinalizePlugin(parent, "applySimpleNoiseVec3", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("applySimpleNoiseVec3", e.what());
    return 0;
  }
}
static const Pb::Register _RP_applySimpleNoiseVec3("", "applySimpleNoiseVec3", _W_3);
extern "C" {
void PbRegister_applySimpleNoiseVec3()
{
  KEEP_UNUSED(_RP_applySimpleNoiseVec3);
}
}

//! Simple noise for a real grid , follows applySimpleNoiseVec3

static void knApplySimpleNoiseReal(const FlagGrid &flags,
                                   Grid<Real> &target,
                                   const WaveletNoiseField &noise,
                                   Real scale,
                                   const Grid<Real> *weight)
{
  const SeparateGrid<Real> weights(weight, &target);
  CellKernel("knApplySimpleNoiseReal", flags, 0, [&](const blender_manta_Range &r) {
    const blender_manta_waveletturbulence_Field field = NoiseAccess::field(noise);
    bld_waveletturbulence_add_simple_real(
        &r, GRID(flags), GRID(target), TILES(noise), &field, scale, GRID_OR_NONE(weights.get()));
  });
}

void applySimpleNoiseReal(const FlagGrid &flags,
                          Grid<Real> &target,
                          const WaveletNoiseField &noise,
                          Real scale = 1.0,
                          const Grid<Real> *weight = nullptr)
{
  knApplySimpleNoiseReal(flags, target, noise, scale, weight);
}
static PyObject *_W_4(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "applySimpleNoiseReal", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      const FlagGrid &flags = *_args.getPtr<FlagGrid>("flags", 0, &_lock);
      Grid<Real> &target = *_args.getPtr<Grid<Real>>("target", 1, &_lock);
      const WaveletNoiseField &noise = *_args.getPtr<WaveletNoiseField>("noise", 2, &_lock);
      Real scale = _args.getOpt<Real>("scale", 3, 1.0, &_lock);
      const Grid<Real> *weight = _args.getPtrOpt<Grid<Real>>("weight", 4, nullptr, &_lock);
      _retval = getPyNone();
      applySimpleNoiseReal(flags, target, noise, scale, weight);
      _args.check();
    }
    pbFinalizePlugin(parent, "applySimpleNoiseReal", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("applySimpleNoiseReal", e.what());
    return 0;
  }
}
static const Pb::Register _RP_applySimpleNoiseReal("", "applySimpleNoiseReal", _W_4);
extern "C" {
void PbRegister_applySimpleNoiseReal()
{
  KEEP_UNUSED(_RP_applySimpleNoiseReal);
}
}

//! Apply vector-based wavelet noise to target grid
//! This is the version with more functionality - supports uv grids, and on-the-fly interpolation
//! of input grids.

static void knApplyNoiseVec3(const FlagGrid &flags,
                             Grid<Vec3> &target,
                             const WaveletNoiseField &noise,
                             Real scale,
                             Real scaleSpatial,
                             const Grid<Real> *weight,
                             const Grid<Vec3> *uv,
                             bool uvInterpol,
                             const Vec3 &sourceFactor)
{
  /* The same grid has the same size, so this only looks at the same cell. */
  const SeparateGrid<Vec3> positions(uv, &target);
  CellKernel("knApplyNoiseVec3", flags, 0, [&](const blender_manta_Range &r) {
    const blender_manta_waveletturbulence_Field field = NoiseAccess::field(noise);
    const blender_manta_Vec3 factor = blood_vec(sourceFactor);
    const blender_manta_Size uv_size = blood_size(uv     ? static_cast<const GridBase &>(*uv) :
                                                  weight ? static_cast<const GridBase &>(*weight) :
                                                           flags);
    bld_waveletturbulence_add(&r,
                              GRID(flags),
                              GRID(target),
                              TILES(noise),
                              &field,
                              scale,
                              scaleSpatial,
                              GRID_OR_NONE(weight),
                              GRID_OR_NONE(positions.get()),
                              &uv_size,
                              uvInterpol,
                              &factor);
  });
}

void applyNoiseVec3(const FlagGrid &flags,
                    Grid<Vec3> &target,
                    const WaveletNoiseField &noise,
                    Real scale = 1.0,
                    Real scaleSpatial = 1.0,
                    const Grid<Real> *weight = nullptr,
                    const Grid<Vec3> *uv = nullptr)
{
  // check whether the uv grid has a different resolution
  bool uvInterpol = false;
  // and pre-compute conversion (only used if uvInterpol==true)
  // used for both uv and weight grid...
  Vec3 sourceFactor = Vec3(1.);
  if (uv) {
    uvInterpol = (target.getSize() != uv->getSize());
    sourceFactor = calcGridSizeFactor(uv->getSize(), target.getSize());
  }
  else if (weight) {
    uvInterpol = (target.getSize() != weight->getSize());
    sourceFactor = calcGridSizeFactor(weight->getSize(), target.getSize());
  }
  if (uv && weight)
    assertMsg(uv->getSize() == weight->getSize(), "UV and weight grid have to match!");

  // note - passing a MAC grid here is slightly inaccurate, we should evaluate each component
  // separately
  knApplyNoiseVec3(
      flags, target, noise, scale, scaleSpatial, weight, uv, uvInterpol, sourceFactor);
}
static PyObject *_W_5(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "applyNoiseVec3", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      const FlagGrid &flags = *_args.getPtr<FlagGrid>("flags", 0, &_lock);
      Grid<Vec3> &target = *_args.getPtr<Grid<Vec3>>("target", 1, &_lock);
      const WaveletNoiseField &noise = *_args.getPtr<WaveletNoiseField>("noise", 2, &_lock);
      Real scale = _args.getOpt<Real>("scale", 3, 1.0, &_lock);
      Real scaleSpatial = _args.getOpt<Real>("scaleSpatial", 4, 1.0, &_lock);
      const Grid<Real> *weight = _args.getPtrOpt<Grid<Real>>("weight", 5, nullptr, &_lock);
      const Grid<Vec3> *uv = _args.getPtrOpt<Grid<Vec3>>("uv", 6, nullptr, &_lock);
      _retval = getPyNone();
      applyNoiseVec3(flags, target, noise, scale, scaleSpatial, weight, uv);
      _args.check();
    }
    pbFinalizePlugin(parent, "applyNoiseVec3", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("applyNoiseVec3", e.what());
    return 0;
  }
}
static const Pb::Register _RP_applyNoiseVec3("", "applyNoiseVec3", _W_5);
extern "C" {
void PbRegister_applyNoiseVec3()
{
  KEEP_UNUSED(_RP_applyNoiseVec3);
}
}

//! Compute energy of a staggered velocity field (at cell center)

static void KnApplyComputeEnergy(const FlagGrid &flags, const MACGrid &vel, Grid<Real> &energy)
{
  CellKernel("KnApplyComputeEnergy", flags, 0, [&](const blender_manta_Range &r) {
    bld_waveletturbulence_energy(&r, GRID(flags), GRID(vel), GRID(energy));
  });
}

void computeEnergy(const FlagGrid &flags, const MACGrid &vel, Grid<Real> &energy)
{
  KnApplyComputeEnergy(flags, vel, energy);
}
static PyObject *_W_6(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "computeEnergy", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      const FlagGrid &flags = *_args.getPtr<FlagGrid>("flags", 0, &_lock);
      const MACGrid &vel = *_args.getPtr<MACGrid>("vel", 1, &_lock);
      Grid<Real> &energy = *_args.getPtr<Grid<Real>>("energy", 2, &_lock);
      _retval = getPyNone();
      computeEnergy(flags, vel, energy);
      _args.check();
    }
    pbFinalizePlugin(parent, "computeEnergy", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("computeEnergy", e.what());
    return 0;
  }
}
static const Pb::Register _RP_computeEnergy("", "computeEnergy", _W_6);
extern "C" {
void PbRegister_computeEnergy()
{
  KEEP_UNUSED(_RP_computeEnergy);
}
}

void computeWaveletCoeffs(Grid<Real> &input)
{
  Grid<Real> temp1(input.getParent()), temp2(input.getParent());
  WaveletNoiseField::computeCoefficients(input, temp1, temp2);
}
static PyObject *_W_7(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "computeWaveletCoeffs", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      Grid<Real> &input = *_args.getPtr<Grid<Real>>("input", 0, &_lock);
      _retval = getPyNone();
      computeWaveletCoeffs(input);
      _args.check();
    }
    pbFinalizePlugin(parent, "computeWaveletCoeffs", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("computeWaveletCoeffs", e.what());
    return 0;
  }
}
static const Pb::Register _RP_computeWaveletCoeffs("", "computeWaveletCoeffs", _W_7);
extern "C" {
void PbRegister_computeWaveletCoeffs()
{
  KEEP_UNUSED(_RP_computeWaveletCoeffs);
}
}

// note - alomst the same as for vorticity confinement
void computeVorticity(const MACGrid &vel, Grid<Vec3> &vorticity, Grid<Real> *norm = nullptr)
{
  Grid<Vec3> velCenter(vel.getParent());
  GetCentered(velCenter, vel);
  CurlOp(velCenter, vorticity);
  if (norm)
    GridNorm(*norm, vorticity);
}
static PyObject *_W_8(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "computeVorticity", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      const MACGrid &vel = *_args.getPtr<MACGrid>("vel", 0, &_lock);
      Grid<Vec3> &vorticity = *_args.getPtr<Grid<Vec3>>("vorticity", 1, &_lock);
      Grid<Real> *norm = _args.getPtrOpt<Grid<Real>>("norm", 2, nullptr, &_lock);
      _retval = getPyNone();
      computeVorticity(vel, vorticity, norm);
      _args.check();
    }
    pbFinalizePlugin(parent, "computeVorticity", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("computeVorticity", e.what());
    return 0;
  }
}
static const Pb::Register _RP_computeVorticity("", "computeVorticity", _W_8);
extern "C" {
void PbRegister_computeVorticity()
{
  KEEP_UNUSED(_RP_computeVorticity);
}
}

// note - very similar to KnComputeProductionStrain, but for use as wavelet turb weighting

static void KnComputeStrainRateMag(const MACGrid &vel,
                                   const Grid<Vec3> &velCenter,
                                   Grid<Real> &prod)
{
  CellKernel("KnComputeStrainRateMag", vel, 1, [&](const blender_manta_Range &r) {
    bld_waveletturbulence_strain(&r, GRID(vel), GRID(velCenter), GRID(prod));
  });
}
void computeStrainRateMag(const MACGrid &vel, Grid<Real> &mag)
{
  Grid<Vec3> velCenter(vel.getParent());
  GetCentered(velCenter, vel);
  KnComputeStrainRateMag(vel, velCenter, mag);
}
static PyObject *_W_9(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "computeStrainRateMag", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      const MACGrid &vel = *_args.getPtr<MACGrid>("vel", 0, &_lock);
      Grid<Real> &mag = *_args.getPtr<Grid<Real>>("mag", 1, &_lock);
      _retval = getPyNone();
      computeStrainRateMag(vel, mag);
      _args.check();
    }
    pbFinalizePlugin(parent, "computeStrainRateMag", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("computeStrainRateMag", e.what());
    return 0;
  }
}
static const Pb::Register _RP_computeStrainRateMag("", "computeStrainRateMag", _W_9);
extern "C" {
void PbRegister_computeStrainRateMag()
{
  KEEP_UNUSED(_RP_computeStrainRateMag);
}
}

// extrapolate a real grid into a flagged region (based on initial flags)
// by default extrapolates from fluid to obstacle cells
template<class T, typename Fn>
static void extrapolSimpleFlagsHelper(
    const FlagGrid &flags, Grid<T> &val, int distance, int flagFrom, int flagTo, const Fn &spread)
{
  Grid<int> tmp(flags.getParent());
  const blender_manta_Size size = blood_size(flags);
  /* The flags can be the values too. The ones that this looks at are not changed before. */
  const SeparateGrid<int> kinds(&flags, &val);
  if (!spread(&size, GRID(*kinds), GRID(val), GRID(tmp), distance, flagFrom, flagTo)) {
    // optimization, skip extrapolation if we dont have any cells to extrapolate to
    debMsg("No target cells found, skipping extrapolation", 1);
  }
}

void extrapolateSimpleFlags(const FlagGrid &flags,
                            GridBase *val,
                            int distance = 4,
                            int flagFrom = FlagGrid::TypeFluid,
                            int flagTo = FlagGrid::TypeObstacle)
{
  if (val->getType() & GridBase::TypeReal) {
    extrapolSimpleFlagsHelper<Real>(flags,
                                    *((Grid<Real> *)val),
                                    distance,
                                    flagFrom,
                                    flagTo,
                                    bld_waveletturbulence_spread_real);
  }
  else if (val->getType() & GridBase::TypeInt) {
    extrapolSimpleFlagsHelper<int>(
        flags, *((Grid<int> *)val), distance, flagFrom, flagTo, bld_waveletturbulence_spread_int);
  }
  else if (val->getType() & GridBase::TypeVec3) {
    extrapolSimpleFlagsHelper<Vec3>(flags,
                                    *((Grid<Vec3> *)val),
                                    distance,
                                    flagFrom,
                                    flagTo,
                                    bld_waveletturbulence_spread_vec3);
  }
  else
    errMsg("extrapolateSimpleFlags: Grid Type is not supported (only int, Real, Vec3)");
}
static PyObject *_W_10(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "extrapolateSimpleFlags", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      const FlagGrid &flags = *_args.getPtr<FlagGrid>("flags", 0, &_lock);
      GridBase *val = _args.getPtr<GridBase>("val", 1, &_lock);
      int distance = _args.getOpt<int>("distance", 2, 4, &_lock);
      int flagFrom = _args.getOpt<int>("flagFrom", 3, FlagGrid::TypeFluid, &_lock);
      int flagTo = _args.getOpt<int>("flagTo", 4, FlagGrid::TypeObstacle, &_lock);
      _retval = getPyNone();
      extrapolateSimpleFlags(flags, val, distance, flagFrom, flagTo);
      _args.check();
    }
    pbFinalizePlugin(parent, "extrapolateSimpleFlags", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("extrapolateSimpleFlags", e.what());
    return 0;
  }
}
static const Pb::Register _RP_extrapolateSimpleFlags("", "extrapolateSimpleFlags", _W_10);
extern "C" {
void PbRegister_extrapolateSimpleFlags()
{
  KEEP_UNUSED(_RP_extrapolateSimpleFlags);
}
}

//! convert vel to a centered grid, then compute its curl
void getCurl(const MACGrid &vel, Grid<Real> &vort, int comp)
{
  Grid<Vec3> velCenter(vel.getParent()), curl(vel.getParent());

  GetCentered(velCenter, vel);
  CurlOp(velCenter, curl);
  GetComponent(curl, vort, comp);
}
static PyObject *_W_11(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "getCurl", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      const MACGrid &vel = *_args.getPtr<MACGrid>("vel", 0, &_lock);
      Grid<Real> &vort = *_args.getPtr<Grid<Real>>("vort", 1, &_lock);
      int comp = _args.get<int>("comp", 2, &_lock);
      _retval = getPyNone();
      getCurl(vel, vort, comp);
      _args.check();
    }
    pbFinalizePlugin(parent, "getCurl", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("getCurl", e.what());
    return 0;
  }
}
static const Pb::Register _RP_getCurl("", "getCurl", _W_11);
extern "C" {
void PbRegister_getCurl()
{
  KEEP_UNUSED(_RP_getCurl);
}
}

}  // namespace Manta
