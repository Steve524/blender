/* SPDX-FileCopyrightText: 2011 Tobias Pfaff, Nils Thuerey
 *
 * SPDX-License-Identifier: Apache-2.0 */

/** \file
 * The kernels and the equations are in viscosity.blood. This has the functions that call them, and
 * the Python interface.
 */

#include "../kernel_shim.hh"

#include "conjugategrad.h"
#include "general.h"
#include "grid.h"
#include "vectorbase.h"

using namespace std;

namespace Manta {

//! Kernel loop over grid with 2x base resolution!

static void KnEstimateVolumeFraction(Grid<Real> &volumes,
                                     const Grid<Real> &phi,
                                     const Vec3 &startCentre,
                                     const Real dx)
{
  CellKernel("KnEstimateVolumeFraction", volumes, 0, [&](const blender_manta_Range &r) {
    const blender_manta_Size size = blood_size(phi);
    const blender_manta_Vec3 start = blood_vec(startCentre);
    bld_viscosity_estimate_volumes(
        &r, GRID(volumes), GRID_UNLESS_SAME(phi, volumes), &size, &start, dx);
  });
}

static void KnUpdateVolumeGrid(Grid<Real> &cVolLiquid,
                               Grid<Real> &uVolLiquid,
                               Grid<Real> &vVolLiquid,
                               Grid<Real> &wVolLiquid,
                               Grid<Real> &exVolLiquid,
                               Grid<Real> &eyVolLiquid,
                               Grid<Real> &ezVolLiquid,
                               const Grid<Real> &src)
{
  CellKernel("KnUpdateVolumeGrid", cVolLiquid, 0, [&](const blender_manta_Range &r) {
    const blender_manta_Size size = blood_size(src);
    bld_viscosity_collect_volumes(&r,
                                  GRID(cVolLiquid),
                                  GRID(uVolLiquid),
                                  GRID(vVolLiquid),
                                  GRID(wVolLiquid),
                                  GRID(exVolLiquid),
                                  GRID(eyVolLiquid),
                                  GRID(ezVolLiquid),
                                  GRID(src),
                                  &size);
  });
}

void computeWeights(const Grid<Real> &phi,
                    Grid<Real> &doubleSized,
                    Grid<Real> &cVolLiquid,
                    Grid<Real> &uVolLiquid,
                    Grid<Real> &vVolLiquid,
                    Grid<Real> &wVolLiquid,
                    Grid<Real> &exVolLiquid,
                    Grid<Real> &eyVolLiquid,
                    Grid<Real> &ezVolLiquid,
                    Real dx)
{
  KnEstimateVolumeFraction(doubleSized, phi, Vec3(0.25 * dx, 0.25 * dx, 0.25 * dx), 0.5 * dx);
  KnUpdateVolumeGrid(cVolLiquid,
                     uVolLiquid,
                     vVolLiquid,
                     wVolLiquid,
                     exVolLiquid,
                     eyVolLiquid,
                     ezVolLiquid,
                     doubleSized);
}

static void KnUpdateFaceStates(const FlagGrid &flags,
                               Grid<int> &uState,
                               Grid<int> &vState,
                               Grid<int> &wState)
{
  CellKernel("KnUpdateFaceStates", flags, 0, [&](const blender_manta_Range &r) {
    bld_viscosity_update_faces(&r, GRID(flags), GRID(uState), GRID(vState), GRID(wState));
  });
}

static void KnApplyVelocities(MACGrid &dst,
                              const Grid<int> &uState,
                              const Grid<int> &vState,
                              const Grid<int> &wState,
                              Grid<Real> &srcU,
                              Grid<Real> &srcV,
                              Grid<Real> &srcW)
{
  CellKernel("KnApplyVelocities", dst, 0, [&](const blender_manta_Range &r) {
    bld_viscosity_apply_velocities(&r,
                                   GRID(dst),
                                   GRID(uState),
                                   GRID(vState),
                                   GRID(wState),
                                   GRID(srcU),
                                   GRID(srcV),
                                   GRID(srcW));
  });
}

void solveViscosity(const FlagGrid &flags,
                    MACGrid &vel,
                    Grid<Real> &cVolLiquid,
                    Grid<Real> &uVolLiquid,
                    Grid<Real> &vVolLiquid,
                    Grid<Real> &wVolLiquid,
                    Grid<Real> &exVolLiquid,
                    Grid<Real> &eyVolLiquid,
                    Grid<Real> &ezVolLiquid,
                    Grid<Real> &viscosity,
                    const Real dt,
                    const Real dx,
                    const Real cgAccuracy,
                    const Real cgMaxIterFac)
{
  const Real factor = dt * square(1.0 / dx);
  const int maxIter = (int)(cgMaxIterFac * flags.getSize().max()) * (flags.is3D() ? 1 : 4);
  GridCg<ApplyMatrixViscosityU> *uGcg;
  GridCg<ApplyMatrixViscosityV> *vGcg;
  GridCg<ApplyMatrixViscosityW> *wGcg;

  // Tmp grids for CG solve in U, V, W dimensions
  FluidSolver *parent = flags.getParent();
  Grid<Real> uResidual(parent);
  Grid<Real> vResidual(parent);
  Grid<Real> wResidual(parent);
  Grid<Real> uSearch(parent);
  Grid<Real> vSearch(parent);
  Grid<Real> wSearch(parent);
  Grid<Real> uTmp(parent);
  Grid<Real> vTmp(parent);
  Grid<Real> wTmp(parent);
  Grid<Real> uRhs(parent);
  Grid<Real> vRhs(parent);
  Grid<Real> wRhs(parent);

  // A matrix U grids
  Grid<Real> uA0(parent);        // diagonal elements in A matrix
  Grid<Real> uAplusi(parent);    // neighbor at i+1
  Grid<Real> uAplusj(parent);    // neighbor at j+1
  Grid<Real> uAplusk(parent);    // neighbor at k+1
  Grid<Real> uAminusi(parent);   // neighbor at i-1
  Grid<Real> uAminusj(parent);   // neighbor at j-1
  Grid<Real> uAminusk(parent);   // neighbor at k-1
  Grid<Real> uAhelper1(parent);  // additional helper grids for off diagonal elements
  Grid<Real> uAhelper2(parent);
  Grid<Real> uAhelper3(parent);
  Grid<Real> uAhelper4(parent);
  Grid<Real> uAhelper5(parent);
  Grid<Real> uAhelper6(parent);
  Grid<Real> uAhelper7(parent);
  Grid<Real> uAhelper8(parent);

  // A matrix V grids
  Grid<Real> vA0(parent);
  Grid<Real> vAplusi(parent);
  Grid<Real> vAplusj(parent);
  Grid<Real> vAplusk(parent);
  Grid<Real> vAminusi(parent);
  Grid<Real> vAminusj(parent);
  Grid<Real> vAminusk(parent);
  Grid<Real> vAhelper1(parent);
  Grid<Real> vAhelper2(parent);
  Grid<Real> vAhelper3(parent);
  Grid<Real> vAhelper4(parent);
  Grid<Real> vAhelper5(parent);
  Grid<Real> vAhelper6(parent);
  Grid<Real> vAhelper7(parent);
  Grid<Real> vAhelper8(parent);

  // A matrix W grids
  Grid<Real> wA0(parent);
  Grid<Real> wAplusi(parent);
  Grid<Real> wAplusj(parent);
  Grid<Real> wAplusk(parent);
  Grid<Real> wAminusi(parent);
  Grid<Real> wAminusj(parent);
  Grid<Real> wAminusk(parent);
  Grid<Real> wAhelper1(parent);
  Grid<Real> wAhelper2(parent);
  Grid<Real> wAhelper3(parent);
  Grid<Real> wAhelper4(parent);
  Grid<Real> wAhelper5(parent);
  Grid<Real> wAhelper6(parent);
  Grid<Real> wAhelper7(parent);
  Grid<Real> wAhelper8(parent);

  // Solution grids for CG solvers
  Grid<Real> uSolution(parent);
  Grid<Real> vSolution(parent);
  Grid<Real> wSolution(parent);

  // Save state of voxel face (fluid or obstacle)
  Grid<int> uState(parent);
  Grid<int> vState(parent);
  Grid<int> wState(parent);

  // Save state of voxel face (fluid or obstacle)
  KnUpdateFaceStates(flags, uState, vState, wState);

  // Main viscosity step: construct A matrices and rhs's in all dimensions
  const blender_manta_Size size = blood_size(flags);
  bld_viscosity_build_x(&size,
                        factor,
                        GRID(uState),
                        GRID(vState),
                        GRID(wState),
                        GRID(vel),
                        GRID(viscosity),
                        GRID(uVolLiquid),
                        GRID(cVolLiquid),
                        GRID(exVolLiquid),
                        GRID(eyVolLiquid),
                        GRID(ezVolLiquid),
                        GRID(uRhs),
                        GRID(uA0),
                        GRID(uAplusi),
                        GRID(uAplusj),
                        GRID(uAplusk),
                        GRID(uAminusi),
                        GRID(uAminusj),
                        GRID(uAminusk),
                        GRID(uAhelper1),
                        GRID(uAhelper2),
                        GRID(uAhelper3),
                        GRID(uAhelper4),
                        GRID(uAhelper5),
                        GRID(uAhelper6),
                        GRID(uAhelper7),
                        GRID(uAhelper8));
  bld_viscosity_build_y(&size,
                        factor,
                        GRID(vState),
                        GRID(uState),
                        GRID(wState),
                        GRID(vel),
                        GRID(viscosity),
                        GRID(vVolLiquid),
                        GRID(cVolLiquid),
                        GRID(exVolLiquid),
                        GRID(eyVolLiquid),
                        GRID(ezVolLiquid),
                        GRID(vRhs),
                        GRID(vA0),
                        GRID(vAplusi),
                        GRID(vAplusj),
                        GRID(vAplusk),
                        GRID(vAminusi),
                        GRID(vAminusj),
                        GRID(vAminusk),
                        GRID(vAhelper1),
                        GRID(vAhelper2),
                        GRID(vAhelper3),
                        GRID(vAhelper4),
                        GRID(vAhelper5),
                        GRID(vAhelper6),
                        GRID(vAhelper7),
                        GRID(vAhelper8));
  bld_viscosity_build_z(&size,
                        factor,
                        GRID(wState),
                        GRID(uState),
                        GRID(vState),
                        GRID(vel),
                        GRID(viscosity),
                        GRID(wVolLiquid),
                        GRID(cVolLiquid),
                        GRID(exVolLiquid),
                        GRID(eyVolLiquid),
                        GRID(ezVolLiquid),
                        GRID(wRhs),
                        GRID(wA0),
                        GRID(wAplusi),
                        GRID(wAplusj),
                        GRID(wAplusk),
                        GRID(wAminusi),
                        GRID(wAminusj),
                        GRID(wAminusk),
                        GRID(wAhelper1),
                        GRID(wAhelper2),
                        GRID(wAhelper3),
                        GRID(wAhelper4),
                        GRID(wAhelper5),
                        GRID(wAhelper6),
                        GRID(wAhelper7),
                        GRID(wAhelper8));

  // CG solver for U
  if (flags.is3D()) {
    vector<Grid<Real> *> uMatA{&uA0,
                               &uAplusi,
                               &uAplusj,
                               &uAplusk,
                               &uAminusi,
                               &uAminusj,
                               &uAminusk,
                               &uAhelper1,
                               &uAhelper2,
                               &uAhelper3,
                               &uAhelper4,
                               &uAhelper5,
                               &uAhelper6,
                               &uAhelper7,
                               &uAhelper8};
    vector<Grid<Real> *> uVecRhs{&vRhs, &wRhs};
    uGcg = new GridCg<ApplyMatrixViscosityU>(
        uSolution, uRhs, uResidual, uSearch, flags, uTmp, uMatA, uVecRhs);
  }
  else {
    errMsg("Viscosity: 2D Matrix application not yet supported in viscosity solver");
  }

  // CG solver for V
  if (flags.is3D()) {
    vector<Grid<Real> *> vMatA{&vA0,
                               &vAplusi,
                               &vAplusj,
                               &vAplusk,
                               &vAminusi,
                               &vAminusj,
                               &vAminusk,
                               &vAhelper1,
                               &vAhelper2,
                               &vAhelper3,
                               &vAhelper4,
                               &vAhelper5,
                               &vAhelper6,
                               &vAhelper7,
                               &vAhelper8};
    vector<Grid<Real> *> vVecRhs{&uRhs, &wRhs};
    vGcg = new GridCg<ApplyMatrixViscosityV>(
        vSolution, vRhs, vResidual, vSearch, flags, vTmp, vMatA, vVecRhs);
  }
  else {
    errMsg("Viscosity: 2D Matrix application not yet supported in viscosity solver");
  }

  // CG solver for W
  if (flags.is3D()) {
    vector<Grid<Real> *> wMatA{&wA0,
                               &wAplusi,
                               &wAplusj,
                               &wAplusk,
                               &wAminusi,
                               &wAminusj,
                               &wAminusk,
                               &wAhelper1,
                               &wAhelper2,
                               &wAhelper3,
                               &wAhelper4,
                               &wAhelper5,
                               &wAhelper6,
                               &wAhelper7,
                               &wAhelper8};
    vector<Grid<Real> *> wVecRhs{&uRhs, &vRhs};
    wGcg = new GridCg<ApplyMatrixViscosityW>(
        wSolution, wRhs, wResidual, wSearch, flags, wTmp, wMatA, wVecRhs);
  }
  else {
    errMsg("Viscosity: 2D Matrix application not yet supported in viscosity solver");
  }

  // Same accuracy for all dimensions
  uGcg->setAccuracy(cgAccuracy);
  vGcg->setAccuracy(cgAccuracy);
  wGcg->setAccuracy(cgAccuracy);

  // CG solve. Preconditioning not supported yet. Instead, U, V, W  can optionally be solved in
  // parallel.
  for (int uIter = 0, vIter = 0, wIter = 0; uIter < maxIter || vIter < maxIter || wIter < maxIter;
       uIter++, vIter++, wIter++)
  {
    if (uIter < maxIter && !uGcg->iterate())
      uIter = maxIter;
    if (vIter < maxIter && !vGcg->iterate())
      vIter = maxIter;
    if (wIter < maxIter && !wGcg->iterate())
      wIter = maxIter;
    // Make sure that next CG iteration has updated rhs grids
    uRhs.copyFrom(uSearch);
    vRhs.copyFrom(vSearch);
    wRhs.copyFrom(wSearch);
  }
  debMsg(
      "Viscosity: solveViscosity() done. "
      "Iterations (u,v,w): ("
          << uGcg->getIterations() << "," << vGcg->getIterations() << "," << wGcg->getIterations()
          << "), "
             "Residual (u,v,w): ("
          << uGcg->getResNorm() << "," << vGcg->getResNorm() << "," << wGcg->getResNorm() << ")",
      2);

  delete uGcg;
  delete vGcg;
  delete wGcg;

  // Apply solutions to global velocity grid
  KnApplyVelocities(vel, uState, vState, wState, uSolution, vSolution, wSolution);
}

//! To use the viscosity plugin, scenes must call this function before solving pressure.
//! Note that the 'volumes' grid uses 2x the base resolution

void applyViscosity(const FlagGrid &flags,
                    const Grid<Real> &phi,
                    MACGrid &vel,
                    Grid<Real> &volumes,
                    Grid<Real> &viscosity,
                    const Real cgAccuracy = 1e-9,
                    const Real cgMaxIterFac = 1.5)
{
  const Real dx = flags.getParent()->getDx();
  const Real dt = flags.getParent()->getDt();

  // Reserve temp grids for volume weight calculation
  FluidSolver *parent = flags.getParent();
  Grid<Real> cVolLiquid(parent);
  Grid<Real> uVolLiquid(parent);
  Grid<Real> vVolLiquid(parent);
  Grid<Real> wVolLiquid(parent);
  Grid<Real> exVolLiquid(parent);
  Grid<Real> eyVolLiquid(parent);
  Grid<Real> ezVolLiquid(parent);

  // Ensure final weight grid gets cleared at every step
  volumes.clear();

  // Save viscous fluid volume in double-sized volumes grid
  computeWeights(phi,
                 volumes,
                 cVolLiquid,
                 uVolLiquid,
                 vVolLiquid,
                 wVolLiquid,
                 exVolLiquid,
                 eyVolLiquid,
                 ezVolLiquid,
                 dx);

  // Set up A matrix and rhs. Solve with CG. Update velocity grid.
  solveViscosity(flags,
                 vel,
                 cVolLiquid,
                 uVolLiquid,
                 vVolLiquid,
                 wVolLiquid,
                 exVolLiquid,
                 eyVolLiquid,
                 ezVolLiquid,
                 viscosity,
                 dt,
                 dx,
                 cgAccuracy,
                 cgMaxIterFac);
}
static PyObject *_W_0(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "applyViscosity", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      const FlagGrid &flags = *_args.getPtr<FlagGrid>("flags", 0, &_lock);
      const Grid<Real> &phi = *_args.getPtr<Grid<Real>>("phi", 1, &_lock);
      MACGrid &vel = *_args.getPtr<MACGrid>("vel", 2, &_lock);
      Grid<Real> &volumes = *_args.getPtr<Grid<Real>>("volumes", 3, &_lock);
      Grid<Real> &viscosity = *_args.getPtr<Grid<Real>>("viscosity", 4, &_lock);
      const Real cgAccuracy = _args.getOpt<Real>("cgAccuracy", 5, 1e-9, &_lock);
      const Real cgMaxIterFac = _args.getOpt<Real>("cgMaxIterFac", 6, 1.5, &_lock);
      _retval = getPyNone();
      applyViscosity(flags, phi, vel, volumes, viscosity, cgAccuracy, cgMaxIterFac);
      _args.check();
    }
    pbFinalizePlugin(parent, "applyViscosity", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("applyViscosity", e.what());
    return 0;
  }
}
static const Pb::Register _RP_applyViscosity("", "applyViscosity", _W_0);
extern "C" {
void PbRegister_applyViscosity()
{
  KEEP_UNUSED(_RP_applyViscosity);
}
}

}  // namespace Manta
