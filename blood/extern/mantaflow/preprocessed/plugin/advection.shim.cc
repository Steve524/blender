/* SPDX-FileCopyrightText: 2011 Tobias Pfaff, Nils Thuerey
 *
 * SPDX-License-Identifier: Apache-2.0 */

/** \file
 * The kernels are in advection.blood. This has the functions that call them, and the Python interface.
 */

#include "../kernel_shim.hh"

using namespace std;

namespace Manta {

static void check_orders(const int orderSpace, const int orderTrace)
{
  assertMsg(orderTrace == 1 || orderTrace == 2, "Unknown backtracing order " << orderTrace);
  assertMsg(orderSpace == 1 || orderSpace == 2, "Unknown interpolation order " << orderSpace);
}

template<typename T> struct Kernels;
template<> struct Kernels<Real> {
  static constexpr auto semi_lagrange = bld_advection_semi_lagrange_real;
  static constexpr auto correct = bld_advection_correct_real;
  static constexpr auto clamp = bld_advection_clamp_real;
};
template<> struct Kernels<Vec3> {
  static constexpr auto semi_lagrange = bld_advection_semi_lagrange_vec3;
  static constexpr auto correct = bld_advection_correct_vec3;
  static constexpr auto clamp = bld_advection_clamp_vec3;
};

template<typename T>
static void SemiLagrange(const FlagGrid &flags,
                         const MACGrid &vel,
                         Grid<T> &dst,
                         const Grid<T> &src,
                         Real dt,
                         int orderSpace,
                         int orderTrace)
{
  CellKernel("SemiLagrange", flags, 1, [&](const blender_manta_Range &r) {
    check_orders(orderSpace, orderTrace);
    Kernels<T>::semi_lagrange(
        &r, GRID(vel), GRID(dst), GRID(src), dt, orderSpace == 2, orderTrace == 2);
  });
}

static void SemiLagrangeMAC(const FlagGrid &flags,
                            const MACGrid &vel,
                            MACGrid &dst,
                            const MACGrid &src,
                            Real dt,
                            int orderSpace,
                            int orderTrace)
{
  CellKernel("SemiLagrangeMAC", flags, 1, [&](const blender_manta_Range &r) {
    check_orders(orderSpace, orderTrace);
    bld_advection_semi_lagrange_mac(
        &r, GRID(vel), GRID(dst), GRID(src), dt, orderSpace == 2, orderTrace == 2);
  });
}

template<typename T>
static void MacCormackCorrect(const FlagGrid &flags,
                              Grid<T> &dst,
                              const Grid<T> &old,
                              const Grid<T> &fwd,
                              const Grid<T> &bwd,
                              Real strength)
{
  IndexKernel("MacCormackCorrect", flags, [&](const size_t begin, const size_t num) {
    Kernels<T>::correct(blood_data(flags) + begin,
                        num,
                        blood_data(dst) + begin,
                        num,
                        blood_data(old) + begin,
                        num,
                        blood_data(fwd) + begin,
                        num,
                        blood_data(bwd) + begin,
                        num,
                        strength);
  });
}

static void MacCormackCorrectMAC(const FlagGrid &flags,
                                 MACGrid &dst,
                                 const MACGrid &old,
                                 const MACGrid &fwd,
                                 const MACGrid &bwd,
                                 Real strength)
{
  CellKernel("MacCormackCorrectMAC", flags, 0, [&](const blender_manta_Range &r) {
    bld_advection_correct_mac(
        &r, GRID(flags), GRID(dst), GRID(old), GRID(fwd), GRID(bwd), strength);
  });
}

template<typename T>
static void MacCormackClamp(const FlagGrid &flags,
                            const MACGrid &vel,
                            Grid<T> &dst,
                            const Grid<T> &orig,
                            const Grid<T> &fwd,
                            Real dt,
                            const int clampMode)
{
  CellKernel("MacCormackClamp", flags, 1, [&](const blender_manta_Range &r) {
    Kernels<T>::clamp(
        &r, GRID(flags), GRID(vel), GRID(dst), GRID(orig), GRID(fwd), dt, clampMode == 1);
  });
}

static void MacCormackClampMAC(const FlagGrid &flags,
                               const MACGrid &vel,
                               MACGrid &dst,
                               const MACGrid &orig,
                               const MACGrid &fwd,
                               Real dt,
                               const int clampMode)
{
  CellKernel("MacCormackClampMAC", flags, 1, [&](const blender_manta_Range &r) {
    bld_advection_clamp_mac(
        &r, GRID(flags), GRID(vel), GRID(dst), GRID(orig), GRID(fwd), dt, clampMode == 1);
  });
}

template<class GridType>
void fnAdvectSemiLagrange(FluidSolver *parent,
                          const FlagGrid &flags,
                          const MACGrid &vel,
                          GridType &orig,
                          int order,
                          Real strength,
                          int orderSpace,
                          int clampMode,
                          int orderTrace)
{
  typedef typename GridType::BASETYPE T;

  Real dt = parent->getDt();

  // forward step
  GridType fwd(parent);
  SemiLagrange<T>(flags, vel, fwd, orig, dt, orderSpace, orderTrace);

  if (order == 1) {
    orig.swap(fwd);
  }
  else if (order == 2) {  // MacCormack
    GridType bwd(parent);
    GridType newGrid(parent);

    // bwd <- backwards step
    SemiLagrange<T>(flags, vel, bwd, fwd, -dt, orderSpace, orderTrace);

    // newGrid <- compute correction
    MacCormackCorrect<T>(flags, newGrid, orig, fwd, bwd, strength);

    // clamp values
    MacCormackClamp<T>(flags, vel, newGrid, orig, fwd, dt, clampMode);

    orig.swap(newGrid);
  }
}

void applyOutflowBC(const FlagGrid &flags, MACGrid &vel, const MACGrid &velPrev, double timeStep)
{
  MACGrid velDst(vel.getParent());  // do not overwrite vel while it is read
  const Real time = max(1.0, timeStep * 4);
  CellKernel("extrapolateVelConvectiveBC", flags, 0, [&](const blender_manta_Range &r) {
    bld_advection_extrapolate(&r, GRID(flags), GRID(vel), GRID(velDst), GRID(velPrev), time);
  });
  IndexKernel("copyChangedVels", flags, [&](const size_t begin, const size_t num) {
    bld_advection_copy_outflow(blood_data(flags) + begin,
                               num,
                               blood_data(velDst) + begin,
                               num,
                               blood_data(vel) + begin,
                               num);
  });
}

//! prevent parts of the surface getting "stuck" in obstacle regions
void resetPhiInObs(const FlagGrid &flags, Grid<Real> &sdf)
{
  IndexKernel("knResetPhiInObs", flags, [&](const size_t begin, const size_t num) {
    bld_advection_reset_in_obstacles(
        blood_data(flags) + begin, num, blood_data(sdf) + begin, num);
  });
}
static PyObject *_W_0(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "resetPhiInObs", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      const FlagGrid &flags = *_args.getPtr<FlagGrid>("flags", 0, &_lock);
      Grid<Real> &sdf = *_args.getPtr<Grid<Real>>("sdf", 1, &_lock);
      _retval = getPyNone();
      resetPhiInObs(flags, sdf);
      _args.check();
    }
    pbFinalizePlugin(parent, "resetPhiInObs", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("resetPhiInObs", e.what());
    return 0;
  }
}
static const Pb::Register _RP_resetPhiInObs("", "resetPhiInObs", _W_0);
extern "C" {
void PbRegister_resetPhiInObs()
{
  KEEP_UNUSED(_RP_resetPhiInObs);
}
}

// advection main calls
//! template function for performing SL advection: specialized version for MAC grids
template<>
void fnAdvectSemiLagrange<MACGrid>(FluidSolver *parent,
                                   const FlagGrid &flags,
                                   const MACGrid &vel,
                                   MACGrid &orig,
                                   int order,
                                   Real strength,
                                   int orderSpace,
                                   int clampMode,
                                   int orderTrace)
{
  Real dt = parent->getDt();

  // forward step
  MACGrid fwd(parent);
  SemiLagrangeMAC(flags, vel, fwd, orig, dt, orderSpace, orderTrace);

  if (orderSpace != 1) {
    debMsg("Warning higher order for MAC grids not yet implemented...", 1);
  }

  if (order == 1) {
    applyOutflowBC(flags, fwd, orig, dt);
    orig.swap(fwd);
  }
  else if (order == 2) {  // MacCormack
    MACGrid bwd(parent);
    MACGrid newGrid(parent);

    // bwd <- backwards step
    SemiLagrangeMAC(flags, vel, bwd, fwd, -dt, orderSpace, orderTrace);

    // newGrid <- compute correction
    MacCormackCorrectMAC(flags, newGrid, orig, fwd, bwd, strength);

    // clamp values
    MacCormackClampMAC(flags, vel, newGrid, orig, fwd, dt, clampMode);

    applyOutflowBC(flags, newGrid, orig, dt);
    orig.swap(newGrid);
  }
}

//! Perform semi-lagrangian advection of target Real- or Vec3 grid
//! Open boundary handling needs information about width of border
//! Clamping modes: 1 regular clamp leading to more overshoot and sharper results, 2 revert to 1st
//! order slightly smoother less overshoot (enable when 1 gives artifacts)

void advectSemiLagrange(const FlagGrid *flags,
                        const MACGrid *vel,
                        GridBase *grid,
                        int order = 1,
                        Real strength = 1.0,
                        int orderSpace = 1,
                        bool openBounds = false,
                        int boundaryWidth = -1,
                        int clampMode = 2,
                        int orderTrace = 1)
{
  assertMsg(order == 1 || order == 2,
            "AdvectSemiLagrange: Only order 1 (regular SL) and 2 (MacCormack) supported");
  if ((boundaryWidth != -1) || (openBounds)) {
    debMsg(
        "Warning: boundaryWidth and openBounds parameters in AdvectSemiLagrange plugin are "
        "deprecated (and have no more effect), please remove.",
        0);
  }

  // determine type of grid
  if (grid->getType() & GridBase::TypeReal) {
    fnAdvectSemiLagrange<Grid<Real>>(flags->getParent(),
                                     *flags,
                                     *vel,
                                     *((Grid<Real> *)grid),
                                     order,
                                     strength,
                                     orderSpace,
                                     clampMode,
                                     orderTrace);
  }
  else if (grid->getType() & GridBase::TypeMAC) {
    fnAdvectSemiLagrange<MACGrid>(flags->getParent(),
                                  *flags,
                                  *vel,
                                  *((MACGrid *)grid),
                                  order,
                                  strength,
                                  orderSpace,
                                  clampMode,
                                  orderTrace);
  }
  else if (grid->getType() & GridBase::TypeVec3) {
    fnAdvectSemiLagrange<Grid<Vec3>>(flags->getParent(),
                                     *flags,
                                     *vel,
                                     *((Grid<Vec3> *)grid),
                                     order,
                                     strength,
                                     orderSpace,
                                     clampMode,
                                     orderTrace);
  }
  else
    errMsg("AdvectSemiLagrange: Grid Type is not supported (only Real, Vec3, MAC, Levelset)");
}
static PyObject *_W_1(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "advectSemiLagrange", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      const FlagGrid *flags = _args.getPtr<FlagGrid>("flags", 0, &_lock);
      const MACGrid *vel = _args.getPtr<MACGrid>("vel", 1, &_lock);
      GridBase *grid = _args.getPtr<GridBase>("grid", 2, &_lock);
      int order = _args.getOpt<int>("order", 3, 1, &_lock);
      Real strength = _args.getOpt<Real>("strength", 4, 1.0, &_lock);
      int orderSpace = _args.getOpt<int>("orderSpace", 5, 1, &_lock);
      bool openBounds = _args.getOpt<bool>("openBounds", 6, false, &_lock);
      int boundaryWidth = _args.getOpt<int>("boundaryWidth", 7, -1, &_lock);
      int clampMode = _args.getOpt<int>("clampMode", 8, 2, &_lock);
      int orderTrace = _args.getOpt<int>("orderTrace", 9, 1, &_lock);
      _retval = getPyNone();
      advectSemiLagrange(flags,
                         vel,
                         grid,
                         order,
                         strength,
                         orderSpace,
                         openBounds,
                         boundaryWidth,
                         clampMode,
                         orderTrace);
      _args.check();
    }
    pbFinalizePlugin(parent, "advectSemiLagrange", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("advectSemiLagrange", e.what());
    return 0;
  }
}
static const Pb::Register _RP_advectSemiLagrange("", "advectSemiLagrange", _W_1);
extern "C" {
void PbRegister_advectSemiLagrange()
{
  KEEP_UNUSED(_RP_advectSemiLagrange);
}
}

}  // namespace Manta
