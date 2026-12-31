/* SPDX-FileCopyrightText: 2011 Tobias Pfaff, Nils Thuerey
 *
 * SPDX-License-Identifier: Apache-2.0 */

/** \file
 * The steps are in conjugategrad.blood. This has the solver that calls them, and the Python
 * interface.
 */

#include "../kernel_shim.hh"

#include "commonkernels.h"
#include "conjugategrad.h"

using namespace std;
namespace Manta {

const int CG_DEBUGLEVEL = 3;

//*****************************************************************************
//  Precondition helpers

//! Preconditioning a la Wavelet Turbulence (needs 4 add. grids)
void InitPreconditionIncompCholesky(const FlagGrid &flags,
                                    Grid<Real> &A0,
                                    Grid<Real> &Ai,
                                    Grid<Real> &Aj,
                                    Grid<Real> &Ak,
                                    Grid<Real> &orgA0,
                                    Grid<Real> &orgAi,
                                    Grid<Real> &orgAj,
                                    Grid<Real> &orgAk)
{
  // compute IC according to Golub and Van Loan
  A0.copyFrom(orgA0);
  Ai.copyFrom(orgAi);
  Aj.copyFrom(orgAj);
  Ak.copyFrom(orgAk);

  const blender_manta_Size size = blood_size(flags);
  bld_conjugategrad_init_cholesky(&size, GRID(flags), GRID(A0), GRID(Ai), GRID(Aj), GRID(Ak));

  // invert A0 for faster computation later
  InvertCheckFluid(flags, A0);
};

//! Preconditioning using modified IC ala Bridson (needs 1 add. grid)
void InitPreconditionModifiedIncompCholesky2(const FlagGrid &flags,
                                             Grid<Real> &Aprecond,
                                             Grid<Real> &A0,
                                             Grid<Real> &Ai,
                                             Grid<Real> &Aj,
                                             Grid<Real> &Ak)
{
  // compute IC according to Golub and Van Loan
  Aprecond.clear();

  const blender_manta_Size size = blood_size(flags);
  bld_conjugategrad_init_modified(
      &size, GRID(flags), GRID(Aprecond), GRID(A0), GRID(Ai), GRID(Aj), GRID(Ak));
};

//! Preconditioning using multigrid ala Dick et al.
void InitPreconditionMultigrid(
    GridMg *MG, Grid<Real> &A0, Grid<Real> &Ai, Grid<Real> &Aj, Grid<Real> &Ak, Real mAccuracy)
{
  // build multigrid hierarchy if necessary
  if (!MG->isASet())
    MG->setA(&A0, &Ai, &Aj, &Ak);
  MG->setCoarsestLevelAccuracy(mAccuracy * 1E-4);
  MG->setSmoothing(1, 1);
};

//! Apply WT-style ICP
void ApplyPreconditionIncompCholesky(Grid<Real> &dst,
                                     Grid<Real> &Var1,
                                     const FlagGrid &flags,
                                     Grid<Real> &A0,
                                     Grid<Real> &Ai,
                                     Grid<Real> &Aj,
                                     Grid<Real> &Ak,
                                     Grid<Real> &orgA0,
                                     Grid<Real> &orgAi,
                                     Grid<Real> &orgAj,
                                     Grid<Real> &orgAk)
{

  const blender_manta_Size size = blood_size(flags);
  bld_conjugategrad_apply_cholesky(
      &size, GRID(flags), GRID(dst), GRID(Var1), GRID(A0), GRID(Ai), GRID(Aj), GRID(Ak));
}

//! Apply Bridson-style mICP
void ApplyPreconditionModifiedIncompCholesky2(Grid<Real> &dst,
                                              Grid<Real> &Var1,
                                              const FlagGrid &flags,
                                              Grid<Real> &Aprecond,
                                              Grid<Real> &A0,
                                              Grid<Real> &Ai,
                                              Grid<Real> &Aj,
                                              Grid<Real> &Ak)
{
  const blender_manta_Size size = blood_size(flags);
  bld_conjugategrad_apply_modified(
      &size, GRID(flags), GRID(dst), GRID(Var1), GRID(Aprecond), GRID(Ai), GRID(Aj), GRID(Ak));
}

//! Perform one Multigrid VCycle
void ApplyPreconditionMultigrid(GridMg *pMG, Grid<Real> &dst, Grid<Real> &Var1)
{
  // one VCycle on "A*dst = Var1" with initial guess dst=0
  pMG->setRhs(Var1);
  pMG->doVCycle(dst);
}

//*****************************************************************************
// Kernels

//! Kernel: Compute the dot product between two Real grids
/*! Uses double precision internally */

static double GridDotProduct(const Grid<Real> &a, const Grid<Real> &b)
{
  return IndexReduce::run(
      "GridDotProduct",
      a,
      0.0,
      [&](const size_t begin, const size_t num, const double sum) {
        return bld_conjugategrad_dot(PART(a), PART(b), sum);
      },
      [](const double a, const double b) { return a + b; });
}

//! Kernel: update search vector

static void UpdateSearchVec(Grid<Real> &dst, Grid<Real> &src, Real factor)
{
  IndexKernel("UpdateSearchVec", dst, [&](const size_t begin, const size_t num) {
    bld_conjugategrad_update_search(PART(dst), PART(src), factor);
  });
}

//*****************************************************************************
// CG class

using Matrices = std::vector<Grid<Real> *>;

/* The kernels in the header are only used to select one of these. */
template<class APPLYMAT>
static void apply_matrix(const FlagGrid &flags,
                         Grid<Real> &dst,
                         const Grid<Real> &src,
                         const Matrices &matrix,
                         const Matrices &others);

template<>
void apply_matrix<ApplyMatrix>(const FlagGrid &flags,
                               Grid<Real> &dst,
                               const Grid<Real> &src,
                               const Matrices &matrix,
                               const Matrices & /*others*/)
{
  IndexKernel("ApplyMatrix", flags, [&](const size_t begin, const size_t num) {
    if (matrix.size() != 4)
      errMsg("ConjugateGrad: Invalid A matrix in apply matrix step");
    bld_conjugategrad_multiply(begin,
                               num,
                               flags.getStrideY(),
                               flags.getStrideZ(),
                               GRID(flags),
                               GRID(dst),
                               GRID(src),
                               GRID(*matrix[0]),
                               GRID(*matrix[1]),
                               GRID(*matrix[2]),
                               GRID(*matrix[3]));
  });
}

template<>
void apply_matrix<ApplyMatrix2D>(const FlagGrid &flags,
                                 Grid<Real> &dst,
                                 const Grid<Real> &src,
                                 const Matrices &matrix,
                                 const Matrices & /*others*/)
{
  IndexKernel("ApplyMatrix2D", flags, [&](const size_t begin, const size_t num) {
    if (matrix.size() != 3)
      errMsg("ConjugateGrad: Invalid A matrix in apply matrix step");
    bld_conjugategrad_multiply(begin,
                               num,
                               flags.getStrideY(),
                               0,
                               GRID(flags),
                               GRID(dst),
                               GRID(src),
                               GRID(*matrix[0]),
                               GRID(*matrix[1]),
                               GRID(*matrix[2]),
                               nullptr,
                               0);
  });
}

static void apply_viscosity(const char *name,
                            const FlagGrid &flags,
                            const size_t a,
                            const size_t b,
                            const size_t c,
                            Grid<Real> &dst,
                            const Grid<Real> &src,
                            const Matrices &matrix,
                            const Matrices &others)
{
  CellKernel(name, flags, 1, [&](const blender_manta_Range &r) {
    if (matrix.size() != 15)
      errMsg("ConjugateGrad: Invalid A matrix in apply matrix step");
    if (others.size() != 2)
      errMsg("ConjugateGrad: Invalid rhs vector in apply matrix step");
    bld_conjugategrad_multiply_viscosity(&r,
                                         a,
                                         b,
                                         c,
                                         GRID(dst),
                                         GRID(src),
                                         GRID(*others[0]),
                                         GRID(*others[1]),
                                         GRID(*matrix[0]),
                                         GRID(*matrix[1]),
                                         GRID(*matrix[2]),
                                         GRID(*matrix[3]),
                                         GRID(*matrix[4]),
                                         GRID(*matrix[5]),
                                         GRID(*matrix[6]),
                                         GRID(*matrix[7]),
                                         GRID(*matrix[8]),
                                         GRID(*matrix[9]),
                                         GRID(*matrix[10]),
                                         GRID(*matrix[11]),
                                         GRID(*matrix[12]),
                                         GRID(*matrix[13]),
                                         GRID(*matrix[14]));
  });
}

template<>
void apply_matrix<ApplyMatrixViscosityU>(const FlagGrid &flags,
                                         Grid<Real> &dst,
                                         const Grid<Real> &src,
                                         const Matrices &matrix,
                                         const Matrices &others)
{
  apply_viscosity("ApplyMatrixViscosityU",
                  flags,
                  flags.getStrideX(),
                  flags.getStrideY(),
                  flags.getStrideZ(),
                  dst,
                  src,
                  matrix,
                  others);
}

template<>
void apply_matrix<ApplyMatrixViscosityV>(const FlagGrid &flags,
                                         Grid<Real> &dst,
                                         const Grid<Real> &src,
                                         const Matrices &matrix,
                                         const Matrices &others)
{
  apply_viscosity("ApplyMatrixViscosityV",
                  flags,
                  flags.getStrideY(),
                  flags.getStrideX(),
                  flags.getStrideZ(),
                  dst,
                  src,
                  matrix,
                  others);
}

template<>
void apply_matrix<ApplyMatrixViscosityW>(const FlagGrid &flags,
                                         Grid<Real> &dst,
                                         const Grid<Real> &src,
                                         const Matrices &matrix,
                                         const Matrices &others)
{
  apply_viscosity("ApplyMatrixViscosityW",
                  flags,
                  flags.getStrideZ(),
                  flags.getStrideX(),
                  flags.getStrideY(),
                  dst,
                  src,
                  matrix,
                  others);
}

static void add_scaled(Grid<Real> &dst, const Grid<Real> &src, const Real factor)
{
  IndexKernel("gridScaledAdd", dst, [&](const size_t begin, const size_t num) {
    bld_conjugategrad_add_scaled(PART(dst), PART(src), factor);
  });
}

template<class APPLYMAT>
GridCg<APPLYMAT>::GridCg(Grid<Real> &dst,
                         Grid<Real> &rhs,
                         Grid<Real> &residual,
                         Grid<Real> &search,
                         const FlagGrid &flags,
                         Grid<Real> &tmp,
                         std::vector<Grid<Real> *> matrixAVec,
                         std::vector<Grid<Real> *> rhsVec)
    : GridCgInterface(),
      mInited(false),
      mIterations(0),
      mDst(dst),
      mRhs(rhs),
      mResidual(residual),
      mSearch(search),
      mFlags(flags),
      mTmp(tmp),
      mMatrixA(matrixAVec),
      mVecRhs(rhsVec),
      mPcMethod(PC_None),
      mpPCA0(nullptr),
      mpPCAi(nullptr),
      mpPCAj(nullptr),
      mpPCAk(nullptr),
      mMG(nullptr),
      mSigma(0.),
      mAccuracy(VECTOR_EPSILON),
      mResNorm(1e20)
{
}

template<class APPLYMAT> void GridCg<APPLYMAT>::doInit()
{
  mInited = true;
  mIterations = 0;

  mDst.clear();
  mResidual.copyFrom(mRhs);  // p=0, residual = b

  if (mPcMethod == PC_ICP) {
    assertMsg(mDst.is3D(), "ICP only supports 3D grids so far");
    InitPreconditionIncompCholesky(mFlags,
                                   *mpPCA0,
                                   *mpPCAi,
                                   *mpPCAj,
                                   *mpPCAk,
                                   *mMatrixA[0],
                                   *mMatrixA[1],
                                   *mMatrixA[2],
                                   *mMatrixA[3]);
    ApplyPreconditionIncompCholesky(mTmp,
                                    mResidual,
                                    mFlags,
                                    *mpPCA0,
                                    *mpPCAi,
                                    *mpPCAj,
                                    *mpPCAk,
                                    *mMatrixA[0],
                                    *mMatrixA[1],
                                    *mMatrixA[2],
                                    *mMatrixA[3]);
  }
  else if (mPcMethod == PC_mICP) {
    assertMsg(mDst.is3D(), "mICP only supports 3D grids so far");
    InitPreconditionModifiedIncompCholesky2(
        mFlags, *mpPCA0, *mMatrixA[0], *mMatrixA[1], *mMatrixA[2], *mMatrixA[3]);
    ApplyPreconditionModifiedIncompCholesky2(
        mTmp, mResidual, mFlags, *mpPCA0, *mMatrixA[0], *mMatrixA[1], *mMatrixA[2], *mMatrixA[3]);
  }
  else if (mPcMethod == PC_MGP) {
    InitPreconditionMultigrid(
        mMG, *mMatrixA[0], *mMatrixA[1], *mMatrixA[2], *mMatrixA[3], mAccuracy);
    ApplyPreconditionMultigrid(mMG, mTmp, mResidual);
  }
  else {
    mTmp.copyFrom(mResidual);
  }

  mSearch.copyFrom(mTmp);
  mSigma = GridDotProduct(mTmp, mResidual);
}

template<class APPLYMAT> bool GridCg<APPLYMAT>::iterate()
{
  if (!mInited)
    doInit();

  mIterations++;

  // create matrix application operator passed as template argument,
  // this could reinterpret the mpA pointers (not so clean right now)
  // tmp = applyMat(search)

  apply_matrix<APPLYMAT>(mFlags, mTmp, mSearch, mMatrixA, mVecRhs);

  // alpha = sigma/dot(tmp, search)
  Real dp = GridDotProduct(mTmp, mSearch);
  Real alpha = 0.;
  if (fabs(dp) > 0.)
    alpha = mSigma / (Real)dp;

  add_scaled(mDst, mSearch, alpha);     // dst += search * alpha
  add_scaled(mResidual, mTmp, -alpha);  // residual += tmp * -alpha

  if (mPcMethod == PC_ICP)
    ApplyPreconditionIncompCholesky(mTmp,
                                    mResidual,
                                    mFlags,
                                    *mpPCA0,
                                    *mpPCAi,
                                    *mpPCAj,
                                    *mpPCAk,
                                    *mMatrixA[0],
                                    *mMatrixA[1],
                                    *mMatrixA[2],
                                    *mMatrixA[3]);
  else if (mPcMethod == PC_mICP)
    ApplyPreconditionModifiedIncompCholesky2(
        mTmp, mResidual, mFlags, *mpPCA0, *mMatrixA[0], *mMatrixA[1], *mMatrixA[2], *mMatrixA[3]);
  else if (mPcMethod == PC_MGP)
    ApplyPreconditionMultigrid(mMG, mTmp, mResidual);
  else
    mTmp.copyFrom(mResidual);

  // use the l2 norm of the residual for convergence check? (usually max norm is recommended
  // instead)
  if (this->mUseL2Norm) {
    mResNorm = GridSumSqr(mResidual).sum;
  }
  else {
    mResNorm = mResidual.getMaxAbs();
  }

  // abort here to safe some work...
  if (mResNorm < mAccuracy) {
    mSigma = mResNorm;  // this will be returned later on to the caller...
    return false;
  }

  Real sigmaNew = GridDotProduct(mTmp, mResidual);
  Real beta = sigmaNew / mSigma;

  // search =  tmp + beta * search
  UpdateSearchVec(mSearch, mTmp, beta);

  debMsg("GridCg::iterate i=" << mIterations << " sigmaNew=" << sigmaNew << " sigmaLast=" << mSigma
                              << " alpha=" << alpha << " beta=" << beta << " ",
         CG_DEBUGLEVEL);
  mSigma = sigmaNew;

  if (!(mResNorm < 1e35)) {
    if (mPcMethod == PC_MGP) {
      // diverging solves can be caused by the static multigrid mode, we cannot detect this here,
      // though only the pressure solve call "knows" whether the MG is static or dynamics...
      debMsg(
          "GridCg::iterate: Warning - this diverging solve can be caused by the 'static' mode of "
          "the MG preconditioner. If the static mode is active, try switching to dynamic.",
          1);
    }
    errMsg("GridCg::iterate: The CG solver diverged, residual norm > 1e30, stopping.");
  }

  // debMsg("PB-CG-Norms::p"<<sqrt( GridOpNormNosqrt(mpDst, mpFlags).getValue() ) <<"
  // search"<<sqrt( GridOpNormNosqrt(mpSearch, mpFlags).getValue(), CG_DEBUGLEVEL ) <<" res"<<sqrt(
  // GridOpNormNosqrt(mpResidual, mpFlags).getValue() ) <<" tmp"<<sqrt( GridOpNormNosqrt(mpTmp,
  // mpFlags).getValue() ), CG_DEBUGLEVEL ); // debug
  return true;
}

template<class APPLYMAT> void GridCg<APPLYMAT>::solve(int maxIter)
{
  for (int iter = 0; iter < maxIter; iter++) {
    if (!iterate())
      iter = maxIter;
  }
  return;
}

static bool gPrint2dWarning = true;
template<class APPLYMAT>
void GridCg<APPLYMAT>::setICPreconditioner(
    PreconditionType method, Grid<Real> *A0, Grid<Real> *Ai, Grid<Real> *Aj, Grid<Real> *Ak)
{
  assertMsg(method == PC_ICP || method == PC_mICP,
            "GridCg<APPLYMAT>::setICPreconditioner: Invalid method specified.");

  mPcMethod = method;
  if ((!A0->is3D())) {
    if (gPrint2dWarning) {
      debMsg("ICP/mICP pre-conditioning only supported in 3D for now, disabling it.", 1);
      gPrint2dWarning = false;
    }
    mPcMethod = PC_None;
  }
  mpPCA0 = A0;
  mpPCAi = Ai;
  mpPCAj = Aj;
  mpPCAk = Ak;
}

template<class APPLYMAT>
void GridCg<APPLYMAT>::setMGPreconditioner(PreconditionType method, GridMg *MG)
{
  assertMsg(method == PC_MGP, "GridCg<APPLYMAT>::setMGPreconditioner: Invalid method specified.");

  mPcMethod = method;
  mMG = MG;
}

// explicit instantiation
template class GridCg<ApplyMatrix>;
template class GridCg<ApplyMatrix2D>;
template class GridCg<ApplyMatrixViscosityU>;
template class GridCg<ApplyMatrixViscosityV>;
template class GridCg<ApplyMatrixViscosityW>;

//*****************************************************************************
// diffusion for real and vec grids, e.g. for viscosity

//! do a CG solve for diffusion; note: diffusion coefficient alpha given in grid space,
//  rescale in python file for discretization independence (or physical correspondence)
//  see lidDrivenCavity.py for an example

void cgSolveDiffusion(const FlagGrid &flags,
                      GridBase &grid,
                      Real alpha = 0.25,
                      Real cgMaxIterFac = 1.0,
                      Real cgAccuracy = 1e-4)
{
  // reserve temp grids
  FluidSolver *parent = flags.getParent();
  Grid<Real> rhs(parent);
  Grid<Real> residual(parent), search(parent), tmp(parent);
  Grid<Real> A0(parent), Ai(parent), Aj(parent), Ak(parent);

  // setup matrix and boundaries
  FlagGrid flagsDummy(parent);
  flagsDummy.setConst(FlagGrid::TypeFluid);
  MakeLaplaceMatrix(flagsDummy, A0, Ai, Aj, Ak);

  FOR_IJK(flags)
  {
    if (flags.isObstacle(i, j, k)) {
      Ai(i, j, k) = Aj(i, j, k) = Ak(i, j, k) = 0.0;
      A0(i, j, k) = 1.0;
    }
    else {
      Ai(i, j, k) *= alpha;
      Aj(i, j, k) *= alpha;
      Ak(i, j, k) *= alpha;
      A0(i, j, k) *= alpha;
      A0(i, j, k) += 1.;
    }
  }

  GridCgInterface *gcg;
  // note , no preconditioning for now...
  const int maxIter = (int)(cgMaxIterFac * flags.getSize().max()) * (flags.is3D() ? 1 : 4);

  if (grid.getType() & GridBase::TypeReal) {
    Grid<Real> &u = ((Grid<Real> &)grid);
    rhs.copyFrom(u);
    vector<Grid<Real> *> matA{&A0, &Ai, &Aj};

    if (flags.is3D()) {
      matA.push_back(&Ak);
      gcg = new GridCg<ApplyMatrix>(u, rhs, residual, search, flags, tmp, matA);
    }
    else {
      gcg = new GridCg<ApplyMatrix2D>(u, rhs, residual, search, flags, tmp, matA);
    }

    gcg->setAccuracy(cgAccuracy);
    gcg->solve(maxIter);

    debMsg("FluidSolver::solveDiffusion iterations:" << gcg->getIterations()
                                                     << ", res:" << gcg->getSigma(),
           CG_DEBUGLEVEL);
  }
  else if ((grid.getType() & GridBase::TypeVec3) || (grid.getType() & GridBase::TypeMAC)) {
    Grid<Vec3> &vec = ((Grid<Vec3> &)grid);
    Grid<Real> u(parent);
    vector<Grid<Real> *> matA{&A0, &Ai, &Aj};

    // core solve is same as for a regular real grid
    if (flags.is3D()) {
      matA.push_back(&Ak);
      gcg = new GridCg<ApplyMatrix>(u, rhs, residual, search, flags, tmp, matA);
    }
    else {
      gcg = new GridCg<ApplyMatrix2D>(u, rhs, residual, search, flags, tmp, matA);
    }

    gcg->setAccuracy(cgAccuracy);

    // diffuse every component separately
    for (int component = 0; component < (grid.is3D() ? 3 : 2); ++component) {
      getComponent(vec, u, component);
      gcg->forceReinit();

      rhs.copyFrom(u);
      gcg->solve(maxIter);
      debMsg("FluidSolver::solveDiffusion vec3, iterations:" << gcg->getIterations()
                                                             << ", res:" << gcg->getSigma(),
             CG_DEBUGLEVEL);

      setComponent(u, vec, component);
    }
  }
  else {
    errMsg("cgSolveDiffusion: Grid Type is not supported (only Real, Vec3, MAC, or Levelset)");
  }

  delete gcg;
}
static PyObject *_W_0(PyObject *_self, PyObject *_linargs, PyObject *_kwds)
{
  try {
    PbArgs _args(_linargs, _kwds);
    FluidSolver *parent = _args.obtainParent();
    bool noTiming = _args.getOpt<bool>("notiming", -1, 0);
    pbPreparePlugin(parent, "cgSolveDiffusion", !noTiming);
    PyObject *_retval = nullptr;
    {
      ArgLocker _lock;
      const FlagGrid &flags = *_args.getPtr<FlagGrid>("flags", 0, &_lock);
      GridBase &grid = *_args.getPtr<GridBase>("grid", 1, &_lock);
      Real alpha = _args.getOpt<Real>("alpha", 2, 0.25, &_lock);
      Real cgMaxIterFac = _args.getOpt<Real>("cgMaxIterFac", 3, 1.0, &_lock);
      Real cgAccuracy = _args.getOpt<Real>("cgAccuracy", 4, 1e-4, &_lock);
      _retval = getPyNone();
      cgSolveDiffusion(flags, grid, alpha, cgMaxIterFac, cgAccuracy);
      _args.check();
    }
    pbFinalizePlugin(parent, "cgSolveDiffusion", !noTiming);
    return _retval;
  }
  catch (std::exception &e) {
    pbSetError("cgSolveDiffusion", e.what());
    return 0;
  }
}
static const Pb::Register _RP_cgSolveDiffusion("", "cgSolveDiffusion", _W_0);
extern "C" {
void PbRegister_cgSolveDiffusion()
{
  KEEP_UNUSED(_RP_cgSolveDiffusion);
}
}

};  // namespace Manta
