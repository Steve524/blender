/* SPDX-FileCopyrightText: 2011 Tobias Pfaff, Nils Thuerey
 *
 * SPDX-License-Identifier: Apache-2.0 */

/** \file
 * The wavelets are in noisefield.blood. This has the class, which makes the random numbers.
 */

#include "kernel_shim.hh"

#include "grid.h"
#include "noisefield.h"
#include "randomstream.h"

using namespace std;

//*****************************************************************************
// Wavelet noise

#if FLOATINGPOINT_PRECISION == 1
#  define TILENAME "waveletNoiseTile.bin"
#else
#  define TILENAME "waveletNoiseTileD.bin"
#endif

namespace Manta {

int WaveletNoiseField::randomSeed = 13322223;
Real *WaveletNoiseField::mNoiseTile = nullptr;
std::atomic<int> WaveletNoiseField::mNoiseReferenceCount(0);

WaveletNoiseField::WaveletNoiseField(FluidSolver *parent, int fixedSeed, int loadFromFile)
    : PbClass(parent),
      mPosOffset(0.),
      mPosScale(1.),
      mValOffset(0.),
      mValScale(1.),
      mClamp(false),
      mClampNeg(0),
      mClampPos(1),
      mTimeAnim(0),
      mGsInvX(0),
      mGsInvY(0),
      mGsInvZ(0)
{
  Real scale = 1.0 / parent->getGridSize().max();
  mGsInvX = scale;
  mGsInvY = scale;
  mGsInvZ = parent->is3D() ? scale : 1;

  // use global random seed with offset if none is given
  if (fixedSeed == -1) {
    fixedSeed = randomSeed + 123;
  }
  RandomStream randStreamPos(fixedSeed);
  mSeedOffset = Vec3(randStreamPos.getVec3Norm());

  generateTile(loadFromFile);
};

string WaveletNoiseField::toString()
{
  std::ostringstream out;
  out << "NoiseField: name '" << mName << "' "
      << "  pos off=" << mPosOffset << " scale=" << mPosScale << "  val off=" << mValOffset
      << " scale=" << mValScale << "  clamp =" << mClamp << " val=" << mClampNeg << " to "
      << mClampPos << "  timeAni =" << mTimeAnim
      << "  gridInv =" << Vec3(mGsInvX, mGsInvY, mGsInvZ);
  return out.str();
}

void WaveletNoiseField::generateTile(int loadFromFile)
{
  // generate tile
  const int n = NOISE_TILE_SIZE;
  const int n3 = n * n * n, n3d = n3 * 3;

  if (mNoiseTile) {
    mNoiseReferenceCount++;
    return;
  }
  Real *noise3 = new Real[n3d];
  if (loadFromFile) {
    FILE *fp = fopen(TILENAME, "rb");
    if (fp) {
      assertMsg(fread(noise3, sizeof(Real), n3d, fp) == n3d,
                "Failed to read wavelet noise tile, file invalid/corrupt? (" << TILENAME << ") ");
      fclose(fp);
      debMsg("Noise tile loaded from file " TILENAME, 1);
      mNoiseTile = noise3;
      mNoiseReferenceCount++;
      return;
    }
  }

  debMsg("Generating 3x " << n << "^3 noise tile ", 1);
  Real *temp13 = new Real[n3d];
  Real *temp23 = new Real[n3d];

  // initialize
  for (int i = 0; i < n3d; i++) {
    temp13[i] = temp23[i] = noise3[i] = 0.;
  }

  // Step 1. Fill the tile with random numbers in the range -1 to 1.
  RandomStream randStreamTile(randomSeed);
  for (int i = 0; i < n3d; i++) {
    // noise3[i] = (randStream.getReal() + randStream2.getReal()) -1.; // produces repeated
    // values??
    noise3[i] = randStreamTile.getRandNorm(0, 1);
  }

  if (n != 128)
    errMsg("WaveletNoise::Fast 128 mod used, change for non-128 resolution");

  // Remove the coarse-scale contribution, and add an odd-offset version of the noise to itself
  for (int tile = 0; tile < 3; tile++) {
    const size_t start = size_t(tile) * n3;
    bld_noisefield_make_tile(noise3 + start, n3, temp13 + start, n3, temp23 + start, n3);
  }

  mNoiseTile = noise3;
  mNoiseReferenceCount++;
  delete[] temp13;
  delete[] temp23;

  if (loadFromFile) {
    FILE *fp = fopen(TILENAME, "wb");
    if (fp) {
      fwrite(noise3, sizeof(Real), n3d, fp);
      fclose(fp);
      debMsg("Noise field saved to file ", 1);
    }
  }
}

void WaveletNoiseField::computeCoefficients(Grid<Real> &input,
                                            Grid<Real> &tempIn1,
                                            Grid<Real> &tempIn2)
{
  const blender_manta_Size size = blood_size(input);
  bld_noisefield_find_details(&size, GRID(input), GRID(tempIn1), GRID(tempIn2));
}

}  // namespace Manta
