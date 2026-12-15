#pragma once

// An ion on a voxel grid.
//
// Everything else this arm traces is a neutral: it sticks with a probability
// and re-emits diffusely, and its rate law only ever sees a flux. An ion is
// different in the three ways that make plasma etching directional, and all
// three have to be carried, not approximated:
//
//   * it arrives with an ENERGY, drawn from the source distribution, and loses
//     some of it at every glancing reflection;
//   * what it does on arrival depends on the ANGLE OF INCIDENCE against the
//     local surface normal, through the yield Y = A max(sqrt(E)-sqrt(Eth),0)
//     f(theta);
//   * it is absorbed on a steep hit and reflects on a grazing one, into a cone
//     about the specular direction rather than a hemisphere.
//
// The physics is taken from ViennaPS's own ChemicalIon
// (psSurfaceChemistry.hpp) and its helpers in psIonModelUtil.hpp, and this
// class calls the same functions, so the two arms differ only in how a ray
// finds the surface and what normal it meets there.
//
// THE NORMAL IS THE POINT. In a purely thermal mechanism the normal enters
// only through a re-emission direction, and a face normal and a Youngs normal
// give answers that differ in the third decimal. An ion yield depends on
// cos(theta) explicitly, so the 15-60 degrees a face normal is wrong by on a
// tilted surface acts directly on the result. This is the case the two
// estimators exist to be compared on.

#include "psChemicalMechanismIO.hpp"
#include "psIonModelUtil.hpp"
#include "psSurfaceChemistry.hpp"

#include "psVoxelFlux.hpp"

#include <rayParticleLaunch.hpp>
#include <rayReflection.hpp>

namespace viennaps {

using namespace viennacore;

template <class NumericType, int D> class VoxelIonFlux {
  using IonSource = typename ChemicalMechanism<NumericType>::IonSource;
  using IonYield = typename ChemicalMechanism<NumericType>::IonYield;

  const ChemicalMechanism<NumericType> &mech_;
  const viennacs::LatticeMap<NumericType, D> &lattice_;
  const std::vector<NumericType> &fill_;
  const std::vector<int> &material_;
  /// the tracer (source, traversal, sides) and the deposit operators
  VoxelFlux<NumericType, D> walker_;
  viennacs::VoxelAdvance<NumericType, D> areas_;

  NumericType aEnergy_ = 0;
  NumericType minEth_ = 0;

public:
  VoxelIonFlux(const ChemicalMechanism<NumericType> &mech,
               const viennacs::LatticeMap<NumericType, D> &lattice,
               const std::vector<NumericType> &fill,
               const std::vector<int> &material,
               viennacs::NormalEstimator estimator =
                   viennacs::NormalEstimator::FillGradientYoungs)
      : mech_(mech), lattice_(lattice), fill_(fill), material_(material),
        walker_(lattice, fill, estimator), areas_(lattice) {
    const auto &src = mech_.ionSource;
    aEnergy_ = NumericType(1) /
               (NumericType(1) +
                src.n_l * (NumericType(M_PI_2) /
                               (src.inflectAngle * NumericType(M_PI) / 180) -
                           NumericType(1)));
    minEth_ = std::numeric_limits<NumericType>::max();
    for (const auto &y : mech_.ionYields)
      minEth_ = std::min(minEth_, y.Eth);
    if (mech_.ionYields.empty())
      minEth_ = 0;
  }

  void setTraversalEngine(viennaray::TraversalEngine e) {
    walker_.setTraversalEngine(e);
  }

  /// Yield-weighted flux per channel, per cell. Index c follows
  /// mech.ionYields, whose gasIndex names the species each channel writes.
  std::vector<std::vector<NumericType>> trace(size_t numRays,
                                              unsigned seed = 1) const {
    walker_.prepareTransport(); // the walker's rays fly outside its trace()
    const size_t nChannels = mech_.ionYields.size();
    std::vector<std::vector<NumericType>> flux(
        nChannels, std::vector<NumericType>(fill_.size(), NumericType(0)));
    if (nChannels == 0)
      return flux;

    const auto &src = mech_.ionSource;
    const NumericType delta = lattice_.gridDelta();
    const auto &dims = lattice_.dims();

    const auto &tracer = walker_.tracer();
    using Hit = viennaray::CellHit<NumericType, D>;
    using Flight =
        typename VoxelFlux<NumericType, D>::Tracer::Flight;
    const NumericType sourceArea = tracer.sourceArea();

    // The ion's source is far more directional than a neutral's: an exponent
    // of several hundred is a near-collimated beam, which is what makes the
    // sidewalls of a feature see almost no ion flux.
    // The geometric share a ray carries. The source flux is applied per
    // channel at deposit time, because each yield channel writes into its own
    // gas species and those species may declare different fluxes. The
    // level-set arm does the same (gamma[g] = flux[g] * gas[g].sourceFlux).
    // Scaling every channel by channel 0's flux silently halves or doubles
    // the others.
    const NumericType rayRate =
        sourceArea / static_cast<NumericType>(numRays);
    std::vector<NumericType> channelFlux(nChannels);
    for (size_t c = 0; c < nChannels; ++c)
      channelFlux[c] = mech_.gas[mech_.ionYields[c].gasIndex].sourceFlux;

    const NumericType thetaRMin = src.thetaRMin * NumericType(M_PI) / 180;
    const NumericType thetaRMax = src.thetaRMax * NumericType(M_PI) / 180;
    const NumericType inflect = src.inflectAngle * NumericType(M_PI) / 180;
    const NumericType minAngle = src.minAngle * NumericType(M_PI) / 180;

    std::vector<std::vector<NumericType>> collected(
        nChannels, std::vector<NumericType>(fill_.size(), NumericType(0)));

    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    std::vector<std::vector<std::vector<NumericType>>> mine(
        static_cast<size_t>(threads));
    // the rays on the threads as they become free, each with its own stream
    // of the run's seed (viennaray::launchParticles), as for the neutrals
    // (VoxelFlux)
    viennaray::launchParticles(
        static_cast<long long>(numRays), threads,
        static_cast<std::uint64_t>(seed), 64, true,
        [&](int thread) {
          mine[thread].assign(nChannels, std::vector<NumericType>(
                                             fill_.size(), NumericType(0)));
        },
        [&](long long, int thread, RNG &rng) {
          // ViennaRay's SourceRandom (viennaray::BoxSource), the same law as
          // the neutrals with the ion's exponent: 3D sample, projected in 2D
          std::array<NumericType, D> origin{}, direction{};
          tracer.sample(src.exponent, rng, origin, direction);

          NumericType energy = impl::initNormalDistEnergy<NumericType>(
              rng, src.meanEnergy, src.sigmaEnergy);
          NumericType weight = rayRate;

          auto hit = walker_.traceToSurface(origin, direction, rng);
          if (!hit.hit())
            return;
          tracer.fly(
              hit, origin, direction, rng, true, false, 64, nullptr, false,
              [&](const Hit &h, std::array<NumericType, D> &o,
                  std::array<NumericType, D> &dir, int bounce) {
                NumericType dot = 0;
                for (int d = 0; d < D; ++d)
                  dot += dir[d] * h.normal[d];
                const NumericType cosTheta =
                    std::min(NumericType(1), std::max(NumericType(0), -dot));
                const NumericType incAngle = std::acos(cosTheta);
                const NumericType sqrtE = std::sqrt(energy);
                const auto mat = MaterialMap::mapToMaterial(material_[h.cellId]);

                for (size_t c = 0; c < nChannels; ++c) {
                  const auto &y = mech_.ionYields[c];
                  const NumericType A = y.materialA.get(mat);
                  const NumericType Eth = y.materialEth.get(mat);
                  NumericType f;
                  if (y.angularLaw == 1 && y.enhanced) {
                    // Guo and Sawin 2009, Table II (IonYield::angularLaw)
                    const NumericType t =
                        incAngle * NumericType(180) / NumericType(M_PI);
                    f = t <= NumericType(25)
                            ? NumericType(1)
                            : std::max((90 - t) / 65 - (t - 25) * (t - 90) / 5000,
                                       NumericType(0));
                  } else if (y.angularLaw == 1) {
                    // Guo, Bai and Sawin 2009, Eq. (8) (IonYield::angularLaw)
                    const NumericType c = cosTheta;
                    f = std::max(
                        ((((NumericType(-81.70) * c + NumericType(224.03)) * c -
                           NumericType(208.19)) * c + NumericType(67.569)) * c -
                         NumericType(0.711)) * c - NumericType(0.0242),
                        NumericType(0));
                  } else if (y.enhanced) {
                    f = cosTheta < NumericType(0.5)
                            ? std::max(NumericType(3) - NumericType(6) * incAngle /
                                                            NumericType(M_PI),
                                       NumericType(0))
                            : NumericType(1);
                  } else {
                    f = std::max((NumericType(1) +
                                  y.B * (NumericType(1) - cosTheta * cosTheta)) *
                                     cosTheta,
                                 NumericType(0));
                  }
                  const NumericType Y =
                      A * std::max(sqrtE - std::sqrt(Eth), NumericType(0)) * f;
                  if (Y > NumericType(0))
                    walker_.deposit(mine[thread][c], h.index,
                                    Y * weight * channelFlux[c]);
                }

                // A steep hit is absorbed; a grazing one reflects.
                NumericType sticking = 1;
                if (incAngle > thetaRMin)
                  sticking = NumericType(1) -
                             std::min(NumericType(1),
                                      std::max(NumericType(0),
                                               (incAngle - thetaRMin) /
                                                   (thetaRMax - thetaRMin)));
                if (sticking >= NumericType(1))
                  return Flight::Stop;

                const NumericType newEnergy = impl::updateEnergy<NumericType>(
                    rng, energy, incAngle, aEnergy_, inflect, src.n_l);
                if (newEnergy <= minEth_)
                  return Flight::Stop;
                energy = newEnergy;

                Vec3D<NumericType> rayDir3{0, 0, 0}, normal3{0, 0, 0};
                for (int d = 0; d < D; ++d) {
                  rayDir3[d] = dir[d];
                  normal3[d] = h.normal[d];
                }
                const auto newDir =
                    viennaray::ReflectionConedCosine<NumericType, D>(
                        rayDir3, normal3, rng,
                        NumericType(M_PI_2) - std::min(incAngle, minAngle));

                weight *= (NumericType(1) - sticking);
                if (weight <= rayRate * NumericType(1e-4))
                  return Flight::Stop;

                // Restart clear of the interface, as the neutral tracer does.
                std::array<NumericType, D> n{};
                for (int d = 0; d < D; ++d)
                  n[d] = normal3[d];
                walker_.restartClear(h, n, o);
                for (int d = 0; d < D; ++d)
                  dir[d] = newDir[d];
                // at most 200 segments per ion
                return bounce + 1 < 200 ? Flight::Trace : Flight::Stop;
              },
              [](const Hit &h, std::array<NumericType, D> &,
                 std::array<NumericType, D> &) { return h.hit(); });
        },
        [&](int thread) {
#pragma omp critical
          for (size_t c = 0; c < nChannels; ++c)
            for (size_t i = 0; i < mine[thread][c].size(); ++i)
              collected[c][i] += mine[thread][c][i];
        });

    // Rates become flux densities, and are smoothed, exactly as the neutral
    // channels are.
    NumericType faceArea = 1;
    for (int d = 0; d < D - 1; ++d)
      faceArea *= delta;
    size_t sites = 1;
    for (int d = 0; d < D; ++d)
      sites *= static_cast<size_t>(dims[d]);

    std::array<int, D> idx{};
    for (size_t flat = 0; flat < sites; ++flat) {
      size_t rem = flat;
      for (int d = 0; d < D; ++d) {
        idx[d] = static_cast<int>(rem % static_cast<size_t>(dims[d]));
        rem /= static_cast<size_t>(dims[d]);
      }
      const int id = lattice_.cellId(idx);
      if (id < 0)
        continue;
      const NumericType area = walker_.areaAt(idx); // per-trace cache
      if (area <= NumericType(1e-2) * faceArea)
        continue;
      for (size_t c = 0; c < nChannels; ++c)
        flux[c][id] = collected[c][id] / area;
    }
    // Same patch normalisation the neutral channels get: a cell's Youngs area
    // and its share of the deposits partition the interface differently, and
    // for the near-collimated ion beam the mismatch is WORSE than for a
    // neutral, because the beam penetrates the partial cell and loads the
    // solid-side cell hardest. Divide summed deposits by summed area across
    // the band instead of cell by cell.
    for (size_t c = 0; c < nChannels; ++c) {
      walker_.bandNormalise(collected[c], flux[c]);
      walker_.smooth(flux[c], 1);
    }
    return flux;
  }
};

} // namespace viennaps
