#pragma once

#include "psProcessParams.hpp"

#include <vcPointData.hpp>
#include <vcSmartPointer.hpp>

#include <vector>

namespace viennaps {

using namespace viennacore;

template <typename NumericType> class SurfaceModel {
protected:
  SmartPointer<PointData<NumericType>> coverages = nullptr;
  SmartPointer<PointData<NumericType>> surfaceData = nullptr;
  SmartPointer<ProcessParams<NumericType>> processParams = nullptr;

public:
  virtual ~SurfaceModel() = default;

  virtual void initializeCoverages(unsigned numGeometryPoints) {
    // if no coverages get initialized here, they won't be used at all
  }

  virtual void initializeProcessParameters() {
    // if no process parameters get initialized here, they won't be used at all
  }

  virtual void initializeSurfaceData(unsigned numGeometryPoints) {
    // if no surface data get initialized here, they won't be used at all
  }

  virtual void
  setSurfaceCoordinates(const std::vector<Vec3D<NumericType>> &coordinates) {}

  virtual void setTimeStep(NumericType dt) {}

  /// Suppress a model's DIAGNOSTIC accumulators for a throwaway evaluation.
  /// psFluxProcessStrategy::predictTimeStep sizes the first advection step by
  /// solving the coverages and evaluating the velocities on a scratch copy,
  /// then discarding both; a model that accumulates per-step statistics inside
  /// calculateVelocities would otherwise book a step that never happened. Only
  /// counters may respond, and the velocities returned must not change.
  virtual void setDiagnosticTally(bool on) {}

  virtual SmartPointer<std::vector<NumericType>>
  calculateVelocities(SmartPointer<PointData<NumericType>> fluxes,
                      const std::vector<Vec3D<NumericType>> &coordinates,
                      const std::vector<NumericType> &materialIds) {
    return nullptr;
  }

  virtual void updateCoverages(SmartPointer<PointData<NumericType>> fluxes,
                               const std::vector<NumericType> &materialIds) {}

  virtual void updateCoveragesFromDesorption(
      SmartPointer<PointData<NumericType>> desorptionFluxes,
      const std::vector<NumericType> &materialIds) {}

  virtual std::optional<std::vector<NumericType>>
  getDesorptionWeights(const std::vector<NumericType> &materialIds) const {
    return std::nullopt;
  }

  virtual std::optional<std::unordered_map<std::string, NumericType>>
  getDiffusionCoefficients() const {
    return std::nullopt;
  }

  // non-virtual functions
  auto getCoverages() const { return coverages; }

  auto getProcessParameters() const { return processParams; }

  auto getSurfaceData() const { return surfaceData; }
};

} // namespace viennaps
