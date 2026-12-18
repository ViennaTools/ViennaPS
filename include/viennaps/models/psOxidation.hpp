#pragma once

/// psOxidation — ViennaPS process model for thermal silicon oxidation.
///
/// Wraps the ViennaLS coupled diffusion+deformation oxidation engine as a
/// psProcess model, exposing process-level inputs (temperature, time, oxidant
/// type, pressure, crystal orientation) instead of raw OxidationParameters.
///
/// Rate constants follow the Deal-Grove model (Deal & Grove, J. Appl. Phys.
/// 36, 3770 (1965)). The model laws (rate constants, oxide viscosity,
/// stress laws, thin-regime term) are those of viennals::OxidationPresets;
/// this model evaluates them at its process conditions.
///
/// Usage:
///   auto model = SmartPointer<Oxidation<T, D>>::New();
///   model->setTemperature(1000.);               // °C
///   model->setTime(0.5);                         // hours
///   model->setOxidant(OxidantType::WET);
///   model->setOrientation(SiliconOrientation::Si100);
///   psProcess<T, D>(domain, model).apply();
///
/// The domain must contain a level set mapped to Material::Si (or BulkSi).
/// If no SiO2 level set is present, the native oxide (setInitialOxideThickness)
/// is created and appended to the top of the level-set stack (only where no
/// mask covers the silicon).  An oxide thinner than three grid cells first
/// grows by the 1-D Deal-Grove law until the grid resolves it (the time is
/// charged to the process; an impermeable mask on the silicon blocks it);
/// the 2-D solve continues from there.

#include <lsAdvect.hpp>
#include <lsBooleanOperation.hpp>
#include <lsGeometricAdvect.hpp>
#include <lsInterior.hpp>
#include <lsOxidation.hpp>
#include <lsOxidationDeformation.hpp>
#include <lsOxidationDiffusion.hpp>
#include <lsOxidationPresets.hpp>
#include <lsResample.hpp>
#include <lsToMesh.hpp>
#include <lsVTKWriter.hpp>
#include <lsVelocityField.hpp>

#include <hrleSparseIterator.hpp>

#include "../materials/psMaterial.hpp"
#include "../process/psProcessModel.hpp"
#include "../psUtil.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <unordered_map>

namespace viennaps {

using namespace viennacore;

using GpuMode = viennals::GpuMode;

template <class NumericType, int D>
class Oxidation : public ProcessModelBase<NumericType, D> {

  // settings
  NumericType temperature_ = 1000.;
  NumericType time_ = 1.;
  OxidantType oxidant_ = OxidantType::DRY;
  NumericType pressure_ = 1.;
  SiliconOrientation orientation_ = SiliconOrientation::Si100;
  NumericType timeStep_ =
      0.; // 0 = no user cap; internal steps remain CFL-limited
  // First internal substep cap (hr).  0 = model default (0.004): start where
  // the cold coupled solve accepts, ramp recovers full step size.
  NumericType initialTimeStep_ = NumericType(0);
  // One-shot persistent regrid: when the
  // thinnest oxide layer clears regridFactor_ * regridDelta_, resample the
  // ENTIRE level-set stack once onto regridDelta_ and continue coarse.
  // 0 = disabled.  Fine grid is spent only while the thin seed needs it.
  NumericType regridDelta_ = NumericType(0);
  NumericType regridFactor_ = NumericType(2);
  NumericType cflFactor_ = NumericType(0.499);
  // Step estimate (hr) at the end of the last apply, the CFL step of its
  // last substep's speeds; the next apply of this model starts from it.
  NumericType carriedStepEstimate_ = NumericType(0);
  // Optional step bound of the program before the adaptive step, see
  // setZeroThicknessStepBound.
  bool zeroThicknessStepBound_ = false;
  NumericType initialOxideThickness_ = NumericType(0.002); // µm (2 nm)
  // The 2-D solve needs the oxide to span this many grid cells: diffusion and
  // mechanics live on the grid points between the Si and the oxide surface.
  // Every validated run started from three (Drob 2025: 1.8 nm on 0.6 nm,
  // Senez 1996: 15 nm on 5 nm, Kao 1987: 30 nm on 10 nm).
  static constexpr NumericType resolvedOxideCells_ = NumericType(3);
  // Gas transfer coefficient h in µm/hr; < 0 = the ViennaLS value
  // (viennals::OxidationPresets::gasTransferCoefficient).
  NumericType transferCoefficient_ = NumericType(-1);
  // Meshed mask diffusion: gamma = D_SiO2/D_mask.  The mask body joins the
  // oxidant diffusion solve with D/gamma; its resistance follows the actual
  // level-set geometry.  0 = impermeable mask (upstream default).
  NumericType maskBarrierPermeabilityRatio_ = NumericType(0);
  bool maskBarrierOnly_ = false;
  NumericType rateB_override_ = NumericType(0);   // 0 = the ViennaLS law
  NumericType rateBoA_override_ = NumericType(0); // 0 = the ViennaLS law
  // Stress-dependent oxidation kinetics (Kao 1988, Senez 1996): the
  // interface normal stress retards the reaction (V_k), the pressure retards
  // oxidant diffusion (V_D), and the D law acts only under compression.
  // Unset (< 0), V_k, V_D and the compression-only switch take the values of
  // viennals::OxidationPresets::kaoStressLaws for the oxidant, fitted with
  // the viscosity of viennals::OxidationPresets::oxideViscosity.
  bool stressDependentOxidation_ = true;
  NumericType reactionActivationVolume_ = NumericType(-1);
  // Shear activation volume of the stress-dependent oxide viscosity (m^3);
  // < 0 = preset (300 A^3), 0 = linear viscosity.
  NumericType shearActivationVolume_ = NumericType(-1);
  NumericType diffusionActivationVolume_ = NumericType(-1);
  // < 0 = the preset, 0 = the D law on both signs, 1 = compression only.
  int diffusionCompressionOnly_ = -1;
  // Conversion zone at the Si front (um); < 0 = the ViennaLS default
  // (viennals::OxidationDeformationParameters::frontZoneWidth), 0 = none.
  NumericType frontZoneWidth_ = NumericType(-1);
  // Massoud thin-regime term (dry O2), see setThinOxideRegime.
  bool thinOxideRegime_ = false;
  // Low-stress oxide viscosity (Pa hr) at the process temperature; <= 0 =
  // viennals::OxidationPresets::oxideViscosity for the oxidant.
  NumericType oxideViscosity_ = NumericType(-1);
  // Shear modulus (Pa) of the Maxwell oxide; < 0 = the preset (3e10 Pa),
  // 0 = purely viscous oxide.
  NumericType oxideShearModulus_ = NumericType(-1);
  std::size_t maxGridPoints_ = 5000000;
  unsigned couplingIterations_ = 30;
  NumericType couplingTolerance_ = NumericType(5e-2);
  bool useSolveBounds_ = false;
  viennahrle::Index<D> solveMinIndex_{};
  viennahrle::Index<D> solveMaxIndex_{};
  Material siliconMaterial_ = Material::Si;
  Material oxideMaterial_ = Material::SiO2;
  Material maskMaterial_ = Material::Si3N4;
  // Mask parameters; unset: Si3N4 at the process temperature
  // (OxidationPresets::siliconNitrideMask).
  viennals::OxidationMaskParameters maskParams_{};
  bool maskParamsSet_ = false;
  GpuMode gpuMode_ = GpuMode::Cpu;
  unsigned mechanicsIterations_ = 200;
  NumericType mechanicsTolerance_ = NumericType(1e-4);
  bool toleranceWarningEmitted_ = false;

  void validateTolerances() {
    if (toleranceWarningEmitted_)
      return;
    toleranceWarningEmitted_ = true;

    // Each outer loop can only converge as tightly as the loop beneath it.
    if (couplingTolerance_ < mechanicsTolerance_)
      Logger::getInstance()
          .addWarning(
              "Oxidation: couplingTolerance (" +
              std::to_string(couplingTolerance_) +
              ") is tighter than mechanicsTolerance (" +
              std::to_string(mechanicsTolerance_) +
              "). The diffusion–deformation coupling cannot converge "
              "more precisely than the mechanics solve — couplingTolerance "
              "will never be reached.")
          .print();
  }

public:
  Oxidation() { this->setProcessName("Oxidation"); }

  bool managesOwnPhysics() const override { return true; }

  void applyModel(SmartPointer<Domain<NumericType, D>> domain) override {
    run(domain);
  }

  // Temperature in °C (valid range: 800–1200 °C)
  void setTemperature(NumericType temperatureC) { temperature_ = temperatureC; }

  // Total oxidation time in hours
  void setTime(NumericType timeHr) { time_ = timeHr; }

  // Oxidant species: OxidantType::DRY (O2) or OxidantType::WET (H2O)
  void setOxidant(OxidantType oxidant) { oxidant_ = oxidant; }

  void setOxidant(const std::string &oxidantStr) {
    oxidant_ = util::convert<OxidantType>(oxidantStr);
  }

  // Ambient pressure in atm (scales both B and B/A linearly; default 1.0)
  void setPressure(NumericType pressureAtm) { pressure_ = pressureAtm; }

  // Crystal orientation: Si100, Si111, or PolySi (isotropic, uses <100> rates)
  void setOrientation(SiliconOrientation orientation) {
    orientation_ = orientation;
  }

  void setOrientation(const std::string &orientationStr) {
    orientation_ = util::convert<SiliconOrientation>(orientationStr);
  }

  // Set the maximum duration of an internal oxidation step in hours.
  // The model always recomputes diffusion/mechanics/contact on CFL-limited
  // internal substeps. A positive value caps those internal steps; it does not
  // force the interfaces to move by this amount if the CFL limit is smaller.
  // Default (0): no user cap, only the CFL limit and remaining process time.
  void setTimeStep(NumericType dtHr) { timeStep_ = dtHr; }

  // Cap only the FIRST internal substep (hr); 0 = model default (0.004 hr).
  void setInitialTimeStep(NumericType dtHr) { initialTimeStep_ = dtHr; }

  // One-shot persistent regrid: coarsen the whole level-set stack to
  // coarseDelta (um) once the thinnest oxide layer exceeds factor*coarseDelta.
  // 0 disables (default).
  void setRegrid(NumericType coarseDelta, NumericType factor = NumericType(2)) {
    regridDelta_ = coarseDelta;
    regridFactor_ = std::max(factor, NumericType(1));
  }

  // Courant number used for CFL-limited internal stepping (default 0.499).
  // The actual internal step is min(user timeStep cap, CFL step, remaining).
  void setCFLFactor(NumericType factor) {
    cflFactor_ = std::clamp(factor, NumericType(1e-3), NumericType(0.499));
  }

  // Bound every internal step by the CFL step of the oxide surface speed
  // over an oxide of zero thickness, (alpha - 1) k C* / (N alpha), times the
  // thin-regime factor k'/k at zero thickness if that term is on.  This was
  // the step bound of the program before the adaptive step: it bounds the
  // interface speeds from above and fixes the step on a grid.  Default
  // false: the step follows the largest interface speed of the last solve.
  void setZeroThicknessStepBound(bool enable) {
    zeroThicknessStepBound_ = enable;
  }

  // Oxide on the silicon at t = 0 (µm; default 2 nm native oxide), created
  // when the domain has no SiO2 layer, not under a mask; 0 = bare silicon.
  // An oxide thinner than three grid cells grows by the 1-D Deal-Grove law
  // until the 2-D solve resolves it (growResolvedOxide).
  void setInitialOxideThickness(NumericType thicknessUm) {
    initialOxideThickness_ = thicknessUm;
  }

  // Gas-transfer coefficient in µm/hr; large values approximate C_s = C*.
  // < 0 (default) = viennals::OxidationPresets::gasTransferCoefficient.
  void setTransferCoefficient(NumericType coefficient) {
    transferCoefficient_ = coefficient;
  }

  // Diffusion THROUGH the mask: the mask body is meshed into the oxidant
  // diffusion solve with D_mask = D_SiO2/gamma, so the oxidant enters the
  // film's outer surface, diffuses across it, and continues through the oxide
  // to react at the Si interface.  The film's resistance follows its actual
  // geometry — the level-set mask thickness IS the barrier thickness e_c, and
  // it must be resolved by the grid (>= ~3 cells).  For a uniform flat film
  // this reproduces Deal-Grove A_coated = A + 2*gamma*e_c (Drob et al. 2025).
  //   permeabilityRatio: gamma = D_SiO2/D_mask (dimensionless).
  // 0 (default) = impermeable mask (upstream zero-flux behaviour).
  void setMaskPermeabilityRatio(NumericType permeabilityRatio) {
    maskBarrierPermeabilityRatio_ = permeabilityRatio;
  }

  // Mask as diffusion barrier only: mechanically transparent, carried by the
  // oxide.  Exact for a full-width mask (uniform growth = pure translation).
  void setMaskBarrierOnly(bool enable) { maskBarrierOnly_ = enable; }

  // Override Deal-Grove parabolic rate B (um^2/hr) and linear rate B/A
  // (um/hr), e.g. to match measured kinetics (Drob 2025 p-type substrate).
  // Pass 0 for either to revert to the rate laws of
  // viennals::OxidationPresets::dealGroveRates.
  void setDealGroveRates(NumericType B, NumericType BoA) {
    rateB_override_ = std::max(B, NumericType(0));
    rateBoA_override_ = std::max(BoA, NumericType(0));
  }

  // Stress-dependent oxidation kinetics on (default) or off.  Off = the
  // stress-free Deal-Grove kinetics (both activation volumes zero); the oxide
  // mechanics, including the stress-dependent viscosity, are unaffected.
  void setStressDependentOxidation(bool enable) {
    stressDependentOxidation_ = enable;
  }

  // Stress-coupling activation volume for interface reaction rate (m^3),
  // acting on the interface normal stress.  < 0 = the ViennaLS preset
  // (default), 1e-29 (10 Å³).
  void setReactionActivationVolume(NumericType volume) {
    reactionActivationVolume_ = volume;
  }

  // Stress-dependent oxide viscosity eta = eta0 x / sinh(x),
  // x = tau Vc / 2kT (Sutardja & Oldham 1989): shear activation volume Vc in
  // m^3; 0 = linear viscosity.  Default: the preset's 300 A^3.
  void setShearActivationVolume(NumericType volume) {
    shearActivationVolume_ = std::max(volume, NumericType(0));
  }

  // Low-stress oxide viscosity (Pa hr) at the process temperature, used in
  // place of the viscosity law of viennals::OxidationPresets::oxideViscosity
  // (e.g. Senez et al. 1996, Table II: 2e14 P = 5.56e9 Pa hr for wet oxide
  // at 1000 C).  <= 0 = that law (default).
  void setOxideViscosity(NumericType viscosity) {
    oxideViscosity_ = viscosity;
  }

  // Shear modulus (Pa) of the Maxwell oxide, relaxation time viscosity /
  // modulus.  0 = purely viscous oxide; < 0 = the preset's 3e10 Pa (default).
  void setOxideShearModulus(NumericType modulus) {
    oxideShearModulus_ = modulus;
  }

  // Stress-coupling activation volume for oxide diffusivity (m^3), acting on
  // the pressure.  < 0 = the ViennaLS preset for the oxidant (default):
  // 2.55e-29 (25.5 Å³) dry, 4.2e-29 (42 Å³) wet.
  void setDiffusionActivationVolume(NumericType volume) {
    diffusionActivationVolume_ = volume;
  }

  // true: the diffusivity law acts only under compression (p > 0), tension
  // leaves D unchanged (Senez et al. 1996 Eq. 1). Default: the ViennaLS
  // preset, true; false = the law acts on both signs (tension raises D).
  void setDiffusionCompressionOnly(bool enable) {
    diffusionCompressionOnly_ = enable ? 1 : 0;
  }

  // Conversion zone at the Si front: width in um of the zone where Si turns
  // into oxide.  The new oxide sheds the in-plane part of its expansion
  // there, and the zone takes the Eyring viscosity (setShearActivationVolume)
  // at that shedding rate, with a tanh profile of the degree of conversion
  // (viennals::OxidationDeformationParameters::frontZoneWidth).  Default:
  // the ViennaLS value, 0.001 um (1 nm); 0 = no zone.
  void setFrontZoneWidth(NumericType width) {
    frontZoneWidth_ = std::max(width, NumericType(0));
  }

  // Thin-regime growth-rate enhancement in dry O2 (Massoud, Plummer and
  // Irene, J. Electrochem. Soc. 132, 2685 (1985), Eq. [9] with Table I, the
  // constants of viennals::OxidationPresets::massoudThinRegime):
  //   dX/dt = B/(2X + A) + C1 exp(-X/L1) + C2 exp(-X/L2),
  // applied as a factor on the surface reaction rate at the local oxide
  // thickness X that makes planar growth follow Eq. [9] exactly
  // (viennals::OxidationParameters::thinRegimeRatio1), in the 2-D solve and
  // in the 1-D start-up.  Dry oxidation only (ignored with a warning for
  // wet); Table I covers 800-1000 C.  Default false.
  void setThinOxideRegime(bool enable) { thinOxideRegime_ = enable; }

  // Maximum Cartesian grid points in the ViennaLS diffusion/mechanics solve.
  void setMaxGridPoints(std::size_t maxGridPoints) {
    maxGridPoints_ = maxGridPoints;
  }

  void setCouplingIterations(unsigned iterations) {
    couplingIterations_ = std::max(1u, iterations);
  }

  void setCouplingTolerance(NumericType tolerance) {
    couplingTolerance_ = std::max(tolerance, NumericType(1e-12));
  }

  void setSolveBounds(const viennahrle::Index<D> &minIndex,
                      const viennahrle::Index<D> &maxIndex) {
    solveMinIndex_ = minIndex;
    solveMaxIndex_ = maxIndex;
    useSolveBounds_ = true;
  }

  void clearSolveBounds() { useSolveBounds_ = false; }

  // Deal-Grove planar oxide thickness estimate in µm for the current settings.
  NumericType
  estimatePlanarOxideThickness(NumericType initialOxideThickness = 0.) const {
    const auto rates = computeDealGroveRates();
    if (rates.B <= NumericType(0) || rates.BoA <= NumericType(0))
      return std::max(initialOxideThickness, NumericType(0));

    const NumericType initial = std::max(initialOxideThickness, NumericType(0));
    const NumericType A = rates.B / rates.BoA;
    const NumericType tau = (initial * initial + A * initial) / rates.B;
    const NumericType effectiveTime = std::max(time_, NumericType(0)) + tau;
    return (std::sqrt(A * A + NumericType(4) * rates.B * effectiveTime) - A) /
           NumericType(2);
  }

  // Override which material is treated as silicon (default: Material::Si)
  void setSiliconMaterial(Material mat) { siliconMaterial_ = mat; }

  // Override which material is treated as oxide (default: Material::SiO2)
  void setOxideMaterial(Material mat) { oxideMaterial_ = mat; }

  // Material treated as the oxidation mask (default: Material::Si3N4).
  // If a level set with this material is present in the domain, LOCOS physics
  // are activated: the mask joins the oxide mechanics solve as an elastic
  // body with Maxwell creep (or, with setMaskBarrierOnly, is a diffusion
  // barrier only).
  void setMaskMaterial(Material mat) { maskMaterial_ = mat; }

  // Elastic constants and creep of the mask (default: Si3N4 at the process
  // temperature, OxidationPresets::siliconNitrideMask: Senez et al. 1996).
  void setMaskParameters(viennals::OxidationMaskParameters params) {
    maskParams_ = params;
    maskParamsSet_ = true;
  }

  /// GPU for the diffusion solve and the 3-D mechanics solve (large systems).
  ///   GpuMode::Cpu  — always CPU (default)
  ///   GpuMode::Gpu  — always GPU (throws if unavailable or unsuccessful)
  ///   GpuMode::Auto — GPU when available, else CPU
  void setGpuMode(GpuMode mode) { gpuMode_ = mode; }

  void setGpuMode(std::string mode) {
    mode = util::detail::lower(mode);
    if (mode == "cpu")
      gpuMode_ = GpuMode::Cpu;
    else if (mode == "gpu")
      gpuMode_ = GpuMode::Gpu;
    else if (mode == "auto")
      gpuMode_ = GpuMode::Auto;
    else
      throw std::invalid_argument("Oxidation: invalid gpuMode string '" + mode +
                                  "'; must be 'cpu', 'gpu', or 'auto'.");
  }

  void setMechanicsIterations(unsigned iterations) {
    mechanicsIterations_ = std::max(1u, iterations);
  }

  void setMechanicsTolerance(NumericType tol) {
    mechanicsTolerance_ = tol;
    toleranceWarningEmitted_ = false;
  }

  // Extracts and saves a mathematically wrapped surface mesh.
  // The mechanics solvers require the level sets to be independent
  // (wrapLowerLevelSet = false), but visualization extractors require
  // layered materials to explicitly enclose all lower layers. These methods
  // perform the necessary deep copies and boolean union operations to safely
  // output the layered meshes without mutating the active simulation state.
  void saveSurfaceMesh(SmartPointer<Domain<NumericType, D>> domain,
                       const std::string &fileName) const {
    namespace ls = viennals;

    auto &levelSets = domain->getLevelSets();
    auto matMap = domain->getMaterialMap();

    if (levelSets.empty() || !matMap) {
      Logger::getInstance()
          .addWarning("Oxidation: domain has no level sets or material map.")
          .print();
      return;
    }

    const auto idx = findMaterialIndices(*domain);
    const int siIdx = idx.si, sio2Idx = idx.sio2, maskIdx = idx.mask;

    if (!idx.valid()) {
      Logger::getInstance()
          .addWarning("Oxidation: missing Silicon or Oxide layer for surface "
                      "mesh extraction.")
          .print();
      return;
    }

    // Deep copies of the base simulation level sets
    auto siCopy = ls::Domain<NumericType, D>::New(levelSets[siIdx]);
    auto oxSurf = ls::Domain<NumericType, D>::New(levelSets[sio2Idx]);

    if (maskIdx >= 0) {
      auto mskSurf = ls::Domain<NumericType, D>::New(levelSets[maskIdx]);
      ls::BooleanOperation<NumericType, D>(oxSurf, mskSurf,
                                           ls::BooleanOperationEnum::UNION)
          .apply();
      auto surfDomain = SmartPointer<Domain<NumericType, D>>::New();
      surfDomain->insertNextLevelSetAsMaterial(
          siCopy, matMap->getMaterialAtIdx(siIdx), false);
      surfDomain->insertNextLevelSetAsMaterial(
          oxSurf, matMap->getMaterialAtIdx(sio2Idx), false);
      surfDomain->insertNextLevelSetAsMaterial(
          mskSurf, matMap->getMaterialAtIdx(maskIdx), false);
      surfDomain->saveSurfaceMesh(fileName);
    } else {
      // Standard geometry (no mask)
      auto surfDomain = SmartPointer<Domain<NumericType, D>>::New();
      surfDomain->insertNextLevelSetAsMaterial(
          siCopy, matMap->getMaterialAtIdx(siIdx), false);
      surfDomain->insertNextLevelSetAsMaterial(
          oxSurf, matMap->getMaterialAtIdx(sio2Idx), false);
      surfDomain->saveSurfaceMesh(fileName);
    }
  }

  // Extracts and saves a mathematically wrapped volume mesh.
  void saveVolumeMesh(SmartPointer<Domain<NumericType, D>> domain,
                      const std::string &baseName) const {
    namespace ls = viennals;

    auto &levelSets = domain->getLevelSets();
    auto matMap = domain->getMaterialMap();

    if (levelSets.empty() || !matMap) {
      Logger::getInstance()
          .addWarning("Oxidation: domain has no level sets or material map.")
          .print();
      return;
    }

    const auto idx = findMaterialIndices(*domain);
    const int siIdx = idx.si, sio2Idx = idx.sio2, maskIdx = idx.mask;

    if (!idx.valid()) {
      Logger::getInstance()
          .addWarning("Oxidation: missing Silicon or Oxide layer for volume "
                      "mesh extraction.")
          .print();
      return;
    }

    auto siCopy = ls::Domain<NumericType, D>::New(levelSets[siIdx]);
    auto oxCopy = ls::Domain<NumericType, D>::New(levelSets[sio2Idx]);

    if (maskIdx >= 0) {
      auto mskCopy = ls::Domain<NumericType, D>::New(levelSets[maskIdx]);
      ls::BooleanOperation<NumericType, D>(oxCopy, siCopy,
                                           ls::BooleanOperationEnum::UNION)
          .apply();
      ls::BooleanOperation<NumericType, D>(mskCopy, oxCopy,
                                           ls::BooleanOperationEnum::UNION)
          .apply();

      auto volDomain = SmartPointer<Domain<NumericType, D>>::New();
      volDomain->insertNextLevelSetAsMaterial(
          siCopy, matMap->getMaterialAtIdx(siIdx), false);
      volDomain->insertNextLevelSetAsMaterial(
          oxCopy, matMap->getMaterialAtIdx(sio2Idx), false);
      volDomain->insertNextLevelSetAsMaterial(
          mskCopy, matMap->getMaterialAtIdx(maskIdx), false);
      volDomain->saveVolumeMesh(baseName);
    } else {
      ls::BooleanOperation<NumericType, D>(oxCopy, siCopy,
                                           ls::BooleanOperationEnum::UNION)
          .apply();
      auto volDomain = SmartPointer<Domain<NumericType, D>>::New();
      volDomain->insertNextLevelSetAsMaterial(
          siCopy, matMap->getMaterialAtIdx(siIdx), false);
      volDomain->insertNextLevelSetAsMaterial(
          oxCopy, matMap->getMaterialAtIdx(sio2Idx), false);
      volDomain->saveVolumeMesh(baseName);
    }

    // Write warm-restart fields (OxVelocity, OxPressure, OxConcentration,
    // OxStressR0-R2) from the original level sets as companion point-cloud
    // files alongside the volume mesh.  Uses the pre-Boolean-op level sets so
    // the pointData arrays are intact; lsToMesh + lsVTKWriter propagate them
    // faithfully, unlike lsWriteVisualizationMesh which strips all point data.
    // Written unconditionally: at step 0 (before any solve) the meshes carry
    // geometry + LSValues only; solver fields appear from the first solve on.
    {
      const auto &oxLS = levelSets[sio2Idx];
      auto oxFieldMesh = ls::SmartPointer<ls::Mesh<NumericType>>::New();
      ls::ToMesh<NumericType, D>(oxLS, oxFieldMesh).apply();
      ls::VTKWriter<NumericType>(oxFieldMesh, baseName + "_oxide_fields.vtp")
          .apply();
    }
    if (maskIdx >= 0) {
      const auto &maskLS = levelSets[maskIdx];
      auto maskFieldMesh = ls::SmartPointer<ls::Mesh<NumericType>>::New();
      ls::ToMesh<NumericType, D>(maskLS, maskFieldMesh).apply();
      ls::VTKWriter<NumericType>(maskFieldMesh, baseName + "_mask_fields.vtp")
          .apply();
    }
  }

private:
  struct MaterialIndices {
    int si = -1, sio2 = -1, mask = -1;
    bool valid() const { return si >= 0 && sio2 >= 0; }
  };

  MaterialIndices
  findMaterialIndices(const Domain<NumericType, D> &domain) const {
    MaterialIndices idx;
    const auto &levelSets = domain.getLevelSets();
    const auto matMap = domain.getMaterialMap();
    if (!matMap)
      return idx;
    for (int i = static_cast<int>(levelSets.size()) - 1; i >= 0; --i) {
      const auto mat = matMap->getMaterialAtIdx(i);
      if (idx.si < 0 && (mat == siliconMaterial_ || mat == Material::BulkSi ||
                         mat == Material::PolySi || mat == Material::aSi))
        idx.si = i;
      if (idx.sio2 < 0 && mat == oxideMaterial_)
        idx.sio2 = i;
      if (idx.mask < 0 && mat == maskMaterial_)
        idx.mask = i;
    }
    return idx;
  }

  bool run(SmartPointer<Domain<NumericType, D>> domainPtr) {
    namespace ls = viennals;

    auto &domain = *domainPtr;
    auto &levelSets = domain.getLevelSets();
    auto matMap = domain.getMaterialMap();

    if (levelSets.empty() || !matMap) {
      Logger::getInstance()
          .addWarning("Oxidation: domain has no level sets or material map.")
          .print();
      return false;
    }

    // Find Si (reaction), SiO2 (ambient), and optional mask level-set indices.
    // Scan top-down so we pick the topmost layer of each material.
    const auto idx = findMaterialIndices(domain);
    const int siIdx = idx.si, sio2Idx = idx.sio2, maskIdx = idx.mask;

    if (siIdx < 0) {
      Logger::getInstance()
          .addWarning("Oxidation: no silicon layer found in domain.")
          .print();
      return false;
    }

    using Presets = viennals::OxidationPresets;
    if (temperature_ < NumericType(Presets::dealGroveMinTemperature) ||
        temperature_ > NumericType(Presets::dealGroveMaxTemperature))
      Logger::getInstance()
          .addWarning(
              "Oxidation: temperature " + std::to_string(temperature_) +
              " °C is outside the calibrated Deal-Grove range [" +
              std::to_string(int(Presets::dealGroveMinTemperature)) + ", " +
              std::to_string(int(Presets::dealGroveMaxTemperature)) +
              "] °C — rate constants may be inaccurate.")
          .print();

    validateTolerances();

    auto reactionInterface = levelSets[siIdx];

    // If no oxide layer exists, start from the native oxide on top of the
    // open Si and grow it in 1-D until the grid resolves it.
    SmartPointer<ls::Domain<NumericType, D>> ambientInterface;
    NumericType startupTime = NumericType(0);
    if (sio2Idx >= 0) {
      ambientInterface = levelSets[sio2Idx];
    } else {
      ambientInterface =
          SmartPointer<ls::Domain<NumericType, D>>::New(reactionInterface);
      if (initialOxideThickness_ > NumericType(0)) {
        Logger::getInstance()
            .addInfo("Oxidation: no SiO₂ layer found; seeding " +
                     std::to_string(initialOxideThickness_) +
                     " µm native oxide.")
            .print();
        auto sphere =
            SmartPointer<ls::SphereDistribution<viennahrle::CoordType, D>>::New(
                initialOxideThickness_);
        ls::GeometricAdvect<NumericType, D>(ambientInterface, sphere).apply();
      } else {
        Logger::getInstance()
            .addInfo("Oxidation: no SiO₂ layer found; starting from bare "
                     "silicon.")
            .print();
      }
      SmartPointer<ls::Domain<NumericType, D>> mask = nullptr;
      if (maskIdx >= 0) {
        // The mask rests on the silicon: no oxide under it.
        mask = levelSets[maskIdx];
        ls::BooleanOperation<NumericType, D>(
            ambientInterface, mask,
            ls::BooleanOperationEnum::RELATIVE_COMPLEMENT)
            .apply();
        if (maskBarrierPermeabilityRatio_ > NumericType(0))
          Logger::getInstance()
              .addWarning("Oxidation: a permeable mask on bare silicon.  The "
                          "1-D start-up treats it as impermeable, and the 2-D "
                          "solve has no reaction where the film rests on the "
                          "silicon; give the film an oxide to rest on.")
              .print();
      }
      startupTime =
          growResolvedOxide(reactionInterface, ambientInterface, mask);
      domain.insertNextLevelSetAsMaterial(ambientInterface, oxideMaterial_,
                                          false);
    }

    NumericType gridDelta = reactionInterface->getGrid().getGridDelta();

    auto cflStep = [&](NumericType maxVel) -> NumericType {
      if (maxVel <= NumericType(0))
        return std::max(time_ / NumericType(20),
                        std::numeric_limits<NumericType>::min());
      return cflFactor_ * gridDelta / maxVel;
    };

    const auto rates = computeDealGroveRates();
    auto oxParams = computeOxParams();
    // B/A is the total oxide growth rate, but the CFL limit is set by the
    // faster of the two surfaces: the ambient interface moves at
    // (β−1)/β × B/A while the reaction interface moves at B/A/β.
    // Using B/A directly over-constrains the seed step by ~β/(β−1) ≈ 1.8×.
    const NumericType beta = oxParams.expansionCoefficient;
    const NumericType maxSurfaceVelocity =
        (rates.BoA > NumericType(0) && beta > NumericType(1))
            ? rates.BoA * (beta - NumericType(1)) / beta
            : (rates.BoA > NumericType(0) ? rates.BoA : NumericType(0));
    // Conservative cold start: the first coupled solve is the most fragile
    // (no warm start), and each rejected attempt burns the full coupling
    // iteration budget before halving dt.  Start at a step the coupling
    // accepts and let the x2 growth ramp recover full size within a few
    // substeps.  initialTimeStep_ > 0 overrides the default cap.
    const NumericType coldStartCap = initialTimeStep_ > NumericType(0)
                                         ? initialTimeStep_
                                         : NumericType(0.004);
    // setZeroThicknessStepBound: the surface speed over an oxide of zero
    // thickness, with the thin-regime factor of ViennaLS
    // OxidationDiffusion::thinRegimeFactor at X = 0 (eps = k/h).
    NumericType zeroThicknessSpeed = NumericType(0);
    if (zeroThicknessStepBound_) {
      NumericType factor = NumericType(1);
      const auto thin = massoudThinRegime();
      if ((thin.ratio1 > NumericType(0) && thin.length1 > NumericType(0)) ||
          (thin.ratio2 > NumericType(0) && thin.length2 > NumericType(0))) {
        const NumericType h = transferCoefficient();
        const NumericType eps =
            (h > NumericType(0)) ? rates.BoA / h : NumericType(0);
        const NumericType q =
            NumericType(1) / (NumericType(1) + eps) + thin.ratio1 + thin.ratio2;
        const NumericType denominator = NumericType(1) - q * eps;
        factor = denominator > q * NumericType(1e-3) ? q / denominator
                                                     : NumericType(1e3);
      }
      zeroThicknessSpeed = maxSurfaceVelocity * factor;
    }
    auto boundedStep = [&](NumericType step) -> NumericType {
      return zeroThicknessSpeed > NumericType(0)
                 ? std::min(step, cflStep(zeroThicknessSpeed))
                 : step;
    };
    const NumericType seedStep =
        boundedStep(std::min(cflStep(maxSurfaceVelocity), coldStartCap));
    const NumericType userStepCap =
        timeStep_ > NumericType(0) ? timeStep_
                                   : std::numeric_limits<NumericType>::max();
    // An apply that continues a run (no oxide start-up in it) starts from
    // the step the last apply reached, so the step follows the growth across
    // output times.  Its first substep is CFL-checked like every other.
    const bool continuing =
        carriedStepEstimate_ > NumericType(0) && startupTime <= NumericType(0);
    const NumericType firstStep =
        continuing ? std::min(userStepCap, carriedStepEstimate_) : seedStep;

    ls::OxidationCouplingParameters coupling;
    coupling.maxIterations = couplingIterations_;
    coupling.tolerance = couplingTolerance_;

    if (Logger::hasInfo()) {
      const std::string mode = (maskIdx >= 0) ? "LOCOS" : "standard";
      const std::string oxStr =
          util::toString(oxidant_) + " (" + util::toString(orientation_) + ")";
      const NumericType initDt = std::min(userStepCap, firstStep);
      Logger::getInstance()
          .addInfo("Oxidation: starting " + mode +
                   " simulation"
                   ", T=" +
                   std::to_string(temperature_) +
                   " °C"
                   ", " +
                   oxStr +
                   " oxidation"
                   ", B=" +
                   std::to_string(rates.B) +
                   " µm²/hr"
                   ", B/A=" +
                   std::to_string(rates.BoA) +
                   " µm/hr"
                   ", Δx=" +
                   std::to_string(gridDelta) +
                   " µm"
                   ", total=" +
                   std::to_string(time_) +
                   " hr"
                   ", initial_dt≤" +
                   std::to_string(initDt) + " hr")
          .print();
    }
    if (thinOxideRegime_) {
      if (oxidant_ != OxidantType::DRY) {
        Logger::getInstance()
            .addWarning("Oxidation: the thin-regime term (setThinOxideRegime) "
                        "applies to dry O2 only; ignored for wet oxidation.")
            .print();
      } else {
        const auto thin = massoudThinRegime();
        Logger::getInstance()
            .addInfo("Oxidation: thin-regime term (Massoud et al. 1985, Eq. "
                     "[9]), dX/dt = B/(2X + A) + (B/A) (" +
                     std::to_string(thin.ratio1) + " exp(-X/" +
                     std::to_string(thin.length1 * 1e3) + " nm) + " +
                     std::to_string(thin.ratio2) + " exp(-X/" +
                     std::to_string(thin.length2 * 1e3) + " nm))")
            .print();
        using Presets = viennals::OxidationPresets;
        if (temperature_ < NumericType(Presets::massoudMinTemperature) ||
            temperature_ > NumericType(Presets::massoudMaxTemperature))
          Logger::getInstance()
              .addWarning(
                  "Oxidation: the thin-regime term is fitted at " +
                  std::to_string(int(Presets::massoudMinTemperature)) + "-" +
                  std::to_string(int(Presets::massoudMaxTemperature)) +
                  " °C (Massoud et al. 1985, Table I); extrapolated to " +
                  std::to_string(temperature_) + " °C.")
              .print();
      }
    }

    const std::string modeLabel = (maskIdx >= 0) ? "LOCOS" : "Oxidation";

    auto locos =
        ls::Oxidation<NumericType, D>::New(reactionInterface, ambientInterface);
    locos->setGpuMode(gpuMode_);
    locos->setOxidationParameters(oxParams);
    locos->setCouplingParameters(coupling);
    if (useSolveBounds_)
      locos->setSolveBounds(solveMinIndex_, solveMaxIndex_);

    if (maskIdx >= 0) {
      auto maskLS = levelSets[maskIdx];
      locos->setMaskInterface(maskLS);
      locos->setMaskParameters(
          maskParamsSet_
              ? maskParams_
              : viennals::OxidationPresets::siliconNitrideMask(temperature_));
      locos->setMaskBarrierOnly(maskBarrierOnly_);
    }

    NumericType time = startupTime;
    unsigned substep = 0;
    NumericType nextStepEstimate = firstStep;
    NumericType lastAcceptedDt = firstStep;
    constexpr NumericType maxStepGrowth = NumericType(2);
    const NumericType timeEps = NumericType(1e-9) * time_;
    while (time_ - time > timeEps) {
      const NumericType growthLimitedStep =
          (substep == 0)
              ? nextStepEstimate
              : std::min(nextStepEstimate, maxStepGrowth * lastAcceptedDt);
      NumericType requestedDt =
          std::min({userStepCap, growthLimitedStep, time_ - time});
      if (requestedDt <= NumericType(0))
        break;

      // One-shot persistent regrid: once the thinnest oxide layer
      // is comfortably resolvable at the coarse target, resample the whole
      // stack in place and continue on the coarse grid.  In-place deepCopy
      // keeps every held SmartPointer valid; the solvers rebuild from the
      // current grids each substep.  The resampled level sets carry no point
      // data, while the next solve starts from the stress history of the
      // oxide and the mask and from the oxidant concentration and pressure
      // stored there (until 2026-12-17, the oxide and the mask restarted free
      // of stress at the regrid).  The interiors of the mask and the oxide are
      // therefore filled as at the end of every step (ls::Oxidation), and the
      // point data are carried over from the fine grid (carryPointData).  The
      // index-keyed concentration cache of ls::Oxidation cannot survive the
      // grid change and is cleared; the diffusion solve then starts from the
      // carried concentration.
      if (regridDelta_ > gridDelta) {
        const NumericType minOxide =
            minOxideLayerUm(reactionInterface, ambientInterface, gridDelta);
        if (minOxide < std::numeric_limits<NumericType>::max() &&
            minOxide >= regridFactor_ * regridDelta_) {
          Logger::getInstance()
              .addInfo(
                  modeLabel + ": REGRID event at t=" + std::to_string(time) +
                  " hr — min oxide layer " + std::to_string(minOxide * 1e3) +
                  " nm; resampling " + std::to_string(levelSets.size()) +
                  " level sets from delta=" + std::to_string(gridDelta) +
                  " to " + std::to_string(regridDelta_) + " um")
              .print();
          std::vector<SmartPointer<ls::Domain<NumericType, D>>> fine;
          fine.reserve(levelSets.size());
          for (auto &ls : levelSets)
            fine.push_back(SmartPointer<ls::Domain<NumericType, D>>::New(ls));
          for (auto &ls : levelSets) {
            ls::Resample<NumericType, D> resampler(ls, regridDelta_);
            resampler.apply();
            if (resampler.getResult())
              ls->deepCopy(resampler.getResult());
          }
          if (maskIdx >= 0) {
            ls::Interior<NumericType, D>(levelSets[maskIdx]).apply();
            ls::BooleanOperation<NumericType, D>(
                ambientInterface, levelSets[maskIdx],
                ls::BooleanOperationEnum::RELATIVE_COMPLEMENT)
                .apply();
          }
          {
            ls::Interior<NumericType, D> fill(ambientInterface);
            fill.setGuide(reactionInterface);
            fill.apply();
          }
          for (std::size_t k = 0; k < levelSets.size(); ++k)
            carryPointData(fine[k], levelSets[k]);
          locos->setConcentrationCache({});
          gridDelta = regridDelta_;
          regridDelta_ = NumericType(0); // one-shot: disarm
        }
      }

      locos->setDeformationParameters(computeDefParams(requestedDt));

      logCFLStepStart(modeLabel, substep + 1, time, requestedDt);

      const NumericType actualDt =
          locos->applyCFLLimited(requestedDt, cflFactor_);
      if (actualDt <= NumericType(0))
        break;

      logCFLStep(modeLabel, ++substep, time, requestedDt, actualDt);

      time += actualDt;
      lastAcceptedDt = actualDt;
      const NumericType maxV = locos->getLastMaxVelocity();
      nextStepEstimate = (maxV > NumericType(0))
                             ? std::min(userStepCap, cflStep(maxV))
                             : std::min(userStepCap, actualDt);
      // The thin-regime law's own step limit (ViennaLS
      // OxidationParameters::thinRegimeStepFraction), so that the next step
      // is not cut and re-solved inside applyCFLLimited.
      nextStepEstimate =
          std::min(nextStepEstimate, locos->getLastThinRegimeTimeLimit());
      nextStepEstimate = boundedStep(nextStepEstimate);
    }
    if (substep > 0)
      carriedStepEstimate_ = nextStepEstimate;
    if (Logger::hasInfo())
      Logger::getInstance()
          .addInfo("Oxidation: " + modeLabel + " complete — " +
                   std::to_string(substep) + " substep(s), " +
                   std::to_string(time) + " hr simulated.")
          .print();

    return true;
  }

  void logCFLStep(const std::string &label, unsigned substep,
                  NumericType elapsed, NumericType requestedDt,
                  NumericType actualDt) const {
    if (!Logger::hasInfo())
      return;

    std::string message = label + " CFL substep " + std::to_string(substep) +
                          ": t=" + std::to_string(elapsed) +
                          " hr, requested_dt=" + std::to_string(requestedDt) +
                          " hr, actual_dt=" + std::to_string(actualDt) + " hr";
    if (actualDt < requestedDt * (NumericType(1) - NumericType(1e-8)))
      message += " (CFL-limited)";
    Logger::getInstance().addInfo(message).print();
  }

  void logCFLStepStart(const std::string &label, unsigned substep,
                       NumericType elapsed, NumericType requestedDt) const {
    if (!Logger::hasInfo())
      return;

    Logger::getInstance()
        .addInfo(label + " CFL substep " + std::to_string(substep) +
                 ": starting solve at t=" + std::to_string(elapsed) +
                 " hr, requested_dt=" + std::to_string(requestedDt) + " hr")
        .print();
  }

  // Normal speed of one surface during the 1-D start-up, by position and
  // normal.
  using StartupSpeed = std::function<NumericType(const Vec3D<NumericType> &,
                                                 const Vec3D<NumericType> &)>;
  class StartupVelocity : public viennals::VelocityField<NumericType> {
    StartupSpeed speed_;

  public:
    explicit StartupVelocity(StartupSpeed speed) : speed_(std::move(speed)) {}

    NumericType getScalarVelocity(const Vec3D<NumericType> &coordinate, int,
                                  const Vec3D<NumericType> &normal,
                                  unsigned long) override {
      return speed_(coordinate, normal);
    }
  };

  // 1-D start-up from bare silicon.  Oxide thinner than resolvedOxideCells_
  // has no grid points of its own, and on this grid it carries no lateral
  // diffusion or stress anyway.  Until it is resolved, every point of the Si
  // surface grows by the 1-D Deal-Grove law with its own linear rate k(n)
  // (the per-face rate of OxidationDiffusion), from the native oxide x_n:
  //   x^2 + A(n) x = B (t + tau(n)),   A(n) = B/k(n) + B/h,
  //   tau(n) = (x_n^2 + A(n) x_n) / B,
  // with h the gas transfer coefficient.  The Si surface recedes by 1/beta
  // of the grown oxide and the oxide surface rises by the rest.  A point
  // whose next grid point along its normal lies inside the mask is covered
  // (the Si under the mask, the oxide surface against its bottom) and does
  // not grow: no oxidant passes an impermeable mask.  The stage ends when
  // the slowest face, k = k_base min(1, ratio), reaches the resolved
  // thickness, or with the process.  On a flat surface this is the solution
  // the 2-D solve continues.  Returns the process time spent.
  NumericType
  growResolvedOxide(SmartPointer<viennals::Domain<NumericType, D>> reaction,
                    SmartPointer<viennals::Domain<NumericType, D>> ambient,
                    SmartPointer<viennals::Domain<NumericType, D>> mask) const {
    namespace ls = viennals;
    const auto rates = computeDealGroveRates();
    const auto params = computeOxParams();
    const NumericType gridDelta = reaction->getGrid().getGridDelta();
    const NumericType native = std::max(initialOxideThickness_, NumericType(0));
    if (rates.B <= NumericType(0) || rates.BoA <= NumericType(0) ||
        time_ <= NumericType(0) ||
        native >= (resolvedOxideCells_ - NumericType(1e-6)) * gridDelta)
      return NumericType(0);

    const NumericType B = rates.B;
    const NumericType ratio = params.reactionRateRatio111;
    auto dealGroveA = [&](NumericType k) {
      return B / k + B / params.transferCoefficient;
    };
    auto tau = [&](NumericType A, NumericType x) {
      return (x * x + A * x) / B;
    };
    const NumericType resolved = resolvedOxideCells_ * gridDelta;
    const NumericType aSlowest =
        dealGroveA(rates.BoA * std::min(NumericType(1), ratio));

    // Thin-regime law (setThinOxideRegime): the 2-D solve makes planar growth
    // follow Massoud's Eq. [9], so the start-up integrates it,
    //   dX/dt = f(X; k) = B / (2X + B/k + B/h) + k E(X),
    //   E = R1 exp(-X/L1) + R2 exp(-X/L2),
    // with the face's linear rate k: the start-up time of the slowest face by
    // Simpson's rule, each face's thickness by RK4, both in steps of at most a
    // fiftieth of the shorter decay length of growth.  Without the law the
    // closed Deal-Grove forms above are used unchanged.
    const NumericType h = params.transferCoefficient;
    const bool thinOn = (params.thinRegimeRatio1 > 0. &&
                         params.thinRegimeLength1 > 0.) ||
                        (params.thinRegimeRatio2 > 0. &&
                         params.thinRegimeLength2 > 0.);
    NumericType shortest = std::numeric_limits<NumericType>::max();
    if (params.thinRegimeRatio1 > 0. && params.thinRegimeLength1 > 0.)
      shortest = std::min(shortest, NumericType(params.thinRegimeLength1));
    if (params.thinRegimeRatio2 > 0. && params.thinRegimeLength2 > 0.)
      shortest = std::min(shortest, NumericType(params.thinRegimeLength2));
    const NumericType growthStep = shortest / NumericType(50);
    auto growthRate = [&](NumericType x, NumericType k) {
      NumericType e = NumericType(0);
      if (params.thinRegimeRatio1 > 0. && params.thinRegimeLength1 > 0.)
        e += params.thinRegimeRatio1 * std::exp(-x / params.thinRegimeLength1);
      if (params.thinRegimeRatio2 > 0. && params.thinRegimeLength2 > 0.)
        e += params.thinRegimeRatio2 * std::exp(-x / params.thinRegimeLength2);
      return B / (NumericType(2) * x + B / k + B / h) + k * e;
    };
    auto growthTime = [&](NumericType k, NumericType x) { // native -> x
      const std::size_t m =
          2 * std::max<std::size_t>(
                  100, static_cast<std::size_t>(std::ceil(
                           std::max(x - native, NumericType(0)) /
                           (NumericType(2) * growthStep))));
      const NumericType dx = (x - native) / NumericType(m);
      NumericType sum = NumericType(1) / growthRate(native, k) +
                        NumericType(1) / growthRate(x, k);
      for (std::size_t j = 1; j < m; ++j)
        sum += NumericType(j % 2 ? 4 : 2) /
               growthRate(native + NumericType(j) * dx, k);
      return sum * dx / NumericType(3);
    };
    auto thicknessAfter = [&](NumericType k, NumericType t) {
      const NumericType fastest = growthRate(native, k);
      const std::size_t steps = std::min<std::size_t>(
          1000000, std::max<std::size_t>(
                       400, static_cast<std::size_t>(
                                std::ceil(fastest * t / growthStep))));
      const NumericType dt = t / NumericType(steps);
      NumericType x = native;
      for (std::size_t j = 0; j < steps; ++j) {
        const NumericType k1 = growthRate(x, k);
        const NumericType k2 = growthRate(x + NumericType(0.5) * dt * k1, k);
        const NumericType k3 = growthRate(x + NumericType(0.5) * dt * k2, k);
        const NumericType k4 = growthRate(x + dt * k3, k);
        x += dt * (k1 + NumericType(2) * (k2 + k3) + k4) / NumericType(6);
      }
      return x;
    };
    const NumericType kSlowest = rates.BoA * std::min(NumericType(1), ratio);
    const NumericType startup =
        thinOn
            ? std::min(time_, growthTime(kSlowest, resolved))
            : std::min(time_, tau(aSlowest, resolved) - tau(aSlowest, native));

    auto grown = [&, startup](const Vec3D<NumericType> &normal) {
      NumericType c = NumericType(0);
      for (unsigned d = 0; d < D; ++d)
        c += normal[d] * NumericType(params.crystalAxis[d]);
      const NumericType k =
          rates.BoA * (NumericType(1) + (ratio - 1) * (NumericType(1) - c * c));
      if (thinOn)
        return thicknessAfter(k, startup) - native;
      const NumericType A = dealGroveA(k);
      return (std::sqrt(A * A + 4 * B * (startup + tau(A, native))) - A) / 2 -
             native;
    };
    // Read-only lookups with an iterator of their own: Advect evaluates the
    // velocity in parallel.
    auto covered = [&](const Vec3D<NumericType> &x,
                       const Vec3D<NumericType> &n) {
      if (mask == nullptr)
        return false;
      viennahrle::Index<D> next;
      for (unsigned d = 0; d < D; ++d)
        next[d] = static_cast<viennahrle::IndexType>(
            std::llround(x[d] / gridDelta + n[d]));
      viennahrle::ConstSparseIterator<
          typename ls::Domain<NumericType, D>::DomainType>
          it(mask->getDomain());
      it.goToIndices(next);
      return it.getValue() < NumericType(0);
    };
    const NumericType beta = params.expansionCoefficient;
    auto advect = [](SmartPointer<ls::Domain<NumericType, D>> levelSet,
                     StartupSpeed distance) {
      ls::Advect<NumericType, D> advection;
      advection.insertNextLevelSet(levelSet);
      advection.setVelocityField(
          SmartPointer<StartupVelocity>::New(std::move(distance)));
      advection.setAdvectionTime(1.);
      advection.apply();
    };
    advect(
        ambient, [&](const Vec3D<NumericType> &x, const Vec3D<NumericType> &n) {
          return covered(x, n) ? NumericType(0) : grown(n) * (beta - 1) / beta;
        });
    advect(reaction,
           [&](const Vec3D<NumericType> &x, const Vec3D<NumericType> &n) {
             return covered(x, n) ? NumericType(0) : -grown(n) / beta;
           });
    if (mask != nullptr)
      ls::BooleanOperation<NumericType, D>(
          ambient, mask, ls::BooleanOperationEnum::RELATIVE_COMPLEMENT)
          .apply();

    const NumericType reached =
        thinOn ? thicknessAfter(kSlowest, startup)
               : (std::sqrt(aSlowest * aSlowest +
                            4 * B * (startup + tau(aSlowest, native))) -
                  aSlowest) /
                     2;
    Logger::getInstance()
        .addInfo("Oxidation: 1-D start-up from " +
                 std::to_string(native * 1e3) + " to " +
                 std::to_string(reached * 1e3) +
                 " nm on the slowest face (resolved: three cells, " +
                 std::to_string(resolved * 1e3) + " nm) in " +
                 std::to_string(startup) + " hr.")
        .print();
    return startup;
  }

  // Map process conditions → OxidationParameters: the rate constants
  // through viennals::OxidationPresets::dealGroveParameters (D = B/2,
  // k = B/A, gas transfer, volume ratio), then the values set on this model.
  viennals::OxidationParameters computeOxParams() const {
    const auto rates = computeDealGroveRates();
    auto p = viennals::OxidationPresets::dealGroveParameters(
        {rates.B, rates.BoA}, temperature_);
    p.transferCoefficient = transferCoefficient();
    // Meshed mask diffusion: the mask body joins the diffusion domain with
    // D_mask = D/gamma.  Oxidant enters the film's outer surface at the
    // ambient Robin BC, diffuses through it, crosses into the oxide, and
    // reacts at the Si interface.  The film's resistance comes from its
    // actual level-set geometry, so the LS mask thickness IS the physical
    // barrier thickness e_c.
    if (maskBarrierPermeabilityRatio_ > NumericType(0))
      p.maskPermeabilityRatio = maskBarrierPermeabilityRatio_;
    p.velocitySign = -1.; // reaction interface moves inward
    // Stress laws: the ViennaLS preset for the oxidant, unless set.
    viennals::OxidationPresets::kaoStressLaws(p, oxidant_ == OxidantType::WET);
    if (reactionActivationVolume_ >= NumericType(0))
      p.reactionActivationVolume = reactionActivationVolume_;
    if (diffusionActivationVolume_ >= NumericType(0))
      p.diffusionActivationVolume = diffusionActivationVolume_;
    if (diffusionCompressionOnly_ >= 0)
      p.diffusionCompressionOnly = diffusionCompressionOnly_ > 0;
    if (!stressDependentOxidation_) {
      p.reactionActivationVolume = 0.;
      p.diffusionActivationVolume = 0.;
    }
    const auto thin = massoudThinRegime();
    p.thinRegimeRatio1 = thin.ratio1;
    p.thinRegimeLength1 = thin.length1;
    p.thinRegimeRatio2 = thin.ratio2;
    p.thinRegimeLength2 = thin.length2;
    // Continuous crystal-axis correction applied per-face by
    // OxidationDiffusion:
    //   k(n) = k_base × [1 + (ratio − 1) × (1 − (n · axis)²)]
    // k_base is the B/A for the chosen bulk orientation; ratio is the B/A of
    // faces perpendicular to the wafer normal divided by k_base
    // (viennals::OxidationPresets::orientationRatio). crystalAxis points
    // along the wafer normal, the last axis (y in 2-D, z in 3-D).
    p.crystalAxis = {0., 0., 0.};
    p.crystalAxis[D - 1] = 1.;
    p.reactionRateRatio111 =
        viennals::OxidationPresets::orientationRatio(lsOrientation());
    p.maxGridPoints = maxGridPoints_;
    p.maxIterations = 10000;
    p.tolerance = 1e-7;
    return p;
  }

  // Oxide mechanics: the ViennaLS preset for the process temperature and
  // oxidant (viscosity law, shear modulus, Eyring volume, conversion zone),
  // with the values set on this model in their place.
  viennals::OxidationDeformationParameters
  computeDefParams(NumericType dt) const {
    auto p = viennals::OxidationPresets::oxideMechanics(
        temperature_, oxidant_ == OxidantType::WET, dt);
    if (oxideViscosity_ > NumericType(0))
      p.viscosity = oxideViscosity_;
    if (oxideShearModulus_ >= NumericType(0))
      p.shearModulus = oxideShearModulus_;
    if (shearActivationVolume_ >= NumericType(0))
      p.shearActivationVolume = shearActivationVolume_;
    if (frontZoneWidth_ >= NumericType(0))
      p.frontZoneWidth = frontZoneWidth_;
    p.mechanicsIterations = mechanicsIterations_;
    p.mechanicsTolerance = mechanicsTolerance_;
    p.maxGridPoints = maxGridPoints_;
    return p;
  }

  // Rate constants B (µm²/hr) and B/A (µm/hr) at the process conditions:
  // viennals::OxidationPresets::dealGroveRates unless set with
  // setDealGroveRates.
  struct DealGroveRates {
    NumericType B = 0.;   // µm²/hr
    NumericType BoA = 0.; // µm/hr
  };

  // Point data of a level set carried from the fine grid of a regrid to the
  // coarse one: every array but the corner shear history, taken at the fine
  // grid point nearest to each coarse grid point (the same point when the
  // coarse spacing is a multiple of the fine one).  A coarse point whose fine
  // point holds no value gets NaN, which the solvers read as no value: the
  // oxide stress history starts from zero there, and a nitride node takes the
  // mean of its neighbours.  The corner shear history is left out, since the
  // corners of the coarse grid lie on fine grid points, and a corner without
  // history starts from the mean shear of its grid points.  Every array is
  // rewritten at the end of the next step, so no NaN reaches an output.
  static void
  carryPointData(SmartPointer<viennals::Domain<NumericType, D>> fine,
                 SmartPointer<viennals::Domain<NumericType, D>> coarse) {
    using It = viennahrle::ConstSparseIterator<
        typename viennals::Domain<NumericType, D>::DomainType>;
    using PointDataType =
        typename viennals::Domain<NumericType, D>::PointDataType;
    const auto &source = fine->getPointData();
    if (source.getScalarDataSize() == 0 && source.getVectorDataSize() == 0)
      return;
    auto key = [](const viennahrle::Index<D> &idx) {
      std::uint64_t k = 0;
      for (int d = 0; d < D; ++d)
        k = (k << 21) |
            (static_cast<std::uint64_t>(static_cast<std::int64_t>(idx[d]) +
                                        (std::int64_t(1) << 20)) &
             ((std::uint64_t(1) << 21) - 1));
      return k;
    };
    std::unordered_map<std::uint64_t, std::size_t> fineId;
    for (It it(fine->getDomain()); !it.isFinished(); ++it)
      if (it.isDefined())
        fineId.emplace(key(it.getStartIndices()), it.getPointId());
    const double ratio =
        coarse->getGrid().getGridDelta() / fine->getGrid().getGridDelta();
    constexpr std::size_t none = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> from;
    for (It it(coarse->getDomain()); !it.isFinished(); ++it) {
      if (!it.isDefined())
        continue;
      auto idx = it.getStartIndices();
      for (int d = 0; d < D; ++d)
        idx[d] = static_cast<std::decay_t<decltype(idx[d])>>(
            std::llround(static_cast<double>(idx[d]) * ratio));
      const auto found = fineId.find(key(idx));
      from.push_back(found == fineId.end() ? none : found->second);
    }
    auto &target = coarse->getPointData();
    const NumericType nan = std::numeric_limits<NumericType>::quiet_NaN();
    for (unsigned i = 0; i < source.getScalarDataSize(); ++i) {
      const auto *data = source.getScalarData(i);
      typename PointDataType::ScalarDataType out;
      out.reserve(from.size());
      for (const auto id : from)
        out.push_back(id < data->size() ? (*data)[id] : nan);
      target.insertReplaceScalarData(std::move(out),
                                     source.getScalarDataLabel(i));
    }
    for (unsigned i = 0; i < source.getVectorDataSize(); ++i) {
      const std::string label = source.getVectorDataLabel(i);
      if (label.find("CornerShear") != std::string::npos)
        continue;
      const auto *data = source.getVectorData(i);
      typename PointDataType::VectorDataType out;
      out.reserve(from.size());
      for (const auto id : from)
        out.push_back(id < data->size()
                          ? (*data)[id]
                          : typename PointDataType::VectorDataType::value_type{
                                nan, nan, nan});
      target.insertReplaceVectorData(std::move(out), label);
    }
  }

  /// Minimum oxide-layer thickness (um): per-column difference between the
  /// ambient (oxide top) and reaction (Si) interface heights along the
  /// growth axis.  Column heights come from each level set's near-surface
  /// defined points (y_surf = (i_y - phi) * delta), so the measure is not
  /// limited by narrow-band width.  Returns max() when no column has both
  /// interfaces measurable — callers must treat that as "unknown", never as
  /// "thick".
  NumericType
  minOxideLayerUm(SmartPointer<viennals::Domain<NumericType, D>> reaction,
                  SmartPointer<viennals::Domain<NumericType, D>> ambient,
                  NumericType delta) const {
    using It = viennahrle::ConstSparseIterator<
        typename viennals::Domain<NumericType, D>::DomainType>;
    auto columnKey = [](const viennahrle::Index<D> &idx) -> long long {
      if constexpr (D == 2)
        return static_cast<long long>(idx[0]);
      else
        return (static_cast<long long>(idx[0]) << 32) ^
               static_cast<long long>(static_cast<unsigned int>(idx[1]));
    };
    // column -> (best |phi|, surface height) from the tightest defined point
    auto columnHeights = [&](SmartPointer<viennals::Domain<NumericType, D>>
                                 ls) {
      std::unordered_map<long long, std::pair<NumericType, NumericType>> cols;
      for (It it(ls->getDomain()); !it.isFinished(); ++it) {
        if (!it.isDefined())
          continue;
        const NumericType v = it.getValue();
        if (std::abs(v) > NumericType(0.9))
          continue;
        const auto idx = it.getStartIndices();
        const NumericType ySurf =
            (NumericType(idx[D - 1]) - v) * delta; // phi positive above
        auto [entry, inserted] =
            cols.try_emplace(columnKey(idx), std::abs(v), ySurf);
        if (!inserted && std::abs(v) < entry->second.first)
          entry->second = {std::abs(v), ySurf};
      }
      return cols;
    };
    const auto reacCols = columnHeights(reaction);
    const auto ambCols = columnHeights(ambient);
    NumericType minTh = std::numeric_limits<NumericType>::max();
    for (const auto &[key, rc] : reacCols) {
      const auto found = ambCols.find(key);
      if (found == ambCols.end())
        continue;
      const NumericType th = found->second.second - rc.second;
      if (th > NumericType(0))
        minTh = std::min(minTh, th);
    }
    return minTh;
  }

  // Thin-regime term of viennals::OxidationPresets::massoudThinRegime with
  // R_i = C_i / (B/A at 1 atm), B/A of setDealGroveRates if set.  Off
  // (R = 0, the ViennaLS defaults) unless setThinOxideRegime(true) and dry
  // O2.
  struct ThinRegime {
    NumericType ratio1, length1, ratio2, length2;
  };
  ThinRegime massoudThinRegime() const {
    viennals::OxidationParameters p;
    if (thinOxideRegime_ && oxidant_ == OxidantType::DRY) {
      const NumericType linearAt1atm =
          (rateBoA_override_ > NumericType(0))
              ? rateBoA_override_
              : NumericType(viennals::OxidationPresets::dealGroveRates(
                                temperature_, false, lsOrientation())
                                .BoA);
      viennals::OxidationPresets::massoudThinRegime(p, temperature_,
                                                    lsOrientation(),
                                                    linearAt1atm);
    }
    return {NumericType(p.thinRegimeRatio1), NumericType(p.thinRegimeLength1),
            NumericType(p.thinRegimeRatio2), NumericType(p.thinRegimeLength2)};
  }

  DealGroveRates computeDealGroveRates() const {
    const auto law = viennals::OxidationPresets::dealGroveRates(
        temperature_, oxidant_ == OxidantType::WET, lsOrientation(),
        std::max(pressure_, NumericType(0)));
    return {(rateB_override_ > NumericType(0)) ? rateB_override_
                                               : NumericType(law.B),
            (rateBoA_override_ > NumericType(0)) ? rateBoA_override_
                                                 : NumericType(law.BoA)};
  }

  // Wafer orientation for the ViennaLS laws.
  viennals::OxidationPresets::Orientation lsOrientation() const {
    using Orientation = viennals::OxidationPresets::Orientation;
    switch (orientation_) {
    case SiliconOrientation::Si110:
      return Orientation::Si110;
    case SiliconOrientation::Si111:
      return Orientation::Si111;
    case SiliconOrientation::PolySi:
      return Orientation::PolySi;
    default:
      return Orientation::Si100;
    }
  }

  // Gas transfer coefficient of the run: the value set on this model, or
  // the ViennaLS value.
  NumericType transferCoefficient() const {
    return transferCoefficient_ >= NumericType(0)
               ? transferCoefficient_
               : NumericType(
                     viennals::OxidationPresets::gasTransferCoefficient);
  }
};

} // namespace viennaps
