#pragma once

#include <cstdlib>

#include <functional>
#include <rayParticle.hpp>
#include <rayReflection.hpp>

#include "../process/psProcessModel.hpp"
#include "../process/psSurfaceModel.hpp"
#include "../process/psVelocityField.hpp"
#include "../psConstants.hpp"
#include "psIonModelUtil.hpp"
#include "../psUnits.hpp"

#include "../materials/psMaterialMap.hpp"
#include "../materials/psMaterialValueMap.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace viennaps {

using namespace viennacore;

// Generic, data-driven CVD surface chemistry.
//
// One class covers every mechanism. The chemistry enters as data (a
// ChemicalMechanism), not as a subclass, because all mechanisms perform the same
// two operations at each surface point:
//
//   solve    sum_j nu_ij * r_j(theta, Gamma) = 0     for every adsorbed species i
//   return   v_n = (1/rho_S) * sum_j n_S,j * r_j
//
// with mass-action rates
//
//   r_j = k_j * prod_g Gamma_g^n_gj * theta_free^n_*j * prod_i theta_i^n_ij
//
// The exponents come from the left-hand side of each reaction. The Jacobian is
// built from those same exponents by the product rule, including the chain term
// from theta_free = 1 - sum_i theta_i, so no symbolic algebra is needed at run
// time. Derivatives multiply the remaining factors instead of dividing, so a
// coverage of zero is safe.
//
// Sticking convention: an adsorption reaction's constant IS the sticking
// coefficient. It is applied once in the rate law here, and once in the
// particle's re-emission during transport. The particle records the raw incident
// flux. Applying it anywhere else counts it twice.
//
// Units: Gamma in 1e15 /cm^2 /s, rho_S in 1e22 /cm^3, so r/rho is nm/s directly.

template <typename NumericType> struct ChemicalMechanism {

  struct Factor {
    int index = 0;    // into coverages, or into the gas species list
    int exponent = 1; // left-hand-side coefficient
  };

  // k = prefactor * T^beta * exp(-Ea / kB T). Reactions and the sticking of a
  // traced species both carry one of these, per material.
  struct RateConstant {
    NumericType prefactor = 0.;
    NumericType Ea = 0.;
    NumericType beta = 0.;
  };

  struct Reaction {
    // k = prefactor * T^beta * exp(-Ea / kB T); for an adsorption step the
    // prefactor is the sticking coefficient s0. beta = 0 is plain Arrhenius.
    // beta = -1/2 arises when a sticking coefficient is derived from an
    // adsorption rate constant, s = 4 k_ads / vbar, since vbar ~ sqrt(T).
    NumericType prefactor = 0.;
    NumericType Ea = 0.;   // eV
    NumericType beta = 0.; // temperature exponent
    bool isAdsorption = false;

    std::vector<Factor> gasFactors;
    std::vector<Factor> coverageFactors;
    std::vector<int> freeSiteExponent; // one entry per site type

    std::string equation;        // the reaction as written, for reporting
    std::vector<NumericType> nu; // one entry per coverage
    NumericType solidAtoms = 0.; // solid atoms produced per event
    // Which solid phase those atoms belong to. A mechanism that deposits a
    // polymer while etching a substrate has two, and their densities differ,
    // so the same atom count moves the surface by different amounts.
    int solidIndex = 0;

    // The rate constant on a given material. A chemistry can differ between
    // materials in more than its overall rate: a different sticking, a
    // different barrier, or both, and a prefactor of zero means the step does
    // not occur there at all. The default applies to any material not named,
    // and is the reaction's own constant unless set otherwise.
    MaterialValueMap<RateConstant> materialConstant;
  };

  // An ion source. The energy and angle dependence of an ion-driven step lives
  // here and in the particle, never in the rate law: the particle deposits a
  // YIELD-WEIGHTED flux, so the surface chemistry treats it like any other flux
  // and the solver needs no notion of ions at all.
  struct IonSource {
    NumericType meanEnergy = 100.;  // eV
    NumericType sigmaEnergy = 10.;  // eV
    NumericType exponent = 200.;    // source distribution power
    NumericType inflectAngle = 89.; // degrees, for the energy loss on reflection
    NumericType n_l = 10.;
    NumericType minAngle = 80.;   // degrees, cone for the reflected direction
    NumericType thetaRMin = 70.;  // below this the ion is absorbed
    NumericType thetaRMax = 90.;  // above this it reflects fully
    bool present = false;
  };

  // One yield channel, produced by an ion-driven reaction. The particle
  // evaluates Y = A * max(sqrt(E) - sqrt(Eth), 0) * f(theta) at every hit and
  // adds Y * rayWeight to this channel's flux.
  struct IonYield {
    std::string label;      // the flux label this channel writes
    NumericType A = 1.;     // yield prefactor
    NumericType Eth = 0.;   // threshold energy, eV
    NumericType B = 0.;     // angular parameter of the sputtering form
    bool enhanced = false;  // true: the ion-enhanced angular form
    // angular law (mechanism file: "angularLaw"). 0: the forms
    // above (ion-enhanced 1 up to 60 deg, then linear to 0 at 90 deg;
    // sputtering (1 + B sin^2) cos). 1 ("guo-sawin-2009"): ion-enhanced after
    // Guo and Sawin, J. Vac. Sci. Technol. A 27, 1326 (2009), Table II, 1 below
    // 25 deg and (90 - t)/65 - (t - 25)(t - 90)/5000 above (t in degrees);
    // sputtering after Guo, Bai and Sawin, J. Vac. Sci. Technol. A 27, 388
    // (2009), Eq. (8), -81.70 c^5 + 224.03 c^4 - 208.19 c^3 + 67.569 c^2 -
    // 0.711 c - 0.0242 with c = cos(theta).
    int angularLaw = 0;
    int gasIndex = 0;       // the gas species this channel writes into
    // per-material A and Eth, for selectivity to a mask or a stop layer
    MaterialValueMap<NumericType> materialA;
    MaterialValueMap<NumericType> materialEth;
  };

  struct GasSpecies {
    std::string label;         // flux label; empty when not traced
    NumericType sourceFlux = 0.;
    bool traced = false;
    // true when this "species" is an ion yield channel. It is traced, because
    // the chemistry reads its flux, but the ION writes it: it must not also get
    // a neutral particle of its own, or the flux is written twice.
    bool isIonChannel = false;
    // sticking of the adsorption step that consumes this species
    NumericType s0 = 0.;
    NumericType stickingEa = 0.;
    NumericType stickingBeta = 0.; // temperature exponent, -1/2 when from k_ads
    int stickingFreeSiteExponent = 0;
    int stickingSite = 0; // site type whose free sites this adsorption consumes
    /// THE COVERAGES THAT BLOCK THIS SPECIES, when it is named explicitly.
    ///
    /// The tracer's sticking is an ATTENUATION: it decides what fraction of
    /// arrivals is consumed. The rate laws then multiply the surviving flux by
    /// their own s0. Those two must agree, or flux is created or destroyed. A
    /// particle that sticks without reacting is lost, and one that reacts
    /// without sticking was never removed from the beam.
    ///
    /// With ONE adsorption step they agree automatically: attenuation
    /// s0*free and rate s0*Gamma*free are the same expression, which is why
    /// a lumped mechanism needs no blocking set. A CHAIN breaks that. Four steps
    ///     F + *  -> SiF     F + SiF -> SiF2     F + SiF2 -> SiF3
    ///     F + SiF3 + Si -> SiF4
    /// consume a total of p*(free + SiF + SiF2 + SiF3) = p*(1 - SiO), yet the
    /// descriptor can only carry one step, so the tracer attenuates by one
    /// step's rule while the surface reacts by all four.
    ///
    /// Stated the other way round: what attenuates the beam is everything the
    /// species can react with, so what does NOT is the blocking set. Naming it
    /// makes free = 1 - sum(blockers), which is 1 - theta_SiO here, and the
    /// two sides agree again. An empty list makes every coverage on
    /// stickingSite block.
    std::vector<int> stickingBlockers;

    // The sticking on a given material, taken from the adsorption step that
    // consumes this species. A selective chemistry adsorbs differently on
    // different materials, and the particle's re-emission has to follow, or the
    // transport inside a feature is wrong even when the surface solve is right.
    MaterialValueMap<RateConstant> stickingConstant;
  };

  // One solid phase of the mechanism: what a reaction deposits or removes.
  struct SolidPhase {
    std::string name;
    NumericType rho = 1.;
    // The density may differ per material: a mask and a substrate are not
    // equally dense, so the same removal rate moves them at different speeds.
    MaterialValueMap<NumericType> rhoMaterial;
    bool materialDependent = false;
  };

  std::string name;          // the mechanism's name, for reporting
  NumericType temperature = 300.;
  NumericType rhoSolid = 1.; // the density of solid 0 when none was declared
  std::vector<SolidPhase> solids;
  NumericType siteDensity = 0.; // optional; unused by the steady-state solve

  int numSiteTypes = 1;
  bool materialDependent = false; // true once any per-material factor is set
  std::vector<int> coverageSite;  // site-type index of each coverage
  std::vector<std::string> coverageNames;
  std::vector<NumericType> diffusionCoefficients; // per coverage, 0 disables
  std::vector<GasSpecies> gas;
  std::vector<Reaction> reactions;
  IonSource ionSource;
  std::vector<IonYield> ionYields; // one per ion-driven reaction

  // --- builder interface (used from Python) -----------------------------
  void setSiteTypeCount(int n) { numSiteTypes = std::max(1, n); }

  int addCoverage(const std::string &name, NumericType diffusion = 0.,
                  int site = 0) {
    coverageNames.push_back(name);
    diffusionCoefficients.push_back(diffusion);
    coverageSite.push_back(site);
    for (auto &r : reactions)
      r.nu.resize(coverageNames.size(), 0.);
    return static_cast<int>(coverageNames.size()) - 1;
  }

  int addGasSpecies(const std::string &label, NumericType sourceFlux,
                    bool traced) {
    GasSpecies g;
    g.label = traced ? label : std::string();
    g.sourceFlux = sourceFlux;
    g.traced = traced;
    gas.push_back(g);
    return static_cast<int>(gas.size()) - 1;
  }

  void setSticking(int gasIndex, NumericType s0, NumericType Ea,
                   int freeSiteExponent, NumericType beta = 0., int site = 0) {
    auto &g = gas.at(gasIndex);
    g.s0 = s0;
    g.stickingEa = Ea;
    g.stickingBeta = beta;
    g.stickingFreeSiteExponent = freeSiteExponent;
    g.stickingSite = site;
    g.stickingBlockers.clear();
    // unless a material says otherwise, every material sticks like this
    g.stickingConstant =
        MaterialValueMap<RateConstant>::fromDefault({s0, Ea, beta});
  }

  /// Name the coverages that BLOCK this species, so the tracer attenuates by
  /// 1 - sum(those) instead of by the free sites of one site type. See
  /// GasSpecies::stickingBlockers.
  void setStickingBlockers(int gasIndex, std::vector<int> coverages) {
    gas.at(gasIndex).stickingBlockers = std::move(coverages);
  }

  // The sticking this species takes on a given material, mirroring the
  // per-material constant of the adsorption step that consumes it.
  void setStickingMaterialConstant(int gasIndex, Material material,
                                   NumericType s0, NumericType Ea,
                                   NumericType beta = 0.) {
    gas.at(gasIndex).stickingConstant.set(material, {s0, Ea, beta});
    materialDependent = true;
  }

  void setStickingMaterialConstantDefault(int gasIndex, NumericType s0,
                                          NumericType Ea,
                                          NumericType beta = 0.) {
    gas.at(gasIndex).stickingConstant.setDefault({s0, Ea, beta});
    materialDependent = true;
  }

  // Sticking of a traced species, evaluated for one material at the mechanism
  // temperature.
  NumericType stickingOf(int gasIndex, Material material) const {
    const auto &c = gas.at(gasIndex).stickingConstant.get(material);
    return arrhenius(c.prefactor, c.Ea, c.beta);
  }

  // This species' sticking evaluated once per material, so a particle does a
  // lookup per hit rather than an exponential.
  MaterialValueMap<NumericType> stickingTable(int gasIndex) const {
    const auto &g = gas.at(gasIndex);
    const auto &d = g.stickingConstant.getDefault();
    auto out = MaterialValueMap<NumericType>::fromDefault(
        arrhenius(d.prefactor, d.Ea, d.beta));
#define PS_EVAL_STICKING(id, sym, cat, dens, cond, color)                      \
  if (g.stickingConstant.has(BuiltInMaterial::sym)) {                          \
    const auto &c = g.stickingConstant.get(BuiltInMaterial::sym);              \
    out.set(Material(BuiltInMaterial::sym),                                    \
            arrhenius(c.prefactor, c.Ea, c.beta));                             \
  }
    BUILTIN_MATERIAL_LIST(PS_EVAL_STICKING)
#undef PS_EVAL_STICKING
    return out;
  }

  int addReaction(NumericType prefactor, NumericType Ea, bool isAdsorption,
                  const std::vector<int> &freeSiteExponent,
                  const std::vector<NumericType> &nu, NumericType solidAtoms,
                  NumericType beta = 0.) {
    Reaction r;
    r.prefactor = prefactor;
    r.Ea = Ea;
    r.beta = beta;
    r.isAdsorption = isAdsorption;
    r.freeSiteExponent = freeSiteExponent;
    r.freeSiteExponent.resize(numSiteTypes, 0);
    r.nu = nu;
    r.nu.resize(coverageNames.size(), 0.);
    r.solidAtoms = solidAtoms;
    // unless a material says otherwise, every material uses these constants
    r.materialConstant =
        MaterialValueMap<RateConstant>::fromDefault(
            {prefactor, Ea, beta});
    reactions.push_back(r);
    return static_cast<int>(reactions.size()) - 1;
  }

  void addGasFactor(int reactionIndex, int gasIndex, int exponent) {
    reactions.at(reactionIndex).gasFactors.push_back({gasIndex, exponent});
  }

  // --- ions --------------------------------------------------------------
  void setIonSource(NumericType meanEnergy, NumericType sigmaEnergy,
                    NumericType exponent) {
    ionSource.meanEnergy = meanEnergy;
    ionSource.sigmaEnergy = sigmaEnergy;
    ionSource.exponent = exponent;
    ionSource.present = true;
  }

  void setIonReflection(NumericType inflectAngle, NumericType n_l,
                        NumericType minAngle, NumericType thetaRMin,
                        NumericType thetaRMax) {
    ionSource.inflectAngle = inflectAngle;
    ionSource.n_l = n_l;
    ionSource.minAngle = minAngle;
    ionSource.thetaRMin = thetaRMin;
    ionSource.thetaRMax = thetaRMax;
  }

  // Declare a yield channel. The returned index is the gas species the channel
  // writes into, so an ion-driven reaction takes it as an ordinary gas factor.
  int addIonYield(const std::string &label, NumericType A, NumericType Eth,
                  NumericType B = 0., bool enhanced = false,
                  NumericType sourceFlux = 1.) {
    IonYield y;
    y.label = label;
    y.A = A;
    y.Eth = Eth;
    y.B = B;
    y.enhanced = enhanced;
    y.materialA = MaterialValueMap<NumericType>::fromDefault(A);
    y.materialEth = MaterialValueMap<NumericType>::fromDefault(Eth);
    // the channel appears to the chemistry as a gas species carrying that
    // flux, scaled by the ion source flux. The ion writes it, so it is flagged
    // to keep the neutral particle loop from writing it as well.
    const int idx = addGasSpecies(label, sourceFlux, true);
    gas[idx].isIonChannel = true;
    y.gasIndex = idx;
    ionYields.push_back(y);
    return idx;
  }

  void setIonYieldMaterial(int yieldIndex, Material material, NumericType A,
                           NumericType Eth) {
    ionYields.at(yieldIndex).materialA.set(material, A);
    ionYields.at(yieldIndex).materialEth.set(material, Eth);
    materialDependent = true;
  }

  // angular law of a yield channel, see IonYield::angularLaw
  void setIonYieldAngularLaw(int yieldIndex, int law) {
    ionYields.at(yieldIndex).angularLaw = law;
  }

  // The rate constant this reaction takes on a given material. Any of the
  // prefactor, the barrier and the temperature exponent may differ, so a
  // chemistry can vary between materials in more than its overall rate. A
  // prefactor of zero means the step does not occur on that material.
  void setMaterialConstant(int reactionIndex, Material material,
                           NumericType prefactor, NumericType Ea,
                           NumericType beta = 0.) {
    reactions.at(reactionIndex)
        .materialConstant.set(material, {prefactor, Ea, beta});
    materialDependent = true;
  }

  // Covers every material not named explicitly, so a selective chemistry sets
  // the default prefactor to zero and names the materials it proceeds on.
  void setMaterialConstantDefault(int reactionIndex, NumericType prefactor,
                                  NumericType Ea, NumericType beta = 0.) {
    reactions.at(reactionIndex)
        .materialConstant.setDefault({prefactor, Ea, beta});
    materialDependent = true;
  }

  // Rate constants evaluated for one material. Called once per material present
  // on the surface, so the exponential is not paid per surface point.
  std::vector<NumericType> rateConstantsFor(Material material) const {
    std::vector<NumericType> k;
    k.reserve(reactions.size());
    for (const auto &r : reactions) {
      const auto &c = r.materialConstant.get(material);
      k.push_back(arrhenius(c.prefactor, c.Ea, c.beta));
    }
    return k;
  }

  void addCoverageFactor(int reactionIndex, int coverageIndex, int exponent) {
    reactions.at(reactionIndex)
        .coverageFactors.push_back({coverageIndex, exponent});
  }

  // --- evaluation --------------------------------------------------------
  NumericType arrhenius(NumericType prefactor, NumericType Ea,
                        NumericType beta = 0.) const {
    NumericType k = prefactor * std::exp(-Ea / (constants::kB * temperature));
    if (beta != 0.)
      k *= std::pow(temperature, beta);
    return k;
  }

  std::vector<NumericType> rateConstants() const {
    std::vector<NumericType> k;
    k.reserve(reactions.size());
    for (const auto &r : reactions)
      k.push_back(arrhenius(r.prefactor, r.Ea, r.beta));
    return k;
  }

  NumericType stickingOf(int gasIndex) const {
    const auto &g = gas.at(gasIndex);
    return arrhenius(g.s0, g.stickingEa, g.stickingBeta);
  }

  static NumericType ipow(NumericType base, int e) {
    NumericType v = 1.;
    for (int i = 0; i < e; ++i)
      v *= base;
    return v;
  }

  NumericType gasPart(const Reaction &r, NumericType k,
                      const std::vector<NumericType> &gamma) const {
    NumericType v = k;
    for (const auto &f : r.gasFactors)
      v *= ipow(gamma[f.index], f.exponent);
    return v;
  }

  // Free-site fraction of each site type: theta_*t = 1 - sum_{i in t} theta_i.
  std::vector<NumericType>
  freeFractions(const std::vector<NumericType> &theta) const {
    std::vector<NumericType> occ(numSiteTypes, 0.);
    for (size_t i = 0; i < theta.size(); ++i)
      occ[coverageSite[i]] += theta[i];
    std::vector<NumericType> free(numSiteTypes);
    for (int t = 0; t < numSiteTypes; ++t)
      free[t] = std::max(NumericType(1.) - occ[t], NumericType(0.));
    return free;
  }

  // Product of theta_*t^n_t over the site types.
  NumericType freePart(const Reaction &r,
                       const std::vector<NumericType> &free) const {
    NumericType v = 1.;
    for (int t = 0; t < numSiteTypes; ++t)
      if (r.freeSiteExponent[t])
        v *= ipow(free[t], r.freeSiteExponent[t]);
    return v;
  }

  NumericType rate(const Reaction &r, NumericType k,
                   const std::vector<NumericType> &gamma,
                   const std::vector<NumericType> &theta,
                   const std::vector<NumericType> &free) const {
    NumericType v = gasPart(r, k, gamma) * freePart(r, free);
    for (const auto &f : r.coverageFactors)
      v *= ipow(theta[f.index], f.exponent);
    return v;
  }

  // d(rate)/d(theta_k), by the product rule over the stored exponents. theta_k
  // acts twice: as an explicit coverage factor, and through the free fraction of
  // its own site type coverageSite[kIdx].
  NumericType dRate(const Reaction &r, NumericType k,
                    const std::vector<NumericType> &gamma,
                    const std::vector<NumericType> &theta,
                    const std::vector<NumericType> &free, int kIdx) const {
    const NumericType base = gasPart(r, k, gamma);
    NumericType total = 0.;

    // theta_k appearing explicitly as a coverage factor; the free part is intact
    for (size_t a = 0; a < r.coverageFactors.size(); ++a) {
      const auto &f = r.coverageFactors[a];
      if (f.index != kIdx)
        continue;
      NumericType term = base * f.exponent * ipow(theta[kIdx], f.exponent - 1);
      for (size_t b = 0; b < r.coverageFactors.size(); ++b) {
        if (b == a)
          continue;
        const auto &g = r.coverageFactors[b];
        term *= ipow(theta[g.index], g.exponent);
      }
      term *= freePart(r, free);
      total += term;
    }

    // through theta_*t of kIdx's own type t; d(theta_*t)/d(theta_k) = -1
    const int tk = coverageSite[kIdx];
    const int n = r.freeSiteExponent[tk];
    if (n) {
      NumericType term = -base * n * ipow(free[tk], n - 1);
      for (const auto &g : r.coverageFactors)
        term *= ipow(theta[g.index], g.exponent);
      for (int t = 0; t < numSiteTypes; ++t)
        if (t != tk && r.freeSiteExponent[t])
          term *= ipow(free[t], r.freeSiteExponent[t]);
      total += term;
    }

    return total;
  }

  // Newton solve of sum_j nu_ij r_j = 0, clamped to the physical simplex.
  // theta is used as the initial guess and overwritten with the solution.
  // The Newton step is damped to keep every coverage in [0,1] and each site
  // type's sum below 1, so a mechanism starting from a bare surface under a
  // large flux climbs in halvings and can need a few hundred steps. The loop
  // exits the moment the step falls below `tolerance`, so a generous cap costs
  // nothing where convergence is quick, and is the difference between a
  // converged answer and a stopped one where it is not.
  /// dt > 0 takes ONE backward-Euler step of dtheta/dt = F(theta) instead of
  /// driving F to zero: solve (I/dt - J) dx = F, theta += dx. The residual the
  /// Newton solver already forms IS dtheta/dt, and the Jacobian is already
  /// assembled, so the transient costs one linear solve. Implicit, so it is
  /// stable for dt >> tau, and it reduces to the steady state as dt -> inf.
  /// This is the same treatment psSingleParticleALD uses for its dose/purge
  /// cycles, where the quasi-steady-state assumption is obviously invalid.
  void solveCoverages(const std::vector<NumericType> &gamma,
                      const std::vector<NumericType> &k,
                      std::vector<NumericType> &theta,
                      int maxIterations = 500,
                      NumericType tolerance = 1e-13,
                      NumericType dt = 0) const {
    const size_t n = coverageNames.size();
    if (n == 0)
      return;

    std::vector<NumericType> F(n), dx(n);
    std::vector<std::vector<NumericType>> J(n, std::vector<NumericType>(n));

    for (int iter = 0; iter < maxIterations; ++iter) {
      const std::vector<NumericType> free = freeFractions(theta);

      std::fill(F.begin(), F.end(), NumericType(0.));
      for (auto &row : J)
        std::fill(row.begin(), row.end(), NumericType(0.));

      for (size_t j = 0; j < reactions.size(); ++j) {
        const auto &r = reactions[j];
        const NumericType rj = rate(r, k[j], gamma, theta, free);
        for (size_t i = 0; i < n; ++i)
          if (r.nu[i] != 0.)
            F[i] += r.nu[i] * rj;
        for (size_t c = 0; c < n; ++c) {
          const NumericType d = dRate(r, k[j], gamma, theta, free, int(c));
          if (d != 0.)
            for (size_t i = 0; i < n; ++i)
              if (r.nu[i] != 0.)
                J[i][c] += r.nu[i] * d;
        }
      }

      // A coverage that no reaction touches on this material is unconstrained:
      // its row of the Jacobian is empty and its residual is zero, which makes
      // the system singular. Nothing produces it, so pin it to zero. This
      // happens whenever a per-material block switches every step that feeds a
      // species off, which is exactly how a chemistry is restricted.
      std::vector<char> pinned(n, 0);
      for (size_t i = 0; i < n; ++i) {
        bool empty = std::abs(F[i]) < 1e-30;
        for (size_t c = 0; c < n && empty; ++c)
          empty = std::abs(J[i][c]) < 1e-30;
        if (empty) {
          J[i][i] = 1.;
          F[i] = theta[i]; // negated below, so the step is dx_i = -theta_i
          pinned[i] = 1;
        }
      }

      // Backward Euler: (I/dt - J) dx = F, one step, then done.
      // A PINNED ROW KEEPS ITS PIN. Subtracting 1/dt from it too would turn
      // dx_i = -theta_i into dx_i = theta_i dt / (1 - dt), so for dt < 1 s a
      // coverage no reaction touches on the point's material would grow by
      // 1/(1 - dt) every step until the clamp at 1, instead of being set to
      // zero. On a film with no chlorine or oxygen step on Polymer, Cl* would
      // go to 1 beside O*, and their sum to 1.95.
      if (dt > NumericType(0)) {
        for (size_t i = 0; i < n; ++i)
          if (!pinned[i])
            J[i][i] -= NumericType(1) / dt;
        for (size_t i = 0; i < n; ++i) F[i] = -F[i];
        if (denseSolve(J, F, dx))
          for (size_t i = 0; i < n; ++i)
            theta[i] = std::min(NumericType(1),
                                std::max(NumericType(0), theta[i] + dx[i]));
        return;
      }
      for (size_t i = 0; i < n; ++i)
        F[i] = -F[i];
      if (!denseSolve(J, F, dx))
        break;

      // Damp so the step keeps each theta_i >= 0 and each type's sum <= 1.
      // A coverage already AT zero must not scale the step: it has no room to
      // give, so scaling by it would be scaling by nothing and the solve would
      // stand still while the rest of the system is still far from balance.
      // The clamp below holds it at zero instead.
      NumericType scale = 1.;
      for (size_t i = 0; i < n; ++i)
        if (theta[i] > 0. && theta[i] + dx[i] < 0. && dx[i] < 0.)
          scale = std::min(scale, NumericType(0.5) * theta[i] / (-dx[i]));
      for (int t = 0; t < numSiteTypes; ++t) {
        NumericType cur = 0., step = 0.;
        for (size_t i = 0; i < n; ++i)
          if (coverageSite[i] == t) {
            cur += theta[i];
            step += dx[i];
          }
        if (cur + scale * step > 1. && step > 0.)
          scale = std::min(scale, std::max(NumericType(0.),
                                           NumericType(0.5) * (1. - cur) / step));
      }

      NumericType delta = 0.;
      for (size_t i = 0; i < n; ++i) {
        const NumericType next =
            std::min(NumericType(1.),
                     std::max(NumericType(0.), theta[i] + scale * dx[i]));
        delta = std::max(delta, std::abs(next - theta[i]));
        theta[i] = next;
      }
      if (delta < tolerance)
        break;
    }
  }

  // The surface velocity: every solid-forming step contributes its atom count
  // divided by the density of ITS OWN solid, so a mechanism depositing a
  // polymer while etching a substrate adds the two motions correctly.
  NumericType growthRate(const std::vector<NumericType> &gamma,
                         const std::vector<NumericType> &k,
                         const std::vector<NumericType> &theta,
                         Material material) const {
    const std::vector<NumericType> free = freeFractions(theta);
    NumericType total = 0.;
    for (size_t j = 0; j < reactions.size(); ++j)
      if (reactions[j].solidAtoms != 0.)
        total += reactions[j].solidAtoms *
                 rate(reactions[j], k[j], gamma, theta, free) /
                 densityOf(reactions[j].solidIndex, material);
    return total;
  }

  NumericType growthRate(const std::vector<NumericType> &gamma,
                         const std::vector<NumericType> &k,
                         const std::vector<NumericType> &theta) const {
    return growthRate(gamma, k, theta, Material(BuiltInMaterial::Undefined));
  }

  // The incident flux of every gas species, as the reaction file supplies it.
  // An ion yield channel carries no flux of its own: the particle produces one
  // by weighting the ion flux with the yield, so what stands here is that yield
  // at NORMAL incidence, which is what a blanket surface sees. Inside a feature
  // the ray tracer resolves it per ray, and this is only the analytic estimate.
  std::vector<NumericType>
  sourceFluxes(Material material = Material(BuiltInMaterial::Undefined)) const {
    std::vector<NumericType> gamma;
    gamma.reserve(gas.size());
    for (const auto &g : gas)
      gamma.push_back(g.sourceFlux);
    for (const auto &y : ionYields) {
      // the angular factor at normal incidence: 1 for every form except the
      // sputtering polynomial of angularLaw 1, whose coefficients sum to 0.9738
      const NumericType f0 =
          (y.angularLaw == 1 && !y.enhanced)
              ? NumericType(-81.70 + 224.03 - 208.19 + 67.569 - 0.711 - 0.0242)
              : NumericType(1);
      gamma[y.gasIndex] *=
          y.materialA.get(material) *
          std::max(std::sqrt(ionSource.meanEnergy) -
                       std::sqrt(y.materialEth.get(material)),
                   NumericType(0.)) *
          f0;
    }
    return gamma;
  }

  // The density of solid `s` under a point of `material`.
  NumericType densityOf(int s, Material material) const {
    if (s < 0 || s >= static_cast<int>(solids.size()))
      return rhoSolid; // no solid was declared; the single-density form
    const auto &sp = solids[s];
    return sp.materialDependent ? sp.rhoMaterial.get(material) : sp.rho;
  }

  int addSolid(const std::string &name, NumericType rho) {
    SolidPhase sp;
    sp.name = name;
    sp.rho = rho;
    solids.push_back(sp);
    if (solids.size() == 1)
      rhoSolid = rho;
    return static_cast<int>(solids.size()) - 1;
  }

  void setSolidDensity(int solidIndex, Material material, NumericType rho) {
    auto &sp = solids.at(solidIndex);
    if (!sp.materialDependent) {
      sp.rhoMaterial = MaterialValueMap<NumericType>::fromDefault(sp.rho);
      sp.materialDependent = true;
    }
    sp.rhoMaterial.set(material, rho);
  }

  // The reaction as written in the file, carried for reporting only.
  void setEquation(int reactionIndex, const std::string &equation) {
    reactions.at(reactionIndex).equation = equation;
  }

  void setSolidAtoms(int reactionIndex, int solidIndex, NumericType atoms) {
    auto &r = reactions.at(reactionIndex);
    r.solidAtoms = atoms;
    r.solidIndex = solidIndex;
  }

  auto toProcessMetaData() const {
    std::unordered_map<std::string, std::vector<double>> md;
    md["Temperature"] = {static_cast<double>(temperature)};
    md["RhoSolid"] = {static_cast<double>(rhoSolid)};
    md["NumCoverages"] = {static_cast<double>(coverageNames.size())};
    md["NumReactions"] = {static_cast<double>(reactions.size())};
    auto k = rateConstants();
    for (size_t j = 0; j < k.size(); ++j)
      md["k_" + std::to_string(j + 1)] = {static_cast<double>(k[j])};
    for (size_t g = 0; g < gas.size(); ++g)
      if (gas[g].traced) {
        md["Flux_" + gas[g].label] = {static_cast<double>(gas[g].sourceFlux)};
        md["Sticking_" + gas[g].label] = {
            static_cast<double>(stickingOf(int(g)))};
      }
    return md;
  }

private:
  // Gaussian elimination with partial pivoting; the system is tiny.
  static bool denseSolve(std::vector<std::vector<NumericType>> A,
                         std::vector<NumericType> b,
                         std::vector<NumericType> &x) {
    const size_t n = b.size();
    x.assign(n, NumericType(0.));
    for (size_t c = 0; c < n; ++c) {
      size_t p = c;
      for (size_t r = c + 1; r < n; ++r)
        if (std::abs(A[r][c]) > std::abs(A[p][c]))
          p = r;
      if (std::abs(A[p][c]) < 1e-300)
        return false;
      std::swap(A[c], A[p]);
      std::swap(b[c], b[p]);
      for (size_t r = c + 1; r < n; ++r) {
        const NumericType f = A[r][c] / A[c][c];
        if (f == 0.)
          continue;
        for (size_t cc = c; cc < n; ++cc)
          A[r][cc] -= f * A[c][cc];
        b[r] -= f * b[c];
      }
    }
    for (size_t i = n; i-- > 0;) {
      NumericType s = b[i];
      for (size_t c = i + 1; c < n; ++c)
        s -= A[i][c] * x[c];
      x[i] = s / A[i][i];
    }
    return true;
  }
};

namespace impl {

template <typename NumericType, int D>
class ChemicalSurfaceModel : public SurfaceModel<NumericType> {
public:
  using SurfaceModel<NumericType>::coverages;
  using SurfaceModel<NumericType>::surfaceData;
  const ChemicalMechanism<NumericType> &mech;

  explicit ChemicalSurfaceModel(const ChemicalMechanism<NumericType> &m)
      : mech(m) {}

  /// THICKNESS REGULATION, Eq. (5) of Zhang & Kushner, JVST A 19, 524 (2001):
  ///
  ///     lambda = 1 / (1 + alpha*[P] + gamma*[P]^2)
  ///
  /// with [P] the thickness of an overlying film in monolayers. Every rate
  /// that needs a species or an energy to cross that film is multiplied by it.
  ///
  /// A continuum surface cannot carry this by itself. The film is a MATERIAL
  /// there, so a point either has it or does not: with the film present every
  /// reaction gated to the substrate is off and nothing etches, and without it
  /// the film chemistry is off and nothing passivates. Measured on a masked
  /// SiO2 trench, the first case seals the opening shut in 21 s. lambda is
  /// what supplies the in-between, and a cell method does not need it because
  /// the film is cells and the shielding is geometric.
  ///
  /// [P] is measured by whatever owns the geometry (the distance between two
  /// level sets, or the filling fractions summed along the normal), so it is
  /// supplied as a callback on the surface point's coordinate. Unset, lambda
  /// is 1 everywhere and nothing changes.
  void setFilmThickness(std::function<NumericType(const Vec3D<NumericType> &)> f,
                        NumericType alpha, NumericType gamma) {
    thickness_ = std::move(f);
    alpha_ = alpha;
    gamma_ = gamma;
  }
  /// Reactions that BUILD this solid are not regulated: the film grows on its
  /// own outer surface, which nothing shields. Everything else is.
  void setRegulatorSolid(int solidIndex) { regulatorSolid_ = solidIndex; }

  /// The film as a THICKNESS, not as a material.
  ///
  /// A continuum surface can carry a fluorocarbon film as a real layer. The
  /// LaMagna model in psFluorocarbonEtching.hpp does so, with a dimensionless
  /// deposition-to-removal ratio setting whether a point grows or etches, and
  /// no thickness anywhere. That works because its film always has a removal
  /// term that can beat deposition where the ions land.
  ///
  /// Table I of Zhang & Kushner does not: its only strong film sink,
  /// F + P -> CF4, is a BULK process (footnote h), so its rate is proportional
  /// to how much film is there. Written as an ordinary surface reaction with a
  /// constant rate it cannot balance growth, and on a masked trench the film
  /// runs away on the sidewalls, where no ion reaches, and seals the opening
  /// in 21 s.
  ///
  /// So [P] is carried explicitly and solved at each surface point from that
  /// point's own fluxes, using exactly the balance the paper's equipment-scale
  /// model solves:
  ///
  ///     growth = top-layer sinks + bulk sink * [P] + lambda([P]) * regulated
  ///
  /// one root, found by bisection. It then does double duty: the bulk sink
  /// scales with it, which stops the runaway, and Eq. (5) reads off it, which
  /// regulates everything that has to cross the film.
  ///
  /// The film's own reactions are then removed from the surface velocity: the
  /// layer sits ON the surface rather than moving it.
  struct FilmRegulation {
    int solidIndex = -1;          ///< the film's solid; <0 disables all of this
    NumericType alpha = 0.6, gamma = 0.1;      ///< Eq. (5)
    NumericType monolayer = 10.0; ///< film atoms per nm^2 in one monolayer
    int bulkSink = -1;            ///< reaction index of the thickness-proportional sink
  };
  void setFilmRegulation(const FilmRegulation &r) { film_ = r; }
  const FilmRegulation &filmRegulation() const { return film_; }

private:
  std::function<NumericType(const Vec3D<NumericType> &)> thickness_;
  NumericType alpha_ = 0, gamma_ = 0;
  int regulatorSolid_ = -1;
  FilmRegulation film_;

  static NumericType lambdaOf(NumericType P, NumericType a, NumericType g) {
    P = std::max(NumericType(0), P);
    return NumericType(1) / (NumericType(1) + a * P + g * P * P);
  }

  /// Film thickness in monolayers at one point, from its own fluxes.
  NumericType solveThickness(const std::vector<NumericType> &k,
                             const std::vector<NumericType> &gamma,
                             const std::vector<NumericType> &theta) const {
    const auto free = mech.freeFractions(theta);
    NumericType grow = 0, top = 0, bulk = 0, reg = 0;
    for (size_t j = 0; j < mech.reactions.size(); ++j) {
      const auto &r = mech.reactions[j];
      if (r.solidIndex != film_.solidIndex || r.solidAtoms == 0)
        continue;
      const NumericType v = mech.rate(r, k[j], gamma, theta, free) *
                            std::abs(r.solidAtoms) / film_.monolayer;
      if (r.solidAtoms > 0)
        grow += v;
      else if (static_cast<int>(j) == film_.bulkSink)
        bulk += v;                        // per monolayer present
      else if (r.gasFactors.size() && mech.gas[r.gasFactors[0].index].isIonChannel)
        reg += v;                         // needs to reach the wafer: regulated
      else
        top += v;                         // the film's own outer surface
    }
    if (grow <= top)
      return 0;                            // consumption wins outright
    auto residual = [&](NumericType P) {
      return grow - top - bulk * P -
             lambdaOf(P, film_.alpha, film_.gamma) * reg;
    };
    NumericType lo = 0, hi = 1;
    for (int i = 0; i < 60 && residual(hi) > 0; ++i)
      hi *= 2;                             // bracket it
    for (int i = 0; i < 80; ++i) {
      const NumericType mid = NumericType(0.5) * (lo + hi);
      if (residual(mid) > 0) lo = mid; else hi = mid;
    }
    return NumericType(0.5) * (lo + hi);
  }

  NumericType lambdaAt(const Vec3D<NumericType> &x) const {
    if (!thickness_)
      return NumericType(1);
    const NumericType P = std::max(NumericType(0), thickness_(x));
    return NumericType(1) / (NumericType(1) + alpha_ * P + gamma_ * P * P);
  }

  /// k scaled by lambda, leaving the film's own growth steps alone.
  std::vector<NumericType> regulate(const std::vector<NumericType> &k,
                                    NumericType lambda) const {
    if (lambda >= NumericType(1) || !thickness_)
      return k;
    std::vector<NumericType> out = k;
    for (size_t j = 0; j < mech.reactions.size() && j < out.size(); ++j)
      if (!(mech.reactions[j].solidAtoms > 0 &&
            mech.reactions[j].solidIndex == regulatorSolid_))
        out[j] *= lambda;
    return out;
  }

public:

  void initializeCoverages(unsigned numGeometryPoints) override {
    // A mechanism without surface intermediates (pure sputtering, say) has no
    // coverage loop to run. Leaving the container null tells the strategy so;
    // creating an empty one would make it iterate over nothing, and the GPU
    // engine would then try to allocate a zero-byte coverage buffer.
    if (mech.coverageNames.empty())
      return;
    if (coverages == nullptr)
      coverages = PointData<NumericType>::New();
    else
      coverages->clear();
    std::vector<NumericType> zero(numGeometryPoints, 0.);
    for (const auto &name : mech.coverageNames)
      coverages->insertNextScalarData(zero, name);
  }

  void initializeSurfaceData(unsigned numGeometryPoints) override {
    if (!Logger::hasIntermediate())
      return;
    if (surfaceData == nullptr)
      surfaceData = PointData<NumericType>::New();
    else
      surfaceData->clear();
    std::vector<NumericType> zero(numGeometryPoints, 0.);
    surfaceData->insertNextScalarData(zero, "growthRate");
    if (film_.solidIndex >= 0)
      surfaceData->insertNextScalarData(zero, "filmMonolayers");
  }

  /// Removed solid per reaction, integrated over the surface points and the
  /// process time. The PMC reports "cells removed by channel"; this is the
  /// continuum's own equivalent, so the two splits can be compared on the SAME
  /// geometry. Points are near-uniformly spaced along the surface, so summing
  /// over points approximates an arc-length integral.
  mutable std::vector<double> channelRemoved;
  const std::vector<double> &removedByChannel() const { return channelRemoved; }

  /// The PHYSICAL flux of every traced gas species at every surface point, as
  /// the coverage solve saw it on the last update: gamma = normalisedFlux *
  /// sourceFlux, the same product fed to the rate law. Snapshotted so the
  /// continuum's flux field along a feature can be compared against the PMC's
  /// per-cell arrival tallies on identical frozen geometry. That is a direct
  /// transport comparison, with no coverage, yield or removal in the way.
  mutable std::vector<std::string> fluxLabels;
  mutable std::vector<std::vector<NumericType>> fluxSnapshot;
  /// Taken in calculateVelocities, which is the ONLY hook that receives the
  /// point coordinates alongside the flux container. Snapshotting the two
  /// together is what makes the correspondence safe: rebuilding a disk mesh
  /// afterwards samples the surface AFTER it has advected, and the counts do
  /// not even match (559 points against 561 values, measured).
  mutable std::vector<Vec3D<NumericType>> fluxCoords;
  const std::vector<std::string> &fluxFieldLabels() const { return fluxLabels; }
  const std::vector<std::vector<NumericType>> &fluxFields() const {
    return fluxSnapshot;
  }
  const std::vector<Vec3D<NumericType>> &fluxFieldCoords() const {
    return fluxCoords;
  }

  /// Set by the process strategy each step; >0 switches the coverage update
  /// from a steady-state solve to one transient step.
  void setTimeStep(NumericType dt) override { dt_ = dt; }
  NumericType dt_ = 0;
  bool transient_ = false;
  void setTransientCoverages(bool on) { transient_ = on; }
  /// SURFACE RENEWAL. The mechanism's coverage balance has no term for the
  /// front replacing covered sites with fresh, unreacted solid as it recedes.
  /// Its steady state is A/(A+S), and on a thermal blanket that is 0.8077
  /// against a frozen cell model's 0.8042. The two agree only while nothing
  /// moves. A receding front exposes one monolayer of new sites every
  /// lambda = sigma0/rho of depth, so every coverage is diluted at
  ///     R = v / lambda = sum_j (-solidAtoms_j) * rate_j / sigma0
  /// i.e. the removal expressed in monolayers per second, which needs
  /// neither rho nor lambda explicitly. Applied as a split step over the same
  /// dt the transient solve uses, so it is consistent to the same order.
  bool renewal_ = false;
  void setSurfaceRenewal(bool on) { renewal_ = on; }
  /// Off only for the strategy's throwaway time-step prediction; see the use
  /// in calculateVelocities.
  bool tally_ = true;
  void setDiagnosticTally(bool on) override { tally_ = on; }

  /// PER-MATERIAL VELOCITIES. The level set receives one velocity per surface
  /// point, and the default velocity field returns it whatever material the
  /// level set queries. When an advection step consumes a thin top layer (a
  /// deposited film), ViennaLS snaps to the layer below and queries THAT
  /// material's velocity for the rest of the step (lsAdvect.hpp, terminal
  /// sub-case). With one velocity per point that query returns the film's
  /// again, and a film that forms and is sputtered in alternate steps cuts
  /// into the mask beneath at its own sputtering rate (mask tops -28 nm,
  /// 0.44 nm/s against 0.46 nm/s estimated). For a mechanism with two or more
  /// solids the velocity of every material seen at the surface is therefore
  /// tabulated at every point, from the point's own fluxes and coverages, and
  /// MaterialVelocityField returns the one requested.
  bool perMaterial_ = false;
  std::vector<int> tableMaterials_;
  std::vector<NumericType> velocityTable_; // point-major, one per material
  NumericType velocityOf(unsigned long p, int material,
                         NumericType fallback) const {
    const size_t n = tableMaterials_.size();
    if (!perMaterial_ || n == 0 || (p + 1) * n > velocityTable_.size())
      return fallback;
    for (size_t m = 0; m < n; ++m)
      if (tableMaterials_[m] == material)
        return velocityTable_[p * n + m];
    return fallback;
  }

  void updateCoverages(SmartPointer<PointData<NumericType>> fluxes,
                       const std::vector<NumericType> &materialIds) override {
    const auto numPoints = materialIds.size();
    const auto k = mech.rateConstants();
    // one set of constants per material present, computed once
    const auto kByMaterial = ratesByMaterial(mech, materialIds);
    const size_t nCov = mech.coverageNames.size();

    // pointers to the recorded flux of each traced gas species
    std::vector<std::vector<NumericType> *> fluxPtr(mech.gas.size(), nullptr);
    for (size_t g = 0; g < mech.gas.size(); ++g)
      if (mech.gas[g].traced)
        fluxPtr[g] = fluxes->getScalarData(mech.gas[g].label);

    std::vector<std::vector<NumericType> *> cov(nCov, nullptr);
    for (size_t i = 0; i < nCov; ++i) {
      cov[i] = coverages->getScalarData(mech.coverageNames[i]);
      cov[i]->resize(numPoints);
    }

#pragma omp parallel
    {
      std::vector<NumericType> gamma(mech.gas.size(), 0.);
      std::vector<NumericType> theta(nCov, 0.);
#pragma omp for
      for (size_t p = 0; p < numPoints; ++p) {
        for (size_t g = 0; g < mech.gas.size(); ++g)
          gamma[g] = fluxPtr[g] ? fluxPtr[g]->at(p) * mech.gas[g].sourceFlux : 0.;
        // warm start from the previous solution at this point
        for (size_t i = 0; i < nCov; ++i)
          theta[i] = cov[i]->at(p);
        // a chemistry that differs between materials uses the constants of the
        // material under this point.
        //
        // No lambda here, and it is not an omission: every reaction that feeds
        // or drains a regulated coverage is itself regulated, so a common
        // factor cancels out of the balance and the steady state is the same
        // with or without it. It survives only in the velocity, which is a
        // rate rather than a ratio, and the velocity is the one place where
        // the surface point's coordinate is available to measure the film.
        // dt == 0 means "solve the steady state". A transient model must
        // therefore never be handed a zero step; the process strategy
        // predicts the first step (predictTimeStep) so that it is not.
        const NumericType dtUse = transient_ ? dt_ : NumericType(0);
        mech.solveCoverages(gamma, ratesAt(kByMaterial, k, materialIds[p]),
                            theta, 500, NumericType(1e-13), dtUse);
        if (renewal_ && dt_ > NumericType(0) &&
            mech.siteDensity > NumericType(0)) {
          const auto &kp = ratesAt(kByMaterial, k, materialIds[p]);
          const auto freeR = mech.freeFractions(theta);
          NumericType atomFlux = 0;
          for (size_t j = 0; j < mech.reactions.size(); ++j) {
            const auto &r = mech.reactions[j];
            if (r.solidAtoms >= 0)
              continue;                       // removal only
            atomFlux += NumericType(-r.solidAtoms) *
                        mech.rate(r, kp[j], gamma, theta, freeR);
          }
          // siteDensity is cm^-2 by the file convention (see gaas_full.yaml);
          // the rates here are per nm^2, so convert: 1 cm^-2 = 1e-14 nm^-2.
          const NumericType sigma0 = mech.siteDensity * NumericType(1e-14);
          const NumericType R = atomFlux / sigma0;
          const NumericType decay = NumericType(1) / (NumericType(1) + R * dt_);
          for (size_t i = 0; i < nCov; ++i)
            theta[i] *= decay;
        }
        for (size_t i = 0; i < nCov; ++i)
          cov[i]->at(p) = theta[i];
      }
    }
  }

  // Rate constants for every material present on the surface, computed once.
  static std::unordered_map<int, std::vector<NumericType>>
  ratesByMaterial(const ChemicalMechanism<NumericType> &mech,
                  const std::vector<NumericType> &materialIds) {
    std::unordered_map<int, std::vector<NumericType>> byMaterial;
    if (!mech.materialDependent)
      return byMaterial;
    for (auto id : materialIds) {
      const int key = static_cast<int>(id);
      if (byMaterial.find(key) == byMaterial.end())
        byMaterial.emplace(key,
                           mech.rateConstantsFor(MaterialMap::mapToMaterial(id)));
    }
    return byMaterial;
  }

  static const std::vector<NumericType> &
  ratesAt(const std::unordered_map<int, std::vector<NumericType>> &byMaterial,
          const std::vector<NumericType> &fallback, NumericType materialId) {
    if (byMaterial.empty())
      return fallback;
    return byMaterial.at(static_cast<int>(materialId));
  }

  SmartPointer<std::vector<NumericType>>
  calculateVelocities(SmartPointer<PointData<NumericType>> fluxes,
                      const std::vector<Vec3D<NumericType>> &coordinates,
                      const std::vector<NumericType> &materialIds) override {
    const auto numPoints = materialIds.size();
    std::vector<NumericType> velocity(numPoints, 0.);
    const auto k = mech.rateConstants();
    // one set of constants per material present, computed once
    const auto kByMaterial = ratesByMaterial(mech, materialIds);
    const size_t nCov = mech.coverageNames.size();

    std::vector<std::vector<NumericType> *> fluxPtr(mech.gas.size(), nullptr);
    for (size_t g = 0; g < mech.gas.size(); ++g)
      if (mech.gas[g].traced)
        fluxPtr[g] = fluxes->getScalarData(mech.gas[g].label);

    // Snapshot flux AND coordinates together for the transport comparison.
    // Off unless asked for, because this is diagnostic and the level set is
    // the reference arm, which must not carry anything on its default path.
    const bool fluxDump = std::getenv("LS_FLUXDUMP") != nullptr;
    if (fluxDump) {
      fluxLabels.clear();
      fluxSnapshot.clear();
      fluxCoords.assign(coordinates.begin(), coordinates.end());
      for (size_t g = 0; g < mech.gas.size(); ++g)
        if (fluxPtr[g]) {
          fluxLabels.push_back(mech.gas[g].label);
          std::vector<NumericType> v(*fluxPtr[g]);
          for (auto &x : v)
            x *= mech.gas[g].sourceFlux;
          fluxSnapshot.push_back(std::move(v));
        }
    }

    std::vector<const std::vector<NumericType> *> cov(nCov, nullptr);
    for (size_t i = 0; i < nCov; ++i)
      cov[i] = coverages->getScalarData(mech.coverageNames[i]);

    // The coverages ride along in the same snapshot, so the composition can be
    // read at the same coordinate as the flux that produced it.
    if (fluxDump)
      for (size_t i = 0; i < nCov; ++i)
        if (cov[i] && cov[i]->size() == fluxCoords.size()) {
          fluxLabels.push_back(mech.coverageNames[i]);
          fluxSnapshot.push_back(*cov[i]);
        }

    std::vector<NumericType> *growth = nullptr;
    std::vector<NumericType> *filmField = nullptr;
    if (Logger::hasIntermediate()) {
      growth = surfaceData->getScalarData("growthRate");
      growth->resize(numPoints);
      if (film_.solidIndex >= 0) {
        filmField = surfaceData->getScalarData("filmMonolayers");
        if (filmField) filmField->resize(numPoints);
      }
    }

    const double unitConversion =
        units::Time::convertSecond() / units::Length::convertNanometer();

    // Sized ONCE, on one thread, before any thread enters the region. Sized
    // lazily inside the omp for instead, every thread would test the size and
    // call assign(), so threads would free and reallocate the same buffer
    // concurrently. That heap race shows as "double free or corruption" and
    // "free(): unaligned chunk in tcache" in about one run in six at 22
    // threads, and never single-threaded (0 in 30). It also loses updates on
    // the += below, so the reported channel split wanders between identical
    // reruns (14.6 / 15.3 / 9.9 %).
    if (channelRemoved.size() < mech.reactions.size())
      channelRemoved.assign(mech.reactions.size(), 0.0);

    // THE PREDICTION PASS MUST NOT BE TALLIED. psFluxProcessStrategy sizes the
    // first advection step by solving the coverages to steady state on a
    // scratch copy and evaluating the velocities that state implies, then
    // throwing both away (predictTimeStep). The channel split below is a
    // dt-WEIGHTED accumulation, and the prediction arrives with dt_ == 0, so
    // the weight falls back to 1.0, larger than the SUM of every real step's
    // dt (0.105 s over a 20 nm trench). Tallied, it would dominate the
    // reported decomposition with a step that never happens.
    //
    // The strategy says so explicitly rather than this being inferred from
    // dt_: in LS_STEADY mode every real step also carries dt_ == 0, so there
    // is no reading of the state that separates the two.
    const bool predicting = !tally_;

    // PER-MATERIAL VELOCITIES (see velocityOf): every material seen at the
    // surface so far, with its rate constants
    perMaterial_ = mech.solids.size() >= 2 && film_.solidIndex < 0;
    std::vector<std::vector<NumericType>> kTable;
    if (perMaterial_) {
      for (auto id : materialIds) {
        const int key = static_cast<int>(id);
        if (std::find(tableMaterials_.begin(), tableMaterials_.end(), key) ==
            tableMaterials_.end())
          tableMaterials_.push_back(key);
      }
      for (int m : tableMaterials_)
        kTable.push_back(mech.rateConstantsFor(MaterialMap::mapToMaterial(m)));
      velocityTable_.assign(numPoints * tableMaterials_.size(), NumericType(0));
    }
    const size_t nTab = perMaterial_ ? tableMaterials_.size() : 0;
    // the film: the solid a reaction deposits, on a Polymer layer of its own
    int filmSolid = -1;
    for (const auto &r : mech.reactions)
      if (r.solidAtoms > 0) {
        filmSolid = r.solidIndex;
        break;
      }
    const Material filmMat(BuiltInMaterial::Polymer);
    const int filmMatId = static_cast<int>(filmMat.legacyId());
    const auto kFilm =
        perMaterial_ ? mech.rateConstantsFor(filmMat) : std::vector<NumericType>{};

#pragma omp parallel
    {
      std::vector<NumericType> gamma(mech.gas.size(), 0.);
      std::vector<NumericType> theta(nCov, 0.);
      std::vector<double> chanLocal(mech.reactions.size(), 0.0);
#pragma omp for
      for (size_t p = 0; p < numPoints; ++p) {
        for (size_t g = 0; g < mech.gas.size(); ++g)
          gamma[g] = fluxPtr[g] ? fluxPtr[g]->at(p) * mech.gas[g].sourceFlux : 0.;
        for (size_t i = 0; i < nCov; ++i)
          theta[i] = cov[i]->at(p);
        // the growth rate follows the material under each point, both in the
        // rate constants and in the density the removal is divided by
        const auto &kp = ratesAt(kByMaterial, k, materialIds[p]);
        const auto mat = MaterialMap::mapToMaterial(materialIds[p]);
        if (film_.solidIndex >= 0) {
          // the film is a thickness here, not a moving boundary: solve it,
          // regulate everything that must cross it, and leave the film's own
          // reactions out of the surface velocity
          const NumericType P = solveThickness(kp, gamma, theta);
          const NumericType lam = lambdaOf(P, film_.alpha, film_.gamma);
          const auto free = mech.freeFractions(theta);
          NumericType v = 0;
          for (size_t j = 0; j < mech.reactions.size(); ++j) {
            const auto &r = mech.reactions[j];
            if (r.solidAtoms == 0 || r.solidIndex == film_.solidIndex)
              continue;
            v += r.solidAtoms * mech.rate(r, kp[j] * lam, gamma, theta, free) /
                 mech.densityOf(r.solidIndex, mat);
          }
          velocity[p] = v * unitConversion;
          if (filmField)
            filmField->at(p) = P;
        } else if (perMaterial_ && filmSolid >= 0 && !thickness_) {
          // A FILM GROWS ON A BARE POINT ONLY WHERE ITS NET RATE BUILDS IT.
          // With the film as its own layer, a film that forms in one step and
          // is sputtered in the next (mask tops, trench floor) leaves the
          // layer boundary a little inside the material beneath on every
          // cycle, and the re-distancing and clipping of the lower layers
          // shave the mask at 0.46 nm/s, with or without per-material
          // velocities. The film's deposition and sputtering are therefore
          // taken together, as on the film itself, and on any other material
          // added only where they build film. The film sputtering yield must
          // be declared on every material, so that its flux reaches the bare
          // points too. The same point's fluxes and coverages under every
          // material seen at the surface make up the table of velocityOf.
          const auto free = mech.freeFractions(theta);
          auto part = [&](const std::vector<NumericType> &kk, const Material mm,
                          bool film) {
            NumericType v = 0;
            for (size_t j = 0; j < mech.reactions.size(); ++j) {
              const auto &r = mech.reactions[j];
              if (r.solidAtoms == 0 || (r.solidIndex == filmSolid) != film)
                continue;
              v += r.solidAtoms * mech.rate(r, kk[j], gamma, theta, free) /
                   mech.densityOf(r.solidIndex, mm);
            }
            return v;
          };
          // THE DEPOSIT COVERS A FRACTION OF THE SURFACE. The film's
          // deposition D and its sputtering S at full cover, apart. A deposit
          // that stacks, with each arriving unit landing on the site it hits
          // and an ion taking the top unit of a covered site, has a thickness
          // per site distributed as (D/S)^n while D < S, so a fraction
          // phi = D/S of the surface is covered and shielded, and above D = S
          // it covers everything and grows as a layer at D - S. The substrate
          // reacts on the rest, 1 - phi. Without this, the substrate under a
          // deposit sputtered faster than it grows would never be shielded,
          // and the substrate under a growing film would go on etching. The
          // cell set, whose film cells shield what they cover, would then etch
          // a blanket under a chlorine mechanism with oxygen 12-14 % slower
          // than this level set.
          NumericType filmDep = 0, filmSput = 0;
          for (size_t j = 0; j < mech.reactions.size(); ++j) {
            const auto &r = mech.reactions[j];
            if (r.solidAtoms == 0 || r.solidIndex != filmSolid)
              continue;
            const NumericType v = r.solidAtoms *
                                  mech.rate(r, kFilm[j], gamma, theta, free) /
                                  mech.densityOf(r.solidIndex, filmMat);
            (v > 0 ? filmDep : filmSput) += std::abs(v);
          }
          const NumericType filmNet = filmDep - filmSput;
          const NumericType phi =
              filmSput > NumericType(0)
                  ? std::min(NumericType(1), filmDep / filmSput)
                  : (filmDep > NumericType(0) ? NumericType(1) : NumericType(0));
          velocity[p] = 0;
          for (size_t m = 0; m < nTab; ++m) {
            const Material mm = MaterialMap::mapToMaterial(tableMaterials_[m]);
            NumericType v = tableMaterials_[m] == filmMatId
                                ? part(kTable[m], mm, false)
                                : (1 - phi) * part(kTable[m], mm, false);
            v += tableMaterials_[m] == filmMatId ? filmNet
                                                 : std::max(filmNet, NumericType(0));
            velocityTable_[p * nTab + m] = v * unitConversion;
            if (tableMaterials_[m] == static_cast<int>(materialIds[p]))
              velocity[p] = v * unitConversion;
          }
          // the removal split as below; the film's own sputtering counts only
          // on the film, where it removes film
          if (!predicting) {
            const double w = dt_ > NumericType(0) ? double(dt_) : 1.0;
            const bool onFilm = static_cast<int>(materialIds[p]) == filmMatId;
            for (size_t j = 0; j < mech.reactions.size(); ++j) {
              const auto &r = mech.reactions[j];
              if (r.solidAtoms >= 0 || (r.solidIndex == filmSolid && !onFilm))
                continue;
              // the substrate's channels act on its uncovered part only
              const double cover =
                  (r.solidIndex != filmSolid && !onFilm) ? double(1 - phi) : 1.0;
              chanLocal[j] += w * cover * double(-r.solidAtoms) *
                              double(mech.rate(r, kp[j], gamma, theta, free)) /
                              double(mech.densityOf(r.solidIndex, mat));
            }
          }
        } else {
          velocity[p] =
              mech.growthRate(gamma,
                              thickness_ ? regulate(kp, lambdaAt(coordinates[p]))
                                         : kp,
                              theta, mat) *
              unitConversion;
          // the same point's fluxes and coverages under every other material
          for (size_t m = 0; m < nTab; ++m)
            velocityTable_[p * nTab + m] =
                tableMaterials_[m] == static_cast<int>(materialIds[p])
                    ? velocity[p]
                    : mech.growthRate(
                          gamma,
                          thickness_
                              ? regulate(kTable[m], lambdaAt(coordinates[p]))
                              : kTable[m],
                          theta, MaterialMap::mapToMaterial(tableMaterials_[m])) *
                          unitConversion;
          // per-reaction split of that same velocity, for comparison with the
          // cell method's per-channel removal counts
          if (!predicting) {
            const auto free = mech.freeFractions(theta);
            const double w = dt_ > NumericType(0) ? double(dt_) : 1.0;
            for (size_t j = 0; j < mech.reactions.size(); ++j) {
              const auto &r = mech.reactions[j];
              if (r.solidAtoms >= 0)
                continue;   // removal only
              chanLocal[j] +=
                  w * double(-r.solidAtoms) *
                  double(mech.rate(r, kp[j], gamma, theta, free)) /
                  double(mech.densityOf(r.solidIndex, mat));
            }
          }
        }
        if (growth)
          growth->at(p) = velocity[p];
      }
#pragma omp critical
      {
        for (size_t j = 0; j < chanLocal.size(); ++j)
          channelRemoved[j] += chanLocal[j];
      }
    }

    return SmartPointer<std::vector<NumericType>>::New(std::move(velocity));
  }

  std::optional<std::unordered_map<std::string, NumericType>>
  getDiffusionCoefficients() const override {
    std::unordered_map<std::string, NumericType> d;
    for (size_t i = 0; i < mech.coverageNames.size(); ++i)
      if (mech.diffusionCoefficients[i] > 0.)
        d[mech.coverageNames[i]] = mech.diffusionCoefficients[i];
    if (d.empty())
      return std::nullopt;
    return d;
  }
};

/// The velocity of the material the level set requests at a point, from the
/// table of ChemicalSurfaceModel::velocityOf, or the point's own velocity
/// where nothing is tabulated, as in DefaultVelocityField.
template <typename NumericType, int D>
class MaterialVelocityField : public VelocityField<NumericType, D> {
public:
  explicit MaterialVelocityField(
      SmartPointer<ChemicalSurfaceModel<NumericType, D>> model)
      : model_(model) {}

  NumericType getScalarVelocity(const Vec3D<NumericType> &, int material,
                                const Vec3D<NumericType> &,
                                unsigned long pointId) override {
    return model_->velocityOf(pointId, material, velocities_->at(pointId));
  }

  void prepare(SmartPointer<Domain<NumericType, D>>,
               SmartPointer<std::vector<NumericType>> velocities,
               const NumericType) override {
    velocities_ = velocities;
  }

private:
  SmartPointer<ChemicalSurfaceModel<NumericType, D>> model_;
  SmartPointer<std::vector<NumericType>> velocities_;
};

// Neutral gas species. Records the raw incident flux; its re-emission uses the
// coverage-dependent sticking of the adsorption step that consumes it.
template <typename NumericType, int D>
class ChemicalParticle final
    : public viennaray::Particle<ChemicalParticle<NumericType, D>, NumericType> {
  const std::string fluxLabel;
  // sticking already evaluated at the mechanism temperature, per material
  const MaterialValueMap<NumericType> sticking;
  const int freeSiteExponent;
  const std::vector<int> siteCoverages; // coverage indices on this site type
  const NumericType sourcePower;

public:
  ChemicalParticle(std::string label, MaterialValueMap<NumericType> stickingAtT,
                   int freeSiteExp, std::vector<int> siteCoverages,
                   NumericType power = 1.)
      : fluxLabel(std::move(label)), sticking(std::move(stickingAtT)),
        freeSiteExponent(freeSiteExp), siteCoverages(std::move(siteCoverages)),
        sourcePower(power) {}

  void surfaceCollision(NumericType rayWeight, const Vec3D<NumericType> &,
                        const Vec3D<NumericType> &, const unsigned int primID,
                        const int, PointData<NumericType> &localData,
                        const PointData<NumericType> *, RNG &) override {
    localData.addToScalarData(0, primID, rayWeight);
  }

  std::pair<NumericType, Vec3D<NumericType>>
  surfaceReflection(NumericType, const Vec3D<NumericType> &,
                    const Vec3D<NumericType> &geomNormal,
                    const unsigned int primID, const int materialId,
                    const PointData<NumericType> *globalData,
                    RNG &rngState) override {
    NumericType occupied = 0.;
    for (int i : siteCoverages)
      occupied += globalData->getScalarData(i)->at(primID);
    NumericType free = std::max(NumericType(1.) - occupied, NumericType(0.));

    // the sticking follows the material under the hit, so a species that
    // adsorbs on one material and not another reflects accordingly
    NumericType sEff = sticking.get(MaterialMap::mapToMaterial(materialId));
    for (int i = 0; i < freeSiteExponent; ++i)
      sEff *= free;

    auto direction =
        viennaray::ReflectionDiffuse<NumericType, D>(geomNormal, rngState);
    return std::pair<NumericType, Vec3D<NumericType>>{sEff, direction};
  }

  NumericType getSourceDistributionPower() const override {
    return sourcePower;
  }
  [[nodiscard]] std::vector<std::string> getLocalDataLabels() const override {
    return {fluxLabel};
  }
};

// An ion. It carries an energy, loses some of it on each glancing reflection,
// and at every hit deposits a YIELD-WEIGHTED flux into one channel per
// ion-driven reaction:
//
//   Y = A(material) * max(sqrt(E) - sqrt(Eth(material)), 0) * f(theta)
//
// Because the yield is folded into the flux here, the surface chemistry treats
// an ion channel exactly like a neutral flux, and the rate law stays mass
// action. Nothing in the solver knows about ions.
template <typename NumericType, int D>
class ChemicalIon final
    : public viennaray::Particle<ChemicalIon<NumericType, D>, NumericType> {
  using IonSource = typename ChemicalMechanism<NumericType>::IonSource;
  using IonYield = typename ChemicalMechanism<NumericType>::IonYield;

  const IonSource source;
  const std::vector<IonYield> yields;
  const NumericType A_energy;
  const NumericType minEth; // stop the ion once it can drive nothing
  NumericType E = 0.;
  // per-thread counts of the averaged ion normal (LS_IONNORM), added to
  // ionnorm:: when the copy used by a thread is destroyed
  unsigned long long nHits_ = 0, nFacet_ = 0, nStopped_ = 0;

  // the averaged element normal (LS_IONNORM) when the ion arrives from
  // outside the averaged surface, false (facet normal) otherwise or if unset
  static bool averagedNormal(const Vec3D<NumericType> &rayDir,
                             const unsigned int primID,
                             Vec3D<NumericType> &n) {
    if (primID >= ionnorm::averaged.size())
      return false;
    const auto &a = ionnorm::averaged[primID];
    const Vec3D<NumericType> m{a[0], a[1], a[2]};
    if (DotProduct(rayDir, m) >= 0)
      return false;
    n = m;
    return true;
  }

public:
  ~ChemicalIon() {
    if (nHits_ | nFacet_ | nStopped_) {
      ionnorm::hits += nHits_;
      ionnorm::facet += nFacet_;
      ionnorm::stopped += nStopped_;
    }
  }

  ChemicalIon(IonSource src, std::vector<IonYield> ys)
      : source(src), yields(std::move(ys)),
        A_energy(1. / (1. + src.n_l * (M_PI_2 / (src.inflectAngle * M_PI /
                                                 180.) -
                                       1.))),
        minEth([&] {
          NumericType m = std::numeric_limits<NumericType>::max();
          for (const auto &y : yields)
            m = std::min(m, y.Eth);
          return yields.empty() ? NumericType(0.) : m;
        }()) {}

  void surfaceCollision(NumericType rayWeight, const Vec3D<NumericType> &rayDir,
                        const Vec3D<NumericType> &geomNormal,
                        const unsigned int primID, const int materialId,
                        PointData<NumericType> &localData,
                        const PointData<NumericType> *, RNG &) override {
    const auto material = MaterialMap::mapToMaterial(materialId);
    Vec3D<NumericType> n = geomNormal;
    if (!ionnorm::averaged.empty()) {
      ++nHits_;
      if (!averagedNormal(rayDir, primID, n))
        ++nFacet_;
    }
    const NumericType cosTheta = util::saturate(-DotProduct(rayDir, n));
    const NumericType angle = std::acos(cosTheta);
    const NumericType sqrtE = std::sqrt(E);

    // the two angular forms of the yield, as used for sputtering and for
    // ion-enhanced etching
    for (size_t c = 0; c < yields.size(); ++c) {
      const auto &y = yields[c];
      const NumericType A = y.materialA.get(material);
      const NumericType Eth = y.materialEth.get(material);

      NumericType f;
      if (y.angularLaw == 1 && y.enhanced) {
        const NumericType t = angle * NumericType(180) / NumericType(M_PI);
        f = t <= NumericType(25)
                ? NumericType(1)
                : std::max((90 - t) / 65 - (t - 25) * (t - 90) / 5000, NumericType(0));
      } else if (y.angularLaw == 1) {
        const NumericType c = cosTheta;
        f = std::max(((((NumericType(-81.70) * c + NumericType(224.03)) * c -
                        NumericType(208.19)) * c + NumericType(67.569)) * c -
                      NumericType(0.711)) * c - NumericType(0.0242),
                     NumericType(0));
      } else if (y.enhanced) {
        f = cosTheta < 0.5 ? std::max(NumericType(3.) - NumericType(6.) * angle /
                                                            NumericType(M_PI),
                                      NumericType(0.))
                           : NumericType(1.);
      } else {
        f = std::max((NumericType(1.) +
                      y.B * (NumericType(1.) - cosTheta * cosTheta)) *
                         cosTheta,
                     NumericType(0.));
      }

      const NumericType Y =
          A * std::max(sqrtE - std::sqrt(Eth), NumericType(0.)) * f;
      localData.addToScalarData(int(c), primID, Y * rayWeight);
    }
  }

  std::pair<NumericType, Vec3D<NumericType>>
  surfaceReflection(NumericType, const Vec3D<NumericType> &rayDir,
                    const Vec3D<NumericType> &geomNormal,
                    const unsigned int primID, const int,
                    const PointData<NumericType> *,
                    RNG &rngState) override {
    Vec3D<NumericType> n = geomNormal;
    const bool averaged = averagedNormal(rayDir, primID, n);
    const NumericType cosTheta = util::saturate(-DotProduct(rayDir, n));
    const NumericType incAngle = std::acos(cosTheta);

    // a steep hit is absorbed; a glancing one reflects
    const NumericType thetaRMin = source.thetaRMin * M_PI / 180.;
    const NumericType thetaRMax = source.thetaRMax * M_PI / 180.;
    NumericType sticking = 1.;
    if (incAngle > thetaRMin)
      sticking = 1. - util::saturate((incAngle - thetaRMin) /
                                     (thetaRMax - thetaRMin));
    if (sticking >= 1.)
      return VIENNARAY_PARTICLE_STOP;

    const NumericType newEnergy =
        updateEnergy(rngState, E, incAngle, A_energy,
                     source.inflectAngle * M_PI / 180., source.n_l);
    if (newEnergy <= minEth)
      return VIENNARAY_PARTICLE_STOP;

    E = newEnergy;
    auto direction = viennaray::ReflectionConedCosine<NumericType, D>(
        rayDir, n, rngState,
        M_PI_2 - std::min(incAngle, NumericType(source.minAngle * M_PI / 180.)));
    // with the averaged normal (LS_IONNORM), a direction off the averaged
    // surface that points into the struck facet cannot leave it, and the ion
    // stops there
    if (averaged && DotProduct(direction, geomNormal) <= 0) {
      ++nStopped_;
      return VIENNARAY_PARTICLE_STOP;
    }
    return std::pair<NumericType, Vec3D<NumericType>>{sticking, direction};
  }

  void initNew(RNG &rngState) override {
    E = initNormalDistEnergy(rngState, source.meanEnergy, source.sigmaEnergy);
  }

  NumericType getSourceDistributionPower() const override {
    return source.exponent;
  }

  [[nodiscard]] std::vector<std::string> getLocalDataLabels() const override {
    std::vector<std::string> labels;
    labels.reserve(yields.size());
    for (const auto &y : yields)
      labels.push_back(y.label);
    return labels;
  }
};

} // namespace impl

// GPU-side data for the particles. Mirrors the definition in
// gpu/models/SurfaceChemistry.cuh, and the layouts must agree.
struct SurfaceChemistryParamsGPU {
  static constexpr int maxParticles = 16; // a published mechanism
                                          // can adsorb a dozen species
  static constexpr int maxCoverages = 16;
  static constexpr int maxMaterials = 8; // per-particle sticking overrides

  int numCoverages = 0;
  int coverageSite[maxCoverages] = {}; // site-type index of each coverage
  int freeSiteExponent[maxParticles] = {};
  int stickingSite[maxParticles] = {}; // site type each particle sticks to

  // Sticking per particle, already evaluated at the mechanism temperature.
  // `defaultSticking` applies unless the material under the hit is listed.
  float defaultSticking[maxParticles] = {};
  int numOverrides[maxParticles] = {};
  int overrideMaterial[maxParticles][maxMaterials] = {}; // legacy material ids
  float overrideSticking[maxParticles][maxMaterials] = {};

  // --- ions -----------------------------------------------------------------
  // Everything below comes from the reaction file, by way of the mechanism.
  static constexpr int maxYields = 6;

  float meanEnergy = 100.f, sigmaEnergy = 10.f;
  float inflectAngle = 89.f, n_l = 10.f; // radians once uploaded
  float minAngle = 80.f, thetaRMin = 70.f, thetaRMax = 90.f;
  float minEth = 0.f; // stop the ion once it can drive nothing

  int numYields = 0;
  float yieldA[maxYields] = {};
  float yieldEth[maxYields] = {};
  float yieldB[maxYields] = {};
  int yieldEnhanced[maxYields] = {};
  // per-material A and Eth, so a mask is harder to sputter
  int yieldNumOverrides[maxYields] = {};
  int yieldOverrideMaterial[maxYields][maxMaterials] = {};
  float yieldOverrideA[maxYields][maxMaterials] = {};
  float yieldOverrideEth[maxYields][maxMaterials] = {};

  // index of the first of three element data arrays (x, y, z) that hold the
  // averaged element normals (LS_IONNORM) after the coverages, -1 if the ion
  // takes the facet normal
  int ionNormalOffset = -1;

  // the coverages that block each neutral, one bit per coverage, from
  // GasSpecies::stickingBlockers. 0 takes every coverage on the particle's
  // sticking site, as the CPU particle does without a blocker list
  int blockerMask[maxParticles] = {};

  // angular law of each yield channel (IonYield::angularLaw), placed last so
  // that the offsets of the fields above stay the same
  int yieldLaw[maxYields] = {};
};

// Host code and GPU code each carry their own copy of this struct, and a
// difference between them goes unnoticed at run time. The bytes the host
// writes are then read on the GPU at the wrong offsets, so a coverage's site
// index becomes garbage and the chemistry quietly changes. Both copies assert
// the same shape, so editing one without the other fails the build instead.
static_assert(SurfaceChemistryParamsGPU::maxParticles == 16 &&
                  SurfaceChemistryParamsGPU::maxCoverages == 16 &&
                  SurfaceChemistryParamsGPU::maxMaterials == 8 &&
                  SurfaceChemistryParamsGPU::maxYields == 6,
              "SurfaceChemistryParamsGPU must have the same shape in "
              "psSurfaceChemistry.hpp and gpu/models/SurfaceChemistry.cuh");

#ifdef VIENNACORE_COMPILE_GPU
namespace gpu {
/// The same mechanism, traced on the GPU. The coverage solve stays on the CPU
/// in ChemicalSurfaceModel and only the transport moves to the GPU, so the
/// chemistry is shared bit for bit with the CPU model.
template <typename NumericType, int D>
class SurfaceChemistry : public ProcessModelGPU<NumericType, D> {
  ::viennaps::ChemicalMechanism<NumericType> mech_;
  SurfaceChemistryParamsGPU deviceParams_;

public:
  explicit SurfaceChemistry(const ::viennaps::ChemicalMechanism<NumericType> &m)
      : mech_(m) {
    const int nCov = static_cast<int>(mech_.coverageNames.size());
    deviceParams_.numCoverages = nCov;
    // with LS_IONNORM set, the averaged element normals follow the coverages
    // in the element data (GPUTriangleEngine)
    if (const char *e = std::getenv("LS_IONNORM"); e && std::atof(e) > 0)
      deviceParams_.ionNormalOffset = nCov;
    if (nCov > SurfaceChemistryParamsGPU::maxCoverages)
      VIENNACORE_LOG_ERROR("SurfaceChemistry GPU: too many coverages.");
    for (int i = 0; i < nCov && i < SurfaceChemistryParamsGPU::maxCoverages;
         ++i)
      deviceParams_.coverageSite[i] = mech_.coverageSite[i];

    std::unordered_map<std::string, unsigned> pMap;
    std::vector<viennaray::gpu::CallableConfig> cMap;

    unsigned p = 0;
    for (size_t g = 0; g < mech_.gas.size(); ++g) {
      if (!mech_.gas[g].traced || mech_.gas[g].isIonChannel)
        continue; // an ion channel is written by the ion, not by a neutral
      if (p >= static_cast<unsigned>(SurfaceChemistryParamsGPU::maxParticles)) {
        VIENNACORE_LOG_ERROR("SurfaceChemistry GPU: too many traced species.");
        break;
      }

      viennaray::gpu::Particle<NumericType> particle{
          .name = mech_.gas[g].label,
          .sticking = static_cast<NumericType>(mech_.stickingOf(int(g)))};
      particle.dataLabels.push_back(mech_.gas[g].label);
      // LS_NEUTRAL_RAYS times the rays per point for the neutrals.
      if (const char *e = std::getenv("LS_NEUTRAL_RAYS"))
        particle.raysFactor = static_cast<unsigned>(std::max(1, std::atoi(e)));

      deviceParams_.freeSiteExponent[p] =
          mech_.gas[g].stickingFreeSiteExponent;
      deviceParams_.stickingSite[p] = mech_.gas[g].stickingSite;
      // the blocking coverages named by the mechanism, as impl::ChemicalParticle
      // uses them for the re-emission on the CPU
      {
        int mask = 0;
        for (const int i : mech_.gas[g].stickingBlockers)
          if (i >= 0 && i < SurfaceChemistryParamsGPU::maxCoverages)
            mask |= (1 << i);
        deviceParams_.blockerMask[p] = mask;
      }

      // per-material sticking, evaluated once here so the shader only looks up
      const auto &d = mech_.gas[g].stickingConstant.getDefault();
      deviceParams_.defaultSticking[p] =
          static_cast<float>(mech_.arrhenius(d.prefactor, d.Ea, d.beta));
      int nOverride = 0;
#define PS_GPU_STICKING(id, sym, cat, dens, cond, color)                       \
  if (mech_.gas[g].stickingConstant.has(BuiltInMaterial::sym)) {               \
    if (nOverride < SurfaceChemistryParamsGPU::maxMaterials) {               \
      deviceParams_.overrideMaterial[p][nOverride] =                           \
          Material(BuiltInMaterial::sym).legacyId();                           \
      deviceParams_.overrideSticking[p][nOverride] = static_cast<float>(       \
          mech_.stickingOf(int(g), Material(BuiltInMaterial::sym)));           \
      ++nOverride;                                                             \
    } else {                                                                   \
      VIENNACORE_LOG_ERROR(                                                    \
          "SurfaceChemistry GPU: too many per-material stickings.");         \
    }                                                                          \
  }
      BUILTIN_MATERIAL_LIST(PS_GPU_STICKING)
#undef PS_GPU_STICKING
      deviceParams_.numOverrides[p] = nOverride;

      pMap[mech_.gas[g].label] = p;
      cMap.push_back({p, viennaray::gpu::CallableSlot::COLLISION,
                      "__direct_callable__chemicalNeutralCollision"});
      cMap.push_back({p, viennaray::gpu::CallableSlot::REFLECTION,
                      "__direct_callable__chemicalNeutralReflection"});

      this->insertNextParticleType(particle);
      ++p;
    }

    // one ion, writing a yield-weighted flux into a channel per ion reaction,
    // exactly as impl::ChemicalIon does on the CPU
    if (mech_.ionSource.present && !mech_.ionYields.empty()) {
      const auto &src = mech_.ionSource;
      constexpr NumericType toRad = M_PI / 180.;

      deviceParams_.meanEnergy = static_cast<float>(src.meanEnergy);
      deviceParams_.sigmaEnergy = static_cast<float>(src.sigmaEnergy);
      deviceParams_.inflectAngle = static_cast<float>(src.inflectAngle * toRad);
      deviceParams_.n_l = static_cast<float>(src.n_l);
      deviceParams_.minAngle = static_cast<float>(src.minAngle * toRad);
      deviceParams_.thetaRMin = static_cast<float>(src.thetaRMin * toRad);
      deviceParams_.thetaRMax = static_cast<float>(src.thetaRMax * toRad);

      viennaray::gpu::Particle<NumericType> ion;
      ion.name = "ChemicalIon";
      ion.sticking = 0.f;
      ion.cosineExponent = static_cast<NumericType>(src.exponent);
      // LS_ION_RAYS times the rays per point for the ion, which carries most
      // of the removal at the bottom corner.
      if (const char *e = std::getenv("LS_ION_RAYS"))
        ion.raysFactor = static_cast<unsigned>(std::max(1, std::atoi(e)));

      NumericType minEth = std::numeric_limits<NumericType>::max();
      int nYield = 0;
      for (const auto &y : mech_.ionYields) {
        if (nYield >= SurfaceChemistryParamsGPU::maxYields) {
          VIENNACORE_LOG_ERROR("SurfaceChemistry GPU: too many ion yields.");
          break;
        }
        ion.dataLabels.push_back(y.label);
        deviceParams_.yieldA[nYield] = static_cast<float>(y.A);
        deviceParams_.yieldEth[nYield] = static_cast<float>(y.Eth);
        deviceParams_.yieldB[nYield] = static_cast<float>(y.B);
        deviceParams_.yieldEnhanced[nYield] = y.enhanced ? 1 : 0;
        deviceParams_.yieldLaw[nYield] = y.angularLaw;
        minEth = std::min(minEth, y.Eth);

        int nOverride = 0;
#define PS_GPU_YIELD(id, sym, cat, dens, cond, color)                          \
  if (y.materialA.has(BuiltInMaterial::sym) ||                                 \
      y.materialEth.has(BuiltInMaterial::sym)) {                               \
    if (nOverride < SurfaceChemistryParamsGPU::maxMaterials) {               \
      const auto mat = Material(BuiltInMaterial::sym);                         \
      deviceParams_.yieldOverrideMaterial[nYield][nOverride] = mat.legacyId(); \
      deviceParams_.yieldOverrideA[nYield][nOverride] =                        \
          static_cast<float>(y.materialA.get(mat));                            \
      deviceParams_.yieldOverrideEth[nYield][nOverride] =                      \
          static_cast<float>(y.materialEth.get(mat));                          \
      ++nOverride;                                                             \
    } else {                                                                   \
      VIENNACORE_LOG_ERROR(                                                    \
          "SurfaceChemistry GPU: too many per-material ion yields.");        \
    }                                                                          \
  }
        BUILTIN_MATERIAL_LIST(PS_GPU_YIELD)
#undef PS_GPU_YIELD
        deviceParams_.yieldNumOverrides[nYield] = nOverride;
        ++nYield;
      }
      deviceParams_.numYields = nYield;
      deviceParams_.minEth = static_cast<float>(minEth);

      pMap[ion.name] = p;
      cMap.push_back({p, viennaray::gpu::CallableSlot::COLLISION,
                      "__direct_callable__chemicalIonCollision"});
      cMap.push_back({p, viennaray::gpu::CallableSlot::REFLECTION,
                      "__direct_callable__chemicalIonReflection"});
      cMap.push_back({p, viennaray::gpu::CallableSlot::INIT,
                      "__direct_callable__chemicalIonInit"});
      this->insertNextParticleType(ion);
      ++p;
    }

    this->setParticleCallableMap(pMap, cMap);
    // the shader resolves the material under every hit, for both the sticking
    // of a neutral and the yield of the ion
    this->setUseMaterialIds(true);

    // the free-site exponents and coverage count reach the shader as customData
    this->processData.alloc(sizeof(SurfaceChemistryParamsGPU));
    this->processData.upload(&deviceParams_, 1);

    auto surfModel =
        SmartPointer<impl::ChemicalSurfaceModel<NumericType, D>>::New(mech_);
    auto velField =
        SmartPointer<impl::MaterialVelocityField<NumericType, D>>::New(surfModel);

    this->setSurfaceModel(surfModel);
    this->setVelocityField(velField);
    this->setProcessName("SurfaceChemistry");
    this->hasGPU = true;

    this->processMetaData = mech_.toProcessMetaData();
  }
};
} // namespace gpu
#endif

/// CVD deposition driven by a reaction mechanism supplied as data.
template <typename NumericType, int D>
class SurfaceChemistry final : public ProcessModelCPU<NumericType, D> {
public:
  /// Removed solid per reaction, integrated over surface points and time.
  std::vector<double> removedByChannel() const {
    auto sm = std::dynamic_pointer_cast<impl::ChemicalSurfaceModel<NumericType, D>>(
        this->getSurfaceModel());
    return sm ? sm->removedByChannel() : std::vector<double>{};
  }

  /// Physical flux per traced species at every surface point, last update.
  std::vector<std::string> fluxFieldLabels() const {
    auto sm = std::dynamic_pointer_cast<impl::ChemicalSurfaceModel<NumericType, D>>(
        this->getSurfaceModel());
    return sm ? sm->fluxFieldLabels() : std::vector<std::string>{};
  }
  std::vector<std::vector<NumericType>> fluxFields() const {
    auto sm = std::dynamic_pointer_cast<impl::ChemicalSurfaceModel<NumericType, D>>(
        this->getSurfaceModel());
    return sm ? sm->fluxFields() : std::vector<std::vector<NumericType>>{};
  }
  std::vector<Vec3D<NumericType>> fluxFieldCoords() const {
    auto sm = std::dynamic_pointer_cast<impl::ChemicalSurfaceModel<NumericType, D>>(
        this->getSurfaceModel());
    return sm ? sm->fluxFieldCoords() : std::vector<Vec3D<NumericType>>{};
  }

  /// Dilute coverages by the receding front's surface renewal.
  void setSurfaceRenewal(bool on) {
    auto sm = std::dynamic_pointer_cast<impl::ChemicalSurfaceModel<NumericType, D>>(
        this->getSurfaceModel());
    if (sm) sm->setSurfaceRenewal(on);
  }

  /// Integrate the coverages in time instead of solving the steady state.
  void setTransientCoverages(bool on) {
    auto sm = std::dynamic_pointer_cast<impl::ChemicalSurfaceModel<NumericType, D>>(
        this->getSurfaceModel());
    if (sm) sm->setTransientCoverages(on);
  }

  SurfaceChemistry() = default;

  explicit SurfaceChemistry(const ChemicalMechanism<NumericType> &m)
      : mech(m) {
    initializeModel();
  }

  void setMechanism(const ChemicalMechanism<NumericType> &m) {
    mech = m;
    initializeModel();
  }

  ChemicalMechanism<NumericType> &getMechanism() { return mech; }

  /// Regulate every rate that must cross an overlying film by Eq. (5),
  /// lambda = 1/(1 + alpha*[P] + gamma*[P]^2). `thickness` returns [P] in
  /// monolayers at a surface point, measured from the geometry by the caller;
  /// `regulatorSolid` is the index of the film's own solid, whose growth steps
  /// are left alone. See ChemicalSurfaceModel::setFilmThickness.
  void setFilmRegulation(
      std::function<NumericType(const Vec3D<NumericType> &)> thickness,
      NumericType alpha, NumericType gamma, int regulatorSolid) {
    auto sm = SmartPointer<impl::ChemicalSurfaceModel<NumericType, D>>::New(mech);
    sm->setFilmThickness(std::move(thickness), alpha, gamma);
    sm->setRegulatorSolid(regulatorSolid);
    this->setSurfaceModel(sm);
    this->setVelocityField(
        SmartPointer<impl::MaterialVelocityField<NumericType, D>>::New(sm));
  }

  /// Carry the film as a per-point THICKNESS solved from the local fluxes,
  /// rather than as a material layer. See
  /// ChemicalSurfaceModel::FilmRegulation.
  void setFilmRegulation(
      const typename impl::ChemicalSurfaceModel<NumericType, D>::FilmRegulation
          &r) {
    auto sm = SmartPointer<impl::ChemicalSurfaceModel<NumericType, D>>::New(mech);
    sm->setFilmRegulation(r);
    this->setSurfaceModel(sm);
    this->setVelocityField(
        SmartPointer<impl::MaterialVelocityField<NumericType, D>>::New(sm));
  }

#ifdef VIENNACORE_COMPILE_GPU
  SmartPointer<ProcessModelBase<NumericType, D>> getGPUModel() override {
    auto model = SmartPointer<gpu::SurfaceChemistry<NumericType, D>>::New(mech);
    model->setProcessName(this->getProcessName().value());
    // The GPU model takes over this model's surface model. Its constructor
    // builds a fresh one from the mechanism, which would lose every setting
    // made here (transient coverages, surface renewal, film regulation) and
    // solve steady-state coverages where the CPU model integrates them in
    // time. The flux snapshot of LS_FLUXDUMP lives in the surface model too.
    if (this->getSurfaceModel())
      model->setSurfaceModel(this->getSurfaceModel());
    // and the velocity field that reads that surface model's per-material
    // velocities (MaterialVelocityField)
    if (this->getVelocityField())
      model->setVelocityField(this->getVelocityField());
    // The advection callback too (voxelCompare's SNAP_NM snapshots): the flags
    // of the process are set from this model, so without it the flux strategy
    // would call a null callback.
    if (this->getAdvectionCallback())
      model->setAdvectionCallback(this->getAdvectionCallback());
    return model;
  }
#endif

private:
  void initializeModel() {
    if (units::Length::getUnit() == units::Length::UNDEFINED ||
        units::Time::getUnit() == units::Time::UNDEFINED) {
      VIENNACORE_LOG_ERROR("Units have not been set.");
    }

    auto surfModel =
        SmartPointer<impl::ChemicalSurfaceModel<NumericType, D>>::New(mech);
    auto velField =
        SmartPointer<impl::MaterialVelocityField<NumericType, D>>::New(surfModel);

    this->setSurfaceModel(surfModel);
    this->setVelocityField(velField);
    this->setProcessName("SurfaceChemistry");
    this->hasGPU = true;
    this->particles.clear();

    const int nCov = static_cast<int>(mech.coverageNames.size());
    for (size_t g = 0; g < mech.gas.size(); ++g) {
      if (!mech.gas[g].traced || mech.gas[g].isIonChannel)
        continue; // an ion channel is written by the ion, not by a neutral
      // the coverages the particle's re-emission sees are those on the site
      // type its adsorption consumes free sites of
      std::vector<int> siteCov;
      if (!mech.gas[g].stickingBlockers.empty()) {
        // the mechanism named them: attenuate by 1 - sum(blockers)
        siteCov = mech.gas[g].stickingBlockers;
      } else {
        for (int i = 0; i < nCov; ++i)
          if (mech.coverageSite[i] == mech.gas[g].stickingSite)
            siteCov.push_back(i);
      }
      auto particle = std::make_unique<impl::ChemicalParticle<NumericType, D>>(
          mech.gas[g].label, mech.stickingTable(int(g)),
          mech.gas[g].stickingFreeSiteExponent, std::move(siteCov));
      this->insertNextParticleType(particle);
    }

    // one ion, writing a yield-weighted flux into a channel per ion reaction
    if (mech.ionSource.present && !mech.ionYields.empty()) {
      auto ion = std::make_unique<impl::ChemicalIon<NumericType, D>>(
          mech.ionSource, mech.ionYields);
      this->insertNextParticleType(ion);
    }

    this->processMetaData = mech.toProcessMetaData();
    this->processMetaData["Units"] = std::vector<double>{
        static_cast<double>(units::Length::getInstance().getUnit()),
        static_cast<double>(units::Time::getInstance().getUnit())};
  }

  ChemicalMechanism<NumericType> mech;
};

PS_PRECOMPILE_PRECISION_DIMENSION(SurfaceChemistry)

} // namespace viennaps
