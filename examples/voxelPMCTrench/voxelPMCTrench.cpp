// voxelPMCTrench: a trench etched in SF6/O2 by the ViennaPS cell
// set through Process, like any other process model. The cells hold one Si atom
// each (dx = 0.271081 nm); the chemistry is the level set's own mechanism file.
//   voxelPMCTrench [nm of blanket etch, default 5]
// Writes initial.vtp, final.vtp (the domain's surface, rebuilt from the cells)
// and cells.vtu (the cells: FillingFraction and Material).
#include <geometries/psMakeTrench.hpp>
#include <models/psChemicalMechanismIO.hpp>
#include <models/psVoxelPMCModel.hpp>
#include <process/psProcess.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>

namespace ps = viennaps;

using T = double;
constexpr int D = 2;

int main(int argc, char **argv) {
  ps::Logger::setLogLevel(ps::LogLevel::INFO);
  const T etch = argc > 1 ? std::atof(argv[1]) : T(5); // nm of blanket etch

  // the trench: 20 nm opening in a 10 nm mask, the cells one Si atom each
  const T dx = 0.271081;
  auto domain = ps::SmartPointer<ps::Domain<T, D>>::New(dx, T(40), T(40));
  ps::MakeTrench<T, D>(domain, T(20), T(0), T(0), T(10), T(0), false,
                       ps::Material::Si, ps::Material::Mask)
      .apply();
  domain->saveSurfaceMesh("initial.vtp");

  // the chemistry: the mechanism file the level set reads
  const auto mech = ps::readChemicalMechanism<T>(VIENNAPS_MECHANISM_DIR
                                                 "/sf6o2.mechanism.json");
  // the blanket etch rate of the mechanism's steady state, for the time step
  // (300 steps per nm, as in the drivers) and the duration
  const auto gamma = mech.sourceFluxes(ps::Material::Si);
  const auto k = mech.rateConstantsFor(ps::Material::Si);
  std::vector<T> theta(mech.coverageNames.size(), T(0));
  mech.solveCoverages(gamma, k, theta);
  const T rate = std::abs(mech.growthRate(gamma, k, theta, ps::Material::Si));
  std::cout << "blanket etch rate " << rate << " nm/s\n";

  ps::VoxelPMCParameters<T> p;
  p.chemistry = ps::VoxelPMCParameters<T>::Chemistry::Mechanism;
  p.Mechanism.mechanism = std::make_shared<const ps::ChemicalMechanism<T>>(mech);
  p.Mechanism.radiiNm = {{"F", T(0.147)}, {"O", T(0.152)}}; // van der Waals
  p.Run.timeStep = T(1) / (T(300) * rate);
  p.Run.depthBelow = etch + T(20); // substrate under the surface, nm
  p.Run.coverAbove = T(4);         // gas over the mask, nm
  p.seed = 1;

  auto model = ps::SmartPointer<ps::VoxelPMCModel<T, D>>::New(p);
  ps::Process<T, D>(domain, model, etch / rate).apply();
  std::cout << model->getSteps() << " steps\n";

  domain->saveSurfaceMesh("final.vtp");
  model->getCellSet()->writeVTU("cells.vtu");
  return 0;
}
