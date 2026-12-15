// voxelPMCProcess: the cell set through Process (VoxelPMCModel,
// CellSetStrategy) must end with the cells of the drivers' procedure for the
// same case and seed. A 2D trench at one Si
// atom per cell (dx = 0.271081 nm) etched by one species at unit sticking:
//   (a) the drivers' procedure: the cells from the level sets with a plane under
//       the substrate and gas up to the cover, VoxelPMC, the steps by hand;
//   (b) Process(domain, VoxelPMCModel, t) on a second copy of the domain;
//   (c) two processes in a row on a third copy: the second goes on from the
//       cells the first left in the domain, as two runs by hand on the same
//       cells do (the gas cells marked GAS between them, as the model writes
//       them).
// The test fails unless every cell has the same fill and material in (b) and
// (c). It prints, without failing, how many cells a cell set built again from
// the level sets the model rebuilt differs in (on the domain's own grid).
#include <models/psVoxelPMCModel.hpp>
#include <process/psProcess.hpp>
#include <geometries/psMakeTrench.hpp>

#include <cstdio>
#include <iostream>

namespace ps = viennaps;
namespace ls = viennals;
namespace cs = viennacs;

using T = double;
constexpr int D = 2;

namespace {

constexpr T dx = 0.271081;
constexpr T width = 10, maskHeight = 5, extent = 20;
constexpr T depthBelow = 15, coverAbove = 4;
constexpr T duration = 0.002; // s, about 0.7 nm of blanket etch
constexpr int steps = 100;

ps::SmartPointer<ps::Domain<T, D>> makeDomain() {
  auto dom = ps::SmartPointer<ps::Domain<T, D>>::New(dx, extent, extent);
  ps::MakeTrench<T, D>(dom, width, T(0), T(0), maskHeight, T(0), false,
                       ps::Material::Si, ps::Material::Mask)
      .apply();
  return dom;
}

ps::VoxelPMCParameters<T> parameters() {
  ps::VoxelPMCParameters<T> p;
  p.chemistry = ps::VoxelPMCParameters<T>::Chemistry::SingleSpecies;
  p.SingleSpecies.sticking = 1;
  p.SingleSpecies.atoms = 1;
  p.fluxIon = 0;
  p.fluxO = 0;
  p.seed = 1;
  p.threads = 2;
  p.Run.timeStep = duration / steps;
  p.Run.depthBelow = depthBelow;
  p.Run.coverAbove = coverAbove;
  return p;
}

// the cells as the drivers build them (voxelCompare makeCells): absolute planes
ps::SmartPointer<cs::DenseCellSet<T, D>>
driverCells(ps::SmartPointer<ps::Domain<T, D>> dom) {
  auto top = dom->getLevelSets().back();
  auto deep = ls::SmartPointer<ls::Domain<T, D>>::New(top->getGrid());
  {
    T o[D] = {}, n[D] = {};
    o[D - 1] = -depthBelow;
    n[D - 1] = T(1);
    ls::MakeGeometry<T, D>(deep, ls::SmartPointer<ls::Plane<T, D>>::New(o, n))
        .apply();
  }
  std::vector<ls::SmartPointer<ls::Domain<T, D>>> lss{deep};
  auto mm = ls::SmartPointer<ls::MaterialMap>::New();
  mm->insertNextMaterial(static_cast<int>(ps::Material::Si));
  for (size_t l = 0; l < dom->getLevelSets().size(); ++l) {
    lss.push_back(dom->getLevelSets()[l]);
    mm->insertNextMaterial(
        static_cast<int>(dom->getMaterialMap()->getMaterialAtIdx(l)));
  }
  auto cells = ps::SmartPointer<cs::DenseCellSet<T, D>>::New();
  cells->setCellSetPosition(true);
  cells->setCoverMaterial(static_cast<int>(ps::Material::GAS));
  cells->fromLevelSets(lss, mm, maskHeight + coverAbove);
  return cells;
}

} // namespace

int main() {
  ps::Logger::setLogLevel(ps::LogLevel::WARNING);
  const auto p = parameters();

  // (a) the drivers' procedure
  auto cellsA = driverCells(makeDomain());
  cs::LatticeMap<T, D> lat(*cellsA);
  const auto &mid = *cellsA->getScalarData("Material");
  std::vector<T> fill(cellsA->getNumberOfCells(), T(0));
  std::vector<int> material(cellsA->getNumberOfCells());
  for (size_t c = 0; c < fill.size(); ++c) {
    material[c] = static_cast<int>(mid[c]);
    fill[c] = material[c] == static_cast<int>(ps::Material::GAS) ? T(0) : T(1);
  }
  {
    ps::VoxelPMC<T, D> pmc(lat, fill, material, p);
    for (int s = 0; s < steps; ++s)
      pmc.step(duration / steps);
    pmc.finishFlights();
  }

  // (b) through Process
  auto dom = makeDomain();
  auto model = ps::SmartPointer<ps::VoxelPMCModel<T, D>>::New(p);
  ps::Process<T, D>(dom, model, duration).apply();
  const auto cellsB = model->getCellSet();
  if (!cellsB || cellsB->getNumberOfCells() != fill.size()) {
    std::cout << "FAILED: the model built "
              << (cellsB ? cellsB->getNumberOfCells() : 0) << " cells, the "
              << "drivers' procedure " << fill.size() << "\n";
    return 1;
  }
  const auto &ffB = *cellsB->getFillingFractions();
  const auto &mB = *cellsB->getScalarData("Material");
  size_t differ = 0, removed = 0;
  for (size_t c = 0; c < fill.size(); ++c) {
    const bool solid = fill[c] >= T(0.5);
    const T matA = solid ? T(material[c]) : T(static_cast<int>(ps::Material::GAS));
    if (ffB[c] != fill[c] || mB[c] != matA)
      ++differ;
    if (!solid && mid[c] != static_cast<int>(ps::Material::GAS))
      ++removed;
  }
  std::cout << "cells " << fill.size() << ", removed " << removed << ", steps "
            << model->getSteps() << "; through Process: " << differ
            << " cells differ from the drivers' procedure\n";

  // the level sets the model rebuilt, back into cells
  auto cellsC = driverCells(dom);
  size_t roundTrip = 0;
  if (cellsC->getNumberOfCells() == fill.size()) {
    const auto &mC = *cellsC->getScalarData("Material");
    for (size_t c = 0; c < fill.size(); ++c)
      roundTrip += mC[c] != mB[c];
    std::cout << "cells from the rebuilt level sets: " << roundTrip
              << " differ from the model's cells\n";
  } else {
    std::cout << "cells from the rebuilt level sets: " << cellsC->getNumberOfCells()
              << " cells, the model's " << fill.size() << "\n";
  }
  if (removed == 0) {
    std::cout << "FAILED: nothing was etched\n";
    return 1;
  }

  // (c) two processes in a row, against two runs by hand on the same cells
  const T gas = T(static_cast<int>(ps::Material::GAS));
  auto cellsH = driverCells(makeDomain());
  cs::LatticeMap<T, D> latH(*cellsH);
  const auto &midH = *cellsH->getScalarData("Material");
  std::vector<T> fillH(cellsH->getNumberOfCells(), T(0));
  std::vector<int> matH(cellsH->getNumberOfCells());
  for (size_t c = 0; c < fillH.size(); ++c) {
    matH[c] = static_cast<int>(midH[c]);
    fillH[c] = matH[c] == static_cast<int>(ps::Material::GAS) ? T(0) : T(1);
  }
  for (int run = 0; run < 2; ++run) {
    ps::VoxelPMC<T, D> pmcH(latH, fillH, matH, p);
    for (int s = 0; s < steps; ++s)
      pmcH.step(duration / steps);
    pmcH.finishFlights();
    for (size_t c = 0; c < fillH.size(); ++c)
      if (fillH[c] < T(0.5))
        matH[c] = static_cast<int>(ps::Material::GAS);
  }
  auto dom2 = makeDomain();
  auto first = ps::SmartPointer<ps::VoxelPMCModel<T, D>>::New(p);
  ps::Process<T, D>(dom2, first, duration).apply();
  auto second = ps::SmartPointer<ps::VoxelPMCModel<T, D>>::New(p);
  ps::Process<T, D>(dom2, second, duration).apply();
  const auto cellsC2 = second->getCellSet();
  size_t differ2 = 0;
  if (cellsC2 != first->getCellSet() || cellsC2->getNumberOfCells() != fillH.size()) {
    std::cout << "FAILED: the second process did not go on from the first's cells\n";
    return 1;
  }
  {
    const auto &ff2 = *cellsC2->getFillingFractions();
    const auto &m2 = *cellsC2->getScalarData("Material");
    for (size_t c = 0; c < fillH.size(); ++c) {
      const T matH2 = fillH[c] >= T(0.5) ? T(matH[c]) : gas;
      if (ff2[c] != fillH[c] || m2[c] != matH2)
        ++differ2;
    }
  }
  std::cout << "two processes in a row: " << differ2
            << " cells differ from two runs by hand\n";
  return differ == 0 && differ2 == 0 ? 0 : 1;
}
