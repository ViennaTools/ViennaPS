#pragma once

#include "psVoxelPMC.hpp"

#include "../process/psProcessModel.hpp"
#include "../psDomain.hpp"

#include <csDenseCellSet.hpp>
#include <lsMakeGeometry.hpp>
#include <lsToSurfaceMesh.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <vector>

namespace viennaps {

using namespace viennacore;

/// The cell set as a ViennaPS process model. With the cell set's parameters
/// (VoxelPMCParameters, its Run group included)
///
///   Process<T, D>(domain, SmartPointer<VoxelPMCModel<T, D>>::New(p), t).apply();
///
/// runs the cell set on the domain for the time t, through its own strategy
/// (CellSetStrategy, chosen by isCellSet):
///   1. THE CELLS: those an earlier cell-set process left in the domain's cell
///      set, exactly as they are, so that the cells carry over from process to
///      process (their extent is the first process's); on a domain without
///      them, the cells from the domain's level sets and materials, by the
///      rules of VoxelProcess: a plane closes the substrate Run.depthBelow under
///      the lowest point of the surface, in the material above it; gas fills
///      the cells up to Run.coverAbove over its highest point; a domain that
///      declares a mask must hold mask cells. The cells have the domain's grid
///      spacing, and in 3D the lateral sides are mirrors. Each process starts
///      the chemistry of the cells bare, and needs a seed of its own.
///   2. THE RUN: VoxelPMC with the parameters, in equal steps of about
///      Run.timeStep over t, and the flights still carried after the last step
///      finished.
///   3. THE RESULT IN THE DOMAIN: the cells as the domain's cell set, marked
///      (the field VoxelPMCCells) for the next cell-set process, and, for the
///      level-set processes and the output, the domain's level sets rebuilt
///      from the cells on its own grid (the value of layer l at a grid point is
///      1 - 2f in grid units, f the share of the 2^D cells around the point that
///      hold a material of a layer up to l; the lateral sides mirrored), a
///      material the cells hold and the domain does not (a deposited film) as a
///      new top layer.
template <typename NumericType, int D>
class VoxelPMCModel : public ProcessModelBase<NumericType, D> {
public:
  using Parameters = VoxelPMCParameters<NumericType>;
  using CellSet = viennacs::DenseCellSet<NumericType, D>;
  using LevelSet = viennals::Domain<NumericType, D>;

private:
  Parameters params_;
  SmartPointer<CellSet> cellSet_;
  std::unique_ptr<viennacs::LatticeMap<NumericType, D>> lattice_;
  std::vector<NumericType> fill_;
  std::vector<int> material_;
  std::unique_ptr<VoxelPMC<NumericType, D>> pmc_;
  int steps_ = 0;

public:
  explicit VoxelPMCModel(const Parameters &p) : params_(p) {
    this->isCellSet = true;
    this->setProcessName("VoxelPMC");
  }

  void applyCellSet(SmartPointer<Domain<NumericType, D>> domain,
                    const NumericType duration) override {
    if (params_.Run.timeStep <= NumericType(0)) {
      VIENNACORE_LOG_ERROR("VoxelPMCModel: Run.timeStep must be positive (s).");
      return;
    }
    if (!buildCells(domain))
      return;
    pmc_ = std::make_unique<VoxelPMC<NumericType, D>>(*lattice_, fill_,
                                                      material_, params_);
    steps_ = std::max(
        1, static_cast<int>(std::lround(duration / params_.Run.timeStep)));
    for (int s = 0; s < steps_; ++s)
      pmc_->step(duration / steps_);
    pmc_->finishFlights();
    writeCells();
    rebuildLevelSets(domain);
    domain->setCellSet(cellSet_);
  }

  const Parameters &getParameters() const { return params_; }
  /// the cells of the last run (FillingFraction 0 or 1, Material, the gas as
  /// GAS) and the model that ran them, with its states and statistics
  SmartPointer<CellSet> getCellSet() const { return cellSet_; }
  VoxelPMC<NumericType, D> *getCellModel() const { return pmc_.get(); }
  const viennacs::LatticeMap<NumericType, D> *getLattice() const {
    return lattice_.get();
  }
  int getSteps() const { return steps_; }

private:
  static int materialOf(const SmartPointer<MaterialMap> &mm, size_t l) {
    return mm ? static_cast<int>(mm->getMaterialAtIdx(l))
              : static_cast<int>(Material::Si);
  }

  bool buildCells(SmartPointer<Domain<NumericType, D>> domain) {
    // the cells an earlier cell-set process left in the domain, as they are
    if (auto previous = domain->getCellSet();
        previous && previous->getCellGrid()->getCellData().getScalarData(
                        "VoxelPMCCells", true) != nullptr) {
      cellSet_ = previous;
      lattice_ =
          std::make_unique<viennacs::LatticeMap<NumericType, D>>(*cellSet_);
      if constexpr (D == 3)
        lattice_->setMirrorLateral(true);
      const auto &ff = *cellSet_->getFillingFractions();
      const auto &mid = *cellSet_->getScalarData("Material");
      fill_.assign(cellSet_->getNumberOfCells(), NumericType(0));
      material_.resize(cellSet_->getNumberOfCells());
      for (size_t c = 0; c < fill_.size(); ++c) {
        fill_[c] = ff[c] >= NumericType(0.5) ? NumericType(1) : NumericType(0);
        material_[c] = static_cast<int>(mid[c]);
      }
      return true;
    }
    const auto &lss = domain->getLevelSets();
    const auto &mm = domain->getMaterialMap();
    // the lowest and the highest point of the surface, on a copy of the top
    // level set (ToSurfaceMesh may expand the one it meshes)
    NumericType zLo = std::numeric_limits<NumericType>::max();
    NumericType zHi = std::numeric_limits<NumericType>::lowest();
    {
      auto mesh = SmartPointer<viennals::Mesh<NumericType>>::New();
      auto top = SmartPointer<LevelSet>::New(lss.back());
      viennals::ToSurfaceMesh<NumericType, D>(top, mesh).apply();
      for (const auto &n : mesh->getNodes()) {
        zLo = std::min(zLo, n[D - 1]);
        zHi = std::max(zHi, n[D - 1]);
      }
    }
    if (zLo > zHi) {
      VIENNACORE_LOG_ERROR("VoxelPMCModel: the domain has no surface.");
      return false;
    }
    auto deep = SmartPointer<LevelSet>::New(lss.back()->getGrid());
    {
      NumericType o[D] = {}, n[D] = {};
      o[D - 1] = zLo - params_.Run.depthBelow;
      n[D - 1] = NumericType(1);
      viennals::MakeGeometry<NumericType, D>(
          deep, SmartPointer<viennals::Plane<NumericType, D>>::New(o, n))
          .apply();
    }
    std::vector<SmartPointer<LevelSet>> cellLevelSets{deep};
    auto cellMaterials = SmartPointer<viennals::MaterialMap>::New();
    // the margin's cells take the material above them below (layer 0 of a
    // domain need not be its bottom: MakeTrench stores the mask first)
    cellMaterials->insertNextMaterial(materialOf(mm, 0));
    bool domainHasMask = false;
    for (size_t l = 0; l < lss.size(); ++l) {
      cellLevelSets.push_back(lss[l]);
      const int m = materialOf(mm, l);
      cellMaterials->insertNextMaterial(m);
      domainHasMask = domainHasMask || m == static_cast<int>(Material::Mask);
    }
    cellSet_ = SmartPointer<CellSet>::New();
    cellSet_->setCellSetPosition(true);
    cellSet_->setCoverMaterial(static_cast<int>(Material::GAS));
    cellSet_->fromLevelSets(cellLevelSets, cellMaterials,
                            zHi + params_.Run.coverAbove);
    // the mark of cells a cell-set process owns (before any reference into the
    // cell data is taken: a new field reallocates them)
    cellSet_->addScalarData("VoxelPMCCells", NumericType(1));
    lattice_ = std::make_unique<viennacs::LatticeMap<NumericType, D>>(*cellSet_);
    if constexpr (D == 3)
      lattice_->setMirrorLateral(true);
    auto &mid = *cellSet_->getScalarData("Material");
    // THE MARGIN continues the substrate: in each column, the cells whose
    // centre lies under the plane take the material of the first cell above it
    {
      const auto &dims = lattice_->dims();
      const NumericType dx = lattice_->gridDelta();
      const NumericType zPlane = zLo - params_.Run.depthBelow;
      const NumericType z0 = lattice_->minCorner()[D - 1];
      int columns = 1;
      for (int d = 0; d < D - 1; ++d)
        columns *= dims[d];
      for (int col = 0; col < columns; ++col) {
        std::array<int, D> idx{};
        int rem = col;
        for (int d = 0; d < D - 1; ++d) {
          idx[d] = rem % dims[d];
          rem /= dims[d];
        }
        int k = 0;
        while (k < dims[D - 1] && z0 + (k + NumericType(0.5)) * dx <= zPlane)
          ++k;
        if (k == 0 || k >= dims[D - 1])
          continue;
        idx[D - 1] = k;
        const int above = lattice_->cellId(idx);
        if (above < 0 || static_cast<int>(mid[above]) ==
                             static_cast<int>(Material::GAS))
          continue;
        for (int j = 0; j < k; ++j) {
          idx[D - 1] = j;
          const int id = lattice_->cellId(idx);
          if (id >= 0)
            mid[id] = mid[above];
        }
      }
    }
    fill_.assign(cellSet_->getNumberOfCells(), NumericType(0));
    material_.resize(cellSet_->getNumberOfCells());
    size_t maskCells = 0;
    for (size_t c = 0; c < fill_.size(); ++c) {
      material_[c] = static_cast<int>(mid[c]);
      fill_[c] = material_[c] == static_cast<int>(Material::GAS)
                     ? NumericType(0)
                     : NumericType(1);
      if (material_[c] == static_cast<int>(Material::Mask))
        ++maskCells;
    }
    if (domainHasMask && maskCells == 0) {
      VIENNACORE_LOG_ERROR("VoxelPMCModel: the domain declares a Mask but the "
                           "cells hold none; the cover lost it.");
      return false;
    }
    return true;
  }

  /// the fills (0 or 1) and the materials into the cell set, gas as GAS
  void writeCells() {
    auto &ff = *cellSet_->getFillingFractions();
    auto &mm = *cellSet_->getScalarData("Material");
    for (size_t c = 0; c < fill_.size(); ++c) {
      const bool solid = fill_[c] >= NumericType(0.5);
      ff[c] = fill_[c];
      mm[c] = solid ? NumericType(material_[c])
                    : NumericType(static_cast<int>(Material::GAS));
    }
  }

  void rebuildLevelSets(SmartPointer<Domain<NumericType, D>> domain) {
    const auto lss = domain->getLevelSets();   // a copy: layers may be added
    const auto &mm = domain->getMaterialMap();
    // the layers: the domain's, then the materials it does not have, on top
    std::vector<int> layerMaterial;
    for (size_t l = 0; l < lss.size(); ++l)
      layerMaterial.push_back(materialOf(mm, l));
    std::map<int, int> layerOf; // a material's lowest layer
    for (int l = static_cast<int>(layerMaterial.size()) - 1; l >= 0; --l)
      layerOf[layerMaterial[l]] = l;
    std::vector<int> cellLayer(fill_.size(), -1); // -1: gas
    for (size_t c = 0; c < fill_.size(); ++c) {
      if (fill_[c] < NumericType(0.5))
        continue;
      if (!layerOf.count(material_[c])) {
        layerOf[material_[c]] = static_cast<int>(layerMaterial.size());
        layerMaterial.push_back(material_[c]);
      }
      cellLayer[c] = layerOf[material_[c]];
    }
    const auto &dims = lattice_->dims();
    const NumericType dx = lattice_->gridDelta();
    const auto &lo = lattice_->minCorner();
    viennahrle::Index<D> origin;
    std::array<int, D> nc{};
    size_t corners = 1;
    for (int d = 0; d < D; ++d) {
      origin[d] = static_cast<viennahrle::IndexType>(std::lround(lo[d] / dx));
      nc[d] = dims[d] + 1;
      corners *= static_cast<size_t>(nc[d]);
    }
    // the cell at a lattice index, the lateral sides mirrored and the bottom
    // row continued downward (the substrate goes on): its id, -2 over the
    // lattice (gas)
    auto cellAt = [&](std::array<int, D> idx) -> int {
      for (int d = 0; d < D - 1; ++d) {
        if (idx[d] < 0)
          idx[d] = -1 - idx[d];
        if (idx[d] >= dims[d])
          idx[d] = 2 * dims[d] - 1 - idx[d];
      }
      if (idx[D - 1] < 0)
        idx[D - 1] = 0;
      if (idx[D - 1] >= dims[D - 1])
        return -2;
      return lattice_->cellId(idx);
    };
    auto cornerOf = [&](size_t f) {
      std::array<int, D> q{};
      for (int d = 0; d < D; ++d) {
        q[d] = static_cast<int>(f % static_cast<size_t>(nc[d]));
        f /= static_cast<size_t>(nc[d]);
      }
      return q;
    };
    auto flatOf = [&](const std::array<int, D> &q) {
      size_t f = 0, s = 1;
      for (int d = 0; d < D; ++d) {
        f += static_cast<size_t>(q[d]) * s;
        s *= static_cast<size_t>(nc[d]);
      }
      return f;
    };
    constexpr int around = 1 << D;
    std::vector<signed char> inside(corners);
    for (size_t l = 0; l < layerMaterial.size(); ++l) {
      // how many of the cells around each corner hold layers up to l
      for (size_t f = 0; f < corners; ++f) {
        const auto q = cornerOf(f);
        int n = 0;
        for (int o = 0; o < around; ++o) {
          std::array<int, D> idx{};
          for (int d = 0; d < D; ++d)
            idx[d] = q[d] - 1 + ((o >> d) & 1);
          const int id = cellAt(idx);
          n += id >= 0 && cellLayer[id] >= 0 &&
               cellLayer[id] <= static_cast<int>(l);
        }
        inside[f] = static_cast<signed char>(n);
      }
      // the corners where those cells differ, and their neighbours along
      // the axes, carry the level set; 1 - 2f in grid units
      auto mixed = [&](size_t f) { return inside[f] > 0 && inside[f] < around; };
      typename LevelSet::PointValueVectorType points;
      for (size_t f = 0; f < corners; ++f) {
        bool keep = mixed(f);
        const auto q = cornerOf(f);
        for (int d = 0; d < D && !keep; ++d)
          for (int s = -1; s <= 1 && !keep; s += 2) {
            auto q2 = q;
            q2[d] += s;
            if (q2[d] >= 0 && q2[d] < nc[d])
              keep = mixed(flatOf(q2));
          }
        if (!keep)
          continue;
        viennahrle::Index<D> p;
        for (int d = 0; d < D; ++d)
          p[d] = origin[d] + q[d];
        points.emplace_back(p, NumericType(1) - NumericType(2 * inside[f]) /
                                                    NumericType(around));
      }
      auto ls = SmartPointer<LevelSet>::New(lss.back()->getGrid());
      ls->insertPoints(points);
      ls->getDomain().segment();
      ls->finalize(2);
      if (l < lss.size())
        lss[l]->deepCopy(ls);
      else
        domain->insertNextLevelSetAsMaterial(
            ls, Material::fromLegacyId(layerMaterial[l]), false);
    }
  }
};

} // namespace viennaps
