#pragma once

#include "../psDomain.hpp"
#include "psGeometryFactory.hpp"

#include <lsBooleanOperation.hpp>

namespace viennaps {

using namespace viennacore;

template <class NumericType, int D> class MakePillar {
  using psDomainType = SmartPointer<Domain<NumericType, D>>;

  psDomainType domain_;
  GeometryFactory<NumericType, D> geometryFactory_;

  const std::string type_;
  const NumericType size_;
  const NumericType height_;
  const NumericType base_;
  const Material material_;

public:
  MakePillar(psDomainType domain, const std::string &type, NumericType size,
             NumericType height, NumericType base = 0.0,
             Material material = Material::Si)
      : domain_(domain), geometryFactory_(domain->getSetup(), __func__),
        type_(type), size_(size), height_(height), base_(base),
        material_(material) {}

  MakePillar(psDomainType domain, NumericType gridDelta, NumericType xExtent,
             NumericType yExtent, const std::string &type, NumericType size,
             NumericType height, NumericType baseHeight = 0.0,
             bool periodicBoundary = false, Material material = Material::Si)
      : domain_(domain), geometryFactory_(domain->getSetup(), __func__),
        type_(type), size_(size), height_(height), base_(baseHeight),
        material_(material) {
    domain_->setup(gridDelta, xExtent, yExtent,
                   periodicBoundary ? BoundaryType::PERIODIC_BOUNDARY
                                    : BoundaryType::REFLECTIVE_BOUNDARY);
  }

  void apply() {
    domain_->clear();
    domain_->getSetup().check();
    geometryFactory_.setup(domain_->getSetup());

    auto substrate = geometryFactory_.makeSubstrate(base_);

    auto grid = domain_->getGrid();
    auto pillar = SmartPointer<viennals::Domain<NumericType, D>>::New(grid);
    
    std::array<NumericType, D> position = {0.}; 
    position[D - 1] = base_;                    

    if (type_ == "circle") {
      pillar = geometryFactory_.makeCylinderStencil(position, size_, height_);
    } else if (type_ == "box") {
      pillar = geometryFactory_.makeBoxStencil(position, size_, height_, 0.0, size_);
    } else if (type_ == "triangle") {
      pillar = geometryFactory_.makeTriangleStencil(position, size_, height_);
    } else if (type_ == "hexagon") {
      pillar = geometryFactory_.makeHexagonStencil(position, size_, height_);
    } else {
      VIENNACORE_LOG_ERROR("MakePillar: Unknown pillar type '" + type_ + "'!");
    }

    viennals::BooleanOperation<NumericType, D>(
        substrate, pillar, viennals::BooleanOperationEnum::UNION)
        .apply();

    domain_->insertNextLevelSetAsMaterial(substrate, material_);
  }
};

PS_PRECOMPILE_PRECISION_DIMENSION(MakePillar)

} // namespace viennaps
