#include <iostream>
#include <string>

#include <psDomain.hpp>
#include <geometries/psMakePillar.hpp> 
#include <models/psSiCEpitaxy.hpp>
#include <process/psProcess.hpp>

namespace ps = viennaps;

int main(int argc, char *argv[]) {
  using NumericType = double;
  constexpr int D = 3;

  ps::util::Parameters params;
  if (argc > 1) {
    params.readConfigFile(argv[1]); 
  } else {
    // Try default config file
    params.readConfigFile("config.txt");
    if (params.m.empty()) {
      std::cout << "No configuration file provided!" << std::endl;
      std::cout << "Usage: " << argv[0] << " <config file>" << std::endl;
      return 1;
    }
  }

  // 1 = circle, 2 = box, 3 = triangle, 4 = hexagon
  int typeCode = static_cast<int>(params.get("pillarType"));
  std::string pType = "circle";
  if (typeCode == 2) pType = "box";
  else if (typeCode == 3) pType = "triangle";
  else if (typeCode == 4) pType = "hexagon";

  std::cout << "--- Initializing Domain Setup ---" << std::endl;
  
  auto geometry = ps::Domain<NumericType, D>::New(
      params.get("gridDelta"), 
      params.get("xExtent"), 
      params.get("yExtent")
  );

  if (static_cast<int>(params.get("periodicBoundary")) == 1) {
      geometry = ps::Domain<NumericType, D>::New(
          params.get("gridDelta"), 
          params.get("xExtent"), 
          params.get("yExtent"),
          viennals::BoundaryConditionEnum::PERIODIC_BOUNDARY
      );
      std::cout << "-> Periodic boundary conditions enabled." << std::endl;
  } else {
      std::cout << "-> Using default framework boundary conditions." << std::endl;
  }

  // Create the pillar geometry
  ps::MakePillar<NumericType, D>(
      geometry,
      pType,                       
      params.get("pillarSize"),       
      params.get("pillarHeight"),     
      params.get("baseHeight"),       
      ps::Material::Si                
  ).apply();

  // Initialize the model
  std::cout << "--- Setting up 3C-SiC Epitaxy Model from Config ---" << std::endl;

  auto model = ps::SmartPointer<ps::SiCEpitaxy<NumericType, D>>::New(
    params.get("R100"),       // Interpolation vertex [001]
    params.get("R110"),       // Interpolation vertex [101]
    params.get("R111"),       // Interpolation vertex [111]
    params.get("R1bar11"),    // Interpolation vertex [1-11]
    params.get("ThieleModulus"),
    params.get("B"),
    params.get("pillarHeight"),
    params.get("baseHeight")
  ); 

  geometry->duplicateTopLevelSet(ps::Material::SiC);

  model->setMaterialRate(ps::Material::Si, 1.0);
  model->setMaterialRate(ps::Material::SiC, 1.0);

  ps::AdvectionParameters advectionParams;
  advectionParams.spatialScheme = 
    viennals::SpatialSchemeEnum::STENCIL_LOCAL_LAX_FRIEDRICHS_1ST_ORDER;


  // Save initial geometry
  std::string initialOutputName =  "initial_pillar_" + pType;  
  std::cout << "Saving initial geometry to: " << initialOutputName << ".vtu" << std::endl;
  geometry->saveVolumeMesh(initialOutputName);

  std::cout << "--- Running Level-Set Advection Simulation ---" << std::endl;

  // Simulate the process 
  {
    ps::Process<NumericType, D> process(geometry, model, params.get("processTime"));
    
    process.setParameters(advectionParams);
    process.apply(); 
  } 

  // Save final geometry
  std::string finalOutputName = "grown_sic_pillar_" + pType;
  std::cout << "Saving final geometry to: " << finalOutputName << ".vtu" << std::endl;
  
  geometry->saveVolumeMesh(finalOutputName);

  std::cout << "--- 3C-SiC Epitaxy Simulation Completed Successfully ---" << std::endl;
  return 0;
}
