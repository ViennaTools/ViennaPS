#### Set variables
set(VIENNAPS_GPU_MODELS
    "${PROJECT_SOURCE_DIR}/gpu/models"
    CACHE STRING "ViennaPS GPU process models.")

# Incldue directories for PTX and optix-ir compilation (force cache to update with new entries)
# ViennaCS's too, since the cell set's callables read its estimators
# (csLatticeNormals.hpp)
if(NOT VIENNAPS_PASSED_FIRST_CONFIGURE)
  set(VIENNACORE_NVCC_INCLUDE_DIRS
      ${VIENNACORE_NVCC_INCLUDE_DIRS} "${PROJECT_SOURCE_DIR}/include/viennaps"
      "${ViennaCS_SOURCE_DIR}/include/viennacs"
      CACHE STRING "PTX include directories" FORCE)
endif()

# Add the callable wrapper
viennacore_add_optixir(
  ViennaPSCallableWrapper
  ${VIENNAPS_GPU_MODELS}/CallableWrapper.cu
  DEPENDS
  "${VIENNAPS_GPU_MODELS}/FaradayCage.cuh"
  "${VIENNAPS_GPU_MODELS}/IonBeamEtching.cuh"
  "${VIENNAPS_GPU_MODELS}/MultiParticle.cuh"
  "${VIENNAPS_GPU_MODELS}/NeutralTransport.cuh"
  "${VIENNAPS_GPU_MODELS}/PlasmaEtching.cuh"
  "${VIENNAPS_GPU_MODELS}/SingleParticle.cuh"
  "${VIENNAPS_GPU_MODELS}/SingleParticleALD.cuh"
  "${VIENNAPS_GPU_MODELS}/SurfaceChemistry.cuh"
  "${VIENNAPS_GPU_MODELS}/TEOSPECVD.cuh"
  "${VIENNAPS_GPU_MODELS}/VoxelPMC.cuh"
  "${PROJECT_SOURCE_DIR}/include/viennaps/models/psVoxelPMCParamsGPU.hpp"
  "${ViennaCS_SOURCE_DIR}/include/viennacs/csLatticeNormals.hpp"
  # ViennaRay's shared GPU headers too, since these callables read
  # LaunchParams. A layout change there must rebuild this module, or the GPU
  # reads a stale struct with no build error (an ion can then read its yield
  # parameters at the wrong offsets and stop etching).
  "${VIENNARAY_GPU_SHARED_HEADERS}")

set(VIENNAPS_GPU_DEPENDENCIES
    ViennaPSCallableWrapper ${VIENNARAY_GPU_DEPENDENCIES}
    CACHE STRING "GPU-related dependencies for ViennaPS targets")

if(VIENNAPS_BUILD_EXAMPLES)
  message(STATUS "[ViennaPS] Adding GPU Benchmarks")
  add_subdirectory(benchmark)
endif(VIENNAPS_BUILD_EXAMPLES)

set(VIENNAPS_PASSED_FIRST_CONFIGURE
    ON
    CACHE INTERNAL "")
