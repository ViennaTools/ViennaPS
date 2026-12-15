#pragma once

#ifdef VIENNACORE_COMPILE_GPU

#include "../psCreateSurfaceMesh.hpp"
#include "../psElementToPointData.hpp"
#include "../psPointToElementData.hpp"

#include "psDesorptionSource.hpp"
#include "psFluxEngine.hpp"
#include "psProcessModel.hpp"

#include <vcContext.hpp>

#include <gpu/raygTraceTriangle.hpp>

#include <cmath>    // averaged ion normal (LS_IONNORM)
#include <cstdlib>  // averaged ion normal (LS_IONNORM)
#include <iostream> // averaged ion normal (LS_IONNORM)

namespace viennaps {

using namespace viennacore;

VIENNAPS_TEMPLATE_ND(NumericType, D)
class GPUTriangleEngine final : public FluxEngine<NumericType, D> {
  using KDTreeType =
      SmartPointer<KDTree<NumericType, std::array<NumericType, 3>>>;
  using MeshType = SmartPointer<viennals::Mesh<float>>;
  using PostProcessingType =
      ElementToPointData<NumericType, float, viennaray::gpu::ResultType, true,
                         D == 3>;

public:
  explicit GPUTriangleEngine(std::shared_ptr<DeviceContext> deviceContext)
      : deviceContext_(deviceContext), rayTracer_(deviceContext) {
    elementKdTree_ = KDTreeType::New();
    surfaceMesh_ = MeshType::New();

    postProcessing_.setElementKdTree(elementKdTree_);
    postProcessing_.setSurfaceMesh(surfaceMesh_);
  }

  ProcessResult checkInput(ProcessContext<NumericType, D> &context) override {

    auto model =
        std::dynamic_pointer_cast<gpu::ProcessModelGPU<NumericType, D>>(
            context.model);
    if (!model) {
      VIENNACORE_LOG_WARNING("Invalid GPU process model.");
      return ProcessResult::INVALID_INPUT;
    }

    const auto name = context.model->getProcessName().value_or("default");
    if (model->getParticleTypes().empty()) {
      VIENNACORE_LOG_WARNING("No particle types in process model: " + name);
      return ProcessResult::INVALID_INPUT;
    }

    if (model->getCallableFileName().empty()) {
      VIENNACORE_LOG_WARNING("No callables in process model: " + name);
      return ProcessResult::INVALID_INPUT;
    }

    model_ = model;

    return ProcessResult::SUCCESS;
  }

  ProcessResult initialize(ProcessContext<NumericType, D> &context) override {
    assert(model_ && "Model not set.");
    if (!rayTracerInitialized_) {
      rayTracer_.setParticleCallableMap(model_->getParticleCallableMap());
      rayTracer_.setCallables(model_->getCallableFileName(),
                              deviceContext_->modulePath);
      rayTracer_.setNumberOfRaysPerPoint(context.rayTracingParams.raysPerPoint);
      rayTracer_.setUseRandomSeeds(context.rayTracingParams.useRandomSeeds);
      rayTracer_.setMaxBoundaryHits(context.rayTracingParams.maxBoundaryHits);
      if (context.rayTracingParams.maxReflections > 0)
        rayTracer_.setMaxReflections(context.rayTracingParams.maxReflections);
      if (!context.rayTracingParams.useRandomSeeds)
        rayTracer_.setRngSeed(context.rayTracingParams.rngSeed);
      for (auto &particle : model_->getParticleTypes()) {
        rayTracer_.insertNextParticle(particle);
      }

      // Check boundary conditions
      if (context.rayTracingParams.ignoreFluxBoundaries) {
        rayTracer_.setIgnoreBoundary(true);
      } else if (context.flags.domainHasPeriodicBoundaries) {
        rayTracer_.setPeriodicBoundary(true);
      }

      rayTracer_.prepareParticlePrograms();
    }
    rayTracer_.setParameters(model_->getProcessDataDPtr());
    rayTracerInitialized_ = true;

    postProcessing_.setDataLabels(model_->getParticleDataLabels());
    postProcessing_.setConversionRadius(
        context.domain->getGridDelta() *
        (context.rayTracingParams.smoothingNeighbors + 1));
    postProcessing_.setDiskMesh(context.diskMesh);

    return ProcessResult::SUCCESS;
  }

  ProcessResult
  updateSurface(ProcessContext<NumericType, D> &context) override {
    this->timer_.start();

    assert(surfaceMesh_ && "Surface mesh not initialized.");
    assert(elementKdTree_ && "Element KDTree not initialized.");
    CreateSurfaceMesh<NumericType, float, D>(
        context.domain->getSurface(), surfaceMesh_, elementKdTree_, 1e-12,
        context.rayTracingParams.minNodeDistanceFactor)
        .apply();
    assert(!surfaceMesh_->nodes.empty());

    viennaray::TriangleMesh triangleMesh;

    if constexpr (D == 2) {
      viennaray::LineMesh lineMesh;
      lineMesh.gridDelta = static_cast<float>(context.domain->getGridDelta());
      lineMesh.lines = std::move(surfaceMesh_->lines);
      lineMesh.nodes = std::move(surfaceMesh_->nodes);
      lineMesh.minimumExtent = surfaceMesh_->minimumExtent;
      lineMesh.maximumExtent = surfaceMesh_->maximumExtent;
      assert(!lineMesh.lines.empty());

      triangleMesh = convertLinesToTriangles(lineMesh);
      assert(!triangleMesh.triangles.empty());

      std::vector<Vec3D<NumericType>> triangleCenters;
      triangleCenters.reserve(triangleMesh.triangles.size());
      for (const auto &tri : triangleMesh.triangles) {
        Vec3D<NumericType> center = {0, 0, 0};
        for (int i = 0; i < 3; ++i) {
          center[0] += triangleMesh.nodes[tri[i]][0];
          center[1] += triangleMesh.nodes[tri[i]][1];
          center[2] += triangleMesh.nodes[tri[i]][2];
        }
        triangleCenters.push_back(center / static_cast<NumericType>(3.0));
      }
      assert(triangleCenters.size() > 0);
      elementKdTree_->setPoints(triangleCenters);
      elementKdTree_->build();
    } else {
      CopyTriangleMesh(static_cast<float>(context.domain->getGridDelta()),
                       surfaceMesh_, triangleMesh);
      // preserves surfaceMesh_
    }

    rayTracer_.setGeometry(triangleMesh);

    if constexpr (D == 2) {
      surfaceMesh_->clear();
      surfaceMesh_->nodes = std::move(triangleMesh.nodes);
      surfaceMesh_->triangles = std::move(triangleMesh.triangles);
      surfaceMesh_->getCellData().insertReplaceVectorData(
          std::move(triangleMesh.normals), "Normals");
      surfaceMesh_->minimumExtent = triangleMesh.minimumExtent;
      surfaceMesh_->maximumExtent = triangleMesh.maximumExtent;
    }

    // With LS_IONNORM set, the element normals are averaged, area-weighted,
    // over the elements within LS_IONNORM grid spacings, as in
    // CPUTriangleEngine. calculateSourceFluxes appends them to the element
    // data, where the ion of gpu::SurfaceChemistry reads them for its
    // incidence angle and reflection.
    ionnorm::averaged.clear();
    if (const char *e = std::getenv("LS_IONNORM"); e && std::atof(e) > 0) {
      const NumericType radius =
          std::atof(e) * context.domain->getGridDelta();
      const auto &nodes = surfaceMesh_->nodes;
      const auto &tris = surfaceMesh_->triangles;
      const auto &nrm = *surfaceMesh_->getNormals();
      const auto numTris = tris.size();
      std::vector<double> area(numTris);
      std::vector<Vec3D<NumericType>> centers(numTris);
      for (size_t i = 0; i < numTris; ++i) {
        const auto &a = nodes[tris[i][0]], &b = nodes[tris[i][1]],
                   &c = nodes[tris[i][2]];
        area[i] = 0.5 * Norm(CrossProduct(b - a, c - a));
        for (int k = 0; k < 3; ++k)
          centers[i][k] = (a[k] + b[k] + c[k]) / NumericType(3);
      }
      ionnorm::averaged.resize(numTris);
#pragma omp parallel for schedule(static)
      for (size_t i = 0; i < numTris; ++i) {
        const auto close =
            elementKdTree_->findNearestWithinRadius(centers[i], radius * radius) // the KD tree of ViennaCore 2.4 and later takes the squared radius
                .value();
        std::array<double, 3> s{0., 0., 0.};
        double w = 0.;
        for (const auto &[j, dist] : close) {
          if (DotProduct(nrm[i], nrm[j]) < -0.5f)
            continue; // the far side of a thin feature
          for (int k = 0; k < 3; ++k)
            s[k] += area[j] * nrm[j][k];
          w += area[j];
        }
        const double l = std::sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
        if (w > 0. && l > 0.5 * w)
          ionnorm::averaged[i] = {float(s[0] / l), float(s[1] / l),
                                  float(s[2] / l)};
        else
          ionnorm::averaged[i] = {float(nrm[i][0]), float(nrm[i][1]),
                                  float(nrm[i][2])};
      }
      if (!ionnormAnnounced_) {
        ionnormAnnounced_ = true;
        std::cout << "  [level set, GPU: ion incidence normal averaged within "
                  << std::atof(e) << " grid spacings (" << radius
                  << " nm)]\n";
      }
    }

    if (model_->useMaterialIds()) {
      auto const &pointMaterialIds = *context.diskMesh->getMaterialIds();
      auto pointKdTree = context.getPointKdTree();
      std::vector<int> elementMaterialIds;
      PointToElementDataSingle<NumericType, NumericType, int, float>(
          pointMaterialIds, elementMaterialIds, *pointKdTree, surfaceMesh_)
          .apply();
      rayTracer_.setMaterialIds(elementMaterialIds);
    }

    assert(context.diskMesh->nodes.size() > 0);
    assert(!surfaceMesh_->nodes.empty());
    this->timer_.finish();

    return ProcessResult::SUCCESS;
  }

  ProcessResult
  calculateSourceFluxes(ProcessContext<NumericType, D> &context,
                        SmartPointer<PointData<NumericType>> &fluxes) override {

    this->timer_.start();

    CudaBuffer d_coverages; // device buffer for coverages
    unsigned numCovElem = 0; // coverage arrays ahead of the averaged normals
    if (context.flags.useCoverages) {
      auto coverages = model_->getSurfaceModel()->getCoverages();
      assert(coverages);
      assert(context.diskMesh);
      assert(context.translationField);
      auto numCov = coverages->getScalarDataSize();
      numCovElem = numCov;
      auto pointKdTree = context.getPointKdTree();
      gpu::PointToElementData<NumericType, float>(d_coverages, coverages,
                                                  *pointKdTree, surfaceMesh_)
          .apply();
      rayTracer_.setElementData(d_coverages, numCov);
    }
    // The averaged element normals (LS_IONNORM) follow the coverages in the
    // element data, three arrays x, y, z, where the ion of
    // gpu::SurfaceChemistry reads them (ionNormalOffset = number of
    // coverages).
    CudaBuffer d_elementData;
    if (!ionnorm::averaged.empty()) {
      const size_t nEl = surfaceMesh_->triangles.size();
      if (ionnorm::averaged.size() != nEl)
        VIENNACORE_LOG_ERROR("LS_IONNORM: averaged normals do not match the "
                             "elements.");
      std::vector<float> data((numCovElem + 3) * nEl);
      if (numCovElem > 0)
        d_coverages.download(data.data(), numCovElem * nEl);
      for (size_t i = 0; i < nEl; ++i)
        for (int k = 0; k < 3; ++k)
          data[i + (numCovElem + k) * nEl] = ionnorm::averaged[i][k];
      d_elementData.allocUpload(data);
      rayTracer_.setElementData(d_elementData, numCovElem + 3);
    }

    // run the ray tracer
    rayTracer_.apply(); // device detach point here
    ++this->fluxCalculationsCount_;

    // Prepare post-processing
    assert(elementKdTree_ && "Element KDTree not initialized.");
    postProcessing_.setPointData(fluxes);
    postProcessing_.prepare();

    rayTracer_.normalizeResults(); // device sync point here
    auto combinedResults = rayTracer_.getResults();

    // always persist per-triangle flux so callers can access it
    saveResultsToPointData(surfaceMesh_->getCellData(), combinedResults);
    context.triangleMesh = surfaceMesh_;

    postProcessing_.setElementDataArrays(std::move(combinedResults));
    postProcessing_.convert(); // run post-processing

    if (Logger::hasDebug()) {
      if (context.flags.useCoverages) {
        auto coverages = model_->getSurfaceModel()->getCoverages();
        downloadCoverages(d_coverages, surfaceMesh_->getCellData(), coverages,
                          surfaceMesh_->getElements<3>().size());
      }
      viennals::VTKWriter<float>(
          surfaceMesh_, context.intermediateOutputPath +
                            context.getProcessName() + "_flux_" +
                            std::to_string(context.currentIteration) + ".vtp")
          .apply();
    }

    d_coverages.free();
    d_elementData.free(); // averaged ion normal (LS_IONNORM)
    this->timer_.finish();

    return ProcessResult::SUCCESS;
  }

  ProcessResult calculateSurfaceFluxes(
      ProcessContext<NumericType, D> &context,
      SmartPointer<PointData<NumericType>> &fluxes) override {

    this->timer_.start();

    auto materialIds = context.diskMesh->getMaterialIds();
    auto desorptionWeights = model_->getSurfaceModel()
                                 ->getDesorptionWeights(*materialIds)
                                 .value_or(std::vector<NumericType>{});

    if (desorptionWeights.size() != context.diskMesh->getNodes().size()) {
      VIENNACORE_LOG_WARNING(
          "Desorption weights size does not match number of mesh nodes. "
          "Skipping surface flux calculation.");
      return ProcessResult::INVALID_INPUT;
    }

    // Map desorption weights from disk mesh nodes to surface mesh elements
    auto pointKdTree = context.getPointKdTree();
    assert(surfaceMesh_ && "Surface mesh not initialized.");
    std::vector<float> elementWeights;
    PointToElementDataSingle<NumericType, NumericType, float, float>(
        desorptionWeights, elementWeights, *pointKdTree, surfaceMesh_)
        .apply();

    const auto &triangles = surfaceMesh_->triangles;
    const auto &nodes = surfaceMesh_->nodes;
    const auto meshNormals = surfaceMesh_->getNormals();
    assert(meshNormals);

    auto sourceData = makeTriangleDesorptionSourceData<float>(
        nodes, triangles, *meshNormals, elementWeights,
        static_cast<float>(context.domain->getGridDelta()));
    if (!sourceData.hasSource) {
      // No active desorption sources, skip ray tracing
      VIENNACORE_LOG_DEBUG(
          "No active desorption sources found. Skipping ray tracing.");
      return ProcessResult::INVALID_INPUT;
    }

    rayTracer_.setSurfaceSource(sourceData.positions, sourceData.normals,
                                sourceData.weights, sourceData.sourceArea,
                                sourceData.sourceOffset);
    rayTracer_.apply();
    ++this->fluxCalculationsCount_;

    // Prepare post-processing
    fluxes->clear();
    postProcessing_.setPointData(fluxes);
    postProcessing_.setPostFix("_surface");
    postProcessing_.prepare(true);

    rayTracer_.normalizeResults();
    auto desorptionResults = rayTracer_.getResults();
    saveResultsToPointData(surfaceMesh_->getCellData(), desorptionResults);

    postProcessing_.setElementDataArrays(std::move(desorptionResults));
    postProcessing_.validate();
    postProcessing_.convert();      // run post-processing
    postProcessing_.setPostFix(""); // clear postfix

    if (Logger::hasDebug()) {
      viennals::VTKWriter<float>(
          surfaceMesh_, context.intermediateOutputPath +
                            context.getProcessName() + "_desorptionFlux_" +
                            std::to_string(context.currentIteration) + ".vtp")
          .apply();
    }

    // reset source
    rayTracer_.clearSurfaceSource();
    this->timer_.finish();

    return ProcessResult::SUCCESS;
  }

private:
  static void downloadCoverages(CudaBuffer &d_coverages,
                                PointData<float> &elementData,
                                SmartPointer<PointData<NumericType>> &coverages,
                                unsigned int numElements) {

    auto numCov = coverages->getScalarDataSize();
    auto *temp = new float[numElements * numCov];
    d_coverages.download(temp, numElements * numCov);

    for (unsigned i = 0; i < numCov; i++) {
      auto covName = coverages->getScalarDataLabel(i);
      std::vector<float> values(numElements);
      std::memcpy(values.data(), &temp[i * numElements],
                  numElements * sizeof(float));
      elementData.insertReplaceScalarData(values, covName);
    }

    delete[] temp;
  }

  void saveResultsToPointData(
      PointData<float> &pointData,
      const std::vector<std::vector<viennaray::gpu::ResultType>> &results) {
    const auto numPoints = rayTracer_.getNumberOfElements();
    assert(numPoints == surfaceMesh_->getElements<3>().size());
    auto particles = rayTracer_.getParticles();
    const auto &dataLabels = model_->getParticleDataLabels();

    assert(dataLabels.size() == results.size());

    for (int dIdx = 0; dIdx < dataLabels.size(); dIdx++) {
      const auto &name = dataLabels[dIdx];
      const auto &data = results[dIdx];

      std::vector<float> values(numPoints);
      for (unsigned i = 0; i < numPoints; ++i) {
        values[i] = static_cast<float>(data[i]);
      }

      pointData.insertReplaceScalarData(std::move(values), name);
    }
  }

private:
  std::shared_ptr<DeviceContext> deviceContext_;
  viennaray::gpu::TraceTriangle<NumericType, D> rayTracer_;
  SmartPointer<gpu::ProcessModelGPU<NumericType, D>> model_;
  PostProcessingType postProcessing_;

  KDTreeType elementKdTree_;
  bool ionnormAnnounced_ = false; // averaged ion normal (LS_IONNORM)
  MeshType surfaceMesh_;

  bool rayTracerInitialized_ = false;
};

} // namespace viennaps

#endif
