#pragma once

// The cell set's batches on the GPU (psVoxelPMC with PMC_GPU=1): the decisions
// the CPU makes at each hit, made on the cell set as it stands at the start of
// the batch and recorded for the host, which applies them with parApply.

#include "vcContext.hpp"
#include "vcVectorType.hpp"

#include "raygCellSetLattice.hpp"
#include "raygLaunchParams.hpp"
#include "raygPerRayData.hpp"

#include "csLatticeNormals.hpp"

#include "models/psVoxelPMCParamsGPU.hpp"

extern "C" __constant__ viennaray::gpu::LaunchParams launchParams;

//
// --- batches with the CPU's rule
//
// The particle meets the cells by the rules of ViennaRay's
// GeneralPipelineCellSet.cu. At each hit the decisions below are the CPU's
// (step() and neutralPath in psVoxelPMCTransport.hpp), made on the cell set as
// it stands at the start of the batch, and what the particle does is recorded
// for the host (VoxelPMCBatchEventGPU), which applies it with parApply.

__forceinline__ __device__ const viennaps::VoxelPMCBatchParamsGPU *pmcbParams() {
  return reinterpret_cast<const viennaps::VoxelPMCBatchParamsGPU *>(
      launchParams.customData);
}

__forceinline__ __device__ void
pmcbCount(const viennaps::VoxelPMCBatchParamsGPU *p, int counter) {
  atomicAdd(&p->counters[counter], 1ull);
}

/// The profile of the flights (PMC_GPUPROF): the GPU's clock where asked for,
/// and the cycles since `t` added to a part of the collision program.
__forceinline__ __device__ long long pmcbClock() {
  return launchParams.cellProfile ? clock64() : 0;
}
__forceinline__ __device__ void pmcbProfAdd(viennaray::gpu::PerRayData *prd,
                                            int part, long long t) {
  if (launchParams.cellProfile)
    prd->cellProf[part] += static_cast<unsigned long long>(clock64() - t);
}

/// A uniform number in [0, 1), as the CPU's uniform_real_distribution: curand
/// gives (0, 1].
__forceinline__ __device__ float pmcbUniform(viennaray::gpu::PerRayData *prd) {
  return 1.f - curand_uniform(&prd->RNGstate);
}

/// The record of what the particle does at its current hit; its bounce, the
/// decisions before this one. Null where the buffer is full (counted).
__forceinline__ __device__ viennaps::VoxelPMCBatchEventGPU *
pmcbRecord(const viennaps::VoxelPMCBatchParamsGPU *p,
           viennaray::gpu::PerRayData *prd, int kind) {
  const long long tRec = pmcbClock();
  const unsigned int k = atomicAdd(p->eventCount, 1u);
  if (k >= p->eventCapacity) {
    atomicAdd(&p->counters[viennaps::pmcbOverflow], 1ull);
    return nullptr;
  }
  viennaps::VoxelPMCBatchEventGPU &e = p->events[k];
  const uint3 idx = optixGetLaunchIndex();
  const uint3 dims = optixGetLaunchDimensions();
  e.particle = static_cast<unsigned long long>(idx.x) +
               static_cast<unsigned long long>(dims.x) *
                   (static_cast<unsigned long long>(idx.y) +
                    static_cast<unsigned long long>(dims.y) * idx.z);
  e.kind = kind;
  e.cell = static_cast<int>(prd->primIDs[0]);
  e.part = static_cast<int>(prd->primIDs[2]);
  e.prim = static_cast<int>(prd->primIDs[3]);
  e.face = prd->primIDs[1] == 0xFFFFFFFFu ? -1 : static_cast<int>(prd->primIDs[1]);
  e.bounce = static_cast<int>(prd->cellBounce);
  e.t = prd->tValues[0];
  for (int d = 0; d < 3; ++d) {
    e.point[d] = prd->pos[d] + prd->traceDir[d] * prd->tValues[0];
    e.dir[d] = prd->traceDir[d];
  }
  pmcbProfAdd(prd, viennaps::pmcbProfRecord, tRec);
  return &e;
}

/// The record of a flight carried into the next step (PMC_CARRY, pmcbCarry):
/// the point and direction of its last re-emission, the cell it left and its
/// decisions so far.
__forceinline__ __device__ void
pmcbCarryRecord(const viennaps::VoxelPMCBatchParamsGPU *p,
                viennaray::gpu::PerRayData *prd, const float origin[3],
                const float dir[3]) {
  const long long tRec = pmcbClock();
  const unsigned int k = atomicAdd(p->eventCount, 1u);
  if (k >= p->eventCapacity) {
    atomicAdd(&p->counters[viennaps::pmcbOverflow], 1ull);
    return;
  }
  viennaps::VoxelPMCBatchEventGPU &e = p->events[k];
  const uint3 idx = optixGetLaunchIndex();
  const uint3 dims = optixGetLaunchDimensions();
  e.particle = static_cast<unsigned long long>(idx.x) +
               static_cast<unsigned long long>(dims.x) *
                   (static_cast<unsigned long long>(idx.y) +
                    static_cast<unsigned long long>(dims.y) * idx.z);
  e.kind = viennaps::pmcbCarry;
  e.bounce = static_cast<int>(prd->cellBounce);
  for (int d = 0; d < 3; ++d) {
    e.point[d] = origin[d];
    e.dir[d] = dir[d];
    e.site[d] = prd->cellPrev[d];
  }
  pmcbProfAdd(prd, viennaps::pmcbProfRecord, tRec);
}

/// The lattice from the launch parameters, its sites read as they stand
/// (shift 0) or as at the last update of the band (kSiteBandShift).
__forceinline__ __device__ viennaray::gpu::CellSetLattice
pmcbLattice(int shift) {
  viennaray::gpu::CellSetLattice L;
  L.siteCell = launchParams.cellSiteCell;
  L.siteFlags = launchParams.cellSiteFlags;
  L.shift = shift;
  for (int d = 0; d < 3; ++d) {
    L.dims[d] = launchParams.cellDims[d];
    L.lo[d] = launchParams.boxLo[d];
  }
  L.delta = launchParams.cellDelta;
  L.mirror = launchParams.cellMirror;
  return L;
}

/// The hit as the CPU's CellHit has it: the cell, its lattice coordinate, the
/// contact point, the face it entered by (TraceCell::firstHit: where the
/// origin lay in the cell, the face of the axis the ray travels most steeply
/// against).
struct PmcbHit {
  int cell = -1;
  int idx[3] = {0, 0, 0};
  float point[3] = {0.f, 0.f, 0.f};
  int axis = 0;
  int sign = 1;
  /// no entered face: the centre started in the cell's stretched box, or
  /// entered the image of the mirror strip in it (the clear restart)
  bool noFace = false;
};

template <int D>
__forceinline__ __device__ PmcbHit
pmcbHitOf(const viennaray::gpu::PerRayData *prd,
          const viennaray::gpu::CellSetLattice &L) {
  PmcbHit h;
  h.cell = static_cast<int>(prd->primIDs[0]);
  viennaray::gpu::cellSetCoordOf<D>(L, launchParams.cellCellSite[h.cell], h.idx);
  for (int d = 0; d < 3; ++d)
    h.point[d] = prd->pos[d] + prd->traceDir[d] * prd->tValues[0];
  const unsigned face = prd->primIDs[1];
  h.noFace = face == 0xFFFFFFFFu;
  if (face != 0xFFFFFFFFu) {
    h.axis = static_cast<int>(face / 2);
    h.sign = (face % 2) ? 1 : -1;
  } else {
    float steepest = 0.f;
    for (int d = 0; d < D; ++d)
      if (fabsf(prd->traceDir[d]) > steepest) {
        steepest = fabsf(prd->traceDir[d]);
        h.axis = d;
      }
    h.sign = prd->traceDir[h.axis] > 0.f ? -1 : 1;
  }
  return h;
}

__forceinline__ __device__ viennacs::gpu::LatticeFitSettings
pmcbFitSettings(const viennaps::VoxelPMCBatchParamsGPU *p) {
  viennacs::gpu::LatticeFitSettings F;
  F.segment = p->fitSegment;
  F.seedRadius = p->fitSeedRadius;
  F.segmentTol = p->fitSegmentTol;
  F.curvatureCap = p->fitCurvatureCap;
  F.curvAlpha = p->fitCurvAlpha;
  F.minRadius = p->fitMinRadius;
  return F;
}

/// The hit's normal, unit (TraceCell::normalAt with VoxelInteraction::hitNormal,
/// unitNormal): the estimator's cached normal on the fills of the last update
/// of the band, or the entered face where it has none.
template <int D>
__forceinline__ __device__ void
pmcbHitNormal(const viennaps::VoxelPMCBatchParamsGPU *p,
              const viennaray::gpu::CellSetLattice &Lband, const PmcbHit &h,
              float n[3]) {
  n[0] = n[1] = n[2] = 0.f;
  float nc[3];
  // on the cube of radius 4 about the cell, gathered once from the band's view
  // (the default radius 3 reads nothing else)
  viennacs::gpu::LatticeBlock<D, 4> B;
  viennacs::gpu::latticeGather<D>(Lband, h.idx, B);
  if (viennacs::gpu::latticeCachedNormal<D, float>(B, h.idx, h.cell, p->normR,
                                                   nc)) {
    for (int d = 0; d < 3; ++d)
      n[d] = nc[d];
  } else {
    n[h.axis] = static_cast<float>(h.sign);
  }
  float len = 0.f;
  for (int d = 0; d < D; ++d)
    len += n[d] * n[d];
  len = len > 0.f ? sqrtf(len) : 1.f;
  for (int d = 0; d < D; ++d)
    n[d] /= len;
}

/// The state of an entry of the table of fits, read with a relaxed load at the
/// GPU's scope. Where the entry is held, pmcbFitAt sets an acquire fence before
/// it reads the normal. With the writer's fence between its normal and its
/// state, the read then returns the normal the writer stored. Two plain loads
/// (__ldcg of the state, then of the normal) are not ordered in the GPU's
/// memory, so a flight could take the normal an entry held before it was
/// cleared, and runs of the same seed would then differ.
__forceinline__ __device__ unsigned int pmcbFitStateOf(const unsigned int *s) {
  unsigned int v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(s) : "memory");
  return v;
}

/// Computes the re-hit rule's plane fit at a cell, latticeFitNormal at
/// reflectRadius on the fills as they stand, on the cube of radius 4 about the
/// cell gathered once into B (a fit at the default radius 3 reads nothing else;
/// a larger one reads the lattice beyond the cube). With the table of the fits
/// per cell id (PMC_GPUFITCACHE) the fit is read where the table holds it.
/// Otherwise it is computed, and the first flight that computes it stores it,
/// the normal before the state with a fence between them. A reader reads the
/// state with pmcbFitStateOf and, where the entry is held, the normal after an
/// acquire fence. Both are read at the L2 cache, since the L1 cache of a
/// multiprocessor is not kept coherent with the writes of the others, so every
/// flight uses the value it would compute. A coordinate beyond a mirrored side,
/// whose fit is the mirror image of the inside one, is computed and not
/// stored. `computed` is the counter of a fit computed here (in a flight, or by
/// a job that fills the table).
template <int D>
__forceinline__ __device__ void
pmcbFitAt(const viennaps::VoxelPMCBatchParamsGPU *p,
          const viennaray::gpu::CellSetLattice &L, const int at[3],
          viennacs::gpu::LatticeBlock<D, 4> &B, float n[3],
          int computed = viennaps::pmcbFitComputed) {
  int id = -1;
  if (p->fitState) {
    bool inside = true;
    for (int d = 0; d < D; ++d)
      inside = inside && at[d] >= 0 && at[d] < L.dims[d];
    if (inside)
      id = viennaray::gpu::cellSetCellId<D>(L, at);
    if (id >= 0 && pmcbFitStateOf(p->fitState + id) == 1u) {
      // the acquire half of the writer's fence: the normal as it was stored
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      const float4 v = __ldcg(reinterpret_cast<const float4 *>(p->fitNormal) + id);
      n[0] = v.x;
      n[1] = v.y;
      n[2] = v.z;
      pmcbCount(p, viennaps::pmcbFitRead);
      return;
    }
  }
  viennacs::gpu::latticeGather<D>(L, at, B);
  viennacs::gpu::latticeFitNormal<D, float>(B, at, p->reflectRadius,
                                            pmcbFitSettings(p), n);
  if (p->fitState) {
    pmcbCount(p, computed);
    if (id >= 0 && atomicCAS(p->fitState + id, 0u, 2u) == 0u) {
      __stcg(reinterpret_cast<float4 *>(p->fitNormal) + id,
             make_float4(n[0], n[1], n[2], 0.f));
      __threadfence();
      atomicExch(p->fitState + id, 1u);
    }
  }
}

/// A JOB THAT FILLS THE TABLE OF FITS (a start of mode 5, the cell in
/// cellPrev): the fit at the cell, unless the table holds it already, stored
/// for the flights of this launch and the next; the job then ends without a
/// flight. The host adds one per exposed cell whose entry it cleared.
template <int D>
__forceinline__ __device__ void pmcbFitJob(viennaray::gpu::PerRayData *prd) {
  const auto *p = pmcbParams();
  if (p->fitState) {
    const int at[3] = {prd->cellPrev[0], prd->cellPrev[1], prd->cellPrev[2]};
    viennacs::gpu::LatticeBlock<D, 4> B;
    float n[3];
    pmcbFitAt<D>(p, pmcbLattice(0), at, B, n, viennaps::pmcbFitJob);
  }
  prd->rayWeight = 0.f;
}

/// The init program of the neutral: nothing for a particle, the job for a
/// start of mode 5.
__forceinline__ __device__ void
pmcbNeutralInit(const void *, viennaray::gpu::PerRayData *prd) {
  if (prd->cellMode != 5u)
    return;
  if (launchParams.D == 2)
    pmcbFitJob<2>(prd);
  else
    pmcbFitJob<3>(prd);
}

/// THE RE-HIT RULE's test (neutralPath, classify): is the hit within
/// sameFacetCells of the cell the particle left, on the same facet (the plane
/// fits at reflectRadius of both cells within sameFacetAngle)? A sub-resolution
/// re-hit, which the level set's smooth surface does not have.
template <int D>
__forceinline__ __device__ bool
pmcbSubResolution(const viennaps::VoxelPMCBatchParamsGPU *p,
                  const viennaray::gpu::CellSetLattice &L, const int idx[3],
                  const int prev[3]) {
  int cheb = 0;
  for (int d = 0; d < D; ++d) {
    const int a = idx[d] - prev[d] < 0 ? prev[d] - idx[d] : idx[d] - prev[d];
    cheb = a > cheb ? a : cheb;
  }
  if (cheb > p->sameFacetCells)
    return false;
  float na[3], nb[3];
  viennacs::gpu::LatticeBlock<D, 4> B;
  pmcbFitAt<D>(p, L, prev, B, na);
  pmcbFitAt<D>(p, L, idx, B, nb);
  float la = 0.f, lb = 0.f, dot = 0.f;
  for (int d = 0; d < D; ++d) {
    la += na[d] * na[d];
    lb += nb[d] * nb[d];
    dot += na[d] * nb[d];
  }
  if (la > 1e-12f && lb > 1e-12f) {
    dot /= sqrtf(la * lb);
    if (dot >= p->cosSameFacet) {
      pmcbCount(p, viennaps::pmcbSubRes);
      return true;
    }
    pmcbCount(p, viennaps::pmcbCornerKeep);
  }
  return false;
}

/// THE CLEAR RESTART's last part (emitClear, reemitFrom's settle): a restart
/// within clearCheck cells beyond the radius of a cell is moved out by the
/// shortest step along an axis (cellSetPushOut), its direction kept; false
/// when no step within clearCells cells clears it.
template <int D>
__forceinline__ __device__ bool
pmcbClearRestart(const viennaps::VoxelPMCBatchParamsGPU *p,
                 const viennaray::gpu::CellSetLattice &L, float rad,
                 bool clearOn, float origin[3]) {
  using namespace viennaray::gpu;
  if (!clearOn || !cellSetOverlaps<D>(L, origin, rad, p->clearCheck * L.delta))
    return true;
  const float o[3] = {origin[0], origin[1], origin[2]};
  int ax = 0, sg = 1;
  if (!cellSetPushOut<D>(L, o, rad, p->clearPush * L.delta, p->clearCells,
                         origin, ax, sg)) {
    pmcbCount(p, viennaps::pmcbClearRestartDrop);
    return false;
  }
  pmcbCount(p, viennaps::pmcbClearRestart);
  return true;
}

/// THE RE-EMISSION (reemitFrom, neutral): the emission normal (the interface
/// average over emitR; where it vanishes, the hit's normal, the estimator's
/// cached normal of the last update of the band or the entered face; on the
/// mask the entered face), a direction by the cosine law about it, the walk
/// out of the material along its steepest axis, the restart at the contact
/// (emitOff cells beyond it; on the mask at it), and the fallback to the
/// contact restart where the walk finds no gas or the restart lies in solid.
/// False when the particle cannot be placed in gas. With the clear restart
/// (emitClear), as reemitFrom: a neutral that met the cell while it overlapped
/// it is moved out by the shortest step along an axis and leaves about it, an
/// emission normal into the touched face becomes that face's normal, and a
/// restart in contact with a cell is moved out (pmcbClearRestart).
template <int D>
__forceinline__ __device__ bool
pmcbReemit(const viennaps::VoxelPMCBatchParamsGPU *p,
           const viennaray::gpu::CellSetLattice &L,
           const viennaray::gpu::CellSetLattice &Lband,
           viennaray::gpu::PerRayData *prd, const PmcbHit &h, bool faceHere,
           float origin[3], float dir[3]) {
  using namespace viennaray::gpu;
  const float rad = launchParams.particleRadius;
  const bool clearOn = p->emitClear != 0 && rad > 0.f;
  if (clearOn && h.noFace && cellSetOverlaps<D>(L, h.point, rad, 0.f)) {
    // it met the cell while it overlapped it: out of every cell by the
    // shortest step along an axis, leaving about that step's direction
    int ax = 0, sg = 1;
    if (!cellSetPushOut<D>(L, h.point, rad, p->clearPush * L.delta,
                           p->clearCells, origin, ax, sg)) {
      pmcbCount(p, viennaps::pmcbClearDrop);
      return false;
    }
    float np[3] = {0.f, 0.f, 0.f};
    np[ax] = static_cast<float>(sg);
    cellSetReflectionDiffuse<D>(&prd->RNGstate, np, dir);
    pmcbCount(p, viennaps::pmcbClearPush);
    return true;
  }
  float n3[3] = {0.f, 0.f, 0.f};
  bool averaged = false;
  if (!faceHere && p->emitR > 0) {
    float na[3];
    viennacs::gpu::latticeInterfaceNormal<D, float>(L, h.idx, p->emitR, na);
    if (na[0] != 0.f || na[1] != 0.f || na[2] != 0.f) {
      for (int d = 0; d < 3; ++d)
        n3[d] = na[d];
      averaged = true;
    }
  }
  if (!averaged) {
    if ((faceHere || p->emitR == 0) && h.axis >= 0 && h.axis < D) {
      n3[h.axis] = static_cast<float>(h.sign);
    } else {
      pmcbHitNormal<D>(p, Lband, h, n3);
    }
  }
  if (clearOn && !h.noFace && h.axis >= 0 && h.axis < D &&
      n3[h.axis] * static_cast<float>(h.sign) < 0.f) {
    // the emission normal points into the face the neutral touched
    for (int d = 0; d < 3; ++d)
      n3[d] = 0.f;
    n3[h.axis] = static_cast<float>(h.sign);
    pmcbCount(p, viennaps::pmcbClearFace);
  }
  float nd[3];
  cellSetReflectionDiffuse<D>(&prd->RNGstate, n3, nd);
  const CellSetWalkOut walk = cellSetWalkOut<D>(L, h.idx, n3);
  if (walk.escaped && walk.clear > 1)
    pmcbCount(p, viennaps::pmcbEmitJumpAxis0 + walk.axis);
  if (!walk.escaped) {
    pmcbCount(p, viennaps::pmcbEmitNoGasAxis0 + walk.axis);
    pmcbCount(p, viennaps::pmcbEmitNoGasEntered0 + h.axis);
    const float below = -h.point[D - 1] / 50.f;
    const int bin = below <= 0.f ? 0 : (below >= 11.f ? 11 : static_cast<int>(below));
    pmcbCount(p, viennaps::pmcbEmitNoGasDepth0 + bin);
    if (!cellSetRestartAtContact<D>(L, &prd->RNGstate, h.point, h.axis, h.sign,
                                    origin, dir)) {
      pmcbCount(p, viennaps::pmcbEmitFallbackFail);
      return false;
    }
    pmcbCount(p, viennaps::pmcbEmitFallback);
    return pmcbClearRestart<D>(p, L, rad, clearOn, origin);
  }
  // the step off the contact is a thousandth of a cell, with the clear restart
  // a hundredth (as in reemitFrom), which keeps every restart along an
  // averaged normal clear of the settle's margin or within it, beyond the
  // float's resolution
  const float step = clearOn ? 1e-2f : 1e-3f;
  const float out = faceHere ? static_cast<float>(walk.clear - 1) + step
                             : static_cast<float>(walk.clear - 1) + p->emitOff +
                                   step;
  cellSetPlaceAlong<D>(L, h.point, n3, out, origin);
  for (int d = 0; d < 3; ++d)
    dir[d] = nd[d];
  pmcbCount(p, viennaps::pmcbReemitCell);
  // with the clear restart a restart within the settle's margin of a face of a
  // cell with no material lies in that cell (as in reemitFrom)
  if (!cellSetEmptyAt<D>(L, origin,
                         clearOn ? p->clearCheck * L.delta : 0.f)) {
    pmcbCount(p, viennaps::pmcbEmitOriginSolid);
    if (walk.clear > 1)
      pmcbCount(p, viennaps::pmcbEmitOriginSolidJump);
    if (!cellSetRestartAtContact<D>(L, &prd->RNGstate, h.point, h.axis, h.sign,
                                    origin, dir)) {
      pmcbCount(p, viennaps::pmcbEmitSolidFail);
      return false;
    }
  }
  return pmcbClearRestart<D>(p, L, rad, clearOn, origin);
}

// ---- In the deposition modes the reaction site and the growth site are chosen
// as on the CPU (viewPoint, visibleFrom and hopSite in psVoxelPMCTransport.hpp,
// cvdSolidAt and cvdGrowTarget in psVoxelPMCChemistry.hpp), on the cell set as
// it stands at the start of the batch.

/// visibleFrom: is the exposed cell nb visible from p, from the face of nb
/// that turns most towards p, a quarter cell out into the gas (a face to a
/// cell that is not solid); no solid cell on the line between them.
template <int D>
__forceinline__ __device__ bool
pmcbVisibleFrom(const viennaray::gpu::CellSetLattice &L, const float p[3],
                const int nb[3]) {
  using namespace viennaray::gpu;
  bool found = false;
  float bestDot = -3.402823466e38f;
  float target[3] = {0.f, 0.f, 0.f};
  for (int d = 0; d < D; ++d)
    for (int sg = -1; sg <= 1; sg += 2) {
      int g[3] = {nb[0], nb[1], nb[2]};
      g[d] += sg;
      const unsigned char b = cellSetBits<D>(L, g);
      if (!(b & kSiteCell) || (b & kSiteSolid))
        continue; // not an exposed face
      float f[3] = {0.f, 0.f, 0.f};
      for (int k = 0; k < D; ++k)
        f[k] = L.lo[k] + L.delta * (static_cast<float>(nb[k]) + 0.5f);
      f[d] += static_cast<float>(sg) * L.delta * 0.75f; // face + a quarter cell
      const float dot = static_cast<float>(sg) * (p[d] - f[d]);
      if (dot > bestDot) {
        bestDot = dot;
        for (int k = 0; k < 3; ++k)
          target[k] = f[k];
        found = true;
      }
    }
  return found && cellSetLineOfSight<D>(L, p, target);
}

/// hopSite: the reaction site of a particle that landed at `at`, a random
/// exposed solid cell that is not mask within hopR cells (Chebyshev), the hit
/// cell included, weighted by its distance from `at` (hopW; all zero: uniform),
/// each other than `at` visible from `from`.
template <int D>
__forceinline__ __device__ void
pmcbHopSite(const viennaps::VoxelPMCBatchParamsGPU *p,
            const viennaray::gpu::CellSetLattice &L,
            viennaray::gpu::PerRayData *prd, const int at[3], const float *from,
            int out[3]) {
  using namespace viennaray::gpu;
  for (int d = 0; d < 3; ++d)
    out[d] = at[d];
  int seen = 0;
  float wsum = 0.f;
  const int R = p->hopR, w = 2 * R + 1;
  int span = 1;
  for (int d = 0; d < D; ++d)
    span *= w;
  for (int t = 0; t < span; ++t) {
    int nb[3] = {at[0], at[1], at[2]};
    int rem = t;
    bool same = true;
    for (int d = 0; d < D; ++d) {
      const int o = rem % w - R;
      nb[d] += o;
      same = same && o == 0;
      rem /= w;
    }
    const unsigned char b = cellSetBits<D>(L, nb);
    if (!(b & kSiteCell) || !(b & kSiteSolid) || (b & kSiteMark))
      continue; // no cell, not solid, or mask
    if (!cellSetExposed<D>(L, nb))
      continue;
    if (from && !same && !pmcbVisibleFrom<D>(L, from, nb)) {
      pmcbCount(p, viennaps::pmcbHopHidden);
      continue;
    }
    if (p->hopW[0] > 0.f) {
      int cheb = 0;
      for (int d = 0; d < D; ++d) {
        const int a = nb[d] - at[d] < 0 ? at[d] - nb[d] : nb[d] - at[d];
        cheb = a > cheb ? a : cheb;
      }
      const float wgt = cheb < 3 ? p->hopW[cheb] : 0.f;
      if (wgt <= 0.f)
        continue;
      wsum += wgt;
      if (pmcbUniform(prd) * wsum < wgt)
        for (int d = 0; d < 3; ++d)
          out[d] = nb[d];
      continue;
    }
    ++seen;
    if (pmcbUniform(prd) * static_cast<float>(seen) < 1.f)
      for (int d = 0; d < 3; ++d)
        out[d] = nb[d];
  }
}

/// cvdSolidAt: solid at a coordinate, the lateral sides mirrored once and the
/// substrate continuing below the lattice (gas above it).
template <int D>
__forceinline__ __device__ bool
pmcbCvdSolidAt(const viennaray::gpu::CellSetLattice &L, const int at[3]) {
  int idx[3] = {at[0], at[1], at[2]};
  for (int d = 0; d < D - 1; ++d) {
    if (idx[d] < 0)
      idx[d] = -1 - idx[d];
    else if (idx[d] >= L.dims[d])
      idx[d] = 2 * L.dims[d] - 1 - idx[d];
  }
  if (idx[D - 1] < 0)
    return true;
  if (idx[D - 1] >= L.dims[D - 1])
    return false;
  return viennaray::gpu::cellSetSolidAt<D>(L, idx);
}

/// cvdGrowTarget: where the film grows from the site `at`, among the cells
/// that are not solid within cvdRelaxSphere cell lengths of it, that share a face with a
/// solid cell that is not mask: the one with the most solid cells among its
/// 3^D - 1 neighbours, ties broken at random. False where there is none.
template <int D>
__forceinline__ __device__ bool
pmcbGrowTarget(const viennaps::VoxelPMCBatchParamsGPU *p,
               const viennaray::gpu::CellSetLattice &L,
               viennaray::gpu::PerRayData *prd, const int at[3], int out[3]) {
  using namespace viennaray::gpu;
  int R = static_cast<int>(ceilf(p->cvdRelaxSphere));
  R = R > 1 ? R : 1;
  const int w = 2 * R + 1;
  const float reach2 = p->cvdRelaxSphere * p->cvdRelaxSphere + 1e-9f;
  int span = 1, span3 = 1;
  for (int d = 0; d < D; ++d) {
    span *= w;
    span3 *= 3;
  }
  int best = -1, ties = 0;
  for (int t = 0; t < span; ++t) {
    int g[3] = {at[0], at[1], at[2]};
    int rem = t, dist2 = 0;
    for (int d = 0; d < D; ++d) {
      const int off = rem % w - R;
      g[d] += off;
      dist2 += off * off;
      rem /= w;
    }
    if (static_cast<float>(dist2) > reach2)
      continue;
    const unsigned char gb = cellSetBits<D>(L, g);
    if (!(gb & kSiteCell) || (gb & kSiteSolid))
      continue;
    bool face = false;
    for (int d = 0; d < D && !face; ++d)
      for (int sg = -1; sg <= 1; sg += 2) {
        int f[3] = {g[0], g[1], g[2]};
        f[d] += sg;
        const unsigned char fb = cellSetBits<D>(L, f);
        if ((fb & kSiteCell) && (fb & kSiteSolid) && !(fb & kSiteMark)) {
          face = true;
          break;
        }
      }
    if (!face)
      continue;
    int c = 0;
    for (int s3 = 0; s3 < span3; ++s3) {
      int nb[3] = {g[0], g[1], g[2]};
      int r2 = s3;
      bool same = true;
      for (int d = 0; d < D; ++d) {
        const int o = r2 % 3 - 1;
        nb[d] += o;
        same = same && o == 0;
        r2 /= 3;
      }
      if (!same && pmcbCvdSolidAt<D>(L, nb))
        ++c;
    }
    if (c > best) {
      best = c;
      ties = 1;
      for (int d = 0; d < 3; ++d)
        out[d] = g[d];
    } else if (c == best && pmcbUniform(prd) * static_cast<float>(++ties) < 1.f) {
      for (int d = 0; d < 3; ++d)
        out[d] = g[d];
    }
  }
  return best >= 0;
}

/// cvdGrowTarget on rows: the cube of radius RB about `at` gathered
/// once, a word per row of sites along the first axis for each of the three
/// tests (solid by cvdSolidAt; a cell and not solid, a candidate; a cell, solid
/// and not mask, a face partner); the candidates then visited in the CPU's
/// order, the faces tested and the solid neighbours counted with shifts and
/// popcounts, the ties drawn as the CPU draws them. False with the radius of
/// the search beyond RB - 1 (the caller then searches site by site).
template <int D, int RB>
__forceinline__ __device__ bool
pmcbGrowTargetRows(const viennaps::VoxelPMCBatchParamsGPU *p,
                   const viennaray::gpu::CellSetLattice &L,
                   viennaray::gpu::PerRayData *prd, const int at[3], int out[3],
                   bool &found) {
  using namespace viennaray::gpu;
  constexpr int W = 2 * RB + 1;
  constexpr int ROWS = D == 3 ? W * W : W;
  int R = static_cast<int>(ceilf(p->cvdRelaxSphere));
  R = R > 1 ? R : 1;
  if (R + 1 > RB)
    return false;
  const float reach2 = p->cvdRelaxSphere * p->cvdRelaxSphere + 1e-9f;
  unsigned int solid[ROWS], cand[ROWS], face[ROWS];
  // the cube inside the lattice: one byte per site, the flat index stepped,
  // every row's sites loaded together
  bool inside = true;
  for (int d = 0; d < D; ++d)
    inside = inside && at[d] - RB >= 0 && at[d] + RB < L.dims[d];
  if (inside) {
    long long stride[3] = {1, 1, 1}, base = 0;
    for (int d = 1; d < D; ++d)
      stride[d] = stride[d - 1] * L.dims[d - 1];
    for (int d = 0; d < D; ++d)
      base += static_cast<long long>(at[d] - RB) * stride[d];
    for (int r = 0; r < ROWS; ++r) {
      const long long rowBase =
          base + static_cast<long long>(D == 3 ? r % W : r) * stride[1] +
          (D == 3 ? static_cast<long long>(r / W) * stride[2] : 0);
      unsigned int sb = 0, cb = 0, fb = 0;
#pragma unroll
      for (int x = 0; x < W; ++x) {
        const unsigned char raw = L.siteFlags[rowBase + x];
        const unsigned char b = static_cast<unsigned char>(
            (raw & (kSiteCell | kSiteMark)) |
            ((raw >> L.shift) & (kSiteSolid | kSiteMaterial)));
        if (b & kSiteSolid)
          sb |= 1u << x; // inside the lattice cvdSolidAt is the solid bit
        if ((b & kSiteCell) && !(b & kSiteSolid))
          cb |= 1u << x;
        if ((b & kSiteCell) && (b & kSiteSolid) && !(b & kSiteMark))
          fb |= 1u << x;
      }
      solid[r] = sb;
      cand[r] = cb;
      face[r] = fb;
    }
  }
  for (int r = 0; r < ROWS && !inside; ++r) {
    const int yo = (D == 3 ? r % W : r) - RB, zo = D == 3 ? r / W - RB : 0;
    unsigned int sb = 0, cb = 0, fb = 0;
    for (int x = 0; x < W; ++x) {
      const int idx[3] = {at[0] + x - RB, at[1] + yo, D == 3 ? at[2] + zo : 0};
      const unsigned char b = cellSetBits<D>(L, idx);
      if ((b & kSiteCell) && !(b & kSiteSolid))
        cb |= 1u << x;
      if ((b & kSiteCell) && (b & kSiteSolid) && !(b & kSiteMark))
        fb |= 1u << x;
      if (pmcbCvdSolidAt<D>(L, idx))
        sb |= 1u << x;
    }
    solid[r] = sb;
    cand[r] = cb;
    face[r] = fb;
  }
  auto rowOf = [](int y, int z) {
    return D == 3 ? (z + RB) * W + (y + RB) : (y + RB);
  };
  int best = -1, ties = 0;
  const int zr = D == 3 ? R : 0;
  for (int z = -zr; z <= zr; ++z)
    for (int y = -R; y <= R; ++y) {
      const int r = rowOf(y, z);
      for (int x = -R; x <= R; ++x) {
        if (static_cast<float>(x * x + y * y + z * z) > reach2)
          continue;
        const int bx = x + RB;
        if (!((cand[r] >> bx) & 1u))
          continue;
        unsigned int f = (face[r] >> (bx - 1)) | (face[r] >> (bx + 1)) |
                         (face[rowOf(y - 1, z)] >> bx) | (face[rowOf(y + 1, z)] >> bx);
        if (D == 3)
          f |= (face[rowOf(y, z - 1)] >> bx) | (face[rowOf(y, z + 1)] >> bx);
        if (!(f & 1u))
          continue;
        int c = 0;
        for (int dz = (D == 3 ? -1 : 0); dz <= (D == 3 ? 1 : 0); ++dz)
          for (int dy = -1; dy <= 1; ++dy)
            c += __popc((solid[rowOf(y + dy, z + dz)] >> (bx - 1)) & 7u);
        c -= static_cast<int>((solid[r] >> bx) & 1u); // the cell itself
        if (c > best) {
          best = c;
          ties = 1;
          out[0] = at[0] + x;
          out[1] = at[1] + y;
          out[2] = D == 3 ? at[2] + z : out[2];
        } else if (c == best &&
                   pmcbUniform(prd) * static_cast<float>(++ties) < 1.f) {
          out[0] = at[0] + x;
          out[1] = at[1] + y;
          out[2] = D == 3 ? at[2] + z : out[2];
        }
      }
    }
  found = best >= 0;
  return true;
}

/// cvdNeighbour: the cell for the hydrogen, a random exposed solid cell that
/// is not mask within one cell (Chebyshev) of `at`, `at` excluded and so is
/// its own mirror image across a mirrored side. False where there is none.
template <int D>
__forceinline__ __device__ bool
pmcbCvdNeighbour(const viennaray::gpu::CellSetLattice &L,
                 viennaray::gpu::PerRayData *prd, const int at[3], int out[3]) {
  using namespace viennaray::gpu;
  const int self = cellSetCellId<D>(L, at);
  int span = 1;
  for (int d = 0; d < D; ++d)
    span *= 3;
  int seen = 0;
  for (int t = 0; t < span; ++t) {
    int nb[3] = {at[0], at[1], at[2]};
    int rem = t;
    bool same = true;
    for (int d = 0; d < D; ++d) {
      const int o = rem % 3 - 1;
      nb[d] += o;
      same = same && o == 0;
      rem /= 3;
    }
    if (same)
      continue;
    const unsigned char b = cellSetBits<D>(L, nb);
    if (!(b & kSiteCell) || !(b & kSiteSolid) || (b & kSiteMark))
      continue;
    if (cellSetCellId<D>(L, nb) == self || !cellSetExposed<D>(L, nb))
      continue;
    ++seen;
    if (pmcbUniform(prd) * static_cast<float>(seen) < 1.f)
      for (int d = 0; d < 3; ++d)
        out[d] = nb[d];
  }
  return seen > 0;
}

/// The mechanism mode (mK and mCovPart): a step's rate constant on a material,
/// and its coverage and free-site factors from a cell's counts (a byte per
/// species, four to a word, species i in bits 8 (i % 4) of the cell's word
/// i / 4, p->mechWords words per cell, so that any number of coverage species
/// fits).
__forceinline__ __device__ float
pmcbMechK(const viennaps::VoxelPMCMechStepGPU &S, int mat) {
  for (int i = 0; i < S.nMat; ++i)
    if (S.matId[i] == mat)
      return S.matK[i];
  return S.k;
}
__forceinline__ __device__ unsigned int pmcbMechCount(const unsigned int *words,
                                                      int i) {
  return (words[i >> 2] >> (8 * (i & 3))) & 0xFFu;
}
__forceinline__ __device__ float
pmcbMechCov(const viennaps::VoxelPMCBatchParamsGPU *p,
            const viennaps::VoxelPMCMechStepGPU &S, const unsigned int *words) {
  const float C = static_cast<float>(p->mechC);
  float v = 1.f;
  for (int i = 0; i < S.nCov; ++i) {
    const float t = static_cast<float>(pmcbMechCount(words, S.covIdx[i])) / C;
    for (int k = 0; k < S.covExp[i]; ++k)
      v *= t;
  }
  if (S.freeExp > 0) {
    int used = 0;
    for (int i = 0; i < p->mechNC; ++i)
      used += static_cast<int>(pmcbMechCount(words, i));
    const float f = static_cast<float>(max(0, p->mechC - used)) / C;
    for (int k = 0; k < S.freeExp; ++k)
      v *= f;
  }
  return v;
}

/// The neutral's collision program (neutralPath with the flight of
/// TraceCell::fly). A re-emitted particle's hit must be exposed, and the
/// re-hit rule tests it against the cell it left: a sub-resolution re-hit is
/// passed (a cell and a half on along the path, up to 8 times, while the point
/// beyond is gas: the GPU traces on from there and comes back here); a re-hit
/// that stands makes no decision. The decision of a single species: consumed
/// with simpleStick and then, unless on the mask, taking atoms with
/// simpleReactP (kSimple); with simpleStick < 0, the cell taken with
/// simpleRemoveP (kSimpleRemove). The deposition modes and the mechanism mode
/// have their own branches below. A neutral that is not consumed is re-emitted
/// (reemitFrom; on the mask about the entered face, at the contact) and flies
/// on.
template <int D>
__forceinline__ __device__ void
pmcbNeutralCollisionD(viennaray::gpu::PerRayData *prd) {
  using namespace viennaray::gpu;
  const auto *p = pmcbParams();
  // where the particle is in its flight (cellMode): 0 from the source, 1
  // re-emitted (also a flight carried over a step), 2 in the re-hit pass, and
  // the first hit of a drain's particle (parDrain): 3 a product or a
  // neutral flying on, no cell left, 4 a neutral turned back from the cell it
  // left (cellPrev); a drain's particle whose first segment meets no exposed
  // cell is lost (nMechEmitLost)
  const bool drainStart = prd->cellMode == 3 || prd->cellMode == 4;
  if (prd->primIDs[0] == 0xFFFFFFFFu) {
    // the flight ended without a hit (out through the top, or nothing ahead);
    // after a re-emission or in the re-hit pass the CPU counts it as escaped
    if (drainStart)
      pmcbCount(p, viennaps::pmcbStartLost);
    else if (prd->cellMode != 0)
      pmcbCount(p, viennaps::pmcbEscape);
    prd->rayWeight = 0.f;
    return;
  }
  const CellSetLattice L = pmcbLattice(0);
  const PmcbHit h = pmcbHitOf<D>(prd, L);
  bool skipReact = false;
  if (prd->cellMode != 0) {
    // re-emitted, or in the re-hit pass: the hit must be exposed (the CPU
    // counts a buried hit after a re-emission as inside and escaped, one in
    // the pass as escaped)
    const long long tExp = pmcbClock();
    const bool exposed = cellSetExposed<D>(L, h.idx);
    pmcbProfAdd(prd, viennaps::pmcbProfExposure, tExp);
    if (!exposed) {
      pmcbCount(p, drainStart            ? viennaps::pmcbStartLost
                   : prd->cellMode == 1 ? viennaps::pmcbInside
                                        : viennaps::pmcbEscape);
      prd->rayWeight = 0.f;
      return;
    }
  }
  if (prd->cellMode != 0 && prd->cellMode != 3) {
    // the re-hit rule against the cell the particle left
    const long long tFit = pmcbClock();
    skipReact = pmcbSubResolution<D>(p, L, h.idx, prd->cellPrev);
    pmcbProfAdd(prd, viennaps::pmcbProfFits, tFit);
    if (skipReact && prd->cellPass < 8) {
      float o2[3] = {0.f, 0.f, 0.f};
      const float along[3] = {prd->traceDir[0], prd->traceDir[1], prd->traceDir[2]};
      cellSetPassThrough<D>(L, h.point, along, o2);
      int i2[3];
      const bool inLattice = cellSetIndexAtPoint<D>(L, o2, i2);
      const bool blocked =
          inLattice ? cellSetSolidAt<D>(L, i2) : !cellSetEmptyAt<D>(L, o2);
      if (blocked) {
        pmcbCount(p, viennaps::pmcbRehitBlocked); // a thick step: the hit stands
      } else {
        pmcbCount(p, viennaps::pmcbRehitPass);
        for (int d = 0; d < 3; ++d) {
          prd->pos[d] = o2[d];
          prd->dir[d] = prd->traceDir[d];
        }
        prd->cellMode = 2;
        ++prd->cellPass;
        return; // traced on from beyond the step
      }
    }
  }
  for (int d = 0; d < 3; ++d)
    prd->cellPrev[d] = h.idx[d];
  prd->cellPass = 0;
  pmcbCount(p, viennaps::pmcbHits);
  const bool mask = p->cellMask[h.cell] != 0;
  if (!skipReact && p->mode == 1) {
    // CONFORMAL DEPOSITION: the molecule sticks with depositP; it bonds on the
    // site the spreading picks from the contact's view point, and the film
    // grows at the site by coordination (cvdGrowTarget) where it is picked
    if (pmcbUniform(prd) < p->depositP) {
      const CellSetLattice Lband = pmcbLattice(kSiteBandShift);
      float n[3], vp[3] = {h.point[0], h.point[1], h.point[2]};
      long long tq = pmcbClock();
      pmcbHitNormal<D>(p, Lband, h, n);
      pmcbProfAdd(prd, viennaps::pmcbProfHitNormal, tq);
      for (int d = 0; d < D; ++d)
        vp[d] = h.point[d] + 0.25f * L.delta * n[d];
      int site[3], grow[3] = {0, 0, 0};
      tq = pmcbClock();
      pmcbHopSite<D>(p, L, prd, h.idx, vp, site);
      pmcbProfAdd(prd, viennaps::pmcbProfSite, tq);
      bool picked = false;
      tq = pmcbClock();
      if (p->depCoordPlace &&
          !pmcbGrowTargetRows<D, 5>(p, L, prd, site, grow, picked))
        picked = pmcbGrowTarget<D>(p, L, prd, site, grow);
      pmcbProfAdd(prd, viennaps::pmcbProfGrowth, tq);
      if (auto *e = pmcbRecord(p, prd, viennaps::pmcbDeposit)) {
        for (int d = 0; d < 3; ++d) {
          e->site[d] = site[d];
          e->mate[d] = grow[d];
        }
        e->picked = picked ? 1 : 0;
      }
      prd->rayWeight = 0.f;
      return;
    }
  } else if (!skipReact && p->mode == 2) {
    // SILANE (R1, SiH4 + 2* -> SiH3* + H*): reflected off the mask; else it
    // sticks with cvdStick to the site the spreading picks, a bare site with
    // a bare exposed neighbour for its hydrogen; anything else reflects
    if (mask) {
      pmcbCount(p, viennaps::pmcbMaskReflect);
    } else if (pmcbUniform(prd) < p->cvdStick) {
      const CellSetLattice Lband = pmcbLattice(kSiteBandShift);
      float n[3], vp[3] = {h.point[0], h.point[1], h.point[2]};
      long long tq = pmcbClock();
      pmcbHitNormal<D>(p, Lband, h, n);
      pmcbProfAdd(prd, viennaps::pmcbProfHitNormal, tq);
      for (int d = 0; d < D; ++d)
        vp[d] = h.point[d] + 0.25f * L.delta * n[d];
      int site[3], mate[3] = {0, 0, 0};
      tq = pmcbClock();
      pmcbHopSite<D>(p, L, prd, h.idx, vp, site);
      pmcbProfAdd(prd, viennaps::pmcbProfSite, tq);
      const int sid = cellSetCellId<D>(L, site);
      bool mated = false;
      if (p->cellBare[sid]) {
        tq = pmcbClock();
        mated = pmcbCvdNeighbour<D>(L, prd, site, mate);
        pmcbProfAdd(prd, viennaps::pmcbProfMate, tq);
      }
      if (!p->cellBare[sid]) {
        pmcbCount(p, viennaps::pmcbCvdSiteBusy);
      } else if (!mated) {
        pmcbCount(p, viennaps::pmcbCvdNoMate);
      } else if (!p->cellBare[cellSetCellId<D>(L, mate)]) {
        pmcbCount(p, viennaps::pmcbCvdMateBusy);
      } else {
        if (auto *e = pmcbRecord(p, prd, viennaps::pmcbCvd)) {
          for (int d = 0; d < 3; ++d) {
            e->site[d] = site[d];
            e->mate[d] = mate[d];
          }
        }
        prd->rayWeight = 0.f;
        return;
      }
    }
  } else if (!skipReact && p->mode == 3) {
    // THE MECHANISM MODE (mNeutralHit): the reaction site by the spreading (on
    // the mask the cell hit), the step drawn with its probability, the rate
    // constant on the site's material times the site's coverage factors;
    // recorded for mFire on the host (kMech); none drawn: the neutral reflects
    int site[3] = {h.idx[0], h.idx[1], h.idx[2]};
    if (!mask) {
      const CellSetLattice Lband = pmcbLattice(kSiteBandShift);
      float n[3], vp[3] = {h.point[0], h.point[1], h.point[2]};
      long long tq = pmcbClock();
      pmcbHitNormal<D>(p, Lband, h, n);
      pmcbProfAdd(prd, viennaps::pmcbProfHitNormal, tq);
      for (int d = 0; d < D; ++d)
        vp[d] = h.point[d] + 0.25f * L.delta * n[d];
      tq = pmcbClock();
      pmcbHopSite<D>(p, L, prd, h.idx, vp, site);
      pmcbProfAdd(prd, viennaps::pmcbProfSite, tq);
    }
    const int sid = cellSetCellId<D>(L, site);
    if (sid >= 0) {
      const int mat = p->cellMaterial[sid];
      const unsigned int *words =
          p->cellCounts + static_cast<size_t>(sid) * static_cast<size_t>(p->mechWords);
      const float u = pmcbUniform(prd);
      float acc = 0.f;
      for (int j = 0; j < p->mechSteps; ++j) {
        const viennaps::VoxelPMCMechStepGPU &S = p->mechStep[j];
        const float pj = pmcbMechK(S, mat) * pmcbMechCov(p, S, words);
        acc += pj;
        if (u < acc) {
          if (auto *e = pmcbRecord(p, prd, viennaps::pmcbMech)) {
            for (int d = 0; d < 3; ++d)
              e->site[d] = site[d];
            e->r = S.r;
            e->pRec = pj;
          }
          prd->rayWeight = 0.f;
          return;
        }
      }
      pmcbCount(p, viennaps::pmcbMechReflect);
    }
  } else if (!skipReact) {
    if (p->simpleStick >= 0.f) {
      if (pmcbUniform(prd) < p->simpleStick) {
        if (mask)
          pmcbCount(p, viennaps::pmcbMaskHits);
        else if (pmcbUniform(prd) < p->simpleReactP)
          pmcbRecord(p, prd, viennaps::pmcbSimple);
        prd->rayWeight = 0.f; // consumed, whether or not it took anything
        return;
      }
    } else if (!mask && pmcbUniform(prd) < p->simpleRemoveP) {
      pmcbRecord(p, prd, viennaps::pmcbSimpleRemove);
      prd->rayWeight = 0.f;
      return;
    }
  }
  if (prd->cellBounce >= p->maxBounce) {
    prd->rayWeight = 0.f; // discarded at the cap
    return;
  }
  pmcbCount(p, viennaps::pmcbBounces);
  const CellSetLattice Lband = pmcbLattice(kSiteBandShift);
  float origin[3], dir[3];
  const long long tEmit = pmcbClock();
  const bool emitted = pmcbReemit<D>(p, L, Lband, prd, h, mask, origin, dir);
  pmcbProfAdd(prd, viennaps::pmcbProfEmission, tEmit);
  if (!emitted) {
    pmcbCount(p, viennaps::pmcbBounceFail);
    prd->rayWeight = 0.f;
    return;
  }
  for (int d = 0; d < 3; ++d) {
    prd->pos[d] = origin[d];
    prd->dir[d] = dir[d];
  }
  prd->cellMode = 1;
  ++prd->cellBounce;
  // PMC_CARRY: re-emitted at its carrySegments-th decision in this launch, the
  // rest of the flight goes on in the next step's batch, from this
  // re-emission, with the re-hit rule against the cell it left (cellPrev)
  if (p->carrySegments > 0 &&
      prd->cellBounce - prd->cellBounce0 >= p->carrySegments) {
    pmcbCarryRecord(p, prd, origin, dir);
    prd->rayWeight = 0.f;
  }
}

/// The collision program: the dimension known when compiled (the loops over
/// the axes unrolled, the coordinates in registers), chosen once per hit.
__forceinline__ __device__ void
pmcbNeutralCollision(const void *, viennaray::gpu::PerRayData *prd) {
  if (launchParams.D == 2)
    pmcbNeutralCollisionD<2>(prd);
  else
    pmcbNeutralCollisionD<3>(prd);
}

// ---- The ions of the mechanism mode follow the ion path of the CPU's step()
// (ionPath in psVoxelPMCTransport.hpp) on the cell set as it stands at the
// start of the batch. Each impact is recorded for mIonHit on the host (kMech
// with ion), which fires the ion steps there in parApply.

/// The ion's energy at the source: the mean plus the standard deviation times
/// a normal draw, not below zero (the init program of the ion particle).
__forceinline__ __device__ void
pmcbIonInit(const void *, viennaray::gpu::PerRayData *prd) {
  const auto *p = pmcbParams();
  const float E =
      p->ionMeanEnergy + p->ionSigmaEnergy * curand_normal(&prd->RNGstate);
  prd->energy = fmaxf(0.f, E);
}

/// reflectedEnergy: the energy an ion keeps on reflecting, a peak fraction set
/// by the incidence angle, smeared by 10 % (at most 64 draws inside [0, E]).
__forceinline__ __device__ float
pmcbReflectedEnergy(const viennaps::VoxelPMCBatchParamsGPU *p,
                    viennaray::gpu::PerRayData *prd, float E, float incAngle) {
  const float halfPi = 1.57079632679489662f;
  const float inflect = p->ionInflect;
  const float A = 1.f / (1.f + p->ionNl * (halfPi / inflect - 1.f));
  const float peak = incAngle >= inflect
                         ? 1.f - (1.f - A) * (halfPi - incAngle) / (halfPi - inflect)
                         : A * powf(incAngle / inflect, p->ionNl);
  float out = peak * E + 0.1f * E * curand_normal(&prd->RNGstate);
  for (int i = 0; i < 64 && (out < 0.f || out > E); ++i)
    out = peak * E + 0.1f * E * curand_normal(&prd->RNGstate);
  return fminf(fmaxf(out, 0.f), E);
}

/// ViennaRay's ReflectionConedCosineCell: the coned cosine about the specular
/// direction (the polar angle by accept-reject, at most 66 tries, then
/// specular; in 3D about a random azimuth, in 2D the in-plane part of the 3D
/// cone), mirrored back where it leaves the gas side of the unit normal n.
template <int D>
__forceinline__ __device__ void
pmcbConedReflection(viennaray::gpu::PerRayData *prd, const float dir[3],
                    const float n[3], float maxCone, float out[3]) {
  float dn = 0.f;
  for (int d = 0; d < D; ++d)
    dn += dir[d] * n[d];
  float w[3] = {0.f, 0.f, 0.f};
  for (int d = 0; d < D; ++d)
    w[d] = dir[d] - 2.f * dn * n[d];
  float wl = 0.f;
  for (int d = 0; d < D; ++d)
    wl += w[d] * w[d];
  wl = wl > 0.f ? sqrtf(wl) : 1.f;
  for (int d = 0; d < D; ++d)
    w[d] /= wl;
  for (int d = 0; d < 3; ++d)
    out[d] = w[d];
  if (maxCone <= 0.f)
    return;
  double theta;
  for (int i = 0;; ++i) {
    const double u = sqrt(static_cast<double>(pmcbUniform(prd)));
    const double sq = sqrt(fmax(1.0 - u, 0.0));
    theta = static_cast<double>(maxCone) * sq;
    if (static_cast<double>(pmcbUniform(prd)) * theta * u <=
        cos(1.5707963267948966 * sq) * sin(theta))
      break;
    if (i > 64) {
      theta = 0;
      break;
    }
  }
  float t[3] = {0.f, 0.f, 0.f};
  if (D == 2) {
    t[0] = -w[1];
    t[1] = w[0];
    const float c = cosf(6.28318530717958648f * pmcbUniform(prd));
    t[0] *= c;
    t[1] *= c;
  } else {
    float a[3] = {1.f, 0.f, 0.f};
    if (fabsf(w[0]) > 0.9f) {
      a[0] = 0.f;
      a[1] = 1.f;
    }
    t[0] = w[1] * a[2] - w[2] * a[1];
    t[1] = w[2] * a[0] - w[0] * a[2];
    t[2] = w[0] * a[1] - w[1] * a[0];
    float tl = sqrtf(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
    tl = tl > 0.f ? tl : 1.f;
    for (int d = 0; d < 3; ++d)
      t[d] /= tl;
    const float b[3] = {w[1] * t[2] - w[2] * t[1], w[2] * t[0] - w[0] * t[2],
                        w[0] * t[1] - w[1] * t[0]};
    const float phi = 6.28318530717958648f * pmcbUniform(prd);
    const float cp = cosf(phi), sp = sinf(phi);
    for (int d = 0; d < 3; ++d)
      t[d] = cp * t[d] + sp * b[d];
  }
  const float st = static_cast<float>(sin(theta)), ct = static_cast<float>(cos(theta));
  for (int d = 0; d < D; ++d)
    out[d] = st * t[d] + ct * w[d];
  float dp = 0.f; // keep it in the gas hemisphere
  for (int d = 0; d < D; ++d)
    dp += out[d] * n[d];
  if (dp <= 0.f)
    for (int d = 0; d < D; ++d)
      out[d] -= 2.f * dp * n[d];
  float ol = 0.f;
  for (int d = 0; d < D; ++d)
    ol += out[d] * out[d];
  ol = ol > 0.f ? sqrtf(ol) : 1.f;
  for (int d = 0; d < D; ++d)
    out[d] /= ol;
  for (int d = D; d < 3; ++d)
    out[d] = 0.f;
}

/// placeOutside (reemitFrom with atContact, not a neutral): out of the material
/// along the steepest axis of the hit's normal, restarted at the contact in the
/// gas cell; false where the walk finds no gas (the ion is dropped).
template <int D>
__forceinline__ __device__ bool
pmcbPlaceOutside(const viennaps::VoxelPMCBatchParamsGPU *p,
                 const viennaray::gpu::CellSetLattice &L,
                 const viennaray::gpu::CellSetLattice &Lband, const PmcbHit &h,
                 float origin[3]) {
  using namespace viennaray::gpu;
  float n3[3] = {0.f, 0.f, 0.f};
  pmcbHitNormal<D>(p, Lband, h, n3);
  const CellSetWalkOut walk = cellSetWalkOut<D>(L, h.idx, n3);
  if (!walk.escaped)
    return false;
  cellSetPlaceAlong<D>(L, h.point, n3, static_cast<float>(walk.clear - 1) + 1e-3f,
                       origin);
  return true;
}

/// The ion's collision program: at each hit the averaged normal (the hit's,
/// replaced by the face-normal average over a ball of ionNormR cells where that
/// is long enough), moving away from it (passed through the cell, at most
/// ionAwayCap times), the impact recorded (also on the mask), the sticking by
/// angle above thetaRMin (the same on the mask as on silicon), the reflected
/// energy and the coned reflection about the averaged normal, the restart at
/// the contact. After a reflection or a pass the next hit must be exposed.
template <int D>
__forceinline__ __device__ void
pmcbIonCollisionD(viennaray::gpu::PerRayData *prd) {
  using namespace viennaray::gpu;
  const auto *p = pmcbParams();
  if (prd->primIDs[0] == 0xFFFFFFFFu) {
    if (prd->cellMode == 2)
      pmcbCount(p, viennaps::pmcbIonAwayEnd);
    prd->rayWeight = 0.f; // left the domain
    return;
  }
  const CellSetLattice L = pmcbLattice(0);
  const PmcbHit h = pmcbHitOf<D>(prd, L);
  if (prd->cellMode != 0 && !cellSetExposed<D>(L, h.idx)) {
    if (prd->cellMode == 2)
      pmcbCount(p, viennaps::pmcbIonAwayEnd);
    prd->rayWeight = 0.f;
    return;
  }
  const CellSetLattice Lband = pmcbLattice(kSiteBandShift);
  float n[3] = {0.f, 0.f, 0.f};
  pmcbHitNormal<D>(p, Lband, h, n);
  {
    float nf[3];
    const long long tq = pmcbClock();
    viennacs::gpu::latticeAvgNormal<D, float>(L, h.idx, p->ionNormR, nf);
    pmcbProfAdd(prd, viennaps::pmcbProfFits, tq);
    float l = 0.f;
    for (int d = 0; d < D; ++d)
      l += nf[d] * nf[d];
    if (l > 0.5f) {
      l = sqrtf(l);
      for (int d = 0; d < D; ++d)
        n[d] = nf[d] / l;
    }
  }
  float cosT = 0.f;
  for (int d = 0; d < D; ++d)
    cosT += -prd->traceDir[d] * n[d];
  if (cosT <= 0.f) {
    // moving away from the averaged surface: the staircase, travel on
    pmcbCount(p, viennaps::pmcbIonAway);
    if (static_cast<int>(++prd->cellPass) > p->ionAwayCap) {
      pmcbCount(p, viennaps::pmcbIonAwayCap);
      prd->rayWeight = 0.f;
      return;
    }
    float o2[3] = {0.f, 0.f, 0.f};
    const float along[3] = {prd->traceDir[0], prd->traceDir[1], prd->traceDir[2]};
    cellSetPassThrough<D>(L, h.point, along, o2);
    for (int d = 0; d < 3; ++d) {
      prd->pos[d] = o2[d];
      prd->dir[d] = prd->traceDir[d];
    }
    prd->cellMode = 2;
    return;
  }
  cosT = fminf(1.f, fmaxf(0.f, cosT));
  const float incAngle = acosf(cosT);
  if (auto *e = pmcbRecord(p, prd, viennaps::pmcbIon)) {
    e->E = prd->energy;
    e->cosT = cosT;
  }
  // the mask reflects as silicon does, as in the CPU's ionPath, with the same
  // sticking by angle, energy law and coned reflection
  float sticking = 1.f;
  if (incAngle > p->ionTMin)
    sticking = 1.f - fminf(1.f, fmaxf(0.f, (incAngle - p->ionTMin) /
                                                  (p->ionTMax - p->ionTMin)));
  if (sticking >= 1.f || pmcbUniform(prd) < sticking ||
      prd->cellBounce >= p->maxBounce) {
    prd->rayWeight = 0.f;
    return;
  }
  const float newE = pmcbReflectedEnergy(p, prd, prd->energy, incAngle);
  if (newE <= p->ionMinEth) {
    prd->rayWeight = 0.f;
    return;
  }
  prd->energy = newE;
  const float dirIn[3] = {prd->traceDir[0], prd->traceDir[1], prd->traceDir[2]};
  float nd[3];
  pmcbConedReflection<D>(prd, dirIn, n,
                         1.57079632679489662f - fminf(incAngle, p->ionMinAngle), nd);
  float origin[3];
  if (!pmcbPlaceOutside<D>(p, L, Lband, h, origin)) {
    prd->rayWeight = 0.f;
    return;
  }
  for (int d = 0; d < 3; ++d) {
    prd->pos[d] = origin[d];
    prd->dir[d] = nd[d];
  }
  prd->cellMode = 1;
  ++prd->cellBounce;
}

__forceinline__ __device__ void
pmcbIonCollision(const void *, viennaray::gpu::PerRayData *prd) {
  if (launchParams.D == 2)
    pmcbIonCollisionD<2>(prd);
  else
    pmcbIonCollisionD<3>(prd);
}
