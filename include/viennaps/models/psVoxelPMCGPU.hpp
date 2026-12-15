#pragma once

#ifdef VIENNACORE_COMPILE_GPU

#include "psVoxelPMCParamsGPU.hpp"

#include <gpu/raygTraceCellSet.hpp>

#include <vcContext.hpp>
#include <vcCudaBuffer.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace viennaps {

using namespace viennacore;

/// The cell set's batches on the GPU, with the CPU's rule. ViennaRay's
/// TraceCellSet traces the particles of a batch by the CPU's rules (the
/// seven-point molecule, the mirrored sides with the fold, the source on the
/// top face, one stream per particle); the callables of VoxelPMC.cuh make the
/// CPU's decisions on the cell set as it stands at the start of the batch and
/// record them; the PMC applies the records with parApply. At every update of
/// the band, prepare() (the tracer's parts follow the band's changes); before
/// each batch, the cells written since the last one (noteCells); then the
/// batch (traceBatch). The mask goes in once, per cell id (setMask).
template <class NumericType, int D> class VoxelPMCBatchGPU {
public:
  /// The particle types, the indices of their callables: the neutral and the
  /// ion of the mechanism mode.
  enum Type : unsigned { Neutral = 0, Ion = 1 };
  static constexpr int numCounters = VoxelPMCBatchParamsGPU::numCounters;

private:
  std::shared_ptr<DeviceContext> context_;
  viennaray::gpu::TraceCellSet<float, D> tracer_;
  VoxelPMCBatchParamsGPU p_{}, pUploaded_{};
  bool pValid_ = false;
  /// the source axis straight down, the neutrals' and by default the ions'
  static constexpr std::array<float, 3> downAxis() {
    return D == 2 ? std::array<float, 3>{0.f, -1.f, 0.f}
                  : std::array<float, 3>{0.f, 0.f, -1.f};
  }
  std::array<float, 3> ionAxis_ = downAxis(); ///< setIonDirection
  /// THE OUTPUT of a batch in one buffer: the counters and the records' count
  /// (kHead bytes), then the records; its copy in page-locked host memory
  static constexpr size_t kHead =
      (sizeof(unsigned long long) * (VoxelPMCBatchParamsGPU::numCounters + 1) + 63) /
      64 * 64;
  /// records per particle a batch of neutrals writes at most (one, where the
  /// flight ends in a decision or is carried over). The copy behind the launch
  /// takes that many per particle, a second copy any beyond, such as the
  /// records of an ion, which records each of its impacts.
  static constexpr size_t kRecordsPerParticle = 1;
  CudaBuffer pBuf_, maskBuf_, outBuf_;
  /// launches from given points (PMC_CARRY): the starts on the GPU and their
  /// page-locked staging on the host
  CudaBuffer startBuf_;
  void *hostStarts_ = nullptr;
  size_t startsCap_ = 0;
  /// silane: 1 where a cell is Bare, per cell id, and the changed
  /// cells' ids and values staged for the scatter before a launch
  CudaBuffer bareBuf_, bareStage_;
  CUfunction scatterFn_ = nullptr;
  /// the mechanism mode: the coverage counts (a byte per species,
  /// packed per cell) and the material per cell id, the changed cells staged
  /// for the scatter, the steps of the gas traced
  CudaBuffer countsBuf_, materialBuf_, mechStage_, mechStepBuf_;
  CUfunction scatterWordsFn_ = nullptr;
  /// the table of the re-hit rule's plane fits (PMC_GPUFITCACHE): a state and
  /// a normal (four floats) per cell id, and the cleared cells staged for the
  /// scatter before a launch
  CudaBuffer fitStateBuf_, fitNormalBuf_, fitStage_;
  size_t fitCells_ = 0;
  bool fitOn_ = false;

public:
  /// THE PROFILE OF THE FLIGHTS (PMC_GPUPROF): ViennaRay's CellSetProfile of
  /// every particle, copied back with its batch, summed over all particles and,
  /// since a batch on the GPU lasts as long as its longest flight, over the
  /// batches for the longest flight of each.
  struct Profile {
    unsigned long long particles = 0, batches = 0;
    viennaray::gpu::CellSetProfile all, longest;
  };
  void setProfile(bool on) { profOn_ = on; }
  /// the mirror strip of the traversal (TraceCellSet::setMirrorStrip), before
  /// the first prepare()
  void setMirrorStrip(double ratio, int cap) { tracer_.setMirrorStrip(ratio, cap); }
  /// the axis of the ions' cosine law (VoxelPMC::setIonTilt), in the frame of
  /// the domain (TraceCellSet::setSourceDirection); the neutrals keep the
  /// source axis
  void setIonDirection(const std::array<float, 3> &axis) { ionAxis_ = axis; }
  std::array<int, 2> stripImages() const {
    return {tracer_.stripImages(0), tracer_.stripImages(1)};
  }
  size_t stripBuilds() const { return tracer_.stripBuilds(); }
  bool profiling() const { return profOn_; }
  const Profile &profile() const { return prof_; }

private:
  bool profOn_ = false;
  CudaBuffer profBuf_;
  void *hostProf_ = nullptr;
  size_t profCap_ = 0;
  Profile prof_;
  static void addProfile(viennaray::gpu::CellSetProfile &a,
                         const viennaray::gpu::CellSetProfile &b) {
    a.total += b.total;
    a.traverse += b.traverse;
    a.collide += b.collide;
    a.queries += b.queries;
    a.mirrors += b.mirrors;
    a.segments += b.segments;
    a.calls += b.calls;
    for (int k = 0; k < 8; ++k)
      a.model[k] += b.model[k];
    a.boxes += b.boxes;
    a.boxesDead += b.boxesDead;
    a.boxesReported += b.boxesReported;
  }
  void *hostOut_ = nullptr;
  unsigned int capacity_ = 0;
  /// wall seconds: band updates (the tracer's prepare: parts, builds, flags),
  /// the launches' set-up on the host (parameters), the host's time queuing
  /// the copies, the scatter and the launch, the wait at the one
  /// synchronisation (the GPU's work not hidden by the queuing), and the
  /// records taken from the host copy
  double tBand_ = 0, tUpload_ = 0, tQueue_ = 0, tWait_ = 0, tDownload_ = 0;

  static double since(std::chrono::steady_clock::time_point &t) {
    const auto now = std::chrono::steady_clock::now();
    const double s = std::chrono::duration<double>(now - t).count();
    t = now;
    return s;
  }

public:
  double bandSeconds() const { return tBand_; }
  double uploadSeconds() const { return tUpload_; }
  double queueSeconds() const { return tQueue_; }
  double waitSeconds() const { return tWait_; }
  double downloadSeconds() const { return tDownload_; }
  /// the tracer's parts: full builds, builds of small parts, their boxes,
  /// and the live flags scattered
  size_t fullBuilds() const { return tracer_.fullBuilds(); }
  size_t smallBuilds() const { return tracer_.smallBuilds(); }
  size_t boxesFull() const { return tracer_.boxesFull(); }
  size_t boxesSmall() const { return tracer_.boxesSmall(); }
  size_t flagsScattered() const { return tracer_.flagsScattered(); }

  explicit VoxelPMCBatchGPU(std::shared_ptr<DeviceContext> context)
      : context_(context), tracer_(context) {
    using viennaray::gpu::CallableSlot;
    viennaray::gpu::Particle<float> particle;
    particle.name = "PMCNeutral";
    particle.dataLabels = {"unused"};
    particle.sticking = 1.f;
    std::unordered_map<std::string, unsigned int> pMap = {{"PMCNeutral", Neutral},
                                                          {"PMCIon", Ion}};
    std::vector<viennaray::gpu::CallableConfig> cMap = {
        {Neutral, CallableSlot::COLLISION, "__direct_callable__pmcbNeutralCollision"},
        {Neutral, CallableSlot::REFLECTION, "__direct_callable__noop"},
        {Neutral, CallableSlot::INIT, "__direct_callable__pmcbNeutralInit"},
        {Ion, CallableSlot::COLLISION, "__direct_callable__pmcbIonCollision"},
        {Ion, CallableSlot::REFLECTION, "__direct_callable__noop"},
        {Ion, CallableSlot::INIT, "__direct_callable__pmcbIonInit"},
    };
    tracer_.setCallables("ViennaPSCallableWrapper", context_->modulePath);
    tracer_.setParticleCallableMap({pMap, cMap});
    tracer_.insertNextParticle(particle);
    viennaray::gpu::Particle<float> ion;
    ion.name = "PMCIon";
    ion.dataLabels = {"unused"};
    ion.sticking = 1.f;
    tracer_.insertNextParticle(ion);
    // once: the modules and the pipeline
    tracer_.prepareParticlePrograms();
    pBuf_.alloc(sizeof(VoxelPMCBatchParamsGPU));
    static_assert(kHead >= sizeof(unsigned long long) * (numCounters + 1),
                  "the counters and the count fit the head of the output");
  }

  ~VoxelPMCBatchGPU() {
    for (auto *b : {&pBuf_, &maskBuf_, &outBuf_, &bareBuf_, &bareStage_, &profBuf_,
                    &startBuf_, &countsBuf_, &materialBuf_, &mechStage_, &mechStepBuf_,
                    &fitStateBuf_, &fitNormalBuf_, &fitStage_})
      b->free();
    if (hostOut_)
      context_->ch.cuMemFreeHost_(hostOut_);
    if (hostStarts_)
      context_->ch.cuMemFreeHost_(hostStarts_);
    if (hostProf_)
      context_->ch.cuMemFreeHost_(hostProf_);
  }

  VoxelPMCBatchGPU(const VoxelPMCBatchGPU &) = delete;
  VoxelPMCBatchGPU &operator=(const VoxelPMCBatchGPU &) = delete;

  /// Which cells are mask, per cell id (once, and when the cells change): for
  /// the decisions, and as the cells' marks in the lattice's site bytes
  /// (kSiteMark) for the walks of the deposition modes and the mechanism mode.
  void setMask(const std::vector<unsigned char> &mask) {
    maskBuf_.allocUpload(mask);
    tracer_.setCellMarks(mask);
  }

  /// Silane: which cells are Bare, per cell id, whole (once, and when the cells
  /// change).
  void setBare(const std::vector<unsigned char> &bare) {
    tracer_.syncStreams();
    bareBuf_.allocUpload(bare);
  }
  /// Silane: cells whose state changed since the last batch (ids and their
  /// new Bare flags), scattered on the stream before the next launch.
  void noteBare(const std::vector<unsigned> &ids,
                const std::vector<unsigned char> &values) {
    if (ids.empty())
      return;
    if (!scatterFn_) {
      CUmodule m = context_->getModule("normKernels.ptx");
      CUDA_CHECK(context_->ch.cuModuleGetFunction_(&scatterFn_, m, "scatter_bytes"));
    }
    tracer_.syncStreams(); // the staging is free again
    const size_t k = ids.size(), offVal = k * sizeof(unsigned);
    std::vector<unsigned char> stage(offVal + k);
    std::memcpy(stage.data(), ids.data(), offVal);
    std::memcpy(stage.data() + offVal, values.data(), k);
    if (bareStage_.sizeInBytes < stage.size()) // grown only
      bareStage_.alloc(std::max(stage.size(), 2 * bareStage_.sizeInBytes));
    CUDA_CHECK(context_->ch.cuMemcpyHtoD_(bareStage_.dPointer(), stage.data(),
                                          stage.size()));
    CUdeviceptr dst = bareBuf_.dPointer(), idx = bareStage_.dPointer(),
                val = bareStage_.dPointer() + offVal;
    unsigned count = static_cast<unsigned>(k);
    void *args[] = {&dst, &idx, &val, &count};
    const unsigned threads = 256;
    const unsigned blocks = std::min(1024u, (count + threads - 1) / threads);
    CUDA_CHECK(context_->ch.cuLaunchKernel_(scatterFn_, blocks, 1, 1, threads, 1, 1,
                                            0, tracer_.stream(), args, nullptr));
  }

  /// The mechanism mode: the coverage counts (packed, `words` per cell in
  /// VoxelPMC::gpuMechWords) and the material of every cell id, whole (once,
  /// and when the cells change).
  void setMechCells(const std::vector<unsigned int> &counts,
                    const std::vector<int> &material) {
    tracer_.syncStreams();
    countsBuf_.allocUpload(counts);
    materialBuf_.allocUpload(material);
  }
  /// The mechanism mode: the cells whose counts or material changed since the
  /// last batch, `words` words of counts per cell (counts holds ids.size()
  /// times words), scattered on the stream before the next launch.
  void noteMechCells(const std::vector<unsigned int> &ids,
                     const std::vector<unsigned int> &counts,
                     const std::vector<int> &material, int words) {
    if (ids.empty())
      return;
    if (!scatterWordsFn_) {
      CUmodule m = context_->getModule("normKernels.ptx");
      CUDA_CHECK(context_->ch.cuModuleGetFunction_(&scatterWordsFn_, m, "scatter_words"));
    }
    tracer_.syncStreams(); // the staging is free again
    // staged: the ids and the materials, then the counts' word indices
    // (id * words + j) and the words
    const size_t k = ids.size(), W = static_cast<size_t>(std::max(1, words));
    const size_t w = k * sizeof(unsigned int), wc = W * w;
    std::vector<unsigned int> cidx(k * W);
    for (size_t i = 0; i < k; ++i)
      for (size_t j = 0; j < W; ++j)
        cidx[i * W + j] = ids[i] * static_cast<unsigned int>(W) + static_cast<unsigned int>(j);
    std::vector<unsigned char> stage(2 * w + 2 * wc);
    std::memcpy(stage.data(), ids.data(), w);
    std::memcpy(stage.data() + w, material.data(), w);
    std::memcpy(stage.data() + 2 * w, cidx.data(), wc);
    std::memcpy(stage.data() + 2 * w + wc, counts.data(), wc);
    if (mechStage_.sizeInBytes < stage.size()) // grown only
      mechStage_.alloc(std::max(stage.size(), 2 * mechStage_.sizeInBytes));
    CUDA_CHECK(context_->ch.cuMemcpyHtoD_(mechStage_.dPointer(), stage.data(),
                                          stage.size()));
    const unsigned threads = 256;
    for (int a = 0; a < 2; ++a) {
      CUdeviceptr dst = a == 0 ? countsBuf_.dPointer() : materialBuf_.dPointer();
      CUdeviceptr idx = mechStage_.dPointer() + (a == 0 ? 2 * w : 0);
      CUdeviceptr val = mechStage_.dPointer() + (a == 0 ? 2 * w + wc : w);
      unsigned count = static_cast<unsigned>(a == 0 ? k * W : k);
      const unsigned blocks = std::min(1024u, (count + threads - 1) / threads);
      void *args[] = {&dst, &idx, &val, &count};
      CUDA_CHECK(context_->ch.cuLaunchKernel_(scatterWordsFn_, blocks, 1, 1, threads, 1,
                                              1, 0, tracer_.stream(), args, nullptr));
    }
  }
  /// The mechanism mode: the steps of the gas the next batches trace.
  void setMechSteps(const std::vector<VoxelPMCMechStepGPU> &steps) {
    tracer_.syncStreams();
    if (!steps.empty())
      mechStepBuf_.allocUpload(steps);
    p_.mechSteps = static_cast<int>(steps.size());
  }

  /// The table of the re-hit rule's plane fits (PMC_GPUFITCACHE), used by the
  /// next launches with room for `cells` cell ids, every entry cleared when
  /// that number changes; not used with 0. The flights fill it (VoxelPMC.cuh,
  /// pmcbFitAt); the owner clears the entries a write of the fills reaches,
  /// before the next launch.
  void setFitTable(size_t cells) {
    if (cells == 0) {
      fitOn_ = false;
      return;
    }
    if (cells != fitCells_) {
      tracer_.syncStreams();
      fitStateBuf_.alloc(cells * sizeof(unsigned int));
      fitNormalBuf_.alloc(cells * 4 * sizeof(float));
      fitCells_ = cells;
      clearAllFits();
    }
    fitOn_ = true;
  }
  /// Every entry of the table cleared, on the stream before the next launch.
  void clearAllFits() {
    if (fitCells_)
      CUDA_CHECK(context_->ch.cuMemsetD8Async_(fitStateBuf_.dPointer(), 0,
                                               fitCells_ * sizeof(unsigned int),
                                               tracer_.stream()));
  }
  /// The entries of these cell ids cleared (repeats allowed), scattered on
  /// the stream before the next launch.
  void clearFits(const std::vector<unsigned int> &ids) {
    if (ids.empty() || !fitCells_)
      return;
    if (!scatterWordsFn_) {
      CUmodule m = context_->getModule("normKernels.ptx");
      CUDA_CHECK(context_->ch.cuModuleGetFunction_(&scatterWordsFn_, m, "scatter_words"));
    }
    tracer_.syncStreams(); // the staging is free again
    const size_t k = ids.size(), w = k * sizeof(unsigned int);
    std::vector<unsigned char> stage(2 * w, 0); // the ids, then zeros
    std::memcpy(stage.data(), ids.data(), w);
    if (fitStage_.sizeInBytes < stage.size()) // grown only
      fitStage_.alloc(std::max(stage.size(), 2 * fitStage_.sizeInBytes));
    CUDA_CHECK(context_->ch.cuMemcpyHtoD_(fitStage_.dPointer(), stage.data(),
                                          stage.size()));
    CUdeviceptr dst = fitStateBuf_.dPointer(), idx = fitStage_.dPointer(),
                val = fitStage_.dPointer() + w;
    unsigned count = static_cast<unsigned>(k);
    void *args[] = {&dst, &idx, &val, &count};
    const unsigned threads = 256;
    const unsigned blocks = std::min(1024u, (count + threads - 1) / threads);
    CUDA_CHECK(context_->ch.cuLaunchKernel_(scatterWordsFn_, blocks, 1, 1, threads, 1, 1,
                                            0, tracer_.stream(), args, nullptr));
  }

  /// The band as it stands now, at every update of the band: the lattice, the
  /// fill per cell id, the band (ViennaCS CellBand), the largest reach of the
  /// particles (`pad`), the sides' fold and mirror cap.
  template <class Lattice, class F, class Band>
  void prepare(const Lattice &lattice, const std::vector<F> &fill,
               const Band &band, float pad, bool fold,
               unsigned maxSideMirrors) {
    auto t = std::chrono::steady_clock::now();
    tracer_.setSides(fold, maxSideMirrors);
    tracer_.prepare(lattice, fill, band, pad);
    tBand_ += since(t);
  }
  bool ready() const { return tracer_.ready(); }

  /// Cells written since the last batch (cell ids, repeats allowed), or all
  /// cells of the band when the writer does not report them.
  template <class It> void noteCells(It first, It last) {
    tracer_.noteCells(first, last);
  }
  void noteAllCells() { tracer_.noteAllCells(); }

  /// The flat lattice index of a record's cell (valid until the next prepare).
  size_t flatOf(int part, int prim) const { return tracer_.flatOf(part, prim); }

  /// The decisions and the flight of the particles (the scalar settings of
  /// the parameter block; the buffers are traceBatch's).
  VoxelPMCBatchParamsGPU &settings() { return p_; }

  /// One batch of `n` particles of type `type` from the source and one from
  /// each of `starts` (PMC_CARRY, particles n on), each with the stream (seed,
  /// its index), the source's cosine exponent `power` and the reach `radius`:
  /// the records, in the order the GPU wrote them, and the counters added. One
  /// synchronisation: the output is cleared, the starts copied, the batch
  /// launched and its output copied back on the same stream before the host
  /// waits. The last `jobs` starts are the jobs that fill the table of fits
  /// (mode 5), left out of the profile of the flights.
  void traceBatch(size_t nSource, unsigned long long seed, unsigned type,
                  float power, float radius,
                  const std::vector<viennaray::gpu::CellSetStart> &starts,
                  std::vector<VoxelPMCBatchEventGPU> &events,
                  std::array<unsigned long long, numCounters> &counters,
                  unsigned recordsPerParticle = 1, size_t jobs = 0) {
    events.clear();
    const size_t n = nSource + starts.size();
    if (n == 0 || !tracer_.ready())
      return;
    auto t = std::chrono::steady_clock::now();
    using Event = VoxelPMCBatchEventGPU;
    using Start = viennaray::gpu::CellSetStart;
    // room for the records: one per particle, more for an ion that records
    // each of its impacts
    const size_t room = n * std::max(1u, recordsPerParticle);
    if (room > capacity_) {
      tracer_.syncStreams();
      capacity_ = static_cast<unsigned int>(std::max<size_t>(room, 1024));
      outBuf_.alloc(kHead + sizeof(Event) * capacity_);
      if (hostOut_)
        context_->ch.cuMemFreeHost_(hostOut_);
      CUDA_CHECK(context_->ch.cuMemAllocHost_(&hostOut_,
                                              kHead + sizeof(Event) * capacity_));
    }
    const CUstream stream = tracer_.stream();
    const CUdeviceptr out = outBuf_.dPointer();
    CUDA_CHECK(context_->ch.cuMemsetD8Async_(out, 0, kHead, stream));
    if (!starts.empty()) {
      // the starts through the page-locked staging, on the stream before the
      // launch (the last batch's copy is done: traceBatch ends synchronised)
      if (starts.size() > startsCap_) {
        tracer_.syncStreams();
        startsCap_ = std::max<size_t>(starts.size(), 1024);
        startBuf_.alloc(sizeof(Start) * startsCap_);
        if (hostStarts_)
          context_->ch.cuMemFreeHost_(hostStarts_);
        CUDA_CHECK(context_->ch.cuMemAllocHost_(&hostStarts_, sizeof(Start) * startsCap_));
      }
      std::memcpy(hostStarts_, starts.data(), sizeof(Start) * starts.size());
      CUDA_CHECK(context_->ch.cuMemcpyHtoDAsync_(startBuf_.dPointer(), hostStarts_,
                                                 sizeof(Start) * starts.size(), stream));
      tracer_.setStarts(reinterpret_cast<const void *>(startBuf_.dPointer()), nSource);
    } else {
      tracer_.setStarts(nullptr, 0);
    }
    p_.cellMask = reinterpret_cast<const unsigned char *>(maskBuf_.dPointer());
    p_.cellBare = reinterpret_cast<const unsigned char *>(bareBuf_.dPointer());
    p_.cellCounts = reinterpret_cast<const unsigned int *>(countsBuf_.dPointer());
    p_.cellMaterial = reinterpret_cast<const int *>(materialBuf_.dPointer());
    p_.mechStep = reinterpret_cast<const VoxelPMCMechStepGPU *>(mechStepBuf_.dPointer());
    p_.fitState = fitOn_ ? reinterpret_cast<unsigned int *>(fitStateBuf_.dPointer()) : nullptr;
    p_.fitNormal = fitOn_ ? reinterpret_cast<float *>(fitNormalBuf_.dPointer()) : nullptr;
    p_.counters = reinterpret_cast<unsigned long long *>(out);
    p_.eventCount = reinterpret_cast<unsigned int *>(
        out + sizeof(unsigned long long) * numCounters);
    p_.events = reinterpret_cast<Event *>(out + kHead);
    p_.eventCapacity = capacity_;
    if (!pValid_ || std::memcmp(&p_, &pUploaded_, sizeof(p_)) != 0) {
      pBuf_.upload(&p_, 1); // rare: when the buffers or the species change
      pUploaded_ = p_;
      pValid_ = true;
    }
    tracer_.setParameters(pBuf_.dPointer());
    tracer_.setSideCounts(p_.counters + pmcbSideMirrors);
    using Prof = viennaray::gpu::CellSetProfile;
    if (profOn_) {
      if (n > profCap_) {
        tracer_.syncStreams();
        profCap_ = std::max<size_t>(n, 1024);
        profBuf_.alloc(sizeof(Prof) * profCap_);
        if (hostProf_)
          context_->ch.cuMemFreeHost_(hostProf_);
        CUDA_CHECK(context_->ch.cuMemAllocHost_(&hostProf_, sizeof(Prof) * profCap_));
      }
      tracer_.setProfile(reinterpret_cast<unsigned long long *>(profBuf_.dPointer()));
    } else {
      tracer_.setProfile(nullptr);
    }
    tUpload_ += since(t);
    tracer_.setSourceDirection(type == Ion ? ionAxis_ : downAxis());
    tracer_.launchBatch(n, seed, type, power, radius);
    const size_t want = std::min<size_t>(n * kRecordsPerParticle, capacity_);
    CUDA_CHECK(context_->ch.cuMemcpyDtoHAsync_(hostOut_, out,
                                               kHead + want * sizeof(Event),
                                               stream));
    if (profOn_)
      CUDA_CHECK(context_->ch.cuMemcpyDtoHAsync_(hostProf_, profBuf_.dPointer(),
                                                 n * sizeof(Prof), stream));
    tQueue_ += since(t);
    tracer_.syncStreams();
    tWait_ += since(t);
    const auto *head = static_cast<const unsigned char *>(hostOut_);
    unsigned long long c[numCounters + 1];
    std::memcpy(c, head, sizeof(c));
    for (int i = 0; i < numCounters; ++i)
      counters[i] += c[i];
    const unsigned int count = static_cast<unsigned int>(c[numCounters] & 0xFFFFFFFFull);
    const size_t k = std::min<size_t>(count, capacity_);
    if (k > want) // more records than the copy behind the launch held
      CUDA_CHECK(context_->ch.cuMemcpyDtoH_(
          static_cast<unsigned char *>(hostOut_) + kHead + want * sizeof(Event),
          out + kHead + want * sizeof(Event), (k - want) * sizeof(Event)));
    const auto *ev = reinterpret_cast<const Event *>(head + kHead);
    events.assign(ev, ev + k);
    const size_t flights = n - std::min(jobs, n);
    if (profOn_ && flights > 0) {
      // every flight, and the longest of the batch (the jobs left out)
      const auto *r = static_cast<const Prof *>(hostProf_);
      size_t longest = 0;
      for (size_t i = 0; i < flights; ++i) {
        addProfile(prof_.all, r[i]);
        if (r[i].total > r[longest].total)
          longest = i;
      }
      addProfile(prof_.longest, r[longest]);
      prof_.particles += flights;
      ++prof_.batches;
    }
    tDownload_ += since(t);
  }
};

} // namespace viennaps

#endif // VIENNACORE_COMPILE_GPU
