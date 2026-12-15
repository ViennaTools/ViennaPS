#pragma once

#include <csVoxelAdvance.hpp>
#include <csVoxelInteraction.hpp>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <rayParticleLaunch.hpp>
#include <rayReflection.hpp>
#include <rayTraceCell.hpp>
#include <rayUtil.hpp>

namespace viennaps {

using namespace viennacore;

/// Monte Carlo flux onto a voxel geometry of filling fractions (the
/// filling-fraction method), its rays traced by viennaray::TraceCell.
///
/// Rays are launched from ViennaRay's own source and reflected by ViennaRay's
/// own laws, neither of which touches embree. That is deliberate: a comparison
/// between a level-set and a voxel simulation is only about the geometry if
/// everything else is shared, and the source distribution and the reflection
/// are everything else. What differs is how a ray reaches the surface (a walk
/// through cells here, a BVH descent over triangles there) and which normal
/// applies at the hit.
///
/// NORMALISATION is the part to get right, and the part that decides whether
/// the two arms can be compared at all. A ray carries a rate, source flux
/// times source area over the ray count. A cell accumulates rates and divides
/// by the interface area it presents, which turns them back into the flux
/// density a rate law expects. On a flat surface facing an unobstructed
/// source, that has to give back the source flux exactly; if it does not, no
/// profile computed from it means anything.
template <class T, int D> class VoxelFlux {
public:
  using Tracer = viennaray::TraceCell<T, D, viennacs::LatticeMap<T, D>>;

private:
  using Hit = viennaray::CellHit<T, D>;
  using Flight = typename Tracer::Flight;
  const viennacs::LatticeMap<T, D> *lattice_ = nullptr;
  const std::vector<T> *fill_ = nullptr;
  viennacs::VoxelInteraction<T, D> interaction_;
  viennacs::VoxelAdvance<T, D> areas_;
  static constexpr int kBandReach = 2; ///< cells to walk each way along the
                                       ///< normal when summing the patch
  mutable std::vector<T> areaCache_; ///< per-trace, fills frozen while rays fly
  /// Unit interface normal per cell, cached for the same reason the area is:
  /// the facet gate below asks for it once per encounter.
  mutable std::vector<Vec3D<T>> normalCache_;
  /// FACET GATE. A ray's deposit is spread over the interface in its 3^D
  /// neighbourhood; this is the smallest cosine between the hit cell's normal
  /// and a neighbour's for that neighbour to count as the SAME surface.
  ///
  /// At a convex corner the neighbourhood straddles two facets, and the share
  /// each takes is set by area alone, so flux leaks across the corner. On the
  /// pristine trench of the deposition benchmark the mouth corner read 1.169
  /// of the incident flux while the flat field read 0.99. Under an etch that
  /// error is self-correcting, because a corner that moves too fast recedes
  /// and stops being a corner. Under deposition it is positive feedback. The
  /// corner grows out, stays a corner, and builds a tower that then shadows
  /// everything below it.
  ///
  /// 0, the default, keeps the isotropic neighbourhood.
  T facetGate_ = 0;
  /// Whether the caches and the acceleration structure describe the CURRENT
  /// fills. Set by prepareTransport, so several species traced against one
  /// unchanged surface share a single build instead of rebuilding per trace.
  mutable bool prepared_ = false;
  /// the tracer of the cells (ViennaRay): source, traversal, reflective sides
  mutable Tracer tracer_;

  /// the tracer's normal at a hit: the estimator's (interaction_); bound
  /// again before every trace, so a moved object traces against its own cells
  void bindTracer() const {
    tracer_.setNormal(
        [this](int id, const std::array<int, D> &idx, const Vec3D<T> &face) {
          return interaction_.hitNormal(id, idx, face);
        });
  }

public:
  VoxelFlux(const viennacs::LatticeMap<T, D> &lattice,
            const std::vector<T> &fill,
            viennacs::NormalEstimator estimator =
                viennacs::NormalEstimator::FillGradientYoungs,
            viennacs::AreaEstimator areaEstimator =
                viennacs::AreaEstimator::Gradient)
      : lattice_(&lattice), fill_(&fill),
        interaction_(lattice, fill, estimator), areas_(lattice, areaEstimator),
        tracer_(lattice, fill) {
    bindTracer();
  }

  void setTraversalEngine(viennaray::TraversalEngine e) {
    tracer_.setTraversalEngine(e);
    interaction_.setBand(tracer_.usesTrees());
  }
  viennaray::TraversalEngine traversalEngine() const {
    return tracer_.traversalEngine();
  }

  /// Rebuilds the acceleration structure AND the per-cell caches from the
  /// current fills. `trace` calls it itself. A caller driving
  /// `traceToSurface` directly, such as the ion walker, must call it before
  /// its parallel region.
  ///
  /// The area cache exists because deposit() runs per ENCOUNTER, tens of
  /// millions of times per step, and without it each call would evaluate a
  /// 27-point area stencil in two 3^D neighbourhoods that cannot change while
  /// the rays fly, since the fills are frozen for the whole trace. Computing
  /// every cell's area once turns those stencils into reads of the same
  /// values.
  void prepareTransport() const {
    prepared_ = true;
    bindTracer();
    interaction_.prepare();
    tracer_.prepare(interaction_.band());
    const auto &dims = lattice_->dims();
    size_t sites = 1;
    for (int d = 0; d < D; ++d)
      sites *= static_cast<size_t>(dims[d]);
    areaCache_.assign(fill_->size(), T(0));
    if (facetGate_ > T(0))
      normalCache_.assign(fill_->size(), Vec3D<T>{0, 0, 0});
#pragma omp parallel for schedule(static)
    for (long long flat = 0; flat < static_cast<long long>(sites); ++flat) {
      std::array<int, D> idx{};
      size_t rem = static_cast<size_t>(flat);
      for (int d = 0; d < D; ++d) {
        idx[d] = static_cast<int>(rem % static_cast<size_t>(dims[d]));
        rem /= static_cast<size_t>(dims[d]);
      }
      const int id = lattice_->cellId(idx);
      if (id < 0)
        continue;
      areaCache_[id] = areas_.interfaceArea(*fill_, idx);
      if (facetGate_ > T(0)) {
        auto g = areas_.fillGradient(*fill_, idx);
        T len = 0;
        for (int d = 0; d < D; ++d)
          len += g[d] * g[d];
        if (len > T(0)) {
          len = std::sqrt(len);
          for (int d = 0; d < D; ++d)
            g[d] /= len;
          normalCache_[id] = g;
        }
      }
    }
  }

  /// The smallest cosine between two cells' interface normals for them to be
  /// treated as the same facet. 0 disables the gate.
  void setFacetGate(T cosine) { facetGate_ = cosine; }
  T facetGate() const { return facetGate_; }

  /// True when `probe` carries interface belonging to the same facet as
  /// `centre`. With no gate, or with either normal undecided, everything
  /// counts.
  bool sameFacet(int centre, int probe) const {
    if (facetGate_ <= T(0) || normalCache_.size() != fill_->size())
      return true;
    if (centre < 0 || probe < 0)
      return true;
    const auto &a = normalCache_[centre];
    const auto &b = normalCache_[probe];
    T dot = 0, la = 0, lb = 0;
    for (int d = 0; d < D; ++d) {
      dot += a[d] * b[d];
      la += a[d] * a[d];
      lb += b[d] * b[d];
    }
    if (la <= T(0) || lb <= T(0))
      return true; // no normal to judge by: do not exclude it
    return dot >= facetGate_;
  }

  /// The cached interface area at a lattice coordinate; zero off the grid.
  /// Falls back to the direct stencil when no cache has been built, so a
  /// caller that never traced still gets the right answer.
  T areaAt(const std::array<int, D> &idx) const {
    const int id = lattice_->cellId(idx);
    if (id < 0)
      return T(0);
    if (areaCache_.size() == fill_->size())
      return areaCache_[id];
    return areas_.interfaceArea(*fill_, idx);
  }

  /// Credits `amount` to the interface at `idx`, spread over the local
  /// interface in proportion to the area each cell carries.
  ///
  /// Crediting only the single cell the ray interacted in, as a binary voxel
  /// code does, is wrong across a smeared interface: a ray meeting a cell of
  /// fill 0.3 passes through it seven times in ten, so the deeper cell
  /// collects more while carrying less area. On a blanket, where the answer
  /// is known, the densities then come out as 90 and 160 on one physical
  /// surface whose true density is 100, and the outermost interface cell
  /// collects nothing at all, so it would stay in place while its neighbour
  /// moved twice as fast.
  ///
  /// Giving each cell a share of the flux equal to its share of the area makes
  /// the density uniform across the smear by construction. The premise is the
  /// same as Youngs' stencil: the interface is a neighbourhood, not a cell.
  ///
  /// The cost is at a corner, where the neighbourhood straddles two surfaces
  /// and flux leaks between them over one cell. That is real, and it is the
  /// resolution limit rather than a choice: a one-cell neighbourhood cannot
  /// tell a corner from a smear.
  void deposit(std::vector<T> &collected, const std::array<int, D> &idx,
               T amount) const {
    int span = 1;
    for (int d = 0; d < D; ++d)
      span *= 3;

    const int centre = lattice_->cellId(idx);
    T totalArea = 0;
    for (int s = 0; s < span; ++s) {
      std::array<int, D> probe = idx;
      int rem = s;
      for (int d = 0; d < D; ++d) {
        probe[d] += rem % 3 - 1;
        rem /= 3;
      }
      const int pid = lattice_->cellId(probe);
      if (pid < 0 || !sameFacet(centre, pid))
        continue;
      totalArea += areaAt(probe);
    }
    if (totalArea <= T(0)) {
      const int id = lattice_->cellId(idx);
      if (id >= 0)
        collected[id] += amount;
      return;
    }
    for (int s = 0; s < span; ++s) {
      std::array<int, D> probe = idx;
      int rem = s;
      for (int d = 0; d < D; ++d) {
        probe[d] += rem % 3 - 1;
        rem /= 3;
      }
      const int id = lattice_->cellId(probe);
      if (id < 0 || !sameFacet(centre, id))
        continue;
      const T area = areaAt(probe);
      if (area > T(0))
        collected[id] += amount * area / totalArea;
    }
  }

  /// Follows a ray until it meets the surface or leaves through the top.
  ///
  /// The lateral boundaries are reflective, as they are in a ViennaPS domain:
  /// a feature is one period of something repeating, not an island. Without
  /// this a ray launched obliquely near the edge simply walks out of the
  /// domain, and the surface receives less flux than was sent, by a third in
  /// 2D and more than half in 3D, which looks exactly like a normalisation
  /// error and is in fact a missing boundary. The mirrors are the tracer's
  /// (viennaray::TraceCell, ReflectiveSides), at most 64 per segment, without
  /// the fold of finite particles. The segment is traced on copies: origin
  /// and direction stay what the caller set.
  template <class Generator>
  Hit traceToSurface(std::array<T, D> origin, std::array<T, D> direction,
                     Generator &rng, T armAfter = T(0)) const {
    return tracer_.trace(origin, direction, rng, true, false, 64, nullptr,
                         armAfter);
  }

  /// The tracer (the ion channels trace their own flights with it).
  const Tracer &tracer() const { return tracer_; }

  /// The restart of a ray re-emitted from a hit about the unit normal n,
  /// clear of the interface: past the last cell holding material along the
  /// normal's steepest axis (at most eight), a thousandth of a cell out.
  void restartClear(const Hit &hit, const std::array<T, D> &n,
                    std::array<T, D> &origin) const {
    const auto walk = tracer_.walkOut(hit, n);
    const int clear = walk.escaped ? walk.clear : walk.clear + 1;
    tracer_.placeAlong(hit, n, static_cast<T>(clear) + T(1e-3), origin);
  }

  struct Result {
    std::vector<T> flux; ///< per cell, in the units of `sourceFlux`
    size_t raysTraced = 0;
    size_t raysAbsorbed = 0; ///< rays that met the surface at least once
  };

  /// Traces `numRays` and returns the flux density on every cell.
  ///
  /// `sticking` is the fraction of a ray's remaining rate deposited at each
  /// encounter; the rest is re-emitted diffusely about the local normal. A
  /// sticking of one gives line of sight, which is the limit where shadowing
  /// is strongest.
  /// `smoothingNeighbors` averages the flux over that many rings of the
  /// interface once it has been normalised, matching what ViennaPS does for
  /// the level-set arm, where RayTracingParameters::smoothingNeighbors is 1 by
  /// default and every engine applies it. Leaving it out here would add noise
  /// and change the transport convention. The comparison is only about the
  /// geometry if everything else matches.
  ///
  /// It matters more than tidiness. Surface velocity is a nonlinear function
  /// of flux, and a growing front is unstable to noise in it: a cell that
  /// samples high grows faster, protrudes, and then genuinely collects more.
  Result trace(size_t numRays, T sourceFlux, T sticking, T cosinePower = T(1),
               unsigned seed = 1, T weightCutoff = T(1e-4),
               int smoothingNeighbors = 1) const {
    return trace(numRays, sourceFlux, std::vector<T>(fill_->size(), sticking),
                 cosinePower, seed, weightCutoff, smoothingNeighbors);
  }

  /// The same, with the sticking resolved PER CELL.
  ///
  /// A selective mechanism adsorbs differently on different materials, and the
  /// re-emission has to follow: a species that sticks on the substrate and
  /// reflects off the mask reaches deep into a feature, and one that sticks
  /// everywhere does not. A single value for the whole surface gets transport
  /// inside a feature wrong even where the surface solve is right, and a
  /// blanket of one material cannot show it.
  Result trace(size_t numRays, T sourceFlux, const std::vector<T> &sticking,
               T cosinePower = T(1), unsigned seed = 1,
               T weightCutoff = T(1e-4), int smoothingNeighbors = 1) const {
    if (!prepared_)
      prepareTransport(); // build the BVH and caches before any ray flies
    const auto &dims = lattice_->dims();
    const T delta = lattice_->gridDelta();

    // The source spans the top of the lattice, looking down: ViennaRay's
    // SourceRandom (viennaray::BoxSource), positions uniform over the top
    // face, cos(theta) = r^(1/(power+1)) about the inward axis, sampled in 3D
    // and projected in 2D.
    const T sourceArea = tracer_.sourceArea();

    Result result;
    result.flux.assign(fill_->size(), T(0));
    result.raysTraced = numRays;

    const T rayRate = sourceFlux * sourceArea / static_cast<T>(numRays);

    std::vector<T> collected(fill_->size(), T(0));

    // Rays are independent, so they are traced in parallel, as ViennaRay
    // traces those of the level-set arm. A serial voxel arm would be slow,
    // and since it is compared against a parallel implementation, any
    // statement about cost would mean nothing.
    //
    // Each thread accumulates into its own buffer and they are summed at the
    // end: contention on a shared buffer would cost more than the tracing.
    // The rays go to the threads as they become free, each with its own
    // stream of the run's seed, its index as the stream (launchParticles, the
    // shared launcher of ViennaRay). A ray's path therefore does not depend on
    // the threads. The sums do, through the rays each thread took and the
    // order of the merge, so two runs of one seed agree to rounding.
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    std::vector<std::vector<T>> mine(static_cast<size_t>(threads));
    viennaray::launchParticles(
        static_cast<long long>(numRays), threads,
        static_cast<std::uint64_t>(seed), 64, true,
        [&](int thread) { mine[thread].assign(fill_->size(), T(0)); },
        [&](long long, int thread, RNG &rng) {
          std::array<T, D> origin{}, direction{};
          tracer_.sample(cosinePower, rng, origin, direction);

          T weight = rayRate;
          bool absorbed = false;
          auto hit = traceToSurface(origin, direction, rng);
          if (hit.hit())
            tracer_.fly(
                hit, origin, direction, rng, true, false, 64, nullptr, false,
                [&](const Hit &h, std::array<T, D> &o, std::array<T, D> &dir,
                    int bounce) {
                  absorbed = true;
                  // The FULL weight, not weight * sticking. What a surface
                  // receives is what arrives at it; whether it sticks is the
                  // rate law's business, and it applies the sticking itself.
                  // Depositing the absorbed part here instead would apply it
                  // twice. The sticking still governs how much of the ray
                  // survives to carry on.
                  deposit(mine[thread], h.index, weight);
                  weight *= (T(1) - sticking[h.cellId]);
                  if (weight <= rayRate * weightCutoff)
                    return Flight::Stop;

                  // Re-emit about the local normal, from OUTSIDE the
                  // interface.
                  //
                  // A fractional interface is two or three cells thick, so a
                  // ray nudged out by a fraction of a cell is still inside it
                  // and can interact again immediately, and where the
                  // sticking is small it keeps its full weight and deposits
                  // that full weight every time. On a binary geometry this
                  // cannot happen: the ray leaves the one solid cell and is
                  // gone. On a fractional one it would inflate the measured
                  // flux from an incident 1000 to 1600 over a few steps, and
                  // the growth rate with it.
                  //
                  // So the ray is placed past the last cell holding any
                  // material along its outward normal. Having left the
                  // surface, it restarts outside it. Three schemes, this one,
                  // a gate on reaching an empty cell and a distance epsilon,
                  // land within a few percent of one another, so the restart
                  // is NOT what separates this arm from the level-set one.
                  // This one is used because it costs the blanket least.
                  Vec3D<T> normal3{0, 0, 0};
                  for (int d = 0; d < D; ++d)
                    normal3[d] = h.normal[d];
                  const auto newDir =
                      viennaray::ReflectionDiffuse<T, D>(normal3, rng);
                  std::array<T, D> n{};
                  for (int d = 0; d < D; ++d)
                    n[d] = normal3[d];
                  restartClear(h, n, o);
                  for (int d = 0; d < D; ++d)
                    dir[d] = newDir[d];
                  // at most 1000 segments per ray
                  return bounce + 1 < 1000 ? Flight::Trace : Flight::Stop;
                },
                [](const Hit &h, std::array<T, D> &, std::array<T, D> &) {
                  return h.hit();
                });
          if (absorbed)
#pragma omp atomic
            ++result.raysAbsorbed;
        },
        [&](int thread) {
#pragma omp critical
          for (size_t c = 0; c < mine[thread].size(); ++c)
            collected[c] += mine[thread][c];
        });

    // Rates become flux densities by dividing out the area each cell shows.
    size_t sites = 1;
    for (int d = 0; d < D; ++d)
      sites *= static_cast<size_t>(dims[d]);
    std::array<int, D> idx{};
    for (size_t flat = 0; flat < sites; ++flat) {
      size_t rem = flat;
      for (int d = 0; d < D; ++d) {
        idx[d] = static_cast<int>(rem % static_cast<size_t>(dims[d]));
        rem /= static_cast<size_t>(dims[d]);
      }
      const int id = lattice_->cellId(idx);
      if (id < 0 || collected[id] == T(0))
        continue;
      // Same guard as the chemistry applies: a sliver of interface would
      // divide a small rate by a smaller area and report an impossible flux.
      T faceArea = 1;
      for (int d = 0; d < D - 1; ++d)
        faceArea *= delta;
      const T area = areaAt(idx);
      if (area > T(1e-2) * faceArea)
        result.flux[id] = collected[id] / area;
    }

    // A cell's own Youngs area and its own share of the deposits are two
    // DIFFERENT partitions of the same interface: the gradient spreads the
    // area over the band, while rays deposit where they happen to interact,
    // which for a collimated beam is deeper. Dividing them cell by cell
    // therefore reports a flux far from incident on the band's outer cells,
    // +12.6% on the solid-side cell of a flat wafer, which alone accounts for
    // the whole 1.6% blanket rate error. Both TOTALS are right, so the cure
    // is to divide totals: sum deposits and areas across the band along the
    // normal and give every cell in that patch the same density.
    bandNormalise(collected, result.flux);
    smooth(result.flux, smoothingNeighbors);
    return result;
  }

  /// flux = (deposits summed across the band) / (area summed across the
  /// band), walking the contiguous interface along the normal. Along the
  /// normal only: an isotropic window of the same reach would average across
  /// a sidewall and flatten real lateral structure.
  void bandNormalise(const std::vector<T> &collected,
                     std::vector<T> &flux) const {
    const T delta = lattice_->gridDelta();
    T faceArea = 1;
    for (int d = 0; d < D - 1; ++d)
      faceArea *= delta;
    const T minArea = T(1e-2) * faceArea;
    const auto &dims = lattice_->dims();
    size_t sites = 1;
    for (int d = 0; d < D; ++d)
      sites *= static_cast<size_t>(dims[d]);

    std::vector<T> patched = flux;
    std::array<int, D> idx{};
    for (size_t flat = 0; flat < sites; ++flat) {
      size_t rem = flat;
      for (int d = 0; d < D; ++d) {
        idx[d] = static_cast<int>(rem % static_cast<size_t>(dims[d]));
        rem /= static_cast<size_t>(dims[d]);
      }
      const int id = lattice_->cellId(idx);
      if (id < 0 || areaAt(idx) <= minArea)
        continue;

      // dominant axis of the interface normal: the direction the band is
      // thick in
      const auto g = areas_.fillGradient(*fill_, idx);
      int axis = 0;
      T best = std::abs(g[0]);
      for (int d = 1; d < D; ++d)
        if (std::abs(g[d]) > best) {
          best = std::abs(g[d]);
          axis = d;
        }
      if (best <= T(0))
        continue; // no usable normal: leave the cell as it is

      T sumC = collected[id], sumA = areaAt(idx);
      for (int sign = -1; sign <= 1; sign += 2)
        for (int step = 1; step <= kBandReach; ++step) {
          auto probe = idx;
          probe[axis] += sign * step;
          const int nid = lattice_->cellId(probe);
          if (nid < 0)
            break;
          const T a = areaAt(probe);
          if (a <= minArea || !sameFacet(id, nid))
            break; // left the band: stop rather than reach across a gap
          sumC += collected[nid];
          sumA += a;
        }
      if (sumA > T(0))
        patched[id] = sumC / sumA;
    }
    flux.swap(patched);
  }

  /// Area-weighted average of the flux over the interface neighbourhood.
  void smooth(std::vector<T> &flux, int rings) const {
    if (rings <= 0)
      return;
    const T delta = lattice_->gridDelta();
    T faceArea = 1;
    for (int d = 0; d < D - 1; ++d)
      faceArea *= delta;
    const T minArea = T(1e-2) * faceArea;

    const auto &dims = lattice_->dims();
    size_t sites = 1;
    for (int d = 0; d < D; ++d)
      sites *= static_cast<size_t>(dims[d]);
    const int width = 2 * rings + 1;
    int span = 1;
    for (int d = 0; d < D; ++d)
      span *= width;

    std::vector<T> smoothed = flux;
    std::array<int, D> idx{};
    for (size_t flat = 0; flat < sites; ++flat) {
      size_t rem = flat;
      for (int d = 0; d < D; ++d) {
        idx[d] = static_cast<int>(rem % static_cast<size_t>(dims[d]));
        rem /= static_cast<size_t>(dims[d]);
      }
      const int id = lattice_->cellId(idx);
      if (id < 0)
        continue;
      if (areaAt(idx) <= minArea)
        continue;

      T sum = 0, weight = 0;
      for (int s = 0; s < span; ++s) {
        std::array<int, D> probe = idx;
        int r = s;
        for (int d = 0; d < D; ++d) {
          probe[d] += r % width - rings;
          r /= width;
        }
        const int nid = lattice_->cellId(probe);
        if (nid < 0 || !sameFacet(id, nid))
          continue;   // averaging across a corner is the same leak again
        const T area = areaAt(probe);
        if (area <= minArea)
          continue;
        sum += flux[nid] * area;
        weight += area;
      }
      if (weight > T(0))
        smoothed[id] = sum / weight;
    }
    flux.swap(smoothed);
  }
};

} // namespace viennaps
