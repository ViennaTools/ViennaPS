// The same trench, with the same chemistry and the same etch time, is written
// out by all three surface representations so they can be laid over one
// another:
//
//   level set        an implicit surface, read as a mesh          -> .vtp
//   voxel            cells carrying a FILLING FRACTION in [0,1]   -> .vtu
//   binary-cell PMC  cells that are solid or gas, plus a STATE    -> .vtu
//
// The first two share ChemicalMechanism, so they run identical reaction rates
// and differ only in how the interface is represented and moved. The PMC
// carries the same network as discrete site states; its rate constants are the
// mechanism's, converted to per-site units by sigma0.
#include <sstream>
#include <cctype>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <models/psChemicalMechanismIO.hpp>
#include <models/psSurfaceChemistry.hpp>
#include <models/psVoxelChemistry.hpp>
#include <models/psVoxelPMC.hpp>
#include <psDomain.hpp>
#include <geometries/psMakeHole.hpp>
#include <geometries/psMakeTrench.hpp>
#include <process/psProcess.hpp>
#include "voxelSettings.hpp"

#include <csDenseCellSet.hpp>
#include <lsBooleanOperation.hpp>
#include <lsFromSurfaceMesh.hpp>
#include <lsMakeGeometry.hpp>
#include <lsToDiskMesh.hpp>
#include <lsToSurfaceMesh.hpp>
#include <lsVTKWriter.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <limits>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <string>

namespace ls = viennals; namespace cs = viennacs; namespace ps = viennaps;
// VC_DIM: the dimension, 2 unless the build sets it (target voxelCompareTrench3D
// sets 3). In 3D the trench runs along y over PMC_YEXT nm (default 4), with the same
// reflective sides as in x, so a 3D run of a long trench can be set against
// the 2D one.
#ifndef VC_DIM
#define VC_DIM 2
#endif
using T = double; constexpr int D = VC_DIM;
#ifndef VIENNAPS_MECHANISM_DIR
#define VIENNAPS_MECHANISM_DIR "."
#endif

static T DX = 1.0;                 // argv[3]: grid spacing
static T W = 40.0, MASKH = 30.0;   // PMC_W / PMC_MASK override, in nm
static T TARGET = 10.0;   // nm of blanket-equivalent etch; argv[1] overrides
static unsigned SEED = 7;  // argv[2]: PMC seed, for spread over seeds

// GEO_OUTLINE: a measured cross-section as the domain, made for the STI trenches of Guo et al. 2024.
// GEO_OUTLINE=<..._outline.csv> holds
// one period of the profile: x_nm, z_nm, ordered from left to right with the solid on the right of the
// direction of travel (as ViennaLS surface meshes), x from -P/2 to P/2 between the centres of two lines.
// GEO_LAYERS=<..._layers.csv> gives the materials as bands of height inside it (material, z_bottom_nm,
// z_top_nm, ...: bottom up, the last one, without z_top, up to the outline); without it, Si below z = 0
// and Mask above. The domain is P wide with mirrored sides; in 3D the outline is extruded along y over the
// slab (PMC_YEXT). GEO_MASK lists the materials made Mask, default "SiO2,Si3N4": the chemistries here
// treat every solid other than Mask as silicon; GEO_MASK=none keeps them. Neighbouring bands of one
// material share one level set. The cover of the cell set lies 4 nm above the top of the outline (unless
// PMC_MASK or PMC_TOP is given), its substrate 300 nm below its bottom (unless PMC_SUB is given).
static T OUTLINE_SUB = T(0);   // the default PMC_SUB of an outline domain, 0 for the built-in geometries

static ps::SmartPointer<ps::Domain<T, D>> outlineDomain(const char *path) {
  std::vector<std::array<T, 2>> pts;
  {
    std::ifstream in(path);
    std::string row;
    std::getline(in, row);                   // x_nm,z_nm
    while (std::getline(in, row)) {
      double x, z;
      if (std::sscanf(row.c_str(), "%lf,%lf", &x, &z) == 2)
        pts.push_back({T(x), T(z)});
    }
  }
  if (pts.size() < 2) {
    std::cerr << "GEO_OUTLINE: no points in " << path << std::endl;
    std::exit(2);
  }
  const T ext = pts.back()[0] - pts.front()[0];
  T zmin = pts[0][1], zmax = pts[0][1];
  for (const auto &p : pts) { zmin = std::min(zmin, p[1]); zmax = std::max(zmax, p[1]); }
  // the open ends 1 nm past the mirrored sides, as for GEO_FROM
  pts.insert(pts.begin(), std::array<T, 2>{pts.front()[0] - T(1), pts.front()[1]});
  pts.push_back(std::array<T, 2>{pts.back()[0] + T(1), pts.back()[1]});
  T extY = T(4);
  if (const char *e = std::getenv("PMC_YEXT")) extY = std::atof(e);
  auto dom = ps::SmartPointer<ps::Domain<T, D>>::New(DX, ext, extY);
  auto mesh = ls::SmartPointer<ls::Mesh<T>>::New();
  if constexpr (D == 2) {
    for (const auto &p : pts) mesh->insertNextNode(ls::Vec3D<T>{p[0], p[1], T(0)});
    for (unsigned i = 0; i + 1 < pts.size(); ++i) mesh->insertNextLine({i, i + 1});
  } else {
    // the outline extruded along y, 1 nm past the slab on both sides; (a0, b0, b1) and (a0, b1, a1) give
    // the normal (-dz, 0, dx), out of the solid as the 2D line normal
    const T ya = -extY / 2 - T(1), yb = extY / 2 + T(1);
    for (const auto &p : pts) {
      mesh->insertNextNode(ls::Vec3D<T>{p[0], ya, p[1]});
      mesh->insertNextNode(ls::Vec3D<T>{p[0], yb, p[1]});
    }
    for (unsigned i = 0; i + 1 < pts.size(); ++i) {
      const unsigned a0 = 2 * i, a1 = 2 * i + 1, b0 = 2 * i + 2, b1 = 2 * i + 3;
      mesh->insertNextTriangle({a0, b0, b1});
      mesh->insertNextTriangle({a0, b1, a1});
    }
  }
  auto outer = ls::SmartPointer<ls::Domain<T, D>>::New(dom->getGrid());
  ls::FromSurfaceMesh<T, D>(outer, mesh).apply();
  // the layers
  struct Layer { std::string name; T ztop; bool top; };
  std::vector<Layer> layers;
  if (const char *e = std::getenv("GEO_LAYERS")) {
    std::ifstream in(e);
    std::string row;
    std::getline(in, row);                   // material,z_bottom_nm,z_top_nm,source
    while (std::getline(in, row)) {
      std::stringstream ss(row);
      std::string mat, zb, zt;
      std::getline(ss, mat, ',');
      std::getline(ss, zb, ',');
      std::getline(ss, zt, ',');
      if (mat.empty()) continue;
      layers.push_back({mat, zt.empty() ? T(0) : T(std::atof(zt.c_str())), zt.empty()});
    }
  } else {
    layers = {{"Si", T(0), false}, {"Mask", T(0), true}};
  }
  if (layers.empty()) {
    std::cerr << "GEO_LAYERS: no layers" << std::endl;
    std::exit(2);
  }
  layers.back().top = true;                  // the last band always reaches the outline
  std::set<std::string> inert = {"SiO2", "Si3N4"};
  if (const char *e = std::getenv("GEO_MASK")) {
    inert.clear();
    std::stringstream ss(e);
    std::string m;
    while (std::getline(ss, m, ','))
      if (!m.empty() && m != "none") inert.insert(m);
  }
  auto material = [&](const std::string &n) -> ps::Material {
    if (inert.count(n)) return ps::Material::Mask;
    if (n == "Si") return ps::Material::Si;
    if (n == "SiO2") return ps::Material::SiO2;
    if (n == "Si3N4") return ps::Material::Si3N4;
    if (n == "Mask") return ps::Material::Mask;
    std::cerr << "GEO_LAYERS: unknown material " << n << std::endl;
    std::exit(2);
  };
  std::vector<std::pair<ps::Material, Layer>> runs;
  std::vector<std::string> names;            // the bands in each run, for the log
  for (const auto &L : layers) {
    const auto m = material(L.name);
    if (!runs.empty() && runs.back().first == m) {
      runs.back().second = L;                // the run now reaches this band's top
      names.back() += "+" + L.name;
    } else {
      runs.push_back({m, L});
      names.push_back(L.name);
    }
  }
  std::cout << "  [geometry from the outline " << path << ": " << pts.size() - 2 << " points, "
            << ext << " nm wide, z " << zmin << " to " << zmax << " nm; level sets:";
  for (size_t r = 0; r < runs.size(); ++r) {
    const auto &[m, L] = runs[r];
    if (L.top) {
      dom->insertNextLevelSetAsMaterial(outer, m);
      std::cout << " material " << (int)m << " (" << names[r] << ") to the outline";
    } else {
      auto band = ls::SmartPointer<ls::Domain<T, D>>::New(dom->getGrid());
      T o[D] = {}, n[D] = {};
      o[D - 1] = L.ztop;
      n[D - 1] = T(1);
      ls::MakeGeometry<T, D>(band, ls::SmartPointer<ls::Plane<T, D>>::New(o, n)).apply();
      ls::BooleanOperation<T, D>(band, outer, ls::BooleanOperationEnum::INTERSECT).apply();
      dom->insertNextLevelSetAsMaterial(band, m);
      std::cout << " material " << (int)m << " (" << names[r] << ") to z = " << L.ztop << ",";
    }
  }
  std::cout << " (ids of ps::Material)]\n";
  if (!std::getenv("PMC_MASK")) MASKH = zmax;
  OUTLINE_SUB = zmin - T(300);
  return dom;
}

static ps::SmartPointer<ps::Domain<T, D>> makeDomain() {
  if (const char *e = std::getenv("GEO_OUTLINE"))
    return outlineDomain(e);
  // PMC_EXTENT: the lateral size of the domain, default 4x the opening. The
  // sides are mirrored, so a narrower extent is a denser array of features
  // rather than an isolated one.
  T ext = T(4) * W;
  if (const char *e = std::getenv("PMC_EXTENT")) ext = std::atof(e);
  // PMC_HOLE=1 (3D only): a cylindrical hole of diameter PMC_W
  // through the mask, on the z axis, in place of the trench. The domain is then
  // square (PMC_EXTENT in x and y unless PMC_YEXT is set), and with the
  // mirrored sides it is a square array of holes. An extent of 2n cells less a
  // fraction of a cell puts the axis on a cell corner with n cells on each side.
  const bool hole = D == 3 && std::getenv("PMC_HOLE") != nullptr;
  // the length along the trench, used in 3D only (2D ignores the y extent)
  T extY = D == 3 ? (hole ? ext : T(4)) : ext;
  if (const char *e = std::getenv("PMC_YEXT"); e && D == 3) extY = std::atof(e);
  auto dom = ps::SmartPointer<ps::Domain<T, D>>::New(DX, ext, extY);
  // PRETRENCH carves a perfect trench of the given depth, with vertical walls,
  // in both arms, because the cells are built from these same level sets.
  // With the surface then frozen, the two arms are compared on identical,
  // static, exactly vertical geometry, so any difference in ion flux or
  // incidence angle comes from transport alone, without evolved roughness,
  // coverage history or exposure-time confound.
  T depth = T(0);
  if (const char *e = std::getenv("PRETRENCH")) depth = std::atof(e);
  // PRETAPER tilts the wall by a known angle. The true outward normal then
  // makes that angle with the horizontal, so |n_z| = sin(taper) is an exact
  // expectation for whatever normal the PMC's estimator reports. This
  // stresses the staircase in a way an axis-aligned wall never does.
  T taper = T(0);
  if (const char *e = std::getenv("PRETAPER")) taper = std::atof(e);
  if (hole) {
    ps::MakeHole<T, D>(dom, W / 2, depth, taper, MASKH, T(0),
                       ps::HoleShape::FULL, ps::Material::Si,
                       ps::Material::Mask).apply();
    std::cout << "  [geometry: cylindrical hole, diameter " << W << " nm, domain "
              << ext << " x " << extY << " nm]\n";
  } else
    ps::MakeTrench<T, D>(dom, W, depth, taper, MASKH, T(0), false,
                         ps::Material::Si, ps::Material::Mask).apply();
  // GEO_FROM=<cmp_ls_snap_*.csv>: replace the trench by a surface written by
  // an earlier run, so that both methods start from the same evolved
  // geometry. The file holds the outer surface of silicon and mask together,
  // which becomes the top level set; the mask level set keeps the part of
  // MakeTrench's mask inside it. W, PMC_MASK and PMC_EXTENT must be those of
  // the run that wrote the file. The segments are read from the .csv, in the
  // order and orientation ToSurfaceMesh gave them; VTK does not read back the
  // .vtp of the same surface.
  // The written surface is an open chain whose two ends lie just outside the
  // reflective side boundaries (x = +-20.04 nm for PMC_EXTENT = 40). Read as
  // it is, FromSurfaceMesh leaves the level set defective at those boundaries,
  // and the first RK2 stage then fails in Expand with point data read out of
  // range. Only the level set is affected, the cell set runs as usual. Each
  // open end within 0.5 nm of a side boundary is therefore extended outward
  // by 1 nm along x, keeping the orientation of the chain.
  if (const char *e = std::getenv("GEO_FROM")) {
    auto mesh = ls::SmartPointer<ls::Mesh<T>>::New();
    std::ifstream in(e);
    std::string row;
    std::getline(in, row);                   // x0,y0,x1,y1
    std::vector<std::array<T, 4>> seg;
    while (std::getline(in, row)) {
      std::array<T, 4> s{};
      if (std::sscanf(row.c_str(), "%lf,%lf,%lf,%lf", &s[0], &s[1], &s[2], &s[3]) != 4)
        continue;
      seg.push_back(s);
    }
    std::map<std::pair<long, long>, int> ends;
    auto key = [](T x, T y) { return std::make_pair(std::lround(x * 1e4), std::lround(y * 1e4)); };
    for (const auto &s : seg) { ++ends[key(s[0], s[1])]; ++ends[key(s[2], s[3])]; }
    const T half = ext / 2;
    std::vector<std::array<T, 4>> extra;
    for (const auto &s : seg) {
      if (ends[key(s[0], s[1])] == 1 && std::abs(s[0]) > half - T(0.5))
        extra.push_back({s[0] + (s[0] > 0 ? T(1) : T(-1)), s[1], s[0], s[1]});
      if (ends[key(s[2], s[3])] == 1 && std::abs(s[2]) > half - T(0.5))
        extra.push_back({s[2], s[3], s[2] + (s[2] > 0 ? T(1) : T(-1)), s[3]});
    }
    seg.insert(seg.end(), extra.begin(), extra.end());
    for (const auto &s : seg) {
      const unsigned i = mesh->insertNextNode(ls::Vec3D<T>{s[0], s[1], T(0)});
      mesh->insertNextLine({i, mesh->insertNextNode(ls::Vec3D<T>{s[2], s[3], T(0)})});
    }
    if (!extra.empty())
      std::cout << "  [geometry: " << extra.size()
                << " open ends extended by 1 nm past the side boundaries]\n";
    if (mesh->lines.empty()) {
      std::cerr << "GEO_FROM: no segments in " << e << std::endl;
      std::exit(2);
    }
    auto outer = ls::SmartPointer<ls::Domain<T, D>>::New(dom->getGrid());
    ls::FromSurfaceMesh<T, D>(outer, mesh).apply();
    const auto &lss = dom->getLevelSets();   // mask, then silicon and mask
    ls::BooleanOperation<T, D>(lss.front(), outer,
                               ls::BooleanOperationEnum::INTERSECT).apply();
    lss.back()->deepCopy(outer);
    std::cout << "  [geometry from " << e << ": " << mesh->lines.size()
              << " segments]\n";
  }
  return dom;
}

// cells from the level sets, with a deep plane closing the bottom so the
// substrate is a finite slab rather than a half space
static ps::SmartPointer<cs::DenseCellSet<T, D>>
makeCells(ps::SmartPointer<ps::Domain<T, D>> dom) {
  auto top = dom->getLevelSets().back();
  auto deep = ls::SmartPointer<ls::Domain<T, D>>::New(top->getGrid());
  // PMC_SUB: how deep the substrate goes. A long etch runs out of silicon at
  // the default -36 nm.
  T sub = T(-36);
  if (OUTLINE_SUB != T(0)) sub = OUTLINE_SUB;   // an outline domain: 300 nm below its bottom
  if (const char *e = std::getenv("PMC_SUB")) sub = std::atof(e);
  { T o[D] = {}, n[D] = {}; o[D - 1] = sub; n[D - 1] = T(1);
    ls::MakeGeometry<T, D>(deep,
        ls::SmartPointer<ls::Plane<T, D>>::New(o, n)).apply(); }
  std::vector<ls::SmartPointer<ls::Domain<T, D>>> lss{deep};
  auto mm = ls::SmartPointer<ls::MaterialMap>::New();
  mm->insertNextMaterial((int)ps::Material::Si);
  for (size_t l = 0; l < dom->getLevelSets().size(); ++l) {
    lss.push_back(dom->getLevelSets()[l]);
    mm->insertNextMaterial((int)dom->getMaterialMap()->getMaterialAtIdx(l));
  }
  // PMC_TOP: the height z of the cover of the cell set, in nm, where the
  // particles start; default 4 nm above the top of the mask. Without a mask
  // that leaves 4 nm above the field, too little for a deposited film of 4 nm.
  T cover = MASKH + T(4);
  if (const char *e = std::getenv("PMC_TOP")) {
    cover = std::atof(e);
    std::cout << "  [cover of the cell set at z = " << cover << " nm]\n";
  }
  auto cs_ = ps::SmartPointer<cs::DenseCellSet<T, D>>::New();
  cs_->setCellSetPosition(true);
  cs_->setCoverMaterial((int)ps::Material::GAS);
  cs_->fromLevelSets(lss, mm, cover);
  return cs_;
}

/// Writes the surface as .vtp and as plain segments (.csv); returns the
/// lowest point of the surface, the trench floor once one has formed.
static T writeSurface(ps::SmartPointer<ps::Domain<T, D>> dom,
                      const std::string &name) {
  auto mesh = ps::SmartPointer<ls::Mesh<T>>::New();
  // Mesh a COPY: ToSurfaceMesh expands a level set narrower than two layers in
  // place, and between advection steps the live one is one layer wide, so
  // meshing it directly would change the domain the next step advects.
  auto lsCopy = ps::SmartPointer<ls::Domain<T, D>>::New(dom->getLevelSets().back());
  ls::ToSurfaceMesh<T, D>(lsCopy, mesh).apply();
  ls::VTKWriter<T>(mesh, name).apply();
  // and the same line segments as plain text: the .vtp is polydata, which the
  // usual python readers do not take, and this is what gets plotted
  const std::string csv = name.substr(0, name.rfind('.')) + ".csv";
  std::ofstream f(csv);
  const auto &nodes = mesh->getNodes();
  if constexpr (D == 2) {
    f << "x0,y0,x1,y1\n";
    for (const auto &l : mesh->template getElements<2>())
      f << nodes[l[0]][0] << ',' << nodes[l[0]][1] << ',' << nodes[l[1]][0] << ','
        << nodes[l[1]][1] << '\n';
  } else {
    // 3D: the triangles, three corners per row
    f << "x0,y0,z0,x1,y1,z1,x2,y2,z2\n";
    for (const auto &t : mesh->template getElements<3>()) {
      for (int k = 0; k < 3; ++k)
        f << nodes[t[k]][0] << ',' << nodes[t[k]][1] << ',' << nodes[t[k]][2]
          << (k < 2 ? ',' : '\n');
    }
  }
  std::cout << "    wrote " << name << " and " << csv << "\n";
  T lowest = std::numeric_limits<T>::max();
  for (const auto &n : nodes) lowest = std::min(lowest, n[D - 1]);
  return lowest;
}

/// LS_STOPDEPTH: the depth of the surface at x = 0 below z = 0 (the floor at the trench centre of an
/// outline domain), from a mesh of a copy of the top level set; -inf without a crossing and in 3D.
static T centreDepth(ps::SmartPointer<ps::Domain<T, D>> dom) {
  if constexpr (D != 2) {
    return -std::numeric_limits<T>::infinity();
  } else {
    auto mesh = ps::SmartPointer<ls::Mesh<T>>::New();
    auto lsCopy = ps::SmartPointer<ls::Domain<T, D>>::New(dom->getLevelSets().back());
    ls::ToSurfaceMesh<T, D>(lsCopy, mesh).apply();
    const auto &nodes = mesh->getNodes();
    T low = std::numeric_limits<T>::infinity();
    for (const auto &l : mesh->template getElements<2>()) {
      const auto &a = nodes[l[0]], &b = nodes[l[1]];
      if ((a[0] - T(0)) * (b[0] - T(0)) > T(0) || a[0] == b[0]) continue;
      low = std::min(low, a[1] + (T(0) - a[0]) / (b[0] - a[0]) * (b[1] - a[1]));
    }
    return -low;
  }
}

/// SNAP_NM: the level-set surface every SNAP_NM nm of blanket-equivalent etch,
/// written from inside the one Process so the transient coverages carry on
/// undisturbed (a chain of shorter Processes would restart them). The cell set
/// writes its cells at the same marks. One run then gives the floor depth
/// against time and the sidewall as the feature deepens.
/// LS_STOPDEPTH=<nm> (2D): end the process once the floor at x = 0 lies <nm> below z = 0, so that a
/// run is compared at a measured depth (as in an STI calibration, where the etch time is unknown);
/// cmp_ls_final is then that surface.
class SnapshotCallback : public ps::AdvectionCallback<T, D> {
  T every_, next_, nm_;
  int k_ = 0;
  /// With LS_FLUXDUMP, the level set's flux and coverage fields at every
  /// snapshot too (cmp_ls_flux_snap_<nm>.csv, the format of cmp_ls_flux.csv).
  /// A plain pointer: the model owns this callback.
  ps::SurfaceChemistry<T, D> *model_ = nullptr;
  T stopDepth_ = T(0);

public:
  SnapshotCallback(T everySeconds, T everyNm,
                   ps::SurfaceChemistry<T, D> *model = nullptr, T stopDepth = T(0))
      : every_(everySeconds), next_(everySeconds), nm_(everyNm), model_(model),
        stopDepth_(stopDepth) {}
  bool applyPostAdvect(const T processTime) override {
    if (stopDepth_ > T(0)) {
      const T d = centreDepth(this->domain);
      if (d >= stopDepth_) {
        std::cout << "    stopped at centre depth " << d << " nm, t = " << processTime << " s"
                  << std::endl;
        return false;
      }
    }
    while (every_ > T(0) && processTime >= next_ * (1 - T(1e-9))) {
      ++k_;
      char tag[32];
      std::snprintf(tag, sizeof tag, std::fmod(nm_, T(1)) == T(0) ? "%04.0f" : "%06.1f", k_ * nm_);
      const T low = writeSurface(this->domain, std::string("cmp_ls_snap_") + tag + ".vtp");
      std::cout << "    level-set snapshot " << tag << " nm at t = " << processTime
                << " s, lowest point z = " << low << " nm" << std::endl;
      if (model_ && std::getenv("LS_FLUXDUMP")) {
        const auto labels = model_->fluxFieldLabels();
        const auto fields = model_->fluxFieldLabels().empty()
                                ? std::vector<std::vector<T>>{}
                                : model_->fluxFields();
        const auto pts = model_->fluxFieldCoords();
        if (!fields.empty() && pts.size() == fields[0].size()) {
          std::ofstream ff(std::string("cmp_ls_flux_snap_") + tag + ".csv");
          ff << (D == 3 ? "x,y,z" : "x,z");
          for (const auto &l : labels) ff << ',' << l;
          ff << "\n";
          for (size_t i = 0; i < pts.size(); ++i) {
            ff << pts[i][0] << ',' << pts[i][1];
            if (D == 3) ff << ',' << pts[i][2];
            for (size_t g = 0; g < fields.size(); ++g) ff << ',' << fields[g][i];
            ff << "\n";
          }
        }
      }
      next_ += every_;
    }
    return true;
  }
};

// PMC_MECH=1: the cell set takes its chemistry from the level set's own
// mechanism (MECH_FILE), as the tables of VoxelPMC::setMechanism
// (VoxelPMC::mechanismTablesOf), so that both methods read the same chemistry
// data files. Gas radii for the transport come from
// PMC_RADII="Cl:0.175,O:0.152,..." in nm, by gas name; a gas not listed
// traces with the particle size.
static std::map<std::string, T> pmcRadii() {
  std::map<std::string, T> radii;
  if (const char *e = std::getenv("PMC_RADII")) {
    std::stringstream ss(e);
    std::string item;
    while (std::getline(ss, item, ',')) {
      const auto c = item.find(':');
      if (c != std::string::npos)
        radii[item.substr(0, c)] = T(std::atof(item.substr(c + 1).c_str()));
    }
  }
  return radii;
}

int main(int argc, char **argv) {
  // Level-set defaults: the ion's incidence angle and reflection from the
  // surface normals averaged over 6 grid spacings (LS_IONNORM), and surface
  // diffusion of the oxide coverage SiO with D = 10 nm^2/s (LS_COVDIFF).
  // Together they keep the deep-trench wall free of the grid-scale zigzag down
  // to 560 nm and leave the shallow profiles unchanged. LS_IONNORM=0 and
  // LS_COVDIFF=none switch them off.
  setenv("LS_IONNORM", "6", 0);
  setenv("LS_COVDIFF", "SiO:10", 0);
  if (argc > 1)
    TARGET = std::atof(argv[1]);
  if (argc > 2)
    SEED = (unsigned)std::atoi(argv[2]);
  if (argc > 3)
    DX = std::atof(argv[3]);
  if (const char *e = std::getenv("PMC_W")) W = std::atof(e);
  if (const char *e = std::getenv("PMC_MASK")) MASKH = std::atof(e);
  const bool pmcOnly = argc > 4;
  ps::Logger::setLogLevel(std::getenv("LS_FLUX") ? ps::LogLevel::INTERMEDIATE
                                                 : ps::LogLevel::ERROR);
  ps::units::Length::setUnit("nm");
  ps::units::Time::setUnit("s");
  const char *mechEnv = std::getenv("MECH_FILE");
  auto mech = ps::readChemicalMechanism<T>(
      mechEnv ? std::string(mechEnv)
              : std::string(VIENNAPS_MECHANISM_DIR) + "/sf6o2.mechanism.json");

  // NO_ION: drop the ion channel from the mechanism, so every arm runs the
  // purely spontaneous etch. The rate is recomputed from it, so the etch
  // time follows automatically.
  // NO_O2 drops the oxygen too: with no ions to clear it the surface simply
  // passivates, so the spontaneous case is F + Si -> SiF4 alone.
  if (std::getenv("NO_ION"))
    for (auto &g : mech.gas)
      if (g.isIonChannel)
        g.sourceFlux = T(0);
  if (std::getenv("NO_O2"))
    for (auto &g : mech.gas)
      if (g.label == "O_flux")
        g.sourceFlux = T(0);
  // NO_F: drop fluorine entirely. NO_IE: drop the ion-ENHANCED yield channels
  // and keep physical sputtering, whose angular form is the other branch.
  if (std::getenv("NO_F"))
    for (auto &g : mech.gas)
      if (g.label == "F_flux")
        g.sourceFlux = T(0);
  if (std::getenv("NO_IE"))
    for (auto &y : mech.ionYields)
      if (y.enhanced) {
        y.A = T(0);
        y.materialA = ps::MaterialValueMap<T>::fromDefault(T(0));
      }
  vsettings::applyMechanismSettings(mech);

  // NOREFL_BOTH: switch ion reflection off in EVERY arm, so what reaches a
  // surface is only what came straight from the source. The level set reflects
  // through thetaRMin (sticking = 1 - sat((theta-thetaRMin)/(thetaRMax-thetaRMin)));
  // pushing thetaRMin to 90 deg means an ion always sticks.
  if (std::getenv("NOREFL_BOTH")) {
    mech.ionSource.thetaRMin = T(90);
    mech.ionSource.thetaRMax = T(90);
    std::cout << "  [ion reflection OFF in every arm]\n";
  }
  // blanket-equivalent etch time, from the mechanism's own steady state
  const auto gam = mech.sourceFluxes(ps::Material::Si);
  const auto kc = mech.rateConstantsFor(ps::Material::Si);
  std::vector<T> th(mech.coverageNames.size(), T(0));
  mech.solveCoverages(gam, kc, th);
  // THE SUBSTRATE'S blanket rate. With a film solid in the mechanism (a step
  // that deposits), growthRate sums the film's own deposition and sputtering
  // in as if they moved the silicon. For the STI mechanism with a passivating
  // film it returns 6.32 nm/s where the silicon etches at 2.865 nm/s. On a
  // blanket the film forms only where its net rate builds it (the level set's
  // net-film rule), so the rate is the substrate's steps plus max(film net, 0).
  int filmSolidER = -1;
  // a film of its own only when the mechanism has more than one solid; a
  // deposit of the only solid (redeposition of the substrate) is part of its
  // net rate
  if (mech.solids.size() > 1)
    for (const auto &r : mech.reactions)
      if (r.solidAtoms > T(0)) filmSolidER = r.solidIndex;
  // The deposit covers phi = min(1, D/S) of the blanket (D its deposition, S
  // its sputtering at full cover), and the substrate etches on the rest; the
  // level set's film branch in psSurfaceChemistry.hpp does the same.
  T erBulk = 0, erFilm = 0, erDep = 0, erSput = 0;
  {
    const auto fr = mech.freeFractions(th);
    for (size_t j = 0; j < mech.reactions.size(); ++j) {
      const auto &r = mech.reactions[j];
      if (r.solidAtoms == T(0)) continue;
      const T v = r.solidAtoms * mech.rate(r, kc[j], gam, th, fr) /
                  mech.densityOf(r.solidIndex, ps::Material::Si);
      if (r.solidIndex == filmSolidER) {
        erFilm += v;
        (v > T(0) ? erDep : erSput) += std::abs(v);
      } else
        erBulk += v;
    }
  }
  const T phiER = erSput > T(0) ? std::min(T(1), erDep / erSput) : (erDep > T(0) ? T(1) : T(0));
  const T ER = filmSolidER < 0 ? std::abs(mech.growthRate(gam, kc, th, ps::Material::Si))
                               : std::abs((1 - phiER) * erBulk + std::max(erFilm, T(0)));
  if (filmSolidER >= 0)
    std::cout << "  [blanket rate of the substrate " << erBulk << " nm/s on its uncovered "
              << 1 - phiER << " (the deposit covers D/S = " << phiER << "); the film's own net "
              << erFilm << " nm/s " << (erFilm > T(0) ? "added" : "(it does not grow)") << "]\n";
  // FORCE_TIME: set the process time directly, in seconds. It is needed for
  // probes where every removal channel is switched off, because the blanket
  // rate is then zero and TARGET/ER is meaningless.
  const T time = std::getenv("FORCE_TIME") ? T(std::atof(std::getenv("FORCE_TIME")))
                                           : TARGET / ER;
  std::cout << std::fixed << std::setprecision(4)
            << "trench W=" << W << " mask=" << MASKH << " dx=" << DX
            << ",  blanket ER " << ER << " nm/s,  t = " << time << " s ("
            << TARGET << " nm blanket-equivalent)\n\n";
  // SNAP_NM: profiles every SNAP_NM nm of blanket-equivalent etch in both arms
  const T snapNm = std::getenv("SNAP_NM") ? T(std::atof(std::getenv("SNAP_NM"))) : T(0);
  const T snapEvery = (snapNm > T(0) && ER > T(0)) ? snapNm / ER : T(0);
  if (snapEvery > T(0))
    std::cout << "  [snapshots every " << snapNm << " nm blanket-equivalent, "
              << snapEvery << " s]\n";

  // ------------------------------------------------------------- level set
  if (!pmcOnly) {
    auto dom = makeDomain();
    // LS_FILM=<material>: a film layer of that material on top of the domain, of zero
    // thickness at the start, for a mechanism that deposits a second solid (the passivating film of the
    // STI model, on Polymer). Deposition grows this layer;
    // where the surface recedes it is etched first, and the material at a point is that of the lowest
    // layer at the surface, so a point without film runs the chemistry of the material beneath.
    if (const char *e = std::getenv("LS_FILM")) {
      dom->duplicateTopLevelSet(std::string(e));
      std::cout << "  [level set: film layer " << e << " on top (LS_FILM)]\n";
    }
    writeSurface(dom, "cmp_ls_initial.vtp");
    auto model = ps::SmartPointer<ps::SurfaceChemistry<T, D>>::New(mech);
    // Transient coverages are the DEFAULT for this SF6/O2 benchmark: the
    // quasi-steady-state assumption fails on the sidewall, where a removed
    // fluorinated cell exposes bare Si that can etch before oxygen re-covers
    // it. Measured at 20 nm: flare 0.098 -> 0.676 nm, closing the gap to the
    // PMC from 15x to 2.2x, at no extra cost (167.6 s vs 166.4 s) and with no
    // change on a blanket, where the QSSA is valid (-4.9511 vs -4.9478).
    // It is NOT the global default for SurfaceChemistry and is set here only.
    // LS_STEADY=1 selects the steady-state solve for comparison.
    if (std::getenv("LS_RENEWAL")) {
      model->setSurfaceRenewal(true);
      std::cout << "  [level set: SURFACE RENEWAL sink enabled]\n";
    }
    if (!std::getenv("LS_STEADY")) {
      model->setTransientCoverages(true);
      std::cout << "  [level set: TRANSIENT coverages (LS_STEADY=1 to disable)]\n";
    }
    ps::Process<T, D> proc(dom, model, time);
    if (!vsettings::applyLevelSetSettings(proc))
      return 2;
    const T stopDepth =
        std::getenv("LS_STOPDEPTH") ? T(std::atof(std::getenv("LS_STOPDEPTH"))) : T(0);
    if (snapEvery > T(0) || stopDepth > T(0))
      model->setAdvectionCallback(ps::SmartPointer<SnapshotCallback>::New(
          snapEvery, snapNm, model.get(), stopDepth));
    std::cout << "level set:\n";
    const auto lsStart = std::chrono::steady_clock::now();
    proc.apply();
    std::cout << "    level set took "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - lsStart).count()
              << " s wall clock" << std::endl;
    writeSurface(dom, "cmp_ls_final.vtp");
    // The continuum's OWN per-channel removal split, integrated over its
    // surface and the process time. The PMC prints "cells removed by channel";
    // the blanket split printed elsewhere is NOT comparable to a trench, since
    // the walls are ion-shadowed, so this is the like-for-like number.
    {
      const auto rem = model->removedByChannel();
      double tot = 0;
      for (double v : rem) tot += v;
      if (tot > 0) {
        std::cout << "    LS removal by channel (trench-integrated): ";
        for (size_t j = 0; j < rem.size(); ++j)
          if (rem[j] > 0)
            std::cout << mech.reactions[j].equation << " "
                      << std::fixed << std::setprecision(1)
                      << 100.0 * rem[j] / tot << " %   ";
        std::cout << "\n";
      }
    }
    // The continuum's flux field is exported along the feature, point by
    // point, so it can be set against the PMC's per-cell arrival tallies on
    // identical frozen geometry. This is transport alone, without coverage,
    // yield, removal placement or the ion-count noise an etch comparison
    // carries.
    {
      const auto labels = model->fluxFieldLabels();
      const auto fields = model->fluxFields();
      if (!labels.empty() && !fields.empty()) {
        // coordinates come from the SAME snapshot as the flux, taken inside
        // calculateVelocities; rebuilding a disk mesh here samples the surface
        // after it has advected and does not even match in count
        const auto pts = model->fluxFieldCoords();
        if (pts.size() != fields[0].size()) {
          std::cout << "    flux export SKIPPED: " << pts.size()
                    << " snapshot points vs " << fields[0].size()
                    << " flux values -- orderings do not correspond\n";
        } else {
          std::ofstream ff("cmp_ls_flux.csv");
          ff << (D == 3 ? "x,y,z" : "x,z");
          for (const auto &l : labels)
            ff << ',' << l;
          ff << "\n";
          for (size_t i = 0; i < pts.size(); ++i) {
            ff << pts[i][0] << ',' << pts[i][1];
            if (D == 3) ff << ',' << pts[i][2];
            for (size_t g = 0; g < fields.size(); ++g)
              ff << ',' << fields[g][i];
            ff << "\n";
          }
          std::cout << "    wrote cmp_ls_flux.csv (" << pts.size()
                    << " points, " << labels.size() << " species:";
          for (const auto &l : labels)
            std::cout << ' ' << l;
          std::cout << ")\n";
        }
      }
    }
  }

  // --------------------------------------------------- filling-fraction voxel
  // LS_ONLY runs the level set and nothing else. A time-step or coverage
  // study varies only that arm, and the other two are the expensive ones.
  const bool lsOnly = std::getenv("LS_ONLY") != nullptr;
  // OFF by default: the level set against the cell set does not use this
  // arm, and it costs about 40 % of every run. FF_ARM=1 runs it.
  if (!pmcOnly && !lsOnly && std::getenv("FF_ARM")) {
    auto cells = makeCells(makeDomain());
    cs::LatticeMap<T, D> lat(*cells);
    const auto &mid = *cells->getScalarData("Material");
    std::vector<T> fill(cells->getNumberOfCells(), T(0));
    std::vector<int> material(cells->getNumberOfCells());
    for (size_t c = 0; c < fill.size(); ++c) {
      material[c] = (int)mid[c];
      fill[c] = material[c] == (int)ps::Material::GAS ? T(0) : T(1);
    }
    cells->addScalarData("State", 0.);
    cells->addScalarData("Nz", -1.);      // estimator normal, for validation   // before any reference is taken
    ps::VoxelChemistry<T, D> vox(mech, lat, fill, material);
    vox.setRaysPerCell(400);
    vox.setTraversalEngine(viennaray::TraversalEngine::EmbreeBVH);
    // VOX_SPREAD: how a cell's surplus fill is handed on, with 0 along the
    // dominant axis, 1 over the outward faces and 2 over the faces and the
    // diagonal. It is a deposition fix, and this setting is here to check
    // that it changes nothing under an etch.
    if (const char *e = std::getenv("VOX_SPREAD"))
      vox.setSurplusSpreading(std::atoi(e));
    if (const char *e = std::getenv("VOX_NGATE"))
      vox.setFacetGate(std::atof(e));
    auto cov = vox.makeCoverages();
    vox.initialiseCoverages(cov, 1000u, 100, T(1e-6));
    auto dump = [&](const std::string &name) {
      auto &ff = *cells->getFillingFractions();
      auto &mmv = *cells->getScalarData("Material");
      auto &state = *cells->getScalarData("State");
      for (size_t c = 0; c < fill.size(); ++c) {
        ff[c] = fill[c];
        // the true material, so the writer can drop the gas by itself. An
        // emptied cell becomes gas; a partly filled one is still silicon,
        // and its detail lives in FillingFraction.
        mmv[c] = fill[c] <= T(1e-6) ? T((int)ps::Material::GAS)
                                    : T(material[c]);
        // same colour key as the PMC, minus the chemistry it does not have
        state[c] = material[c] == (int)ps::Material::Mask ? T(3) : T(0);
      }
      cells->writeVTU(name);
      std::cout << "    wrote " << name << "\n";
    };
    std::cout << "filling-fraction voxel:\n";
    dump("cmp_voxel_initial.vtu");
    const int steps = 200;
    for (int s = 0; s < steps; ++s) vox.step(time / steps, cov, 100003u + s);
    dump("cmp_voxel_final.vtu");
  }

  // ------------------------------------------------------- binary-cell PMC
  // The cell set in its working configuration (interface-average normals,
  // event-driven removal). Its files carry that configuration's tag,
  // cmp_pmciface_*. A PMC_CFG other than pmciface runs no cell set.
  struct Cfg { const char *tag; };
  const Cfg cfgs[] = {{"pmciface"}};
  const char *onlyCfg = std::getenv("PMC_CFG");
  for (const auto &cfg : cfgs) {
    if (lsOnly)
      break;
    if (onlyCfg && std::string(cfg.tag) != onlyCfg)
      continue;
    auto cells = makeCells(makeDomain());
    cs::LatticeMap<T, D> lat(*cells);
    vsettings::applyLatticeSettings(lat);
    const auto &mid = *cells->getScalarData("Material");
    std::vector<T> fill(cells->getNumberOfCells(), T(0));
    std::vector<int> material(cells->getNumberOfCells());
    for (size_t c = 0; c < fill.size(); ++c) {
      material[c] = (int)mid[c];
      fill[c] = material[c] == (int)ps::Material::GAS ? T(0) : T(1);
    }
    // PMC_CELLS_FROM=<csv x,y,material>: start from the solid cells a
    // finished run left (its cmp_<tag>_final.vtu, converted to rows of cell
    // centres and materials), so that its evolved surface can be frozen
    // (PMC_FLUXONLY) and the flux on it tallied. The cell set must be that
    // run's (same W, mask, extent, dx). Etching only removes, so every silicon
    // cell absent from the file becomes gas; mask cells stay. Cells are
    // matched by their centres on the half-cell grid.
    // 3D: rows x,y,z,material, a slab snapshot of voxelCompareTrench3D with
    // the same settings.
    if (const char *e = std::getenv("PMC_CELLS_FROM")) {
      const T g = lat.gridDelta();
      auto key = [g](T x, T y, T z) {
        return std::array<long, 3>{std::lround(2 * x / g), std::lround(2 * y / g),
                                   std::lround(2 * z / g)}; };
      std::map<std::array<long, 3>, int> solid;
      std::ifstream in(e);
      std::string row;
      std::getline(in, row);                 // x,y,material or x,y,z,material
      double x, y, z = 0, m;
      while (std::getline(in, row))
        if (D == 2 ? std::sscanf(row.c_str(), "%lf,%lf,%lf", &x, &y, &m) == 3
                   : std::sscanf(row.c_str(), "%lf,%lf,%lf,%lf", &x, &y, &z, &m) == 4)
          solid[key(x, y, z)] = (int)std::lround(m);
      size_t matched = 0, kept = 0, removed = 0, maskMissing = 0;
      for (size_t c = 0; c < fill.size(); ++c) {
        if (fill[c] < T(0.5)) continue;
        const auto ctr = cells->getCellCenter(c);
        const bool in = solid.count(key(ctr[0], ctr[1], D == 3 ? ctr[2] : T(0))) > 0;
        if (in) ++matched;
        if (material[c] == (int)ps::Material::Mask) { if (!in) ++maskMissing; continue; }
        if (in) { ++kept; continue; }
        fill[c] = T(0);
        material[c] = (int)ps::Material::GAS;
        ++removed;
      }
      std::cout << "  [cells from " << e << ": " << solid.size()
                << " solid cells in the file, " << matched << " matched; silicon kept "
                << kept << ", removed " << removed << "; mask cells missing from the file "
                << maskMissing << "]\n";
      if (matched != solid.size() || solid.empty()) {
        std::cerr << "PMC_CELLS_FROM: " << solid.size() - matched
                  << " cells of the file are not solid in this cell set\n";
        std::exit(2);
      }
    }
    // create the field BEFORE any reference into the cell data is
    // taken: adding one reallocates and would dangle them
    cells->addScalarData("State", 0.);
    cells->addScalarData("Nz", -1.);      // estimator normal, for validation
    // CASCADE identity: 0..4 = Si, SiF, SiF2, SiF3, SiF4, 5 = SiO, 6 = mask.
    // -1 where the cascade is off, so the field is never silently misread as
    // bare silicon when the run did not use it.
    cells->addScalarData("CascadeStep", -1.);
    // With PMC_MECH, one field per coverage of the mechanism file, named as
    // there (F*, O* for SF6/O2): the adsorbates a cell holds over its sites
    // (VoxelPMC::mechanismCount over mechanismSitesPerCell) on every solid
    // cell, the mask included; 0 in the gas
    if (std::getenv("PMC_MECH"))
      for (const auto &n : mech.coverageNames)
        cells->addScalarData(n, 0.);
    ps::VoxelPMC<T, D>::Parameters p;
    // PMC_AIEV / PMC_ETHIE: the ion-enhanced yield coefficient and threshold as
    // values (PMC_AIE below stays a factor on them), and PMC_ESIGMA the spread
    // of the ion energy in eV (default 10), for chemistries other than SF6/O2
    // (Cl2 after Tsuda et al. 2014: monoenergetic ions, Eth 12 eV)
    if (const char *e = std::getenv("PMC_AIEV")) p.A_ie = std::atof(e);
    if (const char *e = std::getenv("PMC_ETHIE")) p.Eth_ie = std::atof(e);
    if (const char *e = std::getenv("PMC_ESIGMA")) p.sigmaEnergy = std::atof(e);
    if (const char *e = std::getenv("PMC_AIE")) p.A_ie *= std::atof(e);
    if (std::getenv("NO_ION")) p.fluxIon = T(0);
    if (std::getenv("NO_F")) p.fluxF = T(0);
    if (std::getenv("NO_IE")) p.A_ie = T(0);
    if (std::getenv("NO_O2")) p.fluxO = T(0);
    // MUST be before the PMC is constructed: it takes a COPY of p, so an
    // override applied afterwards has no effect.
    if (const char *e = std::getenv("PMC_FLUXF")) p.fluxF = std::atof(e);
    if (const char *e = std::getenv("PMC_STICKF")) p.stickF = std::atof(e);
    if (const char *e = std::getenv("PMC_KSIGMA")) p.kSigma = std::atof(e);
    if (const char *e = std::getenv("PMC_BETA")) p.betaSigma = std::atof(e);
    // The rest of the mechanism's numbers, so the PMC can be pointed at the
    // SAME values as the mechanism file the level set reads. Hand-matching is
    // how the two arms drift apart; every number the file sets needs a knob.
    if (const char *e = std::getenv("PMC_FLUXO")) p.fluxO = std::atof(e);
    if (const char *e = std::getenv("PMC_STICKO")) p.stickO = std::atof(e);
    if (const char *e = std::getenv("PMC_FLUXION")) p.fluxIon = std::atof(e);
    if (const char *e = std::getenv("PMC_ENERGY")) p.meanEnergy = std::atof(e);
    // PMC_IONEXP: the exponent of the ion source, cos^n (default 500, the
    // SF6/O2 example); the argon sputtering example uses 200.
    if (const char *e = std::getenv("PMC_IONEXP")) p.cosinePowerIon = std::atof(e);
    if (const char *e = std::getenv("PMC_ASP")) p.A_sp = std::atof(e);
    if (const char *e = std::getenv("PMC_ETHSP")) p.Eth_sp = std::atof(e);
    if (const char *e = std::getenv("PMC_BSP")) p.B_sp = std::atof(e);
    if (const char *e = std::getenv("PMC_AP")) p.A_p = std::atof(e);
    if (const char *e = std::getenv("PMC_ETHP")) p.Eth_p = std::atof(e);
    p.seed = SEED;
    vsettings::cellParameters(p);
    if (std::getenv("PMC_MECH")) {
      p.chemistry = ps::VoxelPMC<T, D>::Chemistry::Mechanism;
      p.Mechanism.mechanism = std::make_shared<const ps::ChemicalMechanism<T>>(mech);
      p.Mechanism.radiiNm = pmcRadii();
      // PMC_THERMALPRODUCTS=1: the products of the thermal steps are traced
      // like those of the other steps; by default they leave the surface, as
      // in the level set
      if (const char *e = std::getenv("PMC_THERMALPRODUCTS"))
        p.Mechanism.traceThermalProducts = std::atoi(e) != 0;
      // PMC_SHAREIONS=0|1: a cell that a removal uncovers shares the
      // adsorbates of its neighbourhood only when an ion removed the cell
      // (Mechanism.shareIonsOnly), on by default; 0 shares on every removal
      if (const char *e = std::getenv("PMC_SHAREIONS")) {
        p.Mechanism.shareIonsOnly = std::atoi(e) != 0;
        if (!p.Mechanism.shareIonsOnly)
          std::cout << "  [cell set: adsorbates shared with uncovered cells on every removal (PMC_SHAREIONS=0)]\n";
      }
      // PMC_SETTLEBARE=0|1: the settling of a detached cell prefers a site
      // next to a cell without adsorbate (Mechanism.settleBareByCoverage), on
      // by default; 0 counts every silicon cell as bare
      if (const char *e = std::getenv("PMC_SETTLEBARE")) {
        p.Mechanism.settleBareByCoverage = std::atoi(e) != 0;
        if (!p.Mechanism.settleBareByCoverage)
          std::cout << "  [cell set: every silicon cell counts as bare for the settling (PMC_SETTLEBARE=0)]\n";
      }
      // a film grows with the silane CVD's placement (voxelDeposit): the reach
      // of the coordination search, PMC_CVDRADIUS cell lengths (default 4, as in
      // the silane CVD of voxelDeposit)
      if (const char *e = std::getenv("PMC_CVDRADIUS")) p.growthReach = std::atof(e);
    }
    // Flux-only (PMC_FLUXONLY): hold the geometry for the whole run and just
    // tally arrivals.
    if (std::getenv("PMC_FLUXONLY"))
      p.Diagnostics.freezeSurface = p.Diagnostics.hitTally = true;
    ps::VoxelPMC<T, D> pmc(lat, fill, material, p);
    vsettings::printCellSettings(pmc, vsettings::CellContext<T>{DX});
    if (pmc.mechanismMode()) {
      const auto &mt = pmc.mechanismTables();
      std::cout << "  [cell set: chemistry from the mechanism file (PMC_MECH), "
                << pmc.mechanismSitesPerCell() << " sites per cell face, "
                << mt.coverages.size() << " coverages, " << mt.gases.size()
                << " gases, " << mt.reactions.size() << " steps, ion flux "
                << mt.ionFlux << " at " << mt.meanEnergy << " eV, cos^"
                << mt.ionExponent << ", reflection from " << mt.thetaRMin
                << " deg]\n";
      for (const auto &g : mt.gases) {
        std::cout << "    gas " << g.name << ": flux " << g.flux << ", radius "
                  << (g.radiusNm >= 0 ? g.radiusNm : pmc.particleSize() * DX)
                  << " nm, " << g.rx.size() << " steps";
        if (g.mult > 1)
          std::cout << "; a unit fills " << g.depCells << " cells: traced as " << g.mult
                    << " particles per molecule, each placing one cell with probability "
                    << g.depCells / g.mult;
        std::cout << "\n";
      }
      for (const auto &r : mt.reactions)
        std::cout << "    step " << r.eq
                  << (r.yield >= 0 ? "  [ion]"
                      : r.gas >= 0 ? ""
                      : pmc.thermalProducts() ? "  [thermal, products traced]"
                                              : "  [thermal]")
                  << ": k " << r.k << "\n";
      for (size_t s = 0; s < mt.solids.size(); ++s)
        std::cout << "    solid " << mt.solids[s] << ": " << mt.rhoPerNm3[s]
                  << " /nm3" << (int(s) == mt.filmSolid
                                    ? (mt.filmMaterial < 0 ? " (also deposited, as the material it grows on)"
                                                           : " (film, grown as Polymer)")
                                    : "")
                  << "\n";
    }
    const std::string tag = cfg.tag;
    auto dump = [&](const std::string &name) {
      auto &ff = *cells->getFillingFractions();
      auto &mmv = *cells->getScalarData("Material");
      auto &state = *cells->getScalarData("State");
      auto &nzf = *cells->getScalarData("Nz");
      auto &step = *cells->getScalarData("CascadeStep");
      { std::vector<T> nz; pmc.fillNormalZ(nz);
        for (size_t c = 0; c < nz.size() && c < nzf.size(); ++c) nzf[c] = nz[c]; }
      const auto &st = pmc.states();
      for (size_t c = 0; c < fill.size(); ++c) {
        ff[c] = fill[c];
        // Material stays the material, and the chemical state is its own
        // field, so neither can alias the other (Mask is 0 and GAS is 3 in the
        // enum). State is the field to colour by, with material and chemistry
        // in one.
        //   0 bare Si | 1 fluorinated | 2 oxidised | 3 mask
        // Material stays the plain ViennaPS id, for analysis.
        const bool solid = fill[c] >= T(0.5);
        const bool mask = material[c] == (int)ps::Material::Mask;
        mmv[c] = solid ? T(material[c]) : T((int)ps::Material::GAS);
        state[c] = !solid ? T(0) : (mask ? T(3) : T(st[c]));
        if (pmc.cascade() && c < pmc.fluorCount().size())
          step[c] = !solid ? T(-1)
                    : mask ? T(6)
                    : st[c] == ps::VoxelPMC<T, D>::Oxidised
                        ? T(5)
                        : T(pmc.fluorCount()[c]);
      }
      if (pmc.mechanismMode()) {
        const auto &names = pmc.mechanismTables().coverages;
        const T sites = T(pmc.mechanismSitesPerCell());
        for (size_t i = 0; i < names.size(); ++i) {
          auto *cov = cells->getScalarData(names[i]);
          if (!cov) continue;
          for (size_t c = 0; c < fill.size() && c < cov->size(); ++c)
            (*cov)[c] = fill[c] >= T(0.5)
                            ? T(pmc.mechanismCount(int(c), int(i))) / sites
                            : T(0);
        }
      }
      cells->writeVTU(name);
      std::cout << "    wrote " << name << "\n";
    };
    std::cout << "binary-cell PMC [" << tag << "]: whole-cell, ion weight "
              << pmc.ionWeight()
              << ", local clearing, re-emission, interface-average normals\n";
    dump("cmp_" + tag + "_initial.vtu");
    // PMC_STEPS overrides the 300-per-nm default. That default is sized for
    // the SF6/O2 benchmark, where coverage has to be resolved in time; at
    // s = 1 there is no coverage, the dose is fixed by the etch depth, and the
    // only thing the extra steps buy is one surface/BVH rebuild each.
    int steps = static_cast<int>(3000 * TARGET / 10.0);
    if (const char *e = std::getenv("PMC_STEPS")) steps = std::atoi(e);
    // Flux-only (set in the parameters above)
    const bool fluxOnly = std::getenv("PMC_FLUXONLY") != nullptr;
    // The continuum re-solves the coverage of every point at every step, so a
    // point uncovered by etching keeps the coverage of its local flux. The
    // cell set hands no adsorbate down: the volatile product takes it along,
    // so the silicon a removal uncovers starts bare in every channel. With
    // hand-down the front fluorinates itself (blanket: 519771 reactions from
    // 1809 adsorptions, see removeCellAt).
    // Sidewall vs floor NEUTRAL ARRIVAL, the direct analogue of the level
    // set's O_flux field. Same geometric bands as the level-set analysis, so
    // the two ratios are comparable without fitting anything.
    auto arrivalReport = [&](const char *when) {
      if (!std::getenv("PMC_HITTALLY")) return;
      std::cout << "    [" << when << "]\n";
      const auto &hO = pmc.neutralHitsO();
      const auto &hF = pmc.neutralHitsF();
      const auto &hI = pmc.ionHitsPerCell();
      const auto &hY = pmc.ionYieldPerCell();
      const auto &hN = pmc.ionNzPerCell();
      const auto &dd = lat.dims();
      double wO = 0, wF = 0, fO = 0, fF = 0, wI = 0, fI = 0, wY = 0, fY = 0, wN = 0, fN = 0;
      size_t nw = 0, nf = 0, wStF = 0, wStO = 0;
      // The floor is the LOWEST COLUMN TOP inside the opening. Taking the
      // lowest solid cell instead lands on the bottom of the domain.
      T zfloor = T(0);
      std::array<int, D> idx{};
      for (int i = 1; i < dd[0] - 1; ++i) {
        const T xx = lat.minCorner()[0] + DX * (i + T(0.5));
        if (std::abs(xx) >= W / 2 - T(1.5)) continue;
        T top = -std::numeric_limits<T>::max();
        // 3D: the height is the LAST index and y runs along the slab
        for (int y = 0; y < (D == 3 ? dd[1] : 1); ++y)
        for (int j = 1; j < dd[D - 1] - 1; ++j) {
          idx[0] = i; idx[D - 1] = j; if (D == 3) idx[1] = y;
          const int c = lat.cellId(idx);
          if (c < 0 || fill[c] < T(0.5)) continue;
          if (material[c] == (int)ps::Material::Mask) continue;
          const T zz = lat.minCorner()[D - 1] + DX * (j + T(0.5));
          if (zz > top) top = zz;
        }
        if (top > -std::numeric_limits<T>::max() && top < zfloor) zfloor = top;
      }
      for (int y = 0; y < (D == 3 ? dd[1] : 1); ++y)  // 3D: every row of the slab
      for (int j = 1; j < dd[D - 1] - 1; ++j)          // skip the domain frame:
        for (int i = 1; i < dd[0] - 1; ++i) {      // its cells read as exposed
          idx[0] = i; idx[D - 1] = j; if (D == 3) idx[1] = y;
          const int c = lat.cellId(idx);
          if (c < 0 || fill[c] < T(0.5)) continue;
          if (material[c] == (int)ps::Material::Mask) continue;
          bool exposed = false;
          for (int d = 0; d < D && !exposed; ++d)
            for (int sg = -1; sg <= 1 && !exposed; sg += 2) {
              auto nb = idx; nb[d] += sg; const int b = lat.cellId(nb);
              if (b < 0 || fill[b] < T(0.5)) exposed = true;
            }
          if (!exposed) continue;
          const T xx = lat.minCorner()[0] + DX * (i + T(0.5));
          const T zz = lat.minCorner()[D - 1] + DX * (j + T(0.5));
          const bool isWall = std::abs(std::abs(xx) - W / 2) < T(1.2) &&
                              zz < T(-0.3) && zz > zfloor + T(0.3);
          const bool isFloor = std::abs(xx) < W / 2 - T(1.5) &&
                               zz < T(-0.3) && zz > zfloor - T(0.4);
          const double hi = (c < (int)hI.size()) ? hI[c] : 0.0;
          const double hy = (c < (int)hY.size()) ? hY[c] : 0.0;
          const double hn = (c < (int)hN.size()) ? hN[c] : 0.0;
          if (isWall)  { wO += hO[c]; wF += hF[c]; wI += hi; wY += hy; wN += hn; ++nw;
                         if (pmc.states()[c] == 1) ++wStF;
                         else if (pmc.states()[c] == 2) ++wStO; }
          if (isFloor) { fO += hO[c]; fF += hF[c]; fI += hi; fY += hy; fN += hn; ++nf; }
        }
      double totO = 0, totF = 0;
      for (size_t q = 0; q < hO.size(); ++q) { totO += hO[q]; totF += hF[q]; }
      std::cout << std::setprecision(6)
                << "    tally check: total O arrivals " << totO << " vs adsorbed "
                << pmc.statistics().nAdsO << ";  total F arrivals " << totF << " vs adsorbed "
                << pmc.statistics().nAdsF << "   (arrivals MUST exceed adsorptions)\n";
      std::cout << std::setprecision(4)
                << "    NEUTRAL ARRIVAL per exposed cell (floor z = " << zfloor << ")\n"
                << "      O: floor " << (nf ? fO / nf : 0) << " (" << nf
                << " cells),  wall " << (nw ? wO / nw : 0) << " (" << nw
                << " cells),  wall/floor " << ((nf && fO) ? (wO / nw) / (fO / nf) : 0)
                << "   [level set O_flux ratio 0.81]\n"
                << "      F: floor " << (nf ? fF / nf : 0) << ",  wall "
                << (nw ? wF / nw : 0) << ",  wall/floor "
                << ((nf && fF) ? (wF / nw) / (fF / nf) : 0)
                << "   [level set F_flux ratio 0.86]\n"
                << "      ION: floor " << (nf ? fI / nf : 0) << ",  wall "
                << (nw ? wI / nw : 0) << ",  wall/floor "
                << ((nf && fI) ? (wI / nw) / (fI / nf) : 0)
                << "   [raw hit count -- NOT comparable to a yield flux]\n"
                << "      ION YIELD-WEIGHTED: floor " << (nf ? fY / nf : 0)
                << ",  wall " << (nw ? wY / nw : 0) << ",  wall/floor "
                << ((nf && fY) ? (wY / nw) / (fY / nf) : 0)
                << "   [level set R4_yieldFlux ratio 0.0562]\n"
                << "      mean yield per wall hit " << (wI ? wY / wI : 0)
                << " vs per floor hit " << (fI ? fY / fI : 0)
                << "   (grazing on a vertical wall should be << floor)\n"
                << "      WALL PROFILE, per exposed wall cell, by depth:\n"
                << "        z[nm]   ionHits   O      F     n\n";
      {
        for (T zlo = T(0); zlo > zfloor; zlo -= T(0.5)) {
          double si = 0, so = 0, sf = 0; size_t n = 0;
          for (int y = 0; y < (D == 3 ? dd[1] : 1); ++y)
          for (int j = 1; j < dd[D - 1] - 1; ++j)
            for (int i = 1; i < dd[0] - 1; ++i) {
              std::array<int, D> q{}; q[0] = i; q[D - 1] = j; if (D == 3) q[1] = y;
              const int c = lat.cellId(q);
              if (c < 0 || fill[c] < T(0.5)) continue;
              if (material[c] == (int)ps::Material::Mask) continue;
              bool ex = false;
              for (int d = 0; d < D && !ex; ++d)
                for (int sg = -1; sg <= 1 && !ex; sg += 2) {
                  auto nb = q; nb[d] += sg; const int b = lat.cellId(nb);
                  if (b < 0 || fill[b] < T(0.5)) ex = true;
                }
              if (!ex) continue;
              const T xx = lat.minCorner()[0] + DX * (i + T(0.5));
              const T zz = lat.minCorner()[D - 1] + DX * (j + T(0.5));
              if (std::abs(std::abs(xx) - W / 2) >= T(1.2)) continue;
              if (zz > zlo || zz <= zlo - T(0.5)) continue;
              si += (c < (int)hI.size()) ? hI[c] : 0.0;
              so += hO[c]; sf += hF[c]; ++n;
            }
          if (n)
            std::cout << "      " << std::setw(6) << std::setprecision(3) << zlo
                      << std::setw(10) << si / n << std::setw(8) << so / n
                      << std::setw(8) << sf / n << std::setw(6) << n << "\n";
        }
        std::cout << std::setprecision(4);
      }
      std::cout << "      WALL COVERAGE, SAME cells: theta_F "
                << (nw ? double(wStF) / nw : 0.0) << ",  theta_O "
                << (nw ? double(wStO) / nw : 0.0) << "\n";
      std::cout << "      mean |n_z| the impact USED: wall " << (wI ? wN / wI : 0)
                << ", floor " << (fI ? fN / fI : 0)
                << "   (a vertical wall must give ~0)\n";
    };
    const int tallyLast = std::getenv("PMC_TALLYLAST")
                              ? std::atoi(std::getenv("PMC_TALLYLAST")) : 0;
    int snapK = 0;
    // the band, normal and change-scan clocks also run in the dumps: count them from here
    const double band0 = pmc.bandSeconds(), normals0 = pmc.normalSeconds(), sync0 = pmc.syncSeconds();
    const auto pmcStart = std::chrono::steady_clock::now();
    // PMC_STOPDEPTH (else LS_STOPDEPTH): stop the cell set once
    // the floor at the trench centre (x = 0, the cell column nearest it; in
    // 3D the one nearest y = 0 too) is that many nm below the Si top (z = 0),
    // as the level set's LS_STOPDEPTH does.
    T pmcStopDepth = T(0);
    if (const char *e = std::getenv("PMC_STOPDEPTH")) pmcStopDepth = std::atof(e);
    else if (const char *e2 = std::getenv("LS_STOPDEPTH")) pmcStopDepth = std::atof(e2);
    std::vector<std::pair<T, int>> centreColumn;   // (z, cell id), top first
    if (pmcStopDepth > T(0)) {
      // ONE column: the cell centre nearest x = 0 (then y = 0), with its sign
      T bx = std::numeric_limits<T>::max(), by = std::numeric_limits<T>::max();
      T cx = 0, cy = 0;
      for (size_t c = 0; c < fill.size(); ++c) {
        const auto ctr = cells->getCellCenter(c);
        const T ax = std::abs(ctr[0]), ay = D == 3 ? std::abs(ctr[1]) : T(0);
        if (ax < bx - T(1e-6) || (std::abs(ax - bx) <= T(1e-6) && ay < by - T(1e-6))) {
          bx = ax; by = ay; cx = ctr[0]; cy = D == 3 ? ctr[1] : T(0);
        }
      }
      for (size_t c = 0; c < fill.size(); ++c) {
        const auto ctr = cells->getCellCenter(c);
        if (std::abs(ctr[0] - cx) <= T(1e-6) && (D == 2 || std::abs(ctr[1] - cy) <= T(1e-6)))
          centreColumn.emplace_back(ctr[D - 1], static_cast<int>(c));
      }
      std::sort(centreColumn.begin(), centreColumn.end(),
                [](const auto &a, const auto &b) { return a.first > b.first; });
      std::cout << "    [cell set stops at centre depth " << pmcStopDepth << " nm; column at |x| = "
                << bx << (D == 3 ? ", |y| = " + std::to_string(by) : std::string()) << ", "
                << centreColumn.size() << " cells]" << std::endl;
    }
    auto pmcCentreDepth = [&]() {
      for (const auto &zc : centreColumn)
        if (zc.first < T(0) && fill[zc.second] > T(0.5))
          return -(zc.first + DX / 2);
      return T(0);
    };
    bool pmcStopped = false;
    int stepsRun = 0; // fewer than steps when the depth ends the run
    for (int s = 0; s < steps && !pmcStopped; ++s) {
      // Reset the tally N steps from the end so arrivals and coverages
      // describe the SAME state: etch running, geometry barely moved.
      if (tallyLast > 0 && s == steps - tallyLast) pmc.resetHitTally();
      pmc.step(time / steps);
      ++stepsRun;
      if (pmcStopDepth > T(0)) {
        const T dC = pmcCentreDepth();
        if (dC >= pmcStopDepth) {
          std::cout << "    cell set stopped at centre depth " << dC << " nm, t = "
                    << T(s + 1) * (time / steps) << " s" << std::endl;
          pmcStopped = true;
        }
      }
      // SNAP_NM: the cells at the same marks as the level-set snapshots
      const T tNow = T(s + 1) * (time / steps);
      while (snapEvery > T(0) && tNow >= T(snapK + 1) * snapEvery * (1 - T(1e-9))) {
        ++snapK;
        char snapTag[32];
        std::snprintf(snapTag, sizeof snapTag,
                      std::fmod(snapNm, T(1)) == T(0) ? "%04.0f" : "%06.1f", snapK * snapNm);
        dump("cmp_" + tag + "_snap_" + snapTag + ".vtu");
        std::cout << std::setprecision(4) << "    cell-set snapshot " << snapTag << " nm at t = " << tNow
                  << " s, " << std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - pmcStart).count()
                  << " s wall clock" << std::endl;
      }
    }
    pmc.finishFlights();   // PMC_CARRY: the flights still in flight to their end
    std::cout << "    cell-set etch took "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - pmcStart).count()
              << " s wall clock" << std::endl;
    if (pmc.mechanismMode()) {
      const auto &mt = pmc.mechanismTables();
      const auto sc = pmc.mechanismSurfaceCoverage();
      std::cout << "    MECHANISM MODE: neutrals reacted " << pmc.statistics().nMechNeutralReact << ", reflected "
                << pmc.statistics().nMechNeutralReflect << ", steps without their solid " << pmc.statistics().nMechNoSolid
                << "; ion events " << pmc.statistics().nMechIonEvents << "; cells removed " << pmc.statistics().nMechRemovedCells
                << ", deposits " << pmc.statistics().nMechDeposits << " (no place for the cell "
                << pmc.statistics().nDepFail << ")"
                << "; adsorbates handed to uncovered cells "
                << pmc.statistics().nMechHandedDown << ", lost " << pmc.statistics().nMechLostAdsorbate
                << ", no room on the receiving cell " << pmc.statistics().nMechOverflow
                << "; uncovered cells mixed with their surroundings " << pmc.statistics().nMechMixed
                << "; products launched " << pmc.statistics().nMechEmitted << " (met no surface "
                << pmc.statistics().nMechEmitLost << ", no gas cell to start in " << pmc.statistics().nMechEmitNoStart << ")\n";
      {
        const auto inv = pmc.mechanismInventory();
        const size_t nc = mt.coverages.size();
        std::cout << "    MECHANISM MODE inventory (adsorbates):";
        for (size_t i = 0; i < nc; ++i)
          std::cout << " " << mt.coverages[i] << " exposed " << inv[i] << " buried "
                    << inv[nc + i] << " on gas " << inv[2 * nc + i] << ";";
        std::cout << "\n";
      }
      std::cout << "    MECHANISM MODE surface:";
      for (size_t i = 0; i < mt.coverages.size(); ++i)
        std::cout << " theta(" << mt.coverages[i] << ") " << sc[i];
      std::cout << " over " << sc[mt.coverages.size()] << " exposed substrate cells, "
                << sc[mt.coverages.size() + 1] << " exposed film cells\n";
      std::cout << "    MECHANISM MODE events per step:";
      const auto &ev = pmc.mechanismEvents();
      for (size_t r = 0; r < ev.size(); ++r)
        std::cout << "\n      " << mt.reactions[r].eq << ": " << ev[r];
      std::cout << std::endl;
    }
    std::cout << "    STEP TIMING [s]: " << stepsRun << " steps " << pmc.statistics().tStep << ", prepare "
              << pmc.statistics().tPrepare << " (band " << pmc.bandSeconds() - band0 << ", normals "
              << pmc.normalSeconds() - normals0 << ", change scan " << pmc.syncSeconds() - sync0
              << "), transport " << pmc.statistics().tTransport << ", timed events " << pmc.statistics().tTimed
              << ", thermal scan " << pmc.statistics().tScan << ", settle detached " << pmc.statistics().tSettle
              << ", normals on first read " << pmc.lazyNormalWallSeconds()
              << (pmc.incrementalCheck() ? ", checked against the full passes in " : "")
              << (pmc.incrementalCheck() ? std::to_string(pmc.incrementalChecks()) + " + " +
                                               std::to_string(pmc.incrementalChecksInteraction()) +
                                               " checks"
                                         : std::string())
              << std::endl;
    std::cout << "    SETTLE DETACHED [s]: surface lists " << pmc.statistics().tSettleSync
              << ", search and settling " << pmc.statistics().tSettle - pmc.statistics().tSettleSync
              << std::endl;
    std::cout << "    RAY-TRACING TREES: " << pmc.treeBuilds() << " full builds, "
              << pmc.recentTreeBuilds() << " builds of the tree of new band cells; boxes built "
              << pmc.treeBoxesFull() << " in full builds, " << pmc.treeBoxesSmall()
              << " in the " << pmc.smallTrees() << " small tree(s)\n";
    vsettings::printParallel(pmc);
    std::cout << "    SPREADING by line of sight: candidates hidden "
              << pmc.hopHidden() << std::endl;
    if (pmc.ionFitHits() + pmc.ionFitMisses() > 0)
      std::cout << "    ION NORMAL plane fits: cached " << pmc.ionFitHits()
                << " (" << pmc.ionFitQuiet() << " without the signature)"
                << ", fitted " << pmc.ionFitMisses() << std::endl;
    if (tallyLast > 0)
      arrivalReport("LAST STEPS OF THE ETCH: same state as the coverages");
    // Sidewall-restricted coverage. The continuum's theta_O = 0.993 is a
    // SIDEWALL number; pmc.coverages() averages the whole surface, floor
    // included, where ions clear O and both arms agree on a low value. The
    // two are not comparable, so measure the wall on its own: exposed,
    // non-mask solid cells out near the wall and below the mask foot.
    auto wallTheta = [&](T &tF, T &tO, size_t &n) {
      const auto &st = pmc.states();
      const auto &dd = lat.dims();
      size_t nF = 0, nO = 0; n = 0;
      std::array<int, D> idx{};
      // 3D: height = last index, every row of the slab
      for (int j = 0; j < dd[D - 1]; ++j) {
        const T zz = lat.minCorner()[D - 1] + DX * (j + T(0.5));
        if (zz > -T(0.3) || zz < -TARGET) continue;      // below the mask foot
        for (int y = 0; y < (D == 3 ? dd[1] : 1); ++y)
        for (int i = 0; i < dd[0]; ++i) {
          const T xx = lat.minCorner()[0] + DX * (i + T(0.5));
          if (std::abs(xx) < W / 2 - T(1.5)) continue;   // wall band only
          idx[0] = i; idx[D - 1] = j; if (D == 3) idx[1] = y;
          const int c = lat.cellId(idx);
          if (c < 0 || fill[c] < T(0.5)) continue;
          if (material[c] == (int)ps::Material::Mask) continue;
          // exposed = at least one face neighbour is not solid
          bool exposed = false;
          for (int d = 0; d < D && !exposed; ++d)
            for (int sg = -1; sg <= 1 && !exposed; sg += 2) {
              auto nb = idx; nb[d] += sg;
              const int b = lat.cellId(nb);
              if (b < 0 || fill[b] < T(0.5)) exposed = true;
            }
          if (!exposed) continue;
          ++n; if (st[c] == 1) ++nF; else if (st[c] == 2) ++nO;
        }
      }
      tF = n ? T(nF) / n : T(0); tO = n ? T(nO) / n : T(0);
    };
    // Per-cell arrival field, for the point-by-point comparison against the
    // continuum's cmp_ls_flux.csv on the SAME frozen geometry. The binned
    // wall/floor report above collapses the profile; this keeps it.
    auto dumpTally = [&]() {
      if (!std::getenv("PMC_HITTALLY")) return;
      const auto &hO = pmc.neutralHitsO();
      const auto &hF = pmc.neutralHitsF();
      const auto &hI = pmc.ionHitsPerCell();
      const auto &hY = pmc.ionYieldPerCell();
      const auto &hN = pmc.ionNzPerCell();
      const auto &hC = pmc.ionCosPerCell();
      const auto &hC2 = pmc.ionCos2PerCell();
      const auto &hS = pmc.ionYspPerCell();
      const auto &dd2 = lat.dims();
      std::ofstream f("cmp_pmc_flux.csv");
      // 3D: every row of the slab, with a y column; the height is the last
      // index
      f << (D == 3 ? "x,y,z," : "x,z,") << "ionHits,ionYield,ionNz,ionCos,ionCos2,ionYsp,O,F,boost\n";
      std::array<int, D> q{};
      for (int j = 0; j < dd2[D - 1]; ++j)
        for (int y = 0; y < (D == 3 ? dd2[1] : 1); ++y)
        for (int i = 0; i < dd2[0]; ++i) {
          q[0] = i; q[D - 1] = j; if (D == 3) q[1] = y;
          const int c = lat.cellId(q);
          if (c < 0 || fill[c] < T(0.5)) continue;
          if (material[c] == (int)ps::Material::Mask) continue;
          // Same predicate as VoxelPMC::isExposed: a neighbour OUTSIDE the
          // lattice is not gas, so it does not expose the cell. Counting it as
          // gas would put the bottom row and both side columns of bulk silicon
          // into this file as "surface", rows that cmp_ls_flux.csv can never
          // contain, in the one file whose whole purpose is a point-by-point
          // comparison against it.
          bool exposed = false;
          for (int d = 0; d < D && !exposed; ++d)
            for (int sg = -1; sg <= 1 && !exposed; sg += 2) {
              auto nb = q; nb[d] += sg;
              const int b = lat.cellId(nb);
              if (b >= 0 && fill[b] < T(0.5)) exposed = true;
            }
          if (!exposed) continue;
          f << lat.minCorner()[0] + DX * (i + T(0.5)) << ',';
          if (D == 3) f << lat.minCorner()[1] + DX * (y + T(0.5)) << ',';
          f << lat.minCorner()[D - 1] + DX * (j + T(0.5)) << ','
            << (c < (int)hI.size() ? hI[c] : 0) << ','
            << (c < (int)hY.size() ? hY[c] : 0.0) << ','
            << (c < (int)hN.size() ? hN[c] : 0.0) << ','
            << (c < (int)hC.size() ? hC[c] : 0.0) << ','
            << (c < (int)hC2.size() ? hC2[c] : 0.0) << ','
            << (c < (int)hS.size() ? hS[c] : 0.0) << ','
            << (c < (int)hO.size() ? hO[c] : 0) << ','
            << (c < (int)hF.size() ? hF[c] : 0) << ','
            << 1 << '\n';   // the boost column, 1, kept for the file's column layout
        }
      std::cout << "    wrote cmp_pmc_flux.csv\n";
    };
    if (fluxOnly) { pmc.setFreezeSurface(false);
                    arrivalReport("FLUX ONLY: perfect trench, frozen, so this IS the flux");
                    dumpTally(); }
    else if (std::getenv("PMC_HITTALLY"))
      dumpTally();                                     // evolved surface too
    { T tF, tO; size_t n; wallTheta(tF, tO, n);
      std::cout << std::setprecision(4) << "    SIDEWALL after the etch: theta_F "
                << tF << "  theta_O " << tO << "  over " << n << " cells\n"; }
    dump("cmp_" + tag + "_final.vtu");
    const auto c = pmc.coverages();
    { long cf = 0, cfd = 0; double cr = 0; pmc.capStats(cf, cfd, cr);
      std::cout << "    curvature cap fired on " << cfd << " of " << cf
                << " fits (" << (cf ? 100.0 * cfd / cf : 0.0)
                << " %),  mean capped radius " << cr << "\n"; }
    // atoms one cell carries, from the SAME parameters the model was given
    // (the model's own value, so a 2D slice, PMC_SLICE, is counted right)
    const double atomsPerCellLedger = double(pmc.atomsPerCellNow());
    const double cellsCharged = double(pmc.removedCells());
    std::cout << std::setprecision(4) << "    theta_F " << c[0] << "  theta_O "
              << c[1] << "   cells removed " << pmc.removedCells() << "\n"
              << "    ion hits " << pmc.statistics().nIons << " (on F: " << pmc.statistics().nIonsOnF
              << "\n    neutrals launched " << pmc.statistics().nLaunch << ", surface hits "
              << pmc.statistics().nHitN
              << ", carried on through a removed cell " << pmc.statistics().nPassRemoved
              << ", reflected off the mask " << pmc.statistics().nMaskReflect
              << "\n    RE-EMISSIONS " << pmc.statistics().nReemitCell
              << "\n    SUB-RESOLUTION re-hits refused " << pmc.subResolutionSkips()
              << ", close re-hits KEPT as a corner " << pmc.cornerKeeps()
              << "\n    HITS PER LAUNCHED NEUTRAL H = " << pmc.hitsPerLaunch()
              << "   (zero-sticking frozen pass gives H0; p = 1 - 1/H0)"
              << "\n    settled onto bare silicon " << pmc.settleOntoBare()
              << "\n    cells settled back onto the surface " << pmc.statistics().nSettled
              << " (no supported site found " << pmc.statistics().nSettleFail << ")"
              << "\n    sticking fails " << pmc.statistics().nStickFail
              << "\n    LATERAL DISPLACEMENT of removals [cells], mean |dx|:"
              << "  thermal " << (pmc.statistics().nDxTh ? pmc.statistics().sumDxTh / pmc.statistics().nDxTh : 0.0)
              << " (n=" << pmc.statistics().nDxTh << ")"
              << ",  ion-enh " << (pmc.statistics().nDxIE ? pmc.statistics().sumDxIE / pmc.statistics().nDxIE : 0.0)
              << " (n=" << pmc.statistics().nDxIE << ")"
              << ",  sputter " << (pmc.statistics().nDxSp ? pmc.statistics().sumDxSp / pmc.statistics().nDxSp : 0.0)
              << " (n=" << pmc.statistics().nDxSp << ")"
              << "\n    SIDE FOLD: hits beyond a side mirrored back " << pmc.statistics().nSideFold
              << ", origins folded in " << pmc.statistics().nOriginFold << ", side mirrors " << pmc.statistics().nSideMirror
              << " (at most " << pmc.maxSideBounce() << " per segment, PMC_SIDETRAVEL " << pmc.maxSideTravel() << " nm)"
              << "\n    REHIT PASS: steps passed " << pmc.statistics().nRehitPass << ", blocked by a thick step " << pmc.statistics().nRehitPassBlocked
              << " (passes across a side into solid " << pmc.statistics().nRehitPassSideSolid << ")"
              // LEDGER AUDIT: atomsAsked() sums the atoms set by the yields, and
              // removedCells()*rho*dx^D is what the lattice lost. removeNearby
              // can only take EXPOSED cells inside the damage ball, so when the
              // ball runs out the rest of the event is dropped and the channel
              // under-etches. removeFails() counts such events of the per-event
              // removals, and the ion channels count the cells they could not
              // take in nIonShort (the ION SAME-SPECIES line).
              << "\n    LEDGER: atoms asked " << pmc.atomsAsked()
              << ", atoms taken " << cellsCharged * atomsPerCellLedger
              << " (in " << pmc.removedCells() << " cells)"
              << "  (spent " << (pmc.atomsAsked() > 0
                     ? 100.0 * cellsCharged * atomsPerCellLedger
                           / pmc.atomsAsked() : 0.0)
              << " %),  removeNearby failures " << pmc.removeFails()
              << "\n    O* FULL BUDGET  (adsorbed " << pmc.statistics().nAdsO << ")"
              << "\n      ion-cleared, DIRECT ion    " << pmc.statistics().nClearODirect
              << "\n      ion-cleared, REFLECTED ion " << pmc.statistics().nClearORefl
              << "\n      cell removed, thermal      " << pmc.statistics().nORemTh
              << "\n      cell removed, ion-enhanced " << pmc.statistics().nORemIE
              << "\n      cell removed, sputter      " << pmc.statistics().nORemSp
              << "\n      reset by a neighbour       " << pmc.statistics().nOLostReset
              << "\n      thermally desorbed         " << pmc.statistics().nThermO
              << "\n      SUM                        "
              << (pmc.statistics().nClearODirect + pmc.statistics().nClearORefl + pmc.statistics().nORemTh + pmc.statistics().nORemIE
                  + pmc.statistics().nORemSp + pmc.statistics().nOLostReset + pmc.statistics().nThermO)
              << "   (the rest is still on the surface)"
              << "\n    O ARRIVALS: found bare " << pmc.statistics().nOHitBare
              << ", found occupied " << pmc.statistics().nOHitOccupied
              << "   -> competition loss "
              << std::setprecision(3)
              << 100.0 * pmc.statistics().nOHitOccupied /
                     std::max<size_t>(pmc.statistics().nOHitBare + pmc.statistics().nOHitOccupied, 1)
              << " %" << std::setprecision(4)
              << "\n    O* DEATHS: ion-cleared " << pmc.statistics().nClearO
              << ", cell itself removed " << pmc.statistics().nOLostRemoved
              << ", reset when a neighbour went " << pmc.statistics().nOLostReset
              << ", thermally desorbed " << pmc.statistics().nThermO
              << "  (adsorbed " << pmc.statistics().nAdsO << ")"
              << "\n    O* ion-clearing location: on WALL cells " << pmc.statistics().nClearOWall
              << " (of those, impact also on a wall cell " << pmc.statistics().nClearOWallDirect
              << "), on floor cells " << pmc.statistics().nClearOFloor
              << "\n    O* budget: adsorbed " << pmc.statistics().nAdsO
              << ", ion-cleared " << pmc.statistics().nClearO
              << ", thermally desorbed " << pmc.statistics().nThermO
              << "\n    F* budget: adsorbed " << pmc.statistics().nAdsF
              << ", ion-cleared " << pmc.statistics().nClearF
              << "\n    F* DEATHS BY CELL REMOVAL: " << pmc.statistics().nFLostRemoved
              << "  (thermal " << pmc.statistics().nFRemTh << ", ion-enh " << pmc.statistics().nFRemIE
              << ", sputter " << pmc.statistics().nFRemSp << ", other " << pmc.statistics().nFRemOther
              << ")   -- outside the 4F*+Si ledger"
              << (pmc.cascade() ? [&] {
                   std::ostringstream o;
                   const auto c = pmc.cascadeCensus();
                   double tot = 0;
                   for (auto v : c) tot += double(v);
                   o << "\n    CASCADE census of " << (long long)tot
                     << " surface cells: ";
                   for (size_t k = 0; k + 1 < c.size(); ++k)
                     o << " SiF" << k << " " << c[k];
                   o << "  SiO " << c.back();
                   if (tot > 0 && c.size() >= 2)
                     o << "   (top step frac "
                       << double(c[c.size() - 2]) / tot << ")";
                   // A chain passes the same current at every step. A split
                   // between these means a step is losing cells to something
                   // other than the next step.
                   o << "\n    CASCADE advances by step:";
                   for (int k = 0; k < pmc.cascadeN(); ++k)
                     o << (k ? " / " : " ") << pmc.statistics().nCasAdv[k];
                   o << "\n    CASCADE SiF4 desorbed " << pmc.statistics().nCasDesorb
                     << ", SiO -> Si " << pmc.statistics().nCasODesorb
                     << ", F reflected off SiO " << pmc.statistics().nCasFonO
                     << "\n    CASCADE ion impacts by identity: Si "
                     << pmc.statistics().nCasIonSi << ", SiF_k " << pmc.statistics().nCasIonF
                     << ", SiO " << pmc.statistics().nCasIonO
                     << "\n    F HOP: radius " << pmc.fHopR_ << " cells, bonds moved to a neighbour "
                     << pmc.statistics().nFHop << ", kept on the hit cell " << pmc.statistics().nFHopStay
                     << ";  O sites moved " << pmc.statistics().nOHop
                     << "\n    ION HOP: moved " << pmc.statistics().nIonHop << ", kept " << pmc.statistics().nIonHopStay
                     << "\n    ION HITS MOVING AWAY: passed "
                     << pmc.statistics().nIonAway << ", ended after a pass (left the domain or met bulk) " << pmc.statistics().nIonAwayEnd
                     << ", dropped at the cap " << pmc.statistics().nIonAwayCap
                     << "\n    WHERE F BONDS: top cells " << pmc.statistics().nFbondTop << ", side-only cells " << pmc.statistics().nFbondSide
                     << "   WHERE SiF4 LEAVES: top cells " << pmc.statistics().nSiF4Top << ", side-only cells " << pmc.statistics().nSiF4Side;
                   return o.str();
                 }() : std::string())
              << "\n    coverages() divided by " << pmc.surfCellCount_ << " surface cells"
              << "\n    F arrivals on non-mask cells " << pmc.statistics().nFarr
              << "\n    CLEARSWEPT AUDIT: delivered " << pmc.statistics().nClearF
              << ", sweep expected " << pmc.statistics().sweptWantF
              << ", continuum target " << pmc.statistics().sweptSiteF
              << ", bare resets " << pmc.statistics().nBareReset
              << "  -> created " << pmc.statistics().nAdsF << " vs destroyed "
              << pmc.statistics().nClearF << ", adsorbed " << (pmc.statistics().nAdsF + pmc.statistics().nAdsO)
              << ", reflections " << pmc.statistics().nBounce
              // Where a neutral's life ENDS. A re-emission that cannot be
              // placed outside the material is DROPPED (nBounceFail), and so
              // is one that exhausts the bounce budget (nBounceCap). Both
              // remove a particle that the continuum would have kept, so they
              // are a direct loss of flux, not a redistribution.
              << "\n    NEUTRAL FATE: dropped at re-emission " << pmc.statistics().nBounceFail
              << ", bounce cap " << pmc.statistics().nBounceCap
              << ", escaped " << pmc.statistics().nEscape
              << ", O adsorbed " << pmc.statistics().nAdsO
              // where the walk out along the emission normal met no gas
              << "\n    NO GAS ALONG THE EMISSION NORMAL: " << pmc.statistics().nEmitNoGasAxis[0] + pmc.statistics().nEmitNoGasAxis[1] + pmc.statistics().nEmitNoGasAxis[2]
              << " (steepest axis x/y/z " << pmc.statistics().nEmitNoGasAxis[0] << "/" << pmc.statistics().nEmitNoGasAxis[1] << "/" << pmc.statistics().nEmitNoGasAxis[2]
              << "; entered face x/y/z " << pmc.statistics().nEmitNoGasEntered[0] << "/" << pmc.statistics().nEmitNoGasEntered[1] << "/" << pmc.statistics().nEmitNoGasEntered[2]
              << "), restarted about the entered face " << pmc.statistics().nEmitFallback
              << ", dropped as the contact point was not in gas " << pmc.statistics().nEmitFallbackFail
              << "\n      by depth below z = 0 [50 nm bins]:";
    for (size_t b = 0; b < pmc.statistics().nEmitNoGasDepth.size(); ++b)
      std::cout << " " << pmc.statistics().nEmitNoGasDepth[b];
    std::cout << "\n    gas only beyond solid cells along the emission normal " << pmc.statistics().nEmitJump
              << " (steepest axis x/y/z " << pmc.statistics().nEmitJumpAxis[0] << "/" << pmc.statistics().nEmitJumpAxis[1] << "/" << pmc.statistics().nEmitJumpAxis[2] << ")"
              << "; restarts in a solid cell " << pmc.statistics().nEmitOriginSolid << " (beyond solid cells "
              << pmc.statistics().nEmitOriginSolidJump << "; moved to the contact " << pmc.statistics().nEmitFallbackSolid
              << ", dropped with the contact in solid " << pmc.statistics().nEmitSolidFail << ")"
              << "; escaped re-emissions that met a buried cell " << pmc.statistics().nNeutInside
              << (!pmc.emitClear() ? std::string()
                  : "\n    CLEAR RESTART (PMC_EMITCLEAR): met a cell while overlapping one, moved out " +
                        std::to_string(pmc.statistics().nClearPush) + " (dropped " +
                        std::to_string(pmc.statistics().nClearDrop) + "); emission normal into the touched face, turned to it " +
                        std::to_string(pmc.statistics().nClearFace) + "; restarts in contact moved out " +
                        std::to_string(pmc.statistics().nClearRestart) + " (dropped " +
                        std::to_string(pmc.statistics().nClearRestartDrop) + ")")
              << "\n    ion hits " << pmc.statistics().nIons << " (on F: " << pmc.statistics().nIonsOnF
              << "),  F ads " << pmc.statistics().nAdsF << ",  O ads " << pmc.statistics().nAdsO
              << ",  bare resets " << pmc.statistics().nBareReset
              << " (per adsorption "
              << double(pmc.statistics().nBareReset) /
                     std::max<size_t>(pmc.statistics().nAdsF + pmc.statistics().nAdsO, 1)
              << ")\n"
              << "    mean cos(theta) seen by ions "
              << (pmc.statistics().nCosIon ? pmc.statistics().sumCosIon / pmc.statistics().nCosIon : 0.0)
              << "   (1.0 = every impact reads normal incidence)\n"
              << "    cells removed by channel: ion-enhanced " << pmc.statistics().remIE
              << "  sputter " << pmc.statistics().remSp << "  thermal " << pmc.statistics().remTh
              << "  oxide-clear " << pmc.statistics().remOx
              << "   (continuum split 82.4 / 0.9 / 12.6 %)\n"
              << "    ION SAME-SPECIES: hit cells taken " << pmc.statistics().nIonHitTaken
              << ", further cells not available in the footprint " << pmc.statistics().nIonShort << "\n";
    {
      std::cout << "    x[nm]  ionHits  onF  ieRem  thermRem  (trench -20..20)\n";
      for (size_t q = 0; q < pmc.statistics().histHit.size(); ++q) {
        const T xx = lat.minCorner()[0] + DX * (q + T(0.5));
        if (std::abs(xx) > 24 || ((int)(xx + 100)) % 2) continue;
        std::cout << "    " << std::setw(6) << std::setprecision(1) << xx
                  << std::setw(8) << pmc.statistics().histHit[q] << std::setw(6)
                  << pmc.statistics().histOnF[q] << std::setw(7) << pmc.statistics().histRem[q]
                  << std::setw(10) << (q < pmc.statistics().histTh.size() ? pmc.statistics().histTh[q] : 0)
                  << "\n";
      }
      {
        size_t rr = 0, dd = 0;
        for (size_t q = 0; q < pmc.statistics().reflRem.size(); ++q) { rr += pmc.statistics().reflRem[q]; dd += pmc.statistics().directRem[q]; }
        std::cout << "    ion-enhanced events: direct " << dd << ", REFLECTED " << rr
                  << "  (" << std::setprecision(3) << 100.0*rr/std::max<size_t>(rr+dd,1)
                  << " %)\n    reflected arrival angle:";
        for (int q = 0; q < 9; ++q)
          if (pmc.statistics().reflAng[q]) std::cout << "  " << 10*q << "-" << 10*q+10 << ":" << pmc.statistics().reflAng[q];
        {
          size_t tf = 0, tw = 0;
          for (int q = 0; q < 9; ++q) { tf += pmc.statistics().reflSrcFloor[q]; tw += pmc.statistics().reflSrcWall[q]; }
          std::cout << "\n    reflections BORN on floor cells " << tf
                    << ", on wall cells " << tw << "  (floor share "
                    << std::setprecision(3)
                    << 100.0 * tf / std::max<size_t>(tf + tw, 1) << " %)"
                    << "\n      a smooth floor under an exponent-500 beam is hit"
                       " at ~0 deg and can reflect NOTHING\n"
                    << "      incidence at birth, floor:";
          for (int q = 0; q < 9; ++q)
            if (pmc.statistics().reflSrcFloor[q]) std::cout << "  " << 10*q << "-" << 10*q+10 << ":" << pmc.statistics().reflSrcFloor[q];
          std::cout << "\n      incidence at birth, wall :";
          for (int q = 0; q < 9; ++q)
            if (pmc.statistics().reflSrcWall[q]) std::cout << "  " << 10*q << "-" << 10*q+10 << ":" << pmc.statistics().reflSrcWall[q];
          std::cout << std::setprecision(4);
        }
        std::cout << "\n    wall-cell ion hits " << pmc.statistics().nWallHits
                  << ", of which < 20 deg: " << pmc.statistics().nWallNear
                  << "  (" << std::setprecision(3)
                  << 100.0 * pmc.statistics().nWallNear / std::max<size_t>(pmc.statistics().nWallHits, 1)
                  << " %)\n      of those near-normal wall hits: estimator had"
                     " NO normal (face fallback) " << pmc.statistics().nWallNearFace
                  << ", entered through the TOP face " << pmc.statistics().nWallNearTop
                  << std::setprecision(4);
        if (!pmc.statistics().wallTrace.empty())
          std::cout << "\n    near-normal wall hits, in full:\n" << pmc.statistics().wallTrace;
        std::cout << "\n    reflections per ion:";
        for (int q = 0; q < 12; ++q)
          if (pmc.statistics().bounceHist[q]) std::cout << "  " << q << ":" << pmc.statistics().bounceHist[q];
        std::cout << "\n    x[nm]   direct  reflected   (trench -20..20)\n";
        for (size_t q = 0; q < pmc.statistics().reflRem.size(); ++q) {
          const T xx = lat.minCorner()[0] + DX * (q + T(0.5));
          if (std::abs(xx) > 24 || ((int)(xx + 100)) % 2) continue;
          std::cout << "    " << std::setw(6) << std::setprecision(1) << xx
                    << std::setw(9) << pmc.statistics().directRem[q] << std::setw(11) << pmc.statistics().reflRem[q] << "\n";
        }
        std::cout << std::setprecision(4);
      }
      std::cout << "    theta   floorHits  <Y_ie>    wallHits  <Y_ie>   f_ion\n";
      for (int q = 0; q < 9; ++q) {
        if (!pmc.statistics().floorHit[q] && !pmc.statistics().wallHit[q]) continue;
        const double th = 10.0 * q + 5.0;
        const double fi = th <= 60 ? 1.0 : std::max(3.0 - 6.0*th/180.0, 0.0);
        std::cout << "    " << std::setw(3) << (int)(10*q) << "-" << std::setw(3)
                  << (int)(10*q+10) << std::setw(10) << pmc.statistics().floorHit[q]
                  << std::setw(9) << std::setprecision(3)
                  << (pmc.statistics().floorHit[q] ? pmc.statistics().floorY[q]/pmc.statistics().floorHit[q] : 0.0)
                  << std::setw(11) << pmc.statistics().wallHit[q] << std::setw(9)
                  << (pmc.statistics().wallHit[q] ? pmc.statistics().wallY[q]/pmc.statistics().wallHit[q] : 0.0)
                  << std::setw(8) << fi << "\n";
      }
      std::cout << std::setprecision(4);
      std::cout << "    theta   ionHits  /bin 0  cos(theta)   f_ion\n";
      for (int q = 0; q < 9; ++q) {
        if (!pmc.statistics().angHit[q]) continue;
        const double th = 10.0 * q + 5.0;
        const double fion = th <= 60 ? 1.0 : std::max(3.0 - 6.0*th/180.0, 0.0);
        const double rel = pmc.statistics().angHit[0]
                               ? double(pmc.statistics().angHit[q]) /
                                     double(pmc.statistics().angHit[0])
                               : 0.0;
        std::cout << "    " << std::setw(3) << (int)(10*q) << "-" << std::setw(3)
                  << (int)(10*q+10) << std::setw(9) << pmc.statistics().angHit[q]
                  << std::setw(8) << std::setprecision(3) << rel << std::setw(12)
                  << std::cos(th*M_PI/180.0) << std::setw(8) << fion << "\n";
      }
      std::cout << std::setprecision(4);
    }
  }
}
