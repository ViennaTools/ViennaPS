#pragma once

#include <array>
#include <atomic>
#include <vector>

// The surface-element normals averaged over a radius (LS_IONNORM), filled by
// CPUTriangleEngine (in 2D) and GPUTriangleEngine. ChemicalIon reads them for
// the ion's incidence angle and reflection, and GPUTriangleEngine appends them
// to the element data for the ion on the GPU. The counters tally the ion hits,
// the hits from behind the averaged surface and the reflections stopped by the
// struck facet. Empty unless LS_IONNORM is set.
namespace viennaps::ionnorm {
inline std::vector<std::array<float, 3>> averaged;
inline std::atomic<unsigned long long> hits{0}, facet{0}, stopped{0};
} // namespace viennaps::ionnorm
