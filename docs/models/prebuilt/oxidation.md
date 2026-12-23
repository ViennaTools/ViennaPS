---
layout: default
title: Thermal Oxidation
parent: Pre-Built Models
grand_parent: Process Models
nav_order: 14
---

# Thermal Oxidation
{: .fs-9 .fw-500}

```c++
#include <models/psOxidation.hpp>
```
---

`Oxidation` models the thermal oxidation of silicon in 2D and 3D using the
coupled oxidation solver of ViennaLS. The model exposes process-level controls
such as furnace temperature, oxidation time, oxidant species, pressure, and
crystal orientation, while the underlying solver handles oxidant diffusion, the
reaction at the Si/SiO2 interface, and the flow of the growing oxide.

Unlike most particle- or velocity-field-based process models, `Oxidation`
manages its own physics. It is applied through the normal `Process` interface,
but the model internally performs the required coupled diffusion and deformation
steps. The oxidation time is set with `setTime`, and a duration passed to
`Process` is not used.

## Physical Model

The growth rate follows the Deal-Grove linear-parabolic model. The built-in rate
constants are Arrhenius laws for lightly doped silicon at 1 atm, those of
SUPREM-III (Ho et al., 1983) for dry oxidation (`O2`) and those of Deal (1978),
measured at 900 to 1100 °C, for wet oxidation in pyrogenic steam (`H2O`). The
model uses these laws from 700 to 1200 °C and warns outside this range, where
they are extrapolated. `setDealGroveRates` replaces them with measured values.
The linear rate B/A
depends on the wafer orientation and on the local direction of the silicon
surface, in the ratios 1 : 1.45 : 1.68 for (100), (110), and (111) faces, so
sidewalls and corners oxidize at their own rates. On a (100) wafer, vertical
sidewalls oxidize as (110) faces.

During each internal time step, the solver computes:

* oxidant diffusion through the oxide,
* reaction at the Si/SiO2 interface,
* oxide volume expansion (2.27 volumes of oxide per volume of consumed silicon),
* the flow of the oxide as an incompressible viscoelastic (Maxwell) material on
  a staggered grid, with a viscosity that decreases with the shear stress
  (Sutardja and Oldham, 1989), and
* stress feedback on the reaction rate and the oxidant diffusivity.

The silicon turns into oxide in a conversion zone of 1 nm at the Si/SiO2
interface. In this zone the new oxide sheds the in-plane part of its volume
expansion by viscous flow, with the stress-dependent viscosity at the shear
stress of this flow.

The stress feedback is on by default. Compressive stress normal to the Si/SiO2
interface slows the reaction, with an activation volume of 10 Å³, down to at
most a tenth of the stress-free rate. Compressive pressure in the oxide slows
the diffusion of the oxidant, with an activation volume of 42 Å³ for wet and
25.5 Å³ for dry oxidation, and tension leaves the diffusivity unchanged. The
low-stress viscosity of the oxide follows an Arrhenius law with 1.1×10¹⁰ Pa·hr
for wet and 3.0×10¹³ Pa·hr for dry oxide at 1000 °C and activation energies of
4.66 eV and 6.73 eV, and the shear modulus of the oxide is 3×10¹⁰ Pa (Spinner,
1956). The activation volumes and the viscosity law were calibrated together on
the oxidized silicon cylinders of Kao et al. (1987), wet at 800 to 1200 °C and
dry at 900 to 1200 °C.

For dry oxidation, `setThinOxideRegime` adds the growth-rate enhancement of
thin oxides measured by Massoud et al. (1985) at 800 to 1000 °C.

If a Si3N4 mask is present in the material stack, the model activates LOCOS
physics. The mask blocks the oxidant and becomes part of the same mechanics
solve as an elastic body with creep, using silicon nitride properties at the
process temperature (Senez et al., 1996). Oxide and nitride share one velocity
field, so the mask bends as the oxide grows under its edge and forms the
characteristic bird's-beak shape.

The numerical method is described in the ViennaLS
[Thermal Oxidation Solver](https://github.com/ViennaTools/ViennaLS/blob/master/docs/OxidationSolver.md)
documentation.

## Domain Requirements

The domain must contain a silicon material level set, typically `Material::Si`
or `Material::BulkSi`. If no SiO2 level set is present, the model creates an
initial oxide of `setInitialOxideThickness` (default 2 nm) on top of the stack,
except where a mask covers the silicon. A thickness of 0 starts from bare
silicon. While the oxide is thinner than three grid cells, every point of the
silicon surface grows it by the one-dimensional Deal-Grove law with the linear
rate of its orientation, and the full solve takes over once the grid resolves
the oxide. The time of this start-up counts towards the oxidation time.

Common material roles are:

| Role | Default material |
|------|------------------|
| Silicon | `Material::Si` |
| Oxide | `Material::SiO2` |
| LOCOS mask | `Material::Si3N4` |

The material roles can be overridden with `setSiliconMaterial`,
`setOxideMaterial`, and `setMaskMaterial`.

## Main Parameters

| Method | Description |
|--------|-------------|
| `setTemperature(temperatureC)` | Furnace temperature in degrees Celsius (default 1000). The model warns outside 700 to 1200 °C. |
| `setTime(timeHr)` | Total oxidation time in hours (default 1). |
| `setOxidant(oxidant)` | Oxidant species: `OxidantType::DRY` (default) or `OxidantType::WET`. Also accepts `"dry"`, `"O2"`, `"wet"`, or `"H2O"`. |
| `setPressure(pressureAtm)` | Ambient pressure in atm; scales both linear and parabolic rates (default 1). |
| `setOrientation(orientation)` | Silicon orientation: `Si100` (default), `Si110`, `Si111`, or `PolySi` (isotropic, with the `<100>` rates). Also accepts `"100"`, `"110"`, `"111"`, or `"poly"`. |
| `setDealGroveRates(B, BoA)` | Replaces the built-in parabolic rate B (µm²/hr) and linear rate B/A (µm/hr). A value of 0 keeps the built-in rate. |
| `setInitialOxideThickness(thicknessUm)` | Initial oxide in micrometers, created if the domain has no oxide (default 0.002; 0 = bare silicon). |
| `setTransferCoefficient(coefficient)` | Gas-transfer coefficient at the oxide/ambient interface in µm/hr (default 100). Large values hold the surface at the equilibrium oxidant concentration. |
| `setTimeStep(dtHr)` | Optional maximum internal time step in hours (default 0: no limit). The actual step remains CFL-limited. |
| `setInitialTimeStep(dtHr)` | Maximum length of the first internal time step in hours (0 = default of 0.004). |
| `setCFLFactor(factor)` | CFL factor for internal interface motion, between 0.001 and 0.499 (default 0.499). |
| `setZeroThicknessStepBound(enable)` | Bounds every internal time step by the CFL step of the oxide surface speed over an oxide of zero thickness, which fixes the step on a given grid (default false: the step follows the largest interface speed of the last solve). |
| `setMaxGridPoints(maxGridPoints)` | Caps the Cartesian grid size used by the ViennaLS solves (default 5,000,000). |
| `setRegrid(coarseDelta, factor)` | Resamples all level sets once to the coarser grid spacing `coarseDelta` (µm) when the thinnest oxide exceeds `factor` × `coarseDelta` (`factor` defaults to 2). The stress history and the solver fields carry over to the coarse grid. A spacing of 0 disables it (default). |

## Stress and Solver Controls

| Method | Description |
|--------|-------------|
| `setStressDependentOxidation(enable)` | Turns the stress feedback on the reaction and diffusion on (default) or off. The oxide mechanics, including the stress-dependent viscosity, are unaffected. |
| `setReactionActivationVolume(volume)` | Activation volume in m³ for the effect of the interface normal stress on the reaction rate (default 1e-29, i.e. 10 Å³). |
| `setDiffusionActivationVolume(volume)` | Activation volume in m³ for the effect of the oxide pressure on the oxidant diffusivity (default 4.2e-29, i.e. 42 Å³, for wet and 2.55e-29, i.e. 25.5 Å³, for dry oxidation). |
| `setDiffusionCompressionOnly(enable)` | The diffusivity law acts only under compression, and tension leaves the diffusivity unchanged (default true). With false, tension raises the diffusivity. |
| `setShearActivationVolume(volume)` | Shear activation volume in m³ of the stress-dependent oxide viscosity (default 3e-28, i.e. 300 Å³; 0 = linear viscosity). |
| `setOxideViscosity(viscosity)` | Low-stress oxide viscosity in Pa·hr at the process temperature, in place of the Arrhenius law (default: the law, 1.1e10 Pa·hr wet and 3.0e13 Pa·hr dry at 1000 °C). A value of 0 or below keeps the law. |
| `setOxideShearModulus(modulus)` | Shear modulus of the Maxwell oxide in Pa (default 3e10; 0 = purely viscous oxide). |
| `setFrontZoneWidth(width)` | Width of the conversion zone at the Si/SiO2 interface in µm (default 0.001; 0 = no zone). |
| `setThinOxideRegime(enable)` | Thin-regime growth-rate enhancement of Massoud et al. (1985) for dry oxidation, fitted at 800 to 1000 °C (default false). It is ignored, with a warning, for wet oxidation. |
| `setCouplingIterations(iterations)` | Maximum outer diffusion-deformation coupling iterations (default 30). |
| `setCouplingTolerance(tolerance)` | Convergence tolerance for the outer coupling loop (default 0.05). It should not be tighter than the mechanics tolerance. |
| `setMechanicsIterations(iterations)` | Maximum mechanics solves in the viscosity iteration of the stress-dependent oxide (default 200). |
| `setMechanicsTolerance(tolerance)` | Relative velocity change at which the viscosity iteration stops (default 1e-4). |
| `setSolveBounds(minIndex, maxIndex)` | Restricts the solve to explicit Cartesian index bounds. |
| `clearSolveBounds()` | Clears explicit solve bounds. |

## LOCOS Mask Controls

These controls are used when the domain contains the configured mask material,
by default `Material::Si3N4`.

| Method | Description |
|--------|-------------|
| `setMaskMaterial(material)` | Selects the material treated as the oxidation mask. |
| `setMaskParameters(params)` | Replaces the elastic constants, creep, and built-in stress of the mask (`viennals::OxidationMaskParameters`). The default is silicon nitride at the process temperature, with a Young's modulus of 270 GPa, a Poisson ratio of 0.27, and the creep of Senez et al. (1996). The field `intrinsicStress` sets a built-in film stress in Pa, tension positive and equibiaxial in the film plane (default 0). |
| `setMaskPermeabilityRatio(ratio)` | Lets the oxidant diffuse through the mask with the diffusivity of the oxide divided by `ratio` (default 0: impermeable). The mask thickness must span at least about three grid cells. |
| `setMaskBarrierOnly(enable)` | Treats the mask as a diffusion barrier only: it is carried by the oxide and takes no part in the mechanics. This is exact for a mask covering the whole surface. |

## GPU Controls

The default solver mode is CPU. GPU acceleration is available when ViennaLS was
built with GPU support.

| Method | Description |
|--------|-------------|
| `setGpuMode(mode)` | Selects `GpuMode::Cpu` (default), `GpuMode::Gpu`, or `GpuMode::Auto`. Also accepts `"cpu"`, `"gpu"`, or `"auto"`. |

On the GPU, systems of at least 20,000 unknowns are solved with AMGCL's CUDA
backend: the oxidant diffusion and, in 3D, the mechanics. Smaller systems and
the assembly stay on the CPU. `GpuMode::Auto` uses the GPU when one is usable and
otherwise warns and continues on the CPU; a GPU that fails during a solve is
reported as an error. `GpuMode::Gpu` requires the GPU. In Python use
`vps.GpuMode.Auto`, `vps.GpuMode.Cpu`, or `vps.GpuMode.Gpu`. This selection
controls the oxidation solver independently of the process ray-tracing
`FluxEngineType`.

## Output Helpers

| Method | Description |
|--------|-------------|
| `estimatePlanarOxideThickness(initialOxideThickness)` | Returns the planar, stress-free Deal-Grove oxide thickness in µm for the current settings. |
| `saveSurfaceMesh(domain, fileName)` | Writes a wrapped surface mesh without mutating the active simulation state. |
| `saveVolumeMesh(domain, baseName)` | Writes a wrapped volume mesh to `<baseName>_volume.vtu` and the solver fields to `<baseName>_oxide_fields.vtp`, plus `<baseName>_mask_fields.vtp` if a mask is present. |

The oxide fields include `OxConcentration` (oxidant concentration relative to
its equilibrium value), `OxMechanicsPressure` (pressure of the mechanics solve
in Pa, compression positive), `OxPressure` (the pressure used by the diffusivity
law), `OxViscosity` (viscosity relative to its low-stress value), `OxVelocity`
(oxide velocity in µm/hr), and `OxStressR0` to `OxStressR2` (rows of the
deviatoric stress in Pa). The mask fields include `MaskVelocity` and the rows of
the mask stress, `MaskStressR0` to `MaskStressR2`.

## Example Usage

<details markdown="1">
<summary markdown="1">
C++
{: .label .label-blue}
</summary>
```c++
using namespace viennaps;

auto model = SmartPointer<Oxidation<double, 2>>::New();
model->setTemperature(1000.0);
model->setTime(0.2);
model->setOxidant(OxidantType::WET);
model->setPressure(1.0);
model->setOrientation(SiliconOrientation::Si100);

Process<double, 2>(domain, model).apply();
```
</details>

<details markdown="1">
<summary markdown="1">
Python
{: .label .label-green}
</summary>
```python
import viennaps as vps

model = vps.Oxidation()
model.setTemperature(1000.0)
model.setTime(0.2)
model.setOxidant(vps.OxidantType.WET)
model.setPressure(1.0)
model.setOrientation(vps.SiliconOrientation.Si100)

vps.Process(domain, model).apply()
```
</details>

## Practical Notes

* Use smaller `gridDelta` values for production results, but keep in mind that
  the diffusion/deformation grid scales strongly with dimension.
* `setTimeStep` is an upper bound. The accepted internal step is still limited
  by the CFL condition.
* If a thin initial oxide needs a fine grid but the final oxide is thick,
  `setRegrid` switches to a coarser grid once the oxide is thick enough.
* LOCOS simulations need enough vertical space above the mask and oxide so that
  the growing oxide and bent mask are not clipped by the domain bounds.
* In narrow or confined geometries, stress feedback can strongly reduce the
  local reaction rate. Inspect the pressure and stress fields written by
  `saveVolumeMesh` to understand growth suppression.

## Related Examples

* [Step Oxidation](https://github.com/ViennaTools/ViennaPS/tree/master/examples/stepOxidation)
* [Fin Oxidation](https://github.com/ViennaTools/ViennaPS/tree/master/examples/finOxidation)
* [Trench Oxidation](https://github.com/ViennaTools/ViennaPS/tree/master/examples/trenchOxidation)
* [LOCOS Oxidation](https://github.com/ViennaTools/ViennaPS/tree/master/examples/locosOxidation)

## References

* B. E. Deal and A. S. Grove, J. Appl. Phys. 36, 3770 (1965). [doi:10.1063/1.1713945](https://doi.org/10.1063/1.1713945)
* B. E. Deal, J. Electrochem. Soc. 125, 576 (1978). [doi:10.1149/1.2131502](https://doi.org/10.1149/1.2131502)
* C. P. Ho, J. D. Plummer, S. E. Hansen, and R. W. Dutton, IEEE Trans. Electron Devices 30, 1438 (1983). [doi:10.1109/T-ED.1983.21322](https://doi.org/10.1109/T-ED.1983.21322)
* H. Z. Massoud, J. D. Plummer, and E. A. Irene, J. Electrochem. Soc. 132, 2685 (1985). [doi:10.1149/1.2113648](https://doi.org/10.1149/1.2113648)
* D.-B. Kao, J. P. McVittie, W. D. Nix, and K. C. Saraswat, IEEE Trans. Electron Devices 34, 1008 (1987). [doi:10.1109/T-ED.1987.23037](https://doi.org/10.1109/T-ED.1987.23037)
* P. Sutardja and W. G. Oldham, IEEE Trans. Electron Devices 36, 2415 (1989). [doi:10.1109/16.43661](https://doi.org/10.1109/16.43661)
* V. Senez, D. Collard, P. Ferreira, and B. Baccus, IEEE Trans. Electron Devices 43, 720 (1996). [doi:10.1109/16.491248](https://doi.org/10.1109/16.491248)
* S. Spinner, J. Am. Ceram. Soc. 39, 113 (1956). [doi:10.1111/j.1151-2916.1956.tb15634.x](https://doi.org/10.1111/j.1151-2916.1956.tb15634.x)
