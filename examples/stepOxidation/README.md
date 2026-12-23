# stepOxidation

Simulates thermal oxidation of a silicon step, a raised platform next to a lower
substrate. The step is half of a fin: the reflective boundary at x = 0 is the
centre of a fin of width `finWidth`, so the simulation shows the platform for
x from 0 to finWidth/2, the step wall at x = finWidth/2, and the substrate up to
x = xExtent. Oxide grows on the platform top, the step wall, and the substrate.

## Geometry

```
 y = finHeight ──────────┐
                         │
          Si platform    │← step wall at x = finWidth/2
                         │
 y = 0                   └──────────────────  substrate top
     x = 0 (reflective)               x = xExtent (reflective)
```

The reflective boundary at x = xExtent mirrors the substrate, so the simulation
represents a row of fins of width `finWidth` with a pitch of 2 × xExtent (2 µm
in the default configuration). In 3D the step is extruded uniformly along y,
z is the vertical axis, and `zExtent` sets the half-length of the domain along
the step.

## Configuration Parameters

All lengths are in **micrometers (µm)**, time in **hours (hr)**, pressure in **atm**.

| Parameter | Default | Description |
|---|---|---|
| `dimensions` | `2` | Simulation dimensionality: `2` or `3` |
| `numThreads` | `16` | OpenMP thread count |
| `gridDelta` | `0.005` | Cartesian grid spacing (µm) |
| `xExtent` | `1.` | Width of the domain in x, from the fin centre (µm) |
| `zExtent` | *(= xExtent)* | 3D only: half-length of the domain along the step (µm) |
| `finWidth` | `0.5` | Width of the full fin (µm); the step wall is at x = finWidth/2 |
| `finHeight` | `1.0` | Height of the platform above the substrate (µm) |
| `oxideThickness` | `0.0` | Oxide on the silicon at t = 0 (µm); 0 = bare silicon. Thinner than three grid cells, it first grows by the 1-D Deal-Grove law until the solver resolves it, and this time counts towards `oxidationTime` |
| `oxidationTime` | `0.1` | Total oxidation time (hr) |
| `temperature` | `1000.` | Furnace temperature (°C). The rate laws cover 700 to 1200 °C |
| `pressure` | `1.` | Ambient pressure (atm); scales both B and B/A linearly |
| `oxidant` | `wet` | `wet` (H₂O) or `dry` (O₂) |
| `orientation` | `100` | Wafer orientation: `100`, `110`, `111`, or `poly` |
| `maxGridPoints` | *(5M)* | Optional cap on Cartesian solve grid nodes |
| `useGpu` | `cpu` | Large linear solves on the GPU: `cpu`, `gpu`, or `auto` (GPU requires `VIENNALS_USE_GPU=ON`) |
| `outputPrefix` | `ps_step_oxidation` | Prefix for all output file names |

### Grid Sizing Guide

The coupled solve starts once the oxide spans three grid cells. Until then,
every point of the silicon surface grows by the 1-D Deal-Grove law without
stress effects, so `gridDelta` must stay well below a third of the final oxide
thickness, 65 nm in the default run. With `gridDelta=0.005` the solve takes
over at 15 nm of oxide, after 0.02 hr. The number of solve grid points scales
as (L/δ)^D, so halving `gridDelta` increases the solve time about 4× in 2D and
8× in 3D.

## Output Files

| File | Contents |
|---|---|
| `<prefix>_initial.vtp` | Surface mesh before oxidation |
| `<prefix>_after.vtp` | Surface mesh after oxidation |
| `<prefix>_after_volume.vtu` | Volume mesh after oxidation |
| `<prefix>_after_oxide_fields.vtp` | Oxide fields on the grid points of the oxide |

The C++ example inserts `_stack` after the prefix, for example
`<prefix>_stack_after.vtp`, and also writes the volume mesh before oxidation.
The oxide fields are `OxConcentration` (oxidant concentration relative to its
equilibrium value), `OxMechanicsPressure` (pressure in Pa, compression
positive), `OxViscosity` (viscosity relative to its low-stress value),
`OxVelocity` (oxide velocity in µm/hr), and `OxStressR0` to `OxStressR2` (rows
of the deviatoric stress in Pa). Open the files in ParaView and show the oxide
fields as points.

## What to Look For

The numbers below are from the default configuration, 0.1 hr of wet oxidation
at 1000 °C on a (100) wafer with a 5 nm grid.

- The platform top and the substrate grow 64 nm of oxide, close to the planar
  Deal-Grove estimate of 65 nm printed at the end of the run.
- On a (100) wafer the step wall oxidizes as a (110) face, whose linear rate
  constant B/A is 1.45 times that of the (100) surfaces. The wall grows 84 nm
  of oxide, 1.3 times the flat surfaces, as the 1-D Deal-Grove law gives for
  this time.
- At the top corner the oxide next to the silicon is compressed to about
  0.7 GPa in `OxMechanicsPressure`, and the silicon corner grows into a tip that
  stands 5 nm above the oxidized platform. The outer oxide around the corner is
  in tension, down to −0.9 GPa.
- At the foot of the step the silicon recedes by 9 nm along the corner
  bisector, against 28 nm on the substrate and 37 nm on the wall, and the
  oxidant concentration at the silicon drops to 0.2 to 0.3 of its equilibrium
  value. The oxide surface above the foot forms a sharp groove, where the
  compression reaches its maximum of 2.1 GPa.

## Model

The model and its solver are the same as in the [fin example](../finOxidation/README.md#solver).
See [`docs/OxidationSolver.md`](https://github.com/ViennaTools/ViennaLS/blob/master/docs/OxidationSolver.md)
in the ViennaLS repository for the full mathematical and implementation details,
and the [Thermal Oxidation](https://viennatools.github.io/ViennaPS/models/prebuilt/oxidation.html)
page of the ViennaPS documentation for all model parameters.
