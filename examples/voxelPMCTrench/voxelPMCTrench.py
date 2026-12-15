# voxelPMCTrench.py: a trench etched in SF6/O2 by the ViennaPS
# cell set through Process, like any other process model. The cells hold one Si
# atom each (dx = 0.271081 nm); the chemistry is the level set's own mechanism
# file. The same case as voxelPMCTrench.cpp.
#   python voxelPMCTrench.py [nm of blanket etch, default 5]
# Writes initial.vtp, final.vtp (the domain's surface, rebuilt from the cells)
# and cells.vtu (the cells: FillingFraction and Material).
import os
import sys

import viennaps as ps

ps.setDimension(2)

etch = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0  # nm of blanket etch

# the trench: 20 nm opening in a 10 nm mask, the cells one Si atom each
dx = 0.271081
domain = ps.Domain(gridDelta=dx, xExtent=40.0, yExtent=40.0)
ps.MakeTrench(domain, trenchWidth=20.0, trenchDepth=0.0, maskHeight=10.0).apply()
domain.saveSurfaceMesh("initial.vtp")

# the chemistry: the mechanism file the level set reads
here = os.path.dirname(os.path.abspath(__file__))
mech = ps.ChemicalMechanism.fromFile(
    os.path.join(here, "..", "surfaceChemistry", "reactions", "sf6o2.mechanism.json")
)
# the blanket etch rate of the mechanism's steady state, for the time step
# (300 steps per nm, as in the drivers) and the duration
gamma = mech.sourceFluxes("Si")
theta = mech.solveCoverages(gamma, [0.0] * len(mech.coverageNames))
rate = abs(mech.growthRate(gamma, theta))
print(f"blanket etch rate {rate} nm/s")

p = ps.VoxelPMCParameters()
p.chemistry = ps.VoxelPMCChemistry.Mechanism
p.Mechanism.mechanism = mech
p.Mechanism.radiiNm = {"F": 0.147, "O": 0.152}  # van der Waals
p.Run.timeStep = 1.0 / (300.0 * rate)
p.Run.depthBelow = etch + 20.0  # substrate under the surface, nm
p.Run.coverAbove = 4.0  # gas over the mask, nm
p.seed = 1

model = ps.VoxelPMCModel(p)
ps.Process(domain, model, etch / rate).apply()
print(f"{model.getSteps()} steps")

domain.saveSurfaceMesh("final.vtp")
model.getCellSet().writeVTU("cells.vtu")
