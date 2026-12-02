# Resolving Transient Support in Rigid-Body Contact on Trimmed CAD Surfaces

[Manuscript PDF](Residual-Aware-CAD-Contact.pdf) · [LaTeX source](Residual-Aware-CAD-Contact.tex) · [Benchmark protocol](../../benchmarks/aes/protocol.md) · [Measured results](../../results/aes/)

The source follows the Elsevier CAS single-column layout of the ICRL `CoFlexSim-AES` manuscript. Add the confirmed author order, affiliations, and corresponding author before preparing the submission metadata.

For case selection, the [mechanism and response atlas](../../results/aes/candidate-curves/atlas.pdf) shows 25 operating cases and their Blender assembly, motion and contact views. The [Chinese selection guide](../../results/aes/candidate-curves/README.md) links each figure to its synchronized solver histories and validation record.

## Research status

The paper develops a conservative test for changes in overlap topology on trimmed CAD solids. For convex paraboloidal pads against a covering plane, a second result eliminates the surface coordinates from the support decision. The free-body experiment measures the angular impulse lost when a support appears and disappears within a step. The single-axis rotor compares the cost of the scalar reduction, a general CAD search and localized patch CCD at the same peak-moment error threshold. [Proof, controls and reproduction commands](../../results/aes/contact-research/rotating-events/README.md)

The manuscript opens with measured cam force and moment. The methods section introduces the CAD queries, contact-onset bracket and implicit force check before the free-body, rotor and industrial reducer results.

## Build

From the repository root, run `python benchmarks/hht/paper.py results/hht` with XeLaTeX, BibTeX, and `latexmk` on `PATH`. The build uses the figures here and publishes the same PDF in this directory and at `docs/manuscript.pdf`. The template uses Times New Roman, Arial, and Consolas and the TeX Live STIX Two Math font.

## Figures and source records

| Study | Source data and reproduction |
| --- | --- |
| Eccentric cam | [Six measured turns, force crossings, four simulation curves and high-order geometry control](../../results/contact_validation/measured-four/extensions/README.md) |
| Free rigid body | [Independent Newton–Euler reference, single-step, event-guided and uniform-step outputs](../../results/aes/contact-research/rotating-events/free-rigid.json) |
| Free-body response histories | [Accepted HHT step endpoints, independent integration and two common-wrench engine runs](../../results/aes/candidate-curves/cases/F01.json) · [signed moments on the common grid](../../results/aes/candidate-curves/cases/F01.csv) |
| Additional primitive checks in the repository | [Original 125 µs displacement and force traces for CAD/HHT, MuJoCo, Drake and RecurDyn](../../results/aes/analytic-traces/) |
| Single-axis rotor | [Exact boundary, direct patch CCD comparison, rotor speeds and timing protocol](../../results/aes/contact-research/rotating-events/bisection.md) |
| Two-stage reducer | [Fixed-pose STEP torques, helical component bounds and five-second CAD, mesh and RecurDyn histories](../../results/aes/contact-research/industrial-cases/reducer-curved/direct-rays/README.md) |

All figures are present in the repository. To regenerate the comparisons and the helical section from the archived outputs, run `python benchmarks/aes/transient_support_figures.py build/native-rays/n6` from the repository root. The last argument is the directory containing the expanded six-subdivision ray meshes. The script verifies the hashes in the [asset manifest](../../results/aes/contact-research/industrial-cases/reducer-curved/direct-rays/assets.json) before sectioning the two helical gears. The [mesh preparation instructions](../../results/aes/contact-research/industrial-cases/reducer-curved/direct-rays/README.md) describe how to rebuild those assets.

Run `python benchmarks/aes/paper_diagrams.py docs/AES/figures` to regenerate the method diagrams. The residual diagram uses a scalar HHT worked example. The onset diagram reads the ordinary sweep for the offset disk in the [STEP onset records](../../results/aes/event-accuracy.csv) and checks its bracket against the analytical rim distance.

The [earlier backend outline](Trimmed-CAD-Contact-Outline.md), [argument map](Manuscript-Argument.papergraph), [regional support studies](../../results/aes/contact-research/four-studies.md) and [sampled-contact results](../../results/aes/resident-reducer/README.md) document additional experiments.
