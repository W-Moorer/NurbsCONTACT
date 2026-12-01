# Resolving Transient Support in Rigid-Body Contact on Trimmed CAD Surfaces

[Manuscript PDF](Residual-Aware-CAD-Contact.pdf) · [LaTeX source](Residual-Aware-CAD-Contact.tex) · [Benchmark protocol](../../benchmarks/aes/protocol.md) · [Measured results](../../results/aes/)

The source follows the Elsevier CAS single-column layout of the ICRL `CoFlexSim-AES` manuscript. Add the confirmed author order, affiliations, and corresponding author before preparing the submission metadata.

For case selection, the [mechanism and response atlas](../../results/aes/candidate-curves/atlas.pdf) shows 25 operating cases and their Blender assembly, motion and contact views. The [Chinese selection guide](../../results/aes/candidate-curves/README.md) links each figure to its synchronized solver histories and validation record.

## Research status

The paper develops a conservative test for changes in overlap topology on trimmed CAD solids. For convex paraboloidal pads against a covering plane, a second result eliminates the surface coordinates from the support decision. The free-body experiment measures the angular impulse lost when a support appears and disappears within a step. The single-axis rotor compares the cost of the scalar reduction, a general CAD search and localized patch CCD at the same peak-moment error threshold. [Proof, controls and reproduction commands](../../results/aes/contact-research/rotating-events/README.md)

The reducer, cam and rail studies document the underlying contact backend and its engineering applications. The earlier outline and argument map record the development of that backend. [Backend outline](Trimmed-CAD-Contact-Outline.md) · [Regional studies](../../results/aes/contact-research/four-studies.md) · [Earlier argument map](Manuscript-Argument.papergraph) · [CPU baseline workflow](../../wiki/RigidContactBackend.md#如何使用和更新四线程基线)

## Build

From the repository root, run `python benchmarks/hht/paper.py results/hht` with XeLaTeX, BibTeX, and `latexmk` on `PATH`. The build uses the figures here and publishes the same PDF in this directory and at `docs/manuscript.pdf`. The template uses Times New Roman, Arial, and Consolas and the TeX Live STIX Two Math font.

The sampled-contact section uses the [cam accuracy and representation experiments](../../results/aes/resident-cam/accuracy-study.md) and the [shared-shaft reducer comparison](../../results/aes/resident-reducer/README.md). Both reports include the Python commands used to reproduce the response figures.

## Contact models and figure sources

| Manuscript figure | Geometry or reference data |
| --- | --- |
| [Free rigid body](figures/free-rigid-footprints.pdf) | Two trimmed quadratic pads and an independent six-degree-of-freedom solution |
| [Rotor and clipped plane](figures/rotor-support-model.pdf) | [Four switches and balanced timing experiment](../../results/aes/contact-research/rotating-events/bisection.md) |
| [Perforated plate](figures/aperture-rim-model.pdf) | [Original STEP solids, reference intersections and three rim passages](../../results/aes/contact-research/aperture/README.md) |
| [Equipment mounting](figures/equipment-base-model.pdf) and [foot reactions](figures/equipment-base-reactions.pdf) | [Nine configurations, native and curved-triangle comparisons, independent dynamics and sampled reactions](../../results/aes/contact-research/support-base/README.md) |
| [Guided shoe](figures/two-rail-shoe-model.pdf) | [Native ruled spans and quadratic triangles](../../benchmarks/aes/secondary_events.cpp) |
| [Manchester wheel and rail](figures/manchester-wheel-footprints.pdf) | [Published CONTACT right-wheel report](https://github.com/eve70a/CONTACT/blob/5644061ade1b0214e7ce70d780066f630d05f782/examples/mbench_a22_right.ref_out) and [21 pose comparisons](../../results/aes/contact-research/secondary-events/manchester-pose-sweep.json) |

The following commands rebuild the seven vector figures from the repository root. The Manchester replay requires the [Manchester profile archive](https://www.cmcc.nl/downloads/manch-benchmark.zip) at the indicated path. Its script obtains the pinned CONTACT report if needed and checks both hashes. It uses the reported heights and poses. Pressure maps come from the original report; their loaded-cell counts are checked before rendering.

```powershell
python benchmarks/aes/manchester_pose_sweep.py build/aes-contact-studies/manchester.zip build/aes-contact-studies/mbench_a22_right.ref_out
python benchmarks/aes/manchester_footprint_figure.py build/aes-contact-studies/manchester.zip build/aes-contact-studies/mbench_a22_right.ref_out
python benchmarks/aes/support_model_figures.py rocking aperture equipment reactions shoe
python benchmarks/aes/rotor_schematic.py
python benchmarks/hht/paper.py results/hht
```

The manuscript also retains the existing geometric renderings of the primitive contacts, cam, spur pair and reducer. Numerical errors and timings appear in the text and tables.
