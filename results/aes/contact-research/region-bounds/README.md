# Fixed-pose bounds on optional contact regions

Lifting a flat plate through the two unequal pads of the archived face-partition control produced 24 poses where a coarse geometric cover left the existence of a support unresolved. At a component tolerance of 1 N and 0.015 N·m on each body, the shared-stiffness law allowed the program to omit discovery at one of those poses. Local additive pressure allowed eight omissions. Relaxing the tolerances to 12 N and 0.15 N·m allowed actual loaded supports to be omitted under both laws. The results below use the continuum elastic loads of the specified pads. [Per-pose data and timings](results.json)

| Force law | Per-component budgets | Poses with optional support | Certified without discovery | Certified with an actual omitted support | Largest accepted force / moment error |
| --- | --- | ---: | ---: | ---: | ---: |
| Shared linear stiffness | 1 N / 0.015 N·m | 24 | 1 | 0 | <10⁻¹³ N / <10⁻¹⁵ N·m |
| Additive local pressure | 1 N / 0.015 N·m | 24 | 8 | 0 | 0.00456 N / 0.00000496 N·m |
| Shared linear stiffness | 12 N / 0.15 N·m | 24 | 23 | 9 | 7.50 N / 0.110 N·m |
| Additive local pressure | 12 N / 0.15 N·m | 24 | 24 | 10 | 0.255 N / 0.00306 N·m |

The 40 fixed poses raise the plate from 64.5 to 103.5 µm in 1 µm increments, permuted before the queries. Sixteen poses had fully determined topology from the cover. The nominal pad heights are 75 and 90 µm. The shared law uses 10⁶ N/m per pair. The additive law uses pressure proportional to local vertical penetration, with coefficient 40 N/mm³, over projected area. Moments refer to origins at (0, 0, 0) and (2, −1, 3) mm in the same frame, with opposite body loads. Maximum errors in the table include both bodies, all six wrench components and rounding the returned load to 0.01 N and 0.01 N·mm.

## Geometric certificate

The source is a vertically extruded solid with a rectangular trim and a roof of the form z = f(x) − a y², with a > 0. The piecewise polynomial f has affine x charts and common endpoints. A finite horizontal plate covers the roof in plan. The certificate checks the footprint, lateral trim, roof thickness, plate thickness and end walls. For accepted inputs each vertical segment of overlap connects to the ridge y = 0 through the interior. A nonpositive ridge slice therefore separates all possible paths through the solid overlap. These conditions permit supports across adjacent source faces. [C++ certificate and load gate](../../../../include/nurbscontact/region_load_bounds.hpp)

The preprocessor splits each Bernstein span twice. At a pose, the largest ordinate in a cell gives an outer height bound. A positive endpoint evaluation supplies an interior penetration witness. The queries group contiguous possible cells. Within each group, positive first differences prove a rise, negative first differences prove a fall, and nonpositive second differences prove concavity over a polynomial span. A rise followed by at most one concave segment and a fall admits at most one positive interval. Continuity is checked by sharing the boundary ordinate across spans. A possible block with an unresolved rise after a fall triggers full discovery. The quartic control hides two maxima in one coarse block and takes this fallback. After refinement it returns two confirmed supports. Adjacent increasing and decreasing source faces joined inside a support return one component. Clipping the plate through the domain or allowing contact with its far wall triggers fallback.

Each certified block supplies an x interval, a depth ceiling D, and a bound √(D/a) on |y|. Symmetry gives a vertical resultant through y = 0. For the shared law the vertical chord is bounded by D, and the projected area's centroid lies inside the x interval. For the additive law the pressure is bounded by K D on a rectangle of width Δx and height 2√(D/a). The interval for each signed moment uses its own lever arm and body origin.

Confirmed circular pads receive an analytical local evaluation. For cap height h above the plate and apex at x = c, the full-stiffness normal force is K h under the shared law and K π h²/(2a) under additive pressure. The line of action passes through c. Rational source coefficients and outward-rounded binary64 operations enclose confirmed loads and all prequery bounds. For shared stiffness the gate tests the lower and upper requested bands after multiplication by the number of active regions. For the additive law it encloses each optional contribution together with zero. It checks every force and moment band for both bodies before returning confirmed loads. The separate all-optional case includes complete separation. An exhaustive subset check on 400 randomized budget decisions and a prior-integration-error rejection exercise the mechanical gate.

## Independent checks and timing

The study exported the continuous roof through the existing STEP generator, reimported it, then intersected it with the plate in Open CASCADE. All 40 component counts matched. For every analytical disk, the study checked its complete footprint, maximum depth, both full-load boxes and its membership in at most one candidate. It compared the archived fixed-96 numerical CAD results at the original pose across eight one-face and split-face geometries. All eight counts agreed. The largest numerical component differences from the analytical load were 0.000469 N and 0.0000469 N·m. These archived integration deviations and the retrospective reducer deletion examples are separate from the input bounds used for certification. [Archived face-partition data](../face-partition/static.json) · [Reducer deletion data](../shared-load/results.json)

The direct curved-triangle comparison divides each quadratic cap into two triangles retaining the source polynomial and diagonal trim. It reconstructs each height polynomial from its six Lagrange values, caches its interior and edge maxima and tests strict positivity on their shared edge to join loaded pieces. A Bernstein upper bound removes the intervening cubic valley at all replay heights. At a given plate lift, cap regions and seam crossings can therefore be resolved by threshold comparisons on cached rational values. The STEP and triangle paths receive the same candidate cover, force law, local circular-cap integral and optional-region rule. The direct triangle path also has a replay using its cached geometry alone. This control applies to a vertically translated plane and these polynomial spans.

The paired online replays traverse the 40 independent poses in both execution orders. Their clocks include queries, reported-load construction, budget decisions and any necessary full discovery. With the tighter tolerances, the additive gate reduced STEP Boolean discoveries from 24 to 16 and reduced total time in both orders. The shared gate saved one query and took longer in both orders. Cached curved-triangle discovery cost less than the gate for both laws. The median geometric-cover query took 0.172 ms through the Python bridge. The median decision including the local evaluator took 2.09 ms, and the median independent STEP common and volume calculation took 99.5 ms. These timings describe this Python/C++ replay on the recorded host. [Run records](results.json)

| Discovery and law | Resolve every optional pose, s | Apply the budgets, s | Direct cached triangle queries alone, s |
| --- | --- | --- | --- |
| STEP Boolean, shared | 2.280 / 2.295 | 2.391 / 2.330 | — |
| STEP Boolean, additive | 2.366 / 2.324 | 1.849 / 1.855 | — |
| Curved triangles, shared | 0.0667 / 0.0663 | 0.0974 / 0.1036 | 0.0581 / 0.0568 |
| Curved triangles, additive | 0.0682 / 0.0726 | 0.1093 / 0.1061 | 0.0772 / 0.0728 |

The reference calculations and STEP export/import are outside the online timers. Source-cover and triangle-cache preparation took 1.65 and 10.36 ms, respectively. These are fixed-pose workloads. General rotated solids, frictional or rate-dependent loads, unstructured trims and implicit trajectories require additional geometric and mechanical bounds.

## Reproduction

From the repository root, with NumPy, cadquery-ocp and a C++20 compiler installed, run the following command. On Windows the script uses CMake and Visual Studio. Temporary STEP files are generated from the archived source procedure.

```powershell
python benchmarks/aes/region_bounds.py results/aes/contact-research/region-bounds/results.json --build-dir build/aes-region-bounds-bridge
```
