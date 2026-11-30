# Secondary support during a loaded two-rail trajectory

A guided 10 kg shoe bears on two fixed horizontal rails. One of its two contact faces has two curved wells. A second region on this face appears and disappears while both rail pairs continue to carry positive load. Across 54 ms, the independent reference gives four entries and three releases. Two trial continuations enclose a crossing even though the secondary support has the same state at both trial endpoints. The first entry and release occur at 2.112495 and 7.795646 ms.

## Geometry and force law

Each opposing face is a graph of height against the transverse coordinate, extruded over a width of 31.25 mm. Two adjacent quadratic Bézier spans tile the left face, and one span covers the right face. Each span has width 62.5 mm and terminates at a ridge of height 0.9765625 mm. With length unit $h=2^{-20}$ m, the minima are $-80h$ and $38h$ at transverse coordinates −0.53125 and −0.46875 m on the left and $-70h$ at +0.53125 m on the right. The trim is rectangular. The rigid motion is vertical translation, with closure positive downwards. A force of $150h\times10^6$ N acts downwards, and the initial closure and downward velocity are 0 m and 0.020 m/s. These binary-exact profile controls and critical heights allow the two encodings to describe the identical geometry.

The reference uses one spring of stiffness $10^6$ N/m per rail, distributed equally among that rail’s active regions. For each region its load is proportional to the vertical chord through the volume centroid. With a symmetric parabolic overlap this chord is the separation of the plane and the parabola at its vertex. Roll is constrained, and the reported reaction moment about the shoe centre has signed lever arm $-x$. The code obtains both rail forces and this moment through the project’s regional force assembler. At the 541 archived instants the two rail forces remain above 31.57 and 22.03 N. The case isolates the mechanism of secondary support with geometry on one common face. It is a manufactured guided shoe, with a vertical regional normal law and no friction. [Force assembly](../../../../src/contact_dynamics.cpp) · [Geometry and trajectory](../../../../benchmarks/aes/secondary_events.cpp)

## Detection and local substepping

For vertical relative translation of a ruled graph against a covering plane, a connected sublevel component can change at a material endpoint or a stationary height. The offline stage extracts these values from the continuous face, including spans that do not initially intersect. The spatial solver clips each curved span analytically, joins positive intervals at material interfaces, and integrates the depth and first moment on each component. The P2 control builds two curved six-node triangles per source span. Its compiler verifies the rectangular trim and all projected midsides, checks extrusion from all six heights, and intersects the resulting common quadratic directly against the plane. Both representations cache this reduction. They therefore share the same online local search. [Profile geometry](../../../../include/nurbscontact/secondary_contact_profile.hpp) · [Implementation](../../../../src/secondary_contact.cpp)

The solver encloses the trial closure on time intervals using the repository’s outward-rounded interval arithmetic for sine and cosine. For every material critical height it discards intervals with a definite sign and bisects the rest. A transverse crossing is verified by a strictly signed velocity enclosure and opposite endpoint signs. The driver then advances to the bracket midpoint, projects onto the critical height, evaluates the one-sided load on both rails, and sweeps the corrected continuation. Each accepted branch here has affine force and moment in closure, which gives an analytical dense path for the scalar mass and a closed-form integral of its moment. The root isolation interface also returns possible grazing and sustained-zero windows. This driver requires a transverse crossing and reports ambiguous windows or exhausted subdivision budgets. General trim, rotation, damping and tangential contact require their own geometric covers and path bounds. [Sweep API](../../../../include/nurbscontact/secondary_contact.hpp)

## Independent reference and errors

The reference integrates position, velocity and angular impulse using SciPy DOP853 and an independently coded spring law. Directional roots locate entries and releases. Velocity roots and one-sided endpoint values capture extrema of the signed moment. Halving the maximum reference step from 100 to 50 µs changes the largest event time difference by $2.36\times10^{-16}$ s, peak absolute moment by $8.53\times10^{-14}$ N·m and impulse by $2.51\times10^{-14}$ N·m·s. The reference peak absolute moment is 25.42919988 N·m, and its signed angular impulse is −0.275463233 N·m·s. [Reference and reproduction script](../../../../benchmarks/aes/secondary_reference.py)

| Method | Macro step | Local time tolerance | Largest event time error | Peak absolute moment error (N·m) | Angular impulse error (N·m·s) | Maximum sampled closure error (µm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Endpoint evaluation | 9 ms | — | No event isolation | 0.3655 | 0.28415 | 70.06 |
| Endpoint evaluation | 10 µs | — | No event isolation | 0.002817 | 0.002123 | 0.4277 |
| Swept CAD and P2 | 9 ms | 10 µs | 2.992 µs | 0.0002314 | 0.00002229 | 0.04609 |
| Swept CAD and P2 | 9 ms | 100 ns | 28.49 ns | 0.000001912 | 0.000001538 | 0.0004036 |
| Swept CAD and P2 | 9 ms | 1 ns | 0.6173 ns | $9.39\times10^{-8}$ | $2.24\times10^{-8}$ | 0.00001032 |
| Swept CAD and P2 | 4.5 ms | 1 ns | 0.2107 ns | $3.45\times10^{-8}$ | $5.07\times10^{-9}$ | 0.000003878 |

At 9 ms and 1 ns, both representations require 848 interval-bound evaluations, 39 spatial span evaluations, seven rejected trial continuations, seven resweeps after changes of branch, and 13 accepted substeps. Recorded CPU times cover scene setup and the full 54 ms trajectory through integration of reaction moment. Trace serialization is outside the timer. The archive gives each first run, nine same-process repeats, and the ten-run cost per trajectory inclusive of preparation. These short, sequentially timed runs use the same online code on both representations. The accuracy gain comes from temporal detection and load redistribution. [All timings and errors](results.json) · [Sampled trajectories and rail reactions](trajectory.csv)

The separate prescribed pulse from the outline has two continuously loaded regions, a temporarily positive quadratic third depth and a pair moment of 90 N·m outside the event. With a 0.1 ns tolerance the detector finds 4.000000022 and 5.999999978 ms, a peak moment change of 29.999999999 N·m in magnitude, and a signed impulse change of −0.0599555542 N·m·s. The analytical targets are 30 N·m and −0.0599555556 N·m·s.

## Reproduction

From the repository root, on Windows with a Visual Studio Release build:

```powershell
cmake -S . -B build/secondary-study -DNC_WITH_OCCT=OFF -DNC_WITH_TBB=OFF
cmake --build build/secondary-study --config Release --target nc_secondary_events
build/secondary-study/Release/nc_secondary_events.exe --self-test
python benchmarks/aes/secondary_reference.py build/secondary-study/Release/nc_secondary_events.exe
```
