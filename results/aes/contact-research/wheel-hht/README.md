# Wheelset reactions and residual-based contact scheduling

A rigid wheelset is free to heave and roll on two fixed rails. A time-varying eccentric load drives two roll cycles over one second, starting at static equilibrium under a 20 kN axle load. The reference reactions on both rails exceed 2.2 kN throughout the archived trajectory. This experiment uses the Manchester S1002 and UIC60 coordinates in a reduced vertical elastic-foundation model. The simulated motion and reactions are same-law predictions. The source archive describes a separate rolling contact benchmark. [Manchester data](https://www.cmcc.nl/downloads/manch-benchmark.zip) · [Source paper](https://doi.org/10.1080/00423110701790749)

## Geometry and dynamics

The wheel file puts the flange back at +70 mm. Reverse its transverse coordinate to match Fig. 6.8 of the specification. Place the gauge at 1,435 mm measured 14 mm below the rail top, use 1,360 mm flange-back spacing and the published 70 mm tape-circle offset. The rail profile includes its inclination. Use the rail-head interval from -42.75 to 29 mm and a 3.5 mm wheelset lateral displacement. PCHIP interpolates the tabulated sections. Sample the ends and midpoints of 256 uniform spans per rail to define a continuous quadratic section. The source evaluator uses the quadratic along the strip. The triangle evaluator queries the six-node shape functions on its two extruded halves. The station locations and offline geometry information are identical. Both evaluators compute and cache the initial lever arms and clearances. All subsequent heave and roll queries use these material columns. This is a measured-coordinate profile fit, with vertical forces and linearized roll, no rolling, yaw, friction or rail flexibility. [Input and static equilibration](../../../../benchmarks/aes/wheel_profile_input.py) · [Native evaluation](../../../../benchmarks/aes/wheel_hht.cpp)

The axle mass is 1,500 kg, roll inertia 600 kg m² and roll reference length 0.75 m. Each station applies a vertical force proportional to its positive penetration, with stiffness per metre of 2 × 10¹⁰ N/m² times the transverse integration width. Both generalized coordinates are measured in metres. Reactions are resolved as wheelset vertical force and axle moment, the two signed rail vertical forces and the moments about the individual rail origins. The output CSV uses positive-up forces on each actual body. Both fixed rails therefore have downward reactions. The nonzero moments about rail origins differ from the axle moment.

## Force bounds in the implicit step

On a tile, cache the affine load and tangent obtained using the anchor state's active columns. For a station with anchor depth d, unchanged branch means its affine force is exact in real arithmetic. If its depth changes by at most s, the one-sided spring residual has magnitude at most k max(0,s−|d|). This follows by taking the distance travelled past zero on either crossing. Replace |d| by the smallest absolute depth in the tile, and bound s by the absolute heave change plus the largest absolute dimensionless arm times the absolute scaled-roll change. Multiply summed force radii by absolute lever arms for each requested moment. The implementation adds roundoff allowances for both the direct and cached sums and recomputes all tiles if final budgets fail. The greedy selector resolves pairs until every requested row passes its tolerance. The greedy choice provides a feasible subset. A zero force request evaluates all columns directly. HHT includes both current and previous accepted force radii in the generalized residual, including line-search comparisons. Bounds on a trial force concern the current configuration. Accumulated error in an accepted trajectory is a separate observable. [Multi-output selector](../../../../include/nurbscontact/contact_scheduler.hpp) · [HHT](../../../../src/hht.cpp)

## Measured accuracy and cost

At 0.5 ms with 48 stations per strip, the scheduled strip evaluates 8,630,160 columns against 98,328,576 for direct integration, but requires 4,333 force calls against 4,001 and 332 tight reevaluations. Median initialization plus integration costs over six runs were 0.425 s direct, 0.456 s with exact-active local reuse and 0.812 s with scheduling. For curved triangles the corresponding values were 0.415, 0.467 and 0.836 s. Dense evaluation skips cache construction for active margins and does not invoke the selector. Local reuse can accept an unchanged active set independently on any strip. Counting saved columns alone would favour an implementation that takes longer.

An untimed independent audit of every scheduled trial compares its returned generalized vector and all requested physical components to a full same-pose column evaluation. Maximum same-pose force and moment differences are 0.01091 N and 0.00807 N m. On the accepted trajectory, maximum axle-moment difference against direct HHT is 0.01911 N m. Against an independent DOP853 trajectory it is 169.01 N m, on a peak of approximately 10,806 N m. Halving only the HHT step reduces the direct discrepancy from 169.01 to 51.87 N m. Doubling only the stations gives 169.00 N m. The reference uses 96 stations per strip and relative tolerance 5 × 10⁻⁹. Joint reference refinement from 48 stations and 2 × 10⁻⁸ changes the maximum sampled axle moment by 0.00830 N m. These refinements compare numerical trajectories under the same model. [Coarse-step measurements](wheel-hht.json) · [Independent convergence](reference.json) · [Signed load histories](wheel-traces.csv)

The stricter cost comparison uses 15.625 µs HHT steps and 12 stations per strip. The common acceptance rule is at most 2 N in every requested force and 0.4 N m in every requested moment at 2,001 matched times against independent DOP853. All six configurations pass. The largest observed force error over these outputs is 0.178 N or less, and the largest moment discrepancy is below 0.165 N m. The smallest force and moment tolerances here apply only at the recorded instants. Each time below starts after the common scene text has been parsed, includes representation-specific geometry construction, initialization, and the entire one-second integration, and ends before trace serialization. Profile preparation from the ZIP is reported separately. Two timed runs per configuration were made in cyclic order. [Complete matched-cost runs](matched.json)

| Representation | Direct evaluation (s) | Exact-active local reuse (s) | Per-pair scheduling (s) |
| --- | ---: | ---: | ---: |
| Quadratic source strips | 4.19, 4.27 | 13.19, 13.18 | 21.12, 20.05 |
| Direct six-node triangles | 4.01, 3.93 | 12.86, 12.81 | 21.20, 20.27 |

This geometry admits an inexpensive direct force update from precalculated columns. Computing active-set and output bounds costs more. Both geometric representations support the same reuse and scheduler. The tests measure a two-coordinate prototype calling the repository's native HHT. General rotating STEP assemblies require their own geometric bounds and timings.

## Reproduction

From the project root with NumPy, SciPy, Python and a native Release compiler:

~~~powershell
cmake -S . -B build/aes-contact-studies/native -DNC_WITH_OCCT=OFF -DNC_WITH_TBB=OFF
cmake --build build/aes-contact-studies/native --config Release --target nc_wheel_hht
$wheelArgs = @("build/aes-contact-studies/native/Release/nc_wheel_hht.exe", "build/aes-contact-studies/manchester.zip", "build/aes-contact-studies/equilibrium", "results/aes/contact-research/wheel-hht")
python benchmarks/aes/wheel_hht_study.py @wheelArgs --reference-only
python benchmarks/aes/wheel_hht_study.py @wheelArgs --repeats 6
python benchmarks/aes/wheel_hht_study.py @wheelArgs --matched --repeats 2
~~~

The script downloads the original archive on first use, verifies its SHA-256, and requires the reference and native scene digests to agree before comparing trajectories.
