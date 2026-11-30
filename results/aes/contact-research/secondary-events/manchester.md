# Secondary support on the Manchester S1002/UIC60 profiles

The archived right-wheel S1002 and right-rail UIC60 profile coordinates produce two separated transverse overlaps at a fixed +5.0 mm lateral offset and zero roll. The primary peak of wheel height minus rail height lies at rail coordinate −23.29224 mm. A second peak toward the gauge side lies at −33.86869 mm and first touches after 4.12461 µm of additional approach. The two components would first join at 39.93742 µm. This offset was selected after inspecting the profile geometry for a separated pair of maxima. [Original Manchester benchmark archive](https://www.cmcc.nl/downloads/manch-benchmark.zip) · [Inputs and results](manchester.json)

The replay uses shape-preserving cubic Hermite interpolation through the published coordinates, the benchmark wheel-coordinate sign correction, 1,435 mm gauge, the rail’s native 1:40 inclination and a 14 mm gauge-point drop. It restricts the comparison to the single-valued rail head on [−42.75, 29.00] mm. Over 10 ms the prescribed vertical approach in mm is $0.012 - 0.010[(t-0.005)/0.005]^2$, measured from first touch on the source profiles. At the start and finish the primary interval spans [−24.36012, −22.30013] mm. At maximum approach the two intervals are [−34.39897, −33.31793] and [−26.09566, −20.93787] mm. These are overlaps of extruded transverse graphs. The pulse and force law are manufactured and supply a numerical control using published profile data. The benchmark does not supply a measured trajectory or force for this pulse.

The source control evaluates the difference of the cubic curves on their 498 common knot intervals. The P2 control interpolates both curves separately at each uniform strip’s two endpoints and midpoint, constructs two six-node triangles on each surface, and compiles each checked triangle pair to its exact transverse polynomial. The native sweep extracts derivative roots and knot extrema, covers every critical height and isolates possible events to 0.1 ns. Every control finds one component at both endpoints, two at maximum approach and two crossing brackets using 111 temporal bound evaluations. SciPy differentiation of the source piecewise polynomial and analytical inversion of the prescribed closure independently give entry at 0.562829338 ms and release at 9.437170662 ms. The native source bracket midpoints differ from these values by at most 0.00046 ns. [Native sweep](../../../../benchmarks/aes/secondary_manchester.cpp) · [Independent evaluation](../../../../benchmarks/aes/secondary_manchester.py)

For each active interval the reporting script integrates positive depth and its first moment across the polynomial pieces, evaluates the vertical chord at the overlap centroid, and shares a $10^6$ N/m spring equally across the active intervals. Signed roll moment about the wheelset centre uses the lateral lever arm from the laterally displaced wheelset centre to each centroid. Doubling the time quadrature from 24 to 48 nodes per smooth interval changes the source impulse by less than $5\times10^{-12}$ N·m·s. Peak magnitude is a numerical estimate using interior extrema and one-sided endpoint probes. The signed moment and impulse are reactions from the tested right-wheel pair alone. [Recorded impulses, peaks and time brackets](manchester.json)

| Right-wheel profile representation | Maximum time error (µs) | Peak absolute moment (N·m) | Signed angular impulse (N·m·s) |
| --- | ---: | ---: | ---: |
| Source cubics | 0.00000046 | 7.222153 | −0.049736403 |
| 64 P2 strips | 6.269 | 7.206073 | −0.049601422 |
| 128 P2 strips | 1.697 | 7.220196 | −0.049716814 |
| 256 P2 strips | 2.747 | 7.225982 | −0.049762154 |
| 512 P2 strips | 0.374 | 7.221793 | −0.049734075 |
| 1,024 P2 strips | 0.417 | 7.222661 | −0.049739780 |

The P2 error varies with the position of a uniform grid relative to the peaks. The 512- and 1,024-strip controls both recover crossing times within 0.42 µs and peak moment within 0.00052 N·m.

```powershell
cmake --build build/secondary-study --config Release --target nc_secondary_manchester
python benchmarks/aes/secondary_manchester.py build/aes-contact-studies/manchester.zip build/secondary-study/Release/nc_secondary_manchester.exe
```


## Continuous point queries on the same profile

Give each fixed surface station exact time intersection with the source profile. The second loaded interval at peak approach is 1.081042 mm wide. Every earlier loaded interval on that well during the pulse lies inside it. For a uniform station lattice with pitch h and phase in [0,h), the set of phases reaching that interval has length min(h,1.081042 mm), by projection modulo h. With 32 stations the spacing is 2.242188 mm and the exact missed fraction over phases is 51.7863%. In the 4096-phase replay, 2122 phases miss the event. With 64 stations the measured count is 146 of 4096. At 128 all phases detect contact, but entry is delayed by as much as 0.67318 ms. These are deterministic fractions over deliberately shifted grids on the stated input. They isolate the spatial sampling issue in point-based continuous contact. The protocol does not time a separate published simulator. [Continuous point detection and penalty loads](https://viterbi-web.usc.edu/~jbarbic/ccd-toh/) · [Phase sweep](manchester.json)
