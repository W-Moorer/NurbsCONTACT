# Direct bisection on the rotating-pad control

Direct bisection is faster than interval subdivision when the minimum signed height and its monotone half-arcs are available. At a common angular tolerance of $2\times10^{-7}$ rad, four binary64 point-value bisections and the interval-window search return identical switch angles, peak moments, angular impulses and sampled speeds. Their median online closed-loop costs are 1.302 and 2.125 ms. The general localized Chen comparison takes 216.28 ms on this repeat. These timings apply to the manufactured rotating fixture and its specialized scalar reduction. [Measurements](bisection.json) · [Geometry, load law and independent DOP853 reference](chen.md)

The pad’s signed maximum depth at rotor angle $\theta$ is

$$D(\theta)=(r-kv_e^2)\cos\theta-H+\frac{\sin^2\theta}{4k\cos\theta},$$

where $v_e$ is the projection of zero into the pad’s transverse interval after clipping to the plane. An interval test covers the complete arc for each of the three pads. One pad stays loaded. For the other two the derivative sign is known on each half-arc, and four endpoint evaluations check the half-arc signs using their symmetry. A binary64 midpoint needs one cosine after algebraic reduction. The outward-rounded midpoint variant uses the same interval arithmetic as the complete window search and requires a definite sign at every midpoint. The separate reflection control uses the exact even symmetry of $D$ to reuse the two entry angles on release. It integrates release times under feedback independently.

| Method | Midpoint values or window bounds | Preparation (µs) | Detection (ms) | Closed loop (ms) | First closed loop including preparation (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Binary64 bisection on both halves | 80 points | 75.4 | 0.0211 | 1.302 | 1.553 |
| Outward-rounded bisection on both halves | 80 points | 67.0 | 0.2418 | 1.367 | 1.572 |
| Full interval-window search | 204 bounds | 66.1 | 0.8964 | 2.125 | 2.638 |
| Binary64 bisection with mirrored release | 40 points | 73.9 | 0.0205 | 1.163 | 1.490 |
| Localized Chen | 60 refinement midpoints | 96.9 | 214.92 | 216.28 | 211.97 |
| Localized Chen with cached endpoint rotations | 60 refinement midpoints | 73.1 | 243.22 | 245.22 | 250.44 |

Each Chen variant additionally makes 16 official calls visiting 74 queue nodes, checks 12 negative results on the original arc and makes 74 posed depth checks including its 60 refinement midpoints. Both versions return identical trajectories. Hoisting the two endpoint rotation bounds outside the nine-pole loop reduces the number of trigonometric enclosure evaluations from 288 to 32 and the median chord-construction time from 1.463 to 1.266 ms. The corresponding official OBB searches take 213.18 and 241.63 ms. The six block medians for the complete Chen solves span 178.58–335.64 and 174.89–272.89 ms, respectively. These measurements support a reduction in chord preparation work; variability in the official search dominates the complete timings.

At the common tolerance all four scalar controls recover the free-rotor switches within 1.901 ns of the independent reference. Their rotor/base peak moment errors are $6.88\times10^{-7}$/$2.10\times10^{-7}$ N·m, and their largest rotor/base angular-impulse component errors are $6.44\times10^{-9}$/$3.31\times10^{-9}$ N·m·s. Both Chen versions give 0.164 ns, peak errors of $4.38\times10^{-8}$/$1.33\times10^{-8}$ N·m and impulse errors of $5.98\times10^{-10}$/$2.78\times10^{-10}$ N·m·s. All six runs also pass the common normal-force, moment, impulse, speed and timing checks for prescribed rotation. [Numerical outputs and work counts](bisection.json)

The timing harness uses six position-balanced Williams orders, covering each ordered pair of different methods once as immediate neighbours. Each method starts a separate process within every block, prepares its assets, and runs the same geometry and mechanics four times. The table reports the median of the six block medians for the last three repeats; the first-run column includes setup. Closed-loop time includes the complete detector and feedback solve. Process startup, the separate prescribed-motion solve and result serialization are outside this timer. Both scalar searches skip construction of unused surface control nets. The JSON preserves each first run, all repeat timings, a coarser tolerance check and per-body outputs. [Timing harness](../../../../benchmarks/chen/secondary_rotating_bisection.py)

```powershell
cmake -S benchmarks/chen -B build/rotor-bisection -DTDIB_SOURCE_DIR=G:/NurbsCONTACT/build/tdib-ccd -DEIGEN_INCLUDE_DIR=C:/vcpkg/installed/x64-windows/include/eigen3
cmake --build build/rotor-bisection --config Release --target nc_secondary_rotating
python benchmarks/chen/secondary_rotating_bisection.py build/rotor-bisection/Release/nc_secondary_rotating.exe
python benchmarks/aes/rotor_schematic.py
```
