# Shim clearance under a rocking equipment base

A 120 kg base rests under gravity on three crowned feet. A fourth crowned stop has an adjustable shim clearance. A finite torque pulse rocks the base and unloads it again. The equations include translation in three axes, a normalized quaternion and three body-frame angular velocities. Each support supplies an independent frictionless normal spring. Changing the shim, the stop location or its trimmed bearing face changes the resulting motion and all four reactions.

## Geometry and loading

The body envelope is 0.64 × 0.48 × 0.30 m. Its center of mass starts at (0, 0, 0.18) m with identity attitude and zero velocity. The principal moments are (3.204, 4.996, 6.400) kg m². Foot centers in body-frame plan coordinates are (−0.205, −0.135), (0.205, −0.135) and (0, 0.180) m. The fourth stop is at (±0.16 or ±0.26, 0.120) m. The implemented sweep uses +0.16, +0.26 and −0.26 m. The initial compression of each primary spring is its static reaction divided by its stiffness, giving initial forces of 336.343, 336.343 and 504.514 N and zero contact moment about the COM.

On each support the material surface is $p=c+(u,v,30(u^2+v^2))$ in meters. The original rectangular chart has $|u|,|v|\leq0.006$ m. A straight trim joins (6,3) to (3,6) mm at the upper-right corner. The edge and vertex versions of the stop also impose $u\geq0.7$ mm and, for the vertex, $v\geq0.6$ mm. The vertical offset of each stop preserves its specified upright clearance. All trims remain convex. This is an exact unit-weight biquadratic Bézier chart. On $[-h,h]^2$ the control positions in either horizontal coordinate are $(-h,0,h)$, and each control height relative to the center is $30(b_i+b_j)$ for $b=(h^2,-h^2,h^2)$. The procedural source gives the same chart directly in power form.

The query plane is world $z=0$. A 1.0 × 0.8 m centered floor gives the identical answer. The entire set of queried material points lies within 0.36 m of the COM under any rotation. The prescribed horizontal force and duration bound horizontal COM travel from rest by 1.1 mm, so the floor trim always contains the projected witnesses.

Each active support applies $1.8\times10^6\max(-g_i,0)$ N vertically at the projected witness, where $g_i$ is its minimum world height. Forces are additive. The body receives gravity and a world-frame external wrench at its COM. The force amplitude is (17, −11, 0) N and the torque amplitude is (9, 65, 2) Nm, multiplied by $\sin^2(\pi t/0.045)$ until 45 ms. Integration continues to 120 ms. The three bearing feet remain compressed throughout the tested traces. The x tilt, yaw and lateral translations are unconstrained. Body angular impulse uses contact moment about the moving COM. Floor angular impulse uses the equal and opposite reaction about the fixed floor origin. The stop impulse integrates its scalar normal reaction.

## Matched representations and time policies

The CAD-side oracle minimizes a scalar convex quadratic over the original trimmed chart. It tries the unconstrained stationary point, then the trim segments when needed. The curved-element oracle fan-triangulates each pentagon into three P2 triangles. Each triangle obtains three vertex and three midedge positions from the source, converts them once to six vector power coefficients and stores them in material coordinates. At a queried pose the oracle minimizes the resulting scalar quadratic over the reference triangle and takes the lowest of its three minima. The affine UV restriction of a polynomial of total degree two is quadratic, so all twelve triangles retain the original crown exactly in real arithmetic. Each pad yields one reaction. Internal element seams contribute no reactions. A deterministic height and witness comparison separately queries directions that place the minimum in the interior, on the physical trims and at their corners.

Both representations call the repository's free-body, penalty-assembly and implicit HHT code with $\alpha=0$. They use the same source-chart interval guard to isolate the effect of replacing the force/witness oracle. The guard bounds the normalized cubic Hermite path of each corrected trial, bounds each pad's directional minimum with a feasible upper and convex tangent lower bound, and retries when a bound contains zero. The maximum trial width is 0.5 ms, with a 0.125 ms cap when the stop may carry load and a 4 µs cutoff when a pad's interval straddles zero. The output lists every accepted terminal candidate as [left time, right time, pad index, physical incidence], with incidence 0/1/2 for face/edge/vertex. An interval enclosure of the unconstrained station, compared with the two straight lower trims, establishes incidence throughout the terminal candidate. The endpoint crossing time is a linear interpolation inside the accepted bracket. The terminal bracket concerns the HHT trial trajectory. Independent trajectory error can exceed 4 µs.

Uniform controls use the same HHT equations, correction tolerance and endpoint force/impulse accumulation at 2 ms and 0.125 ms. The six production runs per configuration share identical forcing and initial conditions. The independent SciPy DOP853 solve uses Newton–Euler equations in world translation and body angular velocity, a direct Euclidean projection onto the chamfered box, and ODE states for all impulses. Its adaptive tolerance and maximum step are refined from $(2\times10^{-9},1\ \mathrm{ms})$ to $(10^{-11},0.5\ \mathrm{ms})$. The code refines sampled local extrema of its dense solution. Full results include both references, all event times, the minimum primary load, all terminal poses, absolute errors, work counts, wall times and the common physical accuracy checks.

## Cost boundary and reproduction

Setup starts at the in-memory procedural source and includes pad and trim creation, the optional P2 conversion, contact model construction and HHT construction. Integration time includes initial loads, all force and tangent assemblies, Newton iterations, rejected and accepted trials, geometry enclosures under the event policy, and physical outputs at accepted endpoints. Precomputed triangles persist for every query in that trajectory. For repeated use of identical geometry, setup is a one-time term and each new trajectory needs another integration. The application has no STEP exchange, mesh generator invocation, serialization, disk import or external preprocessing. The five timing repeats launch fresh processes, rotate and reverse the case order within a configuration, and time the compiled operations internally. All raw measurements are retained. Nominal trace file output is measured in separate untimed runs. The deliberately small model supplies a controlled equipment-foot calculation, with no measured machine parameters or experimental load record.

From the repository root on Windows, run the following commands.

```powershell
cmake -S . -B build/support-base -DBUILD_TESTING=ON -DNC_WITH_OCCT=OFF
cmake --build build/support-base --config Release --target nc_support_base
build/support-base/Release/nc_support_base.exe --geometry-audit
python benchmarks/aes/support_base.py build/support-base/Release/nc_support_base.exe results/aes/contact-research/support-base
```

The Python script requires NumPy and SciPy. It checks independent-reference refinement, CAD/P2 agreement, terminal event widths and physical incidence. `trace.csv` contains the independent nominal trace. `trace-cad.csv` and `trace-p2.csv` contain the accepted HHT event-policy endpoints in the same units.

## Measured engineering response

The table gives the refined independent Newton–Euler solution. Each window comprises an onset and a release. A positive pitch pulse seats the stop at positive x during forcing. Moving it to the opposite side delays first contact to 42.979 ms and the subsequent ringdown produces three windows.

| Stop variant | Windows | First onset (ms) | Peak stop (N) | Stop impulse (Ns) | Peak tilt (mrad) | Body contact angular impulse about y (Nms) |
|---|---:|---:|---:|---:|---:|---:|
| +0.26 m, 25 µm | 3 | 12.787 | 99.210 | 1.39289 | 0.56318 | −1.52402 |
| +0.26 m, 65 µm | 1 | 17.246 | 95.449 | 0.81037 | 0.61882 | −1.50892 |
| +0.26 m, 118 µm | 1 | 21.785 | 62.092 | 0.38602 | 0.69475 | −1.53130 |
| +0.26 m, 166.4 µm | 1 | 28.418 | 0.310 | 0.00015 | 0.72451 | −1.61237 |
| +0.26 m, 210 µm | 0 | — | 0 | 0 | 0.72451 | −1.61241 |
| +0.16 m, 65 µm | 1 | 21.421 | 41.091 | 0.28727 | 0.71156 | −1.57502 |
| −0.26 m, 65 µm | 3 | 42.979 | 121.012 | 1.79240 | 0.72451 | −1.28378 |
| +0.26 m, 65 µm, trimmed edge | 1 | 17.228 | 95.693 | 0.81259 | 0.61803 | −1.50880 |
| +0.26 m, 65 µm, trimmed vertex | 1 | 17.231 | 95.573 | 0.81098 | 0.61828 | −1.50904 |

The near-threshold case uses the maximum free displacement seen with the clear 210 µm stop as a guide. At 166.4 µm, DOP853 detects 0.736 ms of contact; a uniform 2 ms integration misses both crossings and the stop load. Its absolute effect on angular impulse is correspondingly small. A 65 µm clearance produces about 5,300 times the stop impulse of that near-threshold case. The minimum primary reaction across the entire reference sweep is 92.13 N.

| Policy | Cases meeting all eight limits, CAD / P2 | Median online time per case, CAD / P2 (ms) | Accepted steps across nine cases | Pad minima across nine cases | Interval pad bounds |
|---|---:|---:|---:|---:|---:|
| Uniform 2 ms | 0 / 0 | 5.86 / 6.99 | 540 | 10,836 | 0 |
| Guarded 0.5 ms | 8 / 8 | 127.67 / 137.30 | 4,125 | 97,740 | 24,360 |
| Uniform 0.125 ms | 9 / 9 | 73.71 / 89.39 | 8,640 | 162,304 | 0 |

The time entries are medians over nine per-case medians of five repeated trajectories. In the 65 µm, +0.26 m nominal event run, CAD setup took 76.2 µs and integration took 137.33 ms; P2 setup took 100.4 µs and integration took 148.23 ms. Both made 10,260 force/output pad queries, 2,592 additional shared interval pad tests and 1,028 Newton iterations. P2 visited 30,780 triangles. Shared interval work and trial retries outweighed the reduction in accepted steps against fine uniform integration in the nine-case totals. Across the 27 matched comparisons, the maximum difference in peak stop force was $5.0\times10^{-11}$ N and the maximum body angular-impulse difference was $6.51\times10^{-13}$ Nms.

The common check requires matching event count and absolute errors of at most 100 µs in crossing time, 1 N in peak stop force, 0.5 Nm in peak body pitch moment, 5 µrad in peak tilt and in final attitude, 0.003 Ns in stop impulse, and 0.025 Nms in each body/floor angular-impulse vector. The 0.5 ms guarded trials found all crossings. At 166.4 µm their largest physical crossing error was 103.77 µs. The refined 0.125 ms uniform solutions met every limit, with maximum crossing error 11.08 µs. The two independent DOP853 refinements agreed to 0.52 ns in crossing time and $7.83\times10^{-8}$ Nms in body angular impulse across all cases.

Halving only the guarded macrostep to 0.25 ms in the near-threshold follow-up reduced the maximum crossing error to 23.68 µs for both representations. The resulting stop peak was 0.27328 N and both met all eight limits. Median online time was 105.28 ms for CAD and 118.53 ms for P2 on this case. Across the original nine event runs, each representation retained 40 terminal candidate intervals for 24 detected crossings. The other windows also passed the geometric enclosure test and had no observed sign change. The candidate record preserves this distinction.
