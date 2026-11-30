# Rotating interior and trim-edge secondary support against Chen TDIB-CCD

A rotor brings two secondary pads into contact with a finite plane while its primary pad stays loaded. The first secondary contact begins in the interior of the plane. The second begins on the plane’s trim edge. The same four entries and releases are present with prescribed rotation and with contact torque feeding back on the rotor. In the closed-loop test, the localized Chen and source-stratum searches recover all four switches within 0.164 and 2.146 ns respectively. The localized Chen run is faster on this fixture. [Measurements and controls](chen.json)

## Common geometry and loads

The rotor pivots about the world $y$ axis through $(0,0,0.100)$ m. Its three material pads have coordinates $(u,y_i+v,-r_i+60(u^2+v^2))$ with $|u|,|v|\leq0.012$ m. The $(y_i,r_i)$ pairs in metres are $(−0.025,0.10165)$, $(0.010,0.10027)$ and $(0.040,0.10027)$. The stationary plane is at $z=0$, $-0.030\le x\le0.030$ m and $-0.050\le y\le0.0388$ m. Consequently the last pad’s axis lies 1.2 mm outside the plane. Rotation leaves material $y$ unchanged, so exact rectangle restriction eliminates the overhang for both engines. The plane’s $x$ extent contains every participating point over the full arc. All dimensions are in SI units. [Source patch construction](../../../../benchmarks/chen/secondary_rotating.cpp)

Both engines use the same biquadratic Bézier pads, plane extent, pad pairs and active-region law. The shared pair stiffness is 100,000 N/m. Each positive region receives the same stiffness share; the multiplying depth is the vertical chord at the centroid of the overlap volume. The common load evaluator integrates transverse polynomial moments on the clipped footprint, including the projected-area Jacobian, then evaluates the centroid chord. All region loads are recomputed after each switch. The reported rotor moment is about its pivot and the base moment about $(0.008,-0.012,0)$ m. The body forces are equal and opposite. This vertical penalty law and the fixture geometry are manufactured. [Regional load integrals](../../../../benchmarks/chen/secondary_rotating_model.hpp)

## Search and independent reference

The trial spans $-0.125$ to $+0.125$ rad. A support bound certifies that the primary stays loaded. Both general methods receive the other two pad candidates, check each half arc in forward and reverse order and test up to eight angular segments per half. For this convex control, the signed maximum depth on each half is monotone. Given an event candidate, a posed check and bisection on the actual arc resolve its load-state change. The Chen method calls the published OBB priority-queue solver with the repository’s chord-deviation margin and work accounting. The maximum margin is 3.59 µm on the whole patches. Every negative is rechecked on the actual arc. Both general methods use a 4,096-node limit per proposal search and the same final angular tolerance. The source-stratum method includes the material interior, edges and vertices, with signed-height and transversality exclusions on planar carriers. [Pinned Chen source](https://github.com/xw-c/TDIB-CCD/tree/b70aa3e95ab4f75d2166df7e0cbe52b64515a3cb) · [Rotation adapter](../../../../benchmarks/chen/rotation_header.cmake) · [Source-stratum implementation](../../../../src/stratified_contact.cpp)

The localized runs give both engines a conservative material window for first touch. Over each angular segment the minimizing $u$ lies in the interval enclosure of $\tan(\theta)/120$; the minimizing $v$ is the projection of zero onto the material interval after clipping. The window includes these coordinates and a 0.35 mm neighbourhood on each available side. The projected arc bounds provide the corresponding plane rectangle. All 16 window builds are charged online. A separately timed specialized variant encloses the minimum depth directly on the arc. Its scalar reduction uses the paraboloid and plane equations and the restricted rotation. Whole-patch scans quantify the effect of supplying material windows.

The closed-loop rotor has inertia 0.002 kg·m², initial speed 25 rad/s and zero applied drive torque. Its speed remains positive. The solver uses angle as the independent coordinate and integrates physical time, angular speed and body impulses using four-stage Runge–Kutta. A changing speed preserves the swept angular arc and changes its physical event times. The comparison uses an identical maximum angular step and splits it at the computed crossings. The independent reference integrates in physical time using DOP853, locates support onset by a bounded minimization on the actual trimmed graph and integrates the positive volume by direct two-dimensional quadrature. Doubling spatial quadrature from 12 to 24 points per direction and halving the maximum time step from 0.2 to 0.1 ms changes the closed-loop peak moments by less than $6.5\times10^{-12}$ N·m and either angular-impulse component by less than $5.2\times10^{-14}$ N·m·s. [Reference and reproduction script](../../../../benchmarks/chen/secondary_rotating.py)

## Closed-loop findings

The reference gives rotor/base peak moment magnitudes of 3.57418068/2.73835588 N·m and 137.565159 N peak normal force. The rotor angular impulse is $(−0.01958517,0,0)$ N·m·s to the shown precision. The base impulse is $(0.00901754,−0.00704508,0)$ N·m·s. Interior and edge support begin at 1.975834 and 2.537958 ms. The edge releases at 7.883888 ms and the interior at 8.446012 ms. The traverse lasts 10.421846 ms versus 10.000000 ms under the prescribed drive.

The table uses $2\times10^{-7}$ rad event tolerance and a nominal maximum angular step of $0.25/64$ rad. Load-state changes give 67 accepted angular substeps and 268 load evaluations per detected trajectory. Times are the median of three sequential same-process measurements of detection, local chart construction, load integration and feedback dynamics. The JSON also records preparation, the prescribed-drive solve, all timing repeats and a coarser $2\times10^{-5}$ rad / 32-step control. Queue and subdivision nodes are implementation-specific work counts.

| Method | Engine nodes | Closed-loop time (ms) | Largest event error (ns) | Rotor peak moment error (N·m) | Base peak moment error (N·m) | Largest rotor impulse component error (N·m·s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chen, whole patches | 234 | 602.0 | 1.748 | 6.32e−7 | 1.93e−7 | 4.79e−9 |
| Source strata, whole patches | 6,560 | 607.4 | 1.900 | 6.88e−7 | 2.10e−7 | 6.44e−9 |
| Chen, local window | 74 | 315.4 | 0.164 | 4.38e−8 | 1.33e−8 | 5.98e−10 |
| Source strata, local window | 3,932 | 434.9 | 2.146 | 6.88e−7 | 2.10e−7 | 4.15e−9 |
| Specialized scalar feature bound | 204 | 1.183 | 1.900 | 6.88e−7 | 2.10e−7 | 6.44e−9 |
| Hold endpoint contact set | 0 | 0.315 | Four switches missed | 0.5508 | 0.04367 | 0.01753 |

The localized Chen search produced four official candidates and 12 negative results in 16 calls. All four candidate times preceded the verified activation and each seeded a refinement bracket on the original rotation. The localized source-stratum search retained candidates on six of 16 segments, with 18 signed-height exclusions and 94 planar transversality exclusions. Both localized runs finished without a node cap or fallback crossing. Their maximum speed discrepancies at 41 identical orientations were $4.36\times10^{-8}$ and $4.51\times10^{-7}$ rad/s respectively. The two methods share the load evaluator, so their output differences measure the effect of event localization and subsequent integration. The small scalar-feature cost depends on the known extrema of this particular surface and motion family.

## Reproduction

From the repository root with the pinned official source checkout and Eigen headers available:

```powershell
cmake -S benchmarks/chen -B build/chen-common -DTDIB_SOURCE_DIR=G:/NurbsCONTACT/build/tdib-ccd -DEIGEN_INCLUDE_DIR=C:/vcpkg/installed/x64-windows/include/eigen3
cmake --build build/chen-common --config Release --target nc_secondary_rotating
python benchmarks/chen/secondary_rotating.py build/chen-common/Release/nc_secondary_rotating.exe
```
