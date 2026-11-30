# Affine first-exit moments on compiled CAD cells

The `fixed96-moments` mode contracted 312 cells across 12 manufactured box configurations. It replaced 79,872 of 167,724 quadrature columns (47.62%). The maximum change relative to direct fixed-order integration was 0.0038831 N in regional force, 0.000000367 N·m in moment about either body origin, and 11.10 nm in centroid position. On 12 held-out reducer poses every column required the ordinary path. Both methods returned identical memberships, forces, moments and centroids there. [Measurements](moment_study.json)

## Geometry and mechanics

At first use with the moment rule, each solid prepares a 6 × 6 partition for its analytic plane and cylinder faces. Each accepted cell has constant surface metric. With normalized cell coordinates in [−1,1], the stored quantities are its area, mean position, mean outward normal and position variation needed for the admitted depth slopes. A plane admits depth affine in both chart coordinates. A canonical cylinder admits radial depth affine in height against a coaxial cylinder or cone. The two chart frames must use the same Cartesian axes, with identical axis location and identity relative rotation. Axial translation is supported. Trimmed charts contribute interior rectangles whose enclosure misses every trim boundary and whose centre classifies as material. Moment preparation is shared by pairs using the same solid. [Cell geometry and contractions](../../../../src/contact_moments.hpp)

The online check requires a strictly positive exit depth within reach over the whole cell, a valid target parameter footprint, outward crossing and an enclosing swept box free of competing faces on both solids. Interval arithmetic encloses the four planar corner projections or the cylindrical radial and height ranges. A confirmed discovery seed in the cell connects its column prism to the region. Shared face pairs fall back to geometric sample ownership. Edge cells, spline contacts and uncertain classifications retain the existing column tests. The two-sided reduction transforms local moments into a common body frame and queries the final centroid chord. A small resultant relative to total surface area or an invalid centroid chord retries the original rule. Calculations use the midpoint geometry and face bounds of the native compiled solid. Discovery coverage and force-law assumptions still determine the resulting mechanics. [Native evaluation](../../../../src/compiled_contact.cpp)

## Independent controls

The smaller closed box has half-widths (1,1,1) mm and the larger (1.4,1.4,1) mm. The relative offset is (0.08,−0.07,1.9) mm. Twelve poses repeat positive, negative and zero rotations up to 0.035 rad around the second body's y axis. The independent reference intersects convex planar inequalities on both faces, triangulates each contact polygon and integrates the quadratic depth-weighted first moment exactly with a three-point triangle rule. It closes the final centroid chord analytically against both boxes. Both native modes use the same geometry, region discovery, stiffness and 96 × 96 rule on fallback cells. The executable test also exercises a trim hole, disjoint components on one face pair, a competing face, partial reach and an eccentric sleeve. [Tests](../../../../tests/compiled_cad.cpp)

Against the polygon reference, the maximum direct and hybrid force errors were 0.94459 and 0.94844 N. Maximum moments about body A differed from the reference by 0.00386662 and 0.00386663 N·m, respectively. Direct integration over the boundary cells still governs accuracy at this resolution.

For the prescribed 50 mm cylinder sector and coaxial cone, the native cell contraction recovers area vector (500,0,0) mm², oriented first moment (0,2500,0) mm³, volume 3.926990817 mm³ and depth-weighted first moment (187.4854167,0,21.8166156) mm⁴. Two rational triangular restrictions of the exact cylinder and cone reproduce these integrals independently using direct curved ray intersections at 288 Gaussian nodes. Their largest root residual is 1.85 × 10⁻¹⁴ mm. Giving the triangles the same affine branch and precomputed moments also removes all 288 interior rays. This one-sided control has a prescribed branch. It measures integration accuracy and query counts for the representations, without timing a triangle multibody solver. [Triangle construction and reference](../../../../benchmarks/aes/moment_study.py)

## Native CPU timings

Median seconds per batch are shown below. Preparation includes loading the two part files, building the searches and constructing the pair. The query column includes discovery, grouping, branch checks, quadrature and centroid closure over all poses. Process wall time also includes startup, output and teardown. Each pair of runs reverses the order of the two modes. Boxes have four repetitions and the two industrial pose batches have two each. [Individual repetitions](moment_study.json)

| Batch | Rule | Preparation s | Queries s | Process wall s | Quadrature columns |
| --- | --- | ---: | ---: | ---: | ---: |
| Tilted boxes, 12 poses | Direct | 0.00995 | 0.6083 | 0.6892 | 167,724 |
| Tilted boxes, 12 poses | Moments | 0.01058 | 0.4624 | 0.5527 | 87,852 |
| Reducer stage 1, six poses | Direct | 16.620 | 0.4178 | 17.296 | 142,848 |
| Reducer stage 1, six poses | Moments | 17.413 | 0.4321 | 18.017 | 142,848 |
| Reducer stage 2, six poses | Direct | 9.937 | 0.7388 | 10.782 | 335,313 |
| Reducer stage 2, six poses | Moments | 9.617 | 0.7396 | 10.470 | 335,313 |

The eligible planar case reduced median query time by 24.0% and median process time by 19.8%. The archived reducer couples repeated bicubic tooth engagements. None of its 478,161 tested columns qualified for this branch family. Its two repetitions show substantial cold-start variability, particularly in loading the large compiled solids. The results support use on admitted planar and radial contacts and supply no measured gear-contact acceleration. Adaptive strips and non-affine approximations require separate evaluation.

## Closed-loop pad release

A 1 kg pad starts from rest with 0.1 mm compression against a fixed plane, with stiffness 10⁶ N/m. The exact motion follows a spring oscillator up to release at π/2000 s and continues at 0.1 m/s. Both native modes recomputed geometry during Newton iteration, accepted all 24 steps of 0.1 ms without subdivision, and used 40 force evaluations. The first unloaded output sample occurred at 1.6 ms. All saved displacements, velocities and normal forces matched across modes. Relative to the exact motion, maximum displacement and force errors were 0.1265 µm and 0.1245 N. The moment mode replaced 253,952 of 429,040 quadrature columns and reduced cold process times from 0.975 to 0.585 s and from 0.843 to 0.627 s in reversed-order runs. This is a single-coordinate release through a planar contact, with no additional region birth. [Full-step measurements](moment_release.json)

## Reproduction

The release executable used MSVC 19.44 on a Windows 11 AMD Ryzen 9 5900X with the native TBB backend disabled. Run from the repository root with the archived compiled reducer parts available in `build/compiled-contact`.

```powershell
cmake -S . -B build/aes-moment-study -DNC_WITH_OCCT=OFF -DNC_WITH_TBB=OFF -DBUILD_TESTING=ON
cmake --build build/aes-moment-study --config Release --target nc_compiled_poses nc_compiled_tests nc_contact_runtime
ctest --test-dir build/aes-moment-study -C Release -R compiled_cad_contacts --output-on-failure
python benchmarks/aes/moment_study.py build/aes-moment-study/Release/nc_compiled_poses.exe results/aes/contact-research/affine-moments/moment_study.json --reducer-parts build/compiled-contact
python benchmarks/aes/moment_release.py build/aes-moment-study/Release/nc_contact_runtime.exe results/aes/contact-research/affine-moments/moment_release.json
```
