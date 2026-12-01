# Tilted square insertion on NIST Assembly Task Board 1

The moving body represents a compliant wrist holding the 4 mm square peg. The measured source meshes are `KET4_Square_4mm.STL` and `GMC_Laser_Plate_Virtual.STL`. The rectangular bore at board coordinates (191.44962, 197.17577) mm measures 4.110016 × 4.110001 mm through 8.991600 mm of plate. The nominal diametral clearance is 0.110 mm. The peg is 50 mm long, with the 0.4 mm entrance bevel retained. These are nominal model dimensions. NIST supplies no measured insertion-load trace or manufacturing tolerance in these input files. [NIST assembly task boards](https://www.nist.gov/el/intelligent-systems-division-73500/robotic-grasping-and-manipulation-assembly/assembly) · [Official source meshes](https://www.nist.gov/document/taskboard1stlzip) · [Official source CAD](https://www.nist.gov/document/task-board-1-cad-zip)

`geometry.py` verifies the source archive hash and reads the eight vertices around the real aperture. Four convex solids tile the 20 × 20 mm local section without closing the bore. It writes a peg and four wall meshes in metres. It merges coplanar facets into trimmed planar STEP faces in millimetres and checks their enclosed volume against the source convex shapes. The project STEP compiler writes the five NCPart files. The simulation uses this reconstructed B-rep. The complete board is retained for the assembly rendering.

## Physics and observables

The wrist and peg are a freely moving 0.25 kg body with diagonal inertia 0.00014 kg m². A constant downward force of 0.50 N at the center of mass supplies the insertion effort. Two stations at that center and 20 mm below it each carry four opposed, initially unstretched, 180 mm springs with stiffness 1050 N/m and damping 3 N s/m. Anchors lie on the world x and y axes relative to each station's initial position. The leading face center is 55 mm below the reference point. The lowest chamfer corner begins 0.25 mm above the entrance. All six rigid-body coordinates evolve under the passive wrist, effort and native contact reactions. The fixed nominal stiffness is 60 kN/m and the friction coefficient is 0.12.

| Implementation | Geometry, contact and time integration |
| --- | --- |
| CAD/HHT | Reads trimmed planar faces and straight trim curves from the project NCPart files. The convex polyhedral separating-axis test uses both sets of face normals and edge cross products. Each positive overlap uses its minimum translation depth, axis normal and mean of distinct intersection vertices as the contact application point, one resultant per wall. The project assembles its penalty and regularized sliding friction with `add_contact_forces`; its quaternion free body uses HHT with α = 0. This is a fixture-specific planar specialization. |
| MuJoCo | Native convex mesh contact, implicitfast, multiccd enabled. A free joint carries the wrist. Each observation sums physical contact-frame forces and transports each force to the moving wrist. The direct solver reference uses stiffness divided by body mass, and MuJoCo's constraint impedance and effective mass determine its response. |
| Drake | Native point contact between convex meshes with two surface stiffnesses of 120 kN/m, zero Hunt–Crossley dissipation and static/dynamic friction 0.12. A continuous plant uses fixed-step second-order Runge–Kutta. |
| RecurDyn | Native CSURFACE triangles with four SOLIDCONTACT pairs and eight native SPRINGDAMPER elements. The standalone solver's maximum time increment is the requested refinement step. It exports the native action-side resultant about IFLOAT at the wrist center in ground axes. |

The shared inputs are the solid geometry, mass properties, initial placement, passive suspension and applied effort. The algorithms differ in their constitutive regularization, number and location of contact resultants and internal stepping. These differences remain in the archived results. One may reproduce each algorithm's inputs without treating its contact law as identical to the others.

The 0.5 ms output grid includes both endpoints of the 140 ms trial. An upward reaction is positive. The wrist bending magnitude is the norm of the x and y components of the total contact moment about the moving wrist center. The unconstrained tip may move up and down. Force–depth curves retain sample order and all pairwise residuals use the same physical time. The protocol contains the outcomes, numerical limits, and pilot/validation split.

## Reproduction from the repository root

Use the repository's configured OpenCascade STEP compiler, CMake, NumPy 2, scipy, trimesh, CadQuery, Requests, Matplotlib, MuJoCo, and RecurDyn 2023 standalone. In this Windows installation Drake runs in WSL. The `NIST_COMPILE_PART`, `NIST_DRAKE_DISTRO` and `NIST_DRAKE_PYTHON` environment variables select the respective programs.

```powershell
python benchmarks/aes/robot_comparison/nist/run.py prepare
cmake -S benchmarks/aes/robot_comparison/nist -B build/robot-comparison/nist/native
cmake --build build/robot-comparison/nist/native --target nist_planar --config Release --parallel 2
python benchmarks/aes/robot_comparison/nist/run.py run --case offset030 --resume
python benchmarks/aes/robot_comparison/nist/assess.py --case offset030
python benchmarks/aes/robot_comparison/nist/run.py run --resume
python benchmarks/aes/robot_comparison/nist/assess.py
```

The primary case is the frozen 0.30 mm, 1° approach. Each run has a canonical CSV and JSON in `results/aes/robot-comparison/nist/traces/<case>/`. The fine RecurDyn archive in the same directory includes its native input, solver control, messages and RPLT. Scratch runs and repeat logs reside below `build/robot-comparison/nist/`. To measure a fresh main-case trial or rotate the execution order over repeats, run the following command when the other studies are idle.

```powershell
python benchmarks/aes/robot_comparison/nist/run.py run --phase timing --case offset030 --dt .00005 --repeats 3
python benchmarks/aes/robot_comparison/nist/assess.py
```

The full wall clock includes launching a fresh subprocess, importing its runtime, loading the model, solving, observing and exporting the CSV. Drake's measured wall includes the Windows-to-WSL bridge. The RecurDyn substage includes commercial solver launch and vendor output readback. Other startup and export processing remain visible as the difference between measured stages and complete wall time. Source extraction, common mesh export, STEP reconstruction and STEP compilation are reported once and may be reused across offsets and repetitions. The development sweep shared the machine with other tasks.

```powershell
blender -b -t 2 --python-exit-code 1 -P benchmarks/aes/robot_comparison/nist/render.py -- build/robot-comparison/nist/stl.zip results/aes/robot-comparison/nist/geometry results/aes/robot-comparison/nist/traces/offset010/drake-50us.csv results/aes/robot-comparison/nist
```

The assembly view uses the complete NIST plate, measured peg and illustrative gripper hardware. The section removes the camera-facing wall for visibility and uses the same recorded peg pose as the overview.
