"""Compare straight and quadratic triangles on the frozen two-stage reducer poses."""

import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import gmsh
import manifold3d as mf
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "apps"))
from prepare_contact_mesh import check_topology, map_four_sided_faces, open_step, sha256

AUDIT = ROOT / "results/aes/cpu-bezier/boundary"


def intrinsic_midpoints(sorted_tags, xyz):
    """Correct face-interior midnodes on slender four-sided STEP strips."""
    for _, face in gmsh.model.getEntities(2):
        if gmsh.model.getType(2, face) != "BSpline surface":
            continue
        edges = gmsh.model.getBoundary([(2, face)], oriented=False, combined=False)
        if len(set(edges)) != 4 or len(edges) != 4:
            continue
        lengths = [gmsh.model.occ.getMass(1, tag) for _, tag in edges]
        # A spatial midpoint projected onto a very narrow rotating strip may land
        # on its edge. Other charts keep the ordinary Gmsh second-order placement.
        if min(lengths) >= 0.01 * max(lengths):
            continue
        _, connectivity = gmsh.model.mesh.getElementsByType(9, face)
        cells = np.asarray(connectivity).reshape(-1, 6)
        tags, _, uv = gmsh.model.mesh.getNodes(2, face, includeBoundary=True, returnParametricCoord=True)
        interior, _, _ = gmsh.model.mesh.getNodes(2, face, includeBoundary=False, returnParametricCoord=False)
        # Only nodes of edges internal to this chart can move. Neighboring STEP faces
        # retain their shared Gmsh curve nodes, including the end-cap trim boundaries.
        mids, first = np.unique(cells[:, 3:].ravel(), return_index=True)
        use = np.isin(mids, interior)
        mids, first = mids[use], first[use]
        if not len(mids):
            continue
        tri, edge = np.divmod(first, 3)
        ends = np.column_stack((cells[tri, edge], cells[tri, (edge + 1) % 3]))
        order = np.argsort(tags)
        pos = np.searchsorted(tags[order], ends)
        if not np.array_equal(tags[order][pos], ends):
            raise ValueError("Could not recover edge endpoint parameters")
        centers = np.asarray(uv).reshape(-1, 2)[order][pos].mean(axis=1)
        xyz[np.searchsorted(sorted_tags, mids)] = np.asarray(
            gmsh.model.getValue(2, face, centers.ravel())
        ).reshape(-1, 3)


def prepare(work, size, chord, gmsh_midpoints=False):
    expected = json.loads((AUDIT / "step-reference.json").read_text())["assets"]
    records = {}
    for name, fingerprint in expected.items():
        path = ROOT / "results/gears/models" / name
        if sha256(path) != fingerprint:
            raise ValueError(f"STEP file differs from the reference: {name}")
        start = perf_counter()
        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.option.setNumber("General.NumThreads", 1)
            open_step(path)
            gmsh.option.setNumber("Mesh.MeshSizeMax", size)
            map_four_sided_faces(size, chord)
            gmsh.model.mesh.generate(2)
            gmsh.model.mesh.setOrder(2)
            types, _, blocks = gmsh.model.mesh.getElements(2)
            if list(types) != [9]:
                raise ValueError(f"Expected six-node triangles, got {types}")
            tags, xyz, _ = gmsh.model.mesh.getNodes()
            order = tags.argsort()
            used = np.asarray(blocks[0]).reshape(-1, 6)
            idx = np.searchsorted(tags[order], used)
            if not np.array_equal(tags[order][idx], used):
                raise ValueError("Unknown node tag")
            cells = idx.astype(np.int32)
            xyz = xyz.reshape(-1, 3)[order]
            if not gmsh_midpoints:
                intrinsic_midpoints(tags[order], xyz)
            check_topology(xyz, cells[:, :3])
            dest = work / (path.stem + ".npz")
            np.savez(dest, xyz_mm=xyz, cells=cells)
            records[name] = dict(
                sha256=fingerprint,
                triangles=len(cells),
                nodes=len(xyz),
                archive_bytes=dest.stat().st_size,
                archive_sha256=sha256(dest),
                prep_s=perf_counter() - start,
            )
        finally:
            gmsh.finalize()
        print(name, records[name], flush=True)
    (work / "preparation.json").write_text(
        json.dumps(
            dict(
                size_mm=size,
                chord_mm=chord,
                gmsh=gmsh.__version__,
                midpoint_rule="gmsh" if gmsh_midpoints else "slender-strip-uv",
                assets=records,
            ),
            indent=2,
        )
        + "\n"
    )


def linearized_mesh(path, n):
    """Evaluate P2 shape functions on a barycentric grid, sharing all edge samples."""
    with np.load(path) as data:
        xyz, cells = data["xyz_mm"], data["cells"]
    corners, corner_id = np.unique(cells[:, :3], return_inverse=True)
    mids, edge_id = np.unique(cells[:, 3:], return_inverse=True)
    corner_id = corner_id.reshape(-1, 3)
    edge_id = edge_id.reshape(-1, 3)
    first_inside = len(corners) + len(mids) * (n - 1)
    n_inside = (n - 1) * (n - 2) // 2
    points = np.empty((first_inside + len(cells) * n_inside, 3))
    face_index = np.arange(len(cells))
    grid = {}
    inside = 0
    for i in range(n + 1):
        for j in range(n + 1 - i):
            b = np.array([n - i - j, i, j])
            if max(b) == n:
                k = b.argmax()
                idx = corner_id[:, k]
                points[idx] = xyz[cells[:, k]]
            else:
                if min(b) == 0:
                    k = (b.argmin() + 1) % 3
                    end = (k + 1) % 3
                    offset = np.where(cells[:, k] < cells[:, end], b[end], b[k])
                    idx = len(corners) + edge_id[:, k] * (n - 1) + offset - 1
                else:
                    idx = first_inside + n_inside * face_index + inside
                    inside += 1
                l = b / n
                weights = np.r_[l * (2 * l - 1), 4 * l * np.roll(l, -1)]
                points[idx] = np.einsum("j,ijk->ik", weights, xyz[cells])
            grid[i, j] = idx
    faces = []
    for i in range(n):
        for j in range(n - i):
            faces.append(np.column_stack((grid[i, j], grid[i + 1, j], grid[i, j + 1])))
            if i + j + 1 < n:
                faces.append(np.column_stack((grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1])))
    return points, np.vstack(faces).astype(np.int32)


def freeze_linear(work, n, out):
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for name in json.loads((work / "preparation.json").read_text())["assets"]:
        fname = Path(name).with_suffix(".npz").name
        start = perf_counter()
        points, faces = linearized_mesh(work / fname, n)
        dest = out / fname
        np.savez(dest, xyz_mm=points, triangles=faces)
        report[name] = dict(
            archive_bytes=dest.stat().st_size,
            archive_sha256=sha256(dest),
            nodes=len(points),
            triangles=len(faces),
            extra_prep_s=perf_counter() - start,
        )
    (out / "preparation.json").write_text(json.dumps(dict(subdivisions=n, assets=report), indent=2) + "\n")


def load_solid(path, n, flat):
    if flat:
        with np.load(path) as data:
            points, faces = data["xyz_mm"], data["triangles"]
    else:
        points, faces = linearized_mesh(path, n)
    solid = mf.Manifold(mf.Mesh64(points, faces.astype(np.uint64))).as_original()
    if solid.status() != mf.Error.NoError or solid.volume() <= 0 or solid.genus() != 1:
        raise ValueError(f"Invalid gear boundary: {path}, {solid.status()}")
    return solid


def export_gmsh(folder):
    """Write stored flat triangles in the native contour-ray reader's metre units."""
    for name in json.loads((folder / "preparation.json").read_text())["assets"]:
        base = folder / Path(name).stem
        with np.load(base.with_suffix(".npz")) as data, base.with_suffix(".msh").open("w", newline="\n") as f:
            points = data["xyz_mm"] * 0.001
            cells = data["triangles"] + 1
            f.write(f"$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{len(points)}\n")
            nodes = np.column_stack((np.arange(1, len(points) + 1), points))
            np.savetxt(f, nodes, fmt="%d %.17g %.17g %.17g")
            f.write(f"$EndNodes\n$Elements\n{len(cells)}\n")
            np.savetxt(f, np.column_stack((np.arange(1, len(cells) + 1), cells)), fmt="%d 2 0 %d %d %d")
            f.write("$EndElements\n")


def validate_meshes(folder, n, out):
    import igl.copyleft.cgal as cgal

    result = {}
    for name in json.loads((folder / "preparation.json").read_text())["assets"]:
        path = (folder / name).with_suffix(".npz")
        points, faces = linearized_mesh(path, n)
        start = perf_counter()
        # Match the native solver's metre units and the rounding of the .msh export.
        pairs = cgal.remesh_self_intersections(points * 0.001, faces, detect_only=True, first_only=True)[2]
        result[name] = dict(
            sha256=sha256(path),
            triangles=len(faces),
            self_intersection_found=bool(len(pairs)),
            check_s=perf_counter() - start,
        )
    out.write_text(json.dumps(dict(subdivisions=n, assets=result), indent=2) + "\n")
    if any(r["self_intersection_found"] for r in result.values()):
        raise ValueError("Self-intersecting linearization; see " + str(out))


def placement(pose):
    axis = np.asarray(pose[3:6])
    if np.linalg.norm(axis[:2]) > 1e-14 or not np.isclose(abs(axis[2]), 1):
        raise ValueError("The common end-cap test requires parallel gear axes")
    rot = Rotation.from_rotvec(pose[6] * axis).as_matrix()
    return np.column_stack((rot, 1000 * np.asarray(pose[:3])))


def region_data(piece, solid_a_id, solid_b_id, caps, solids, reach):
    mesh = piece.to_mesh64()
    tri = np.asarray(mesh.vert_properties)[np.asarray(mesh.tri_verts)]
    # Center the tetrahedral sum near the overlap. These solids may be only a few microns thick.
    base = tri[0, 0]
    local = tri - base
    volumes6 = np.einsum("ij,ij->i", local[:, 0], np.cross(local[:, 1], local[:, 2]))
    volume6 = volumes6.sum()
    if volume6 <= 0:
        raise ValueError("Non-positive overlap volume")
    center = base + np.einsum("i,ij->j", volumes6, local.sum(axis=1)) / (4 * volume6)

    # Like the STEP reference, exclude boundary pieces shared by both solids.
    # In these reducer poses both axial end planes coincide.
    z = tri[:, :, 2]
    common = np.any(np.max(np.abs(z[:, :, None] - caps), axis=1) < 1e-7, axis=1)
    owners = np.repeat(mesh.run_original_id, np.diff(mesh.run_index) // 3)
    if not np.all(np.isin(owners, [solid_a_id, solid_b_id])):
        raise ValueError("Unknown source of an overlap face")
    signed = np.where(owners == solid_a_id, 1.0, -1.0) * (~common)
    areas = 0.5 * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) * signed[:, None]
    vector = areas.sum(axis=0)
    magnitude = np.linalg.norm(vector)
    if not magnitude > 1e-10 * np.linalg.norm(areas, axis=1).sum():
        raise ValueError("Undefined pressure normal")
    normal = vector / magnitude
    arm = np.cross(tri.mean(axis=1) - center, areas).sum(axis=0) / magnitude
    depth = 0.0
    for solid, d in zip(solids, (normal, -normal), strict=True):
        hits = solid.ray_cast(center, center + reach * d)
        if not hits or np.dot(hits[0].normal, d) <= 1e-8:
            raise ValueError("Unresolved positive exit chord from overlap centroid")
        depth += hits[0].distance * reach
    return np.r_[0.001 * center, normal, 0.001 * arm, 0.001 * depth]


def replay(work, n, output, flat=False):
    from cpu_cad_pressure_report import wrench

    if flat:
        n = json.loads((work / "preparation.json").read_text())["subdivisions"]
    config = json.loads((AUDIT / "poses.json").read_text())
    ref = json.loads((AUDIT / "step-reference.json").read_text())
    refs = {(r["stage"], r["step"]): r for r in ref["rows"]}
    rows = []
    for stage in config["stages"]:
        base = [load_solid(work / (name + ".npz"), n, flat) for name in stage["parts"]]
        ids = [s.original_id() for s in base]
        for step, pose in zip(stage["steps"], stage["poses"], strict=True):
            start = perf_counter()
            solids = [s.transform(placement(p)) for s, p in zip(base, (pose[:7], pose[7:]), strict=True)]
            caps = np.array([[s.bounding_box()[2], s.bounding_box()[5]] for s in solids])
            if not np.allclose(caps[0], caps[1], rtol=0, atol=1e-7):
                raise ValueError("Axial extents differ in the recorded pose")
            intersection = solids[0] ^ solids[1]
            if intersection.status() != mf.Error.NoError:
                raise RuntimeError(str(intersection.status()))
            pieces = intersection.decompose()
            labels = dict(stage=stage["stage"], step=step, held_out=step in stage["held_out_steps"])
            truth = refs[(stage["stage"], step)]
            result = None
            status = "resolved"
            try:
                regions = [
                    region_data(piece, *ids, caps[0], solids, 2000 * stage["limit_m"]) for piece in pieces
                ]
                result = wrench(
                    regions, pose[7:10], pose[10:13], stage["stiffness_N_m"], stage["limit_m"], True
                )
                if result is None or not np.isfinite(result).all():
                    raise ValueError("Invalid depth or wrench")
            except ValueError as error:
                status = str(error)
                result = None
            rows.append(
                dict(
                    **labels,
                    subdivisions=n,
                    status=status,
                    regions=len(pieces),
                    step_regions=truth["regions"],
                    shaft_Nm=result[-1] if result is not None else None,
                    reference_Nm=truth["wrench"][-1],
                    query_s=perf_counter() - start,
                )
            )
        print(f"Stage {stage['stage']}, n={n}: {len(rows)} cumulative poses", flush=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--prepare", action="store_true")
    p.add_argument(
        "--gmsh-midpoints", action="store_true", help="Use default Gmsh nodes to reproduce the geometry audit"
    )
    p.add_argument("--size-mm", type=float, default=6.0)
    p.add_argument("--chord-mm", type=float, default=0.05)
    p.add_argument("--subdivisions", type=int, default=2, help="1 for P1, >=2 linearizes a P2 element")
    p.add_argument("--out", type=Path)
    p.add_argument("--freeze-linear", type=Path, help="Save the subdivided meshes as independent flat inputs")
    p.add_argument("--flat-inputs", action="store_true", help="Replay stored flat vertices and triangles")
    p.add_argument("--export-msh", action="store_true", help="Export stored flat inputs for native mesh-obb")
    p.add_argument("--validate", type=Path, help="Test the subdivided surfaces for self-intersections")
    args = p.parse_args()
    if not any((args.prepare, args.out, args.freeze_linear, args.export_msh, args.validate)):
        p.error("select --prepare, --out, --freeze-linear or --export-msh")
    if args.prepare and not all(np.isfinite(x) and x > 0 for x in (args.size_mm, args.chord_mm)):
        p.error("mesh size and chord tolerance must be finite and positive")
    args.work.mkdir(parents=True, exist_ok=True)
    if args.prepare:
        prepare(args.work, args.size_mm, args.chord_mm, args.gmsh_midpoints)
    if args.subdivisions < 1:
        p.error("--subdivisions must be positive")
    if args.freeze_linear:
        freeze_linear(args.work, args.subdivisions, args.freeze_linear)
    if args.validate:
        validate_meshes(args.work, args.subdivisions, args.validate)
    if args.export_msh:
        export_gmsh(args.work)
    if args.out:
        replay(args.work, args.subdivisions, args.out, args.flat_inputs)
