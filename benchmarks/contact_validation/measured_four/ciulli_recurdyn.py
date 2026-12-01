"""RecurDyn MMKS rotating eccentric sphere and spring-backed translating plate."""

import numpy as np
from commercial import INSTALLED, guide, local_recurdyn_slot, marker, native, part, tail
from ciulli_cam import M, Q0, REST, KC, K, DAMP, save


def run(work, rpm, dt, reuse=False):
    folder = work / f"rd-{rpm}"
    folder.mkdir(parents=True, exist_ok=True)
    pieces = [
        "! Ciulli eccentric cam\nPART / 1, GROUND\n, NAME = 'Ground'\n, TYPEENTITY = GENERAL",
        marker(1, "Ground.CM", 1),
        part(2, "Cam", 1, 2, 0, 100.0),
        marker(2, "Cam.CM", 2),
        part(3, "Plate", M, 3, 0, 100.0),
        marker(3, "Plate.CM", 3, z=Q0 * 1000),
    ]
    for n, name, body in [(4, "Cam.Axis", 2), (5, "Ground.Axis", 1)]:
        pieces.append(
            marker(n, name, body).replace(
                "REULER = 0, 0, 0", "REULER = 0, 1.5707963267948966, 0"
            )
        )
    omega = rpm * np.pi / 30
    pieces += [
        marker(6, "Ground.Guide", 1, z=Q0 * 1000),
        marker(7, "Ground.Anchor", 1, z=-100),
        marker(8, "Cam.Center", 2, z=-2),
        marker(9, "Plate.Corner", 3, -50, -50, Q0 * 1000),
        "JOINT / 1\n, NAME = 'Shaft'\n, I = 4\n, J = 5\n, Revolute\n",
        guide(2, "Guide", 3, 6),
        f"MOTION / 1\n, NAME = 'Drive'\n, JOINT = 1\n, ROTATION\n, DISPLACEMENT\n, FUNCTION = {omega}*TIME\\\n",
        f"SPRINGDAMPER / 1\n, NAME = 'Spring'\n, I = 3\n, J = 7\n, TRANSLATION\n, K = {K/1000}\n"
        f", C = {DAMP/1000}\n, LENGTH = {100+REST*1000}\n, FORCE = 0\n",
        "STOBOCONTACT / 1\n, NAME = 'Hit'\n, I = 8\n, J = 9\n, IRADIUS = 20\n, EPARAMETER = 1\n"
        f", HPARAMETER = 0\n, K = {KC/1000}\n, KORDER = 1\n, C = 0\n, D_F_C = 0\n, S_F_C = 0\n"
        ", S_T_V = 1\n, D_T_V = 2\n, LENGTH = 100, 100, 10\n",
        tail("Cam", dt),
    ]
    if reuse:
        from commercial_shuttle import plot_channels

        if "Analysis is accomplished successfully" not in (
            folder / "cam.msg"
        ).read_text(errors="replace"):
            raise ValueError("Incomplete commercial run")
        y = plot_channels(folder / "cam.rplt")
    else:
        y = native(
            INSTALLED / "Solver/RDSolverRun.exe",
            folder,
            "cam",
            "\n".join(pieces),
            120 / rpm,
            dt * 2,
            timeout=600,
        )
    t = y["TIME"]
    pos = y["Bodies/Plate/Pos_TZ"]
    q = Q0 + (pos - pos[0]) * 0.001
    force = y[
        "Contact/Sphere To Box Contact/Hit/ContactPoints/ContactPoint1/NormalForce1"
    ]
    save(work, "recurdyn", rpm, t, q, force)
