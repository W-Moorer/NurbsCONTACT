"""Compare clean-build CAD results with the exact samples in the four-way figures."""
import argparse
import gzip
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
from execution_site import require_site


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def audit(folder,replay,base_revision):
    require_site("cad")
    software=replay/"bin"
    mapping={"moveo":("wrist.csv","replay_wrist"),"nist":("nist.csv","replay_peg"),
             "openqdd":("qdd.csv","replay_qdd"),"m06":("m06/trace.csv","core/nc_contact_runtime")}
    evidence=dict(base_revision=base_revision,platform=platform.platform(),cases={})
    for case,(name,exe) in mapping.items():
        src=replay/"run"/name
        with gzip.open(folder/f"data/{case}-cad.csv.gz","rt") as f:
            published=np.loadtxt(f,delimiter=",",skiprows=1)
        rerun=np.loadtxt(src,delimiter=",",skiprows=0 if case=="moveo" else 1)
        if published.shape!=rerun.shape or not np.isfinite(rerun).all():raise ValueError(f"Invalid replay for {case}")
        # The Moveo Python adapter writes the native output a second time with %.15g.
        # Allow the decimal conversion, and report the measured error per column.
        np.testing.assert_allclose(published,rerun,atol=5e-12,rtol=2e-13)
        evidence["cases"][case]=dict(frames=len(rerun),columns=rerun.shape[1],
            max_absolute_difference_per_column=np.max(abs(rerun-published),axis=0).tolist(),
            replay_csv_sha256=sha(src),executable_sha256=sha(software/exe))
    for p in ("qdd-report.log","qdd-topology-substeps.log"):
        path=replay.parent/p
        if path.exists():
            with path.open() as f:
                lines=f.read().splitlines()
            evidence.setdefault("unresolved_general_cad",{})[p]=dict(sha256=sha(path),
                failures=[s for s in lines if s.startswith("unresolved pair")],
                kernel_alerts=sorted({t for s in lines for t in s.split() if t.startswith("BOPAlgo_")}),
                elapsed_s=next(float(s.split()[1]) for s in reversed(lines) if s.startswith("real ")))
    (folder/"clean-replay.json").write_text(json.dumps(evidence,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("replay",type=Path)
    p.add_argument("base_revision")
    args=p.parse_args()
    audit(args.out,args.replay,args.base_revision)
