"""Package validated responses from the remote snapshot and local commercial runs."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from split_trials import BUILD, RESULT, ROOT, check_grid, sha


def compressed(source,target):
    with source.open("rb") as inp,target.open("wb") as raw:
        with gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0) as out:
            shutil.copyfileobj(inp,out)


def main(out,remote,verification):
    data=out/"data";data.mkdir(parents=True,exist_ok=True)
    rb=remote/"build/robot-comparison"; rr=remote/"results/aes/robot-comparison"
    vr=verification/"results/aes/robot-comparison"
    manifest={"hosts":{"server2":"1110server2, Intel Core i7-14700K, Linux",
                       "workstation":"AMD Ryzen 9 5900X, Windows, RecurDyn pinned to one logical CPU"},
              "traces":{},"pending":[]}
    def add(case,engine,source,meta,kind):
        if not source.is_file() or not meta.is_file():
            manifest["pending"].append(f"{case}/{engine}")
            return
        check_grid(source,case)
        name=f"{case}-{engine}.csv.gz"; compressed(source,data/name)
        raw=json.loads(meta.read_text(encoding="utf-8-sig"))
        manifest["traces"].setdefault(case,{})[engine]=dict(
            file="data/"+name,file_sha256=sha(data/name),source_csv_sha256=sha(source),
            source_metadata_sha256=sha(meta),host="workstation" if engine=="recurdyn" else "server2",
            method=kind,metadata=raw)
    for e in ("cad","mujoco","drake","recurdyn"):
        native=e=="cad";rd=e=="recurdyn"
        sub=RESULT if rd else vr
        moveo=sub/"moveo/runs"/f"{'split-four1' if rd else 'server2'}-{'native' if native else e}-{0 if native else 32}-0.00005000.csv"
        kind="analytic pin/bore CAD profile and HHT" if native else "32-facet pin/bore model"
        if e=="mujoco":
            compressed(moveo,data/"supplement-moveo-mujoco-matched.csv.gz")
            manifest["moveo_matched_supplement"]=dict(file="data/supplement-moveo-mujoco-matched.csv.gz",
                source_csv_sha256=sha(moveo),method="MuJoCo mesh collision, one shared penalty spring per bearing")
            moveo=rr/"moveo/runs/server2-constraint-mujoco-32-0.00005000.csv"
            kind="native MuJoCo unilateral mesh constraints and mj_contactForce, 32 facets"
        add("moveo",e,moveo,moveo.with_suffix(".json"),
            kind)
        nist=(BUILD/"nist/timing/offset030/recurdyn-50us-r1/trace.csv" if rd else
              vr/f"nist/traces/offset030/{e}-50us.csv")
        add("nist",e,nist,nist.with_suffix(".json"),"planar STEP charts and HHT" if native else "mesh insertion")
    m=rb/"m06/four1"
    for e in ("mujoco","drake"):
        add("m06",e,m/(e+".csv"),m/(e+".json"),"convex tooth meshes")
    add("m06","cad",m/"cad/trace.csv",m/"cad/native.json","compiled CAD region contact")
    local=BUILD/"m06/split-four1-recurdyn"
    add("m06","recurdyn",local/"trace.csv",local/"native.json","matched native commercial gear deck")
    q=rb/"openqdd/coarse"
    add("openqdd","mujoco",q/"mujoco-pitch.0001.csv",q/"mujoco-pitch.0001.json","rigid flex triangle meshes on massless pitch-radius frames")
    add("openqdd","drake",q/"drake-four1.csv",q/"drake-four1.json","hydroelastic mesh contact and discrete SAP")
    qlocal=BUILD/"openqdd/coarse"
    add("openqdd","recurdyn",qlocal/"recurdyn-four1.csv",qlocal/"recurdyn-four1.json","action-side forces verified against three pin reactions")
    sections=rb/"openqdd/sections-32-9"
    add("openqdd","cad",sections/"trace.csv",rb/"split-trials/openqdd/cad/1/measurement.json",
        "parallel-axis STEP section approximation, 32 rays/tooth, 9 heights, one normal spring per connected footprint, project HHT")
    if (sections/"inputs.json").exists():
        manifest["openqdd_section_preprocessing"]=json.loads((sections/"inputs.json").read_text())
    if "cad" in manifest["traces"].get("openqdd",{}):
        cad=manifest["traces"]["openqdd"]["cad"]
        if cad["source_csv_sha256"]!=cad["metadata"]["trace_sha256"]:
            raise ValueError("OpenQDD primary trajectory differs from its timed independent rerun")
    partial=q/"cad-topology-substeps.csv"
    if partial.exists():
        diagnostics=out/"diagnostics"
        diagnostics.mkdir(exist_ok=True)
        compressed(partial,diagnostics/"openqdd-general-partial.csv.gz")
        with partial.open() as f:
            rows=list(csv.DictReader(f))
        manifest["openqdd_general_partial"]=dict(status="unresolved",file="diagnostics/openqdd-general-partial.csv.gz",
            accepted_samples=len(rows),expected_samples=401,last_accepted_s=float(rows[-1]["time_s"]),source_sha256=sha(partial))
    ref=rr/"moveo/runs/server2-reference-reference-0-0.00010000.csv"
    check_grid(ref,"moveo")
    compressed(ref,data/"moveo-reference.csv.gz")
    manifest["moveo_reference"]=dict(source=ref.name,sha256=sha(ref))
    assembly=BUILD/"m06/published-inputs/assembly.npz"
    with np.load(assembly) as d:
        np.savez_compressed(data/"m06-balance.npz",brake_Nm=d["loads"][:,2],
                            shaft_constants=[d["coord"][2,0],d["coord"][2,2],d["bodies"][3,8]])
    manifest["m06_input_sha256"]=sha(assembly)
    native_paths={
        "moveo":(BUILD/"moveo/recurdyn-32-0.00005000/MoveoWrist.rplt","retained same-configuration repeat"),
        "nist":(BUILD/"nist/timing/offset030/recurdyn-50us-r1/peg.rplt","primary"),
        "openqdd":(BUILD/"openqdd/coarse/recurdyn-four1/model.rplt","primary"),
        "m06":(local/"reducer.rplt","primary")}
    commercial={}
    for case,(raw,origin) in native_paths.items():
        if "recurdyn" not in manifest["traces"].get(case,{}):continue
        trace=manifest["traces"][case]["recurdyn"]
        digest=sha(raw)
        expected=trace["metadata"].get("source_RPLT_SHA256",trace["metadata"].get("raw_sha256"))
        if expected and digest!=expected:raise ValueError(f"Commercial native output changed: {raw}")
        if case=="moveo":
            receipt=BUILD/"split-trials/moveo/recurdyn/3/measurement.json"
            if not receipt.exists():continue
            if json.loads(receipt.read_text())["trace_sha256"]!=trace["source_csv_sha256"]:
                raise ValueError("Moveo retained repeat differs from primary trace")
        commercial[case]=dict(origin=origin,filename=raw.name,sha256=digest,bytes=raw.stat().st_size)
    manifest["commercial_native_files"]=commercial
    images={"moveo-overview":"moveo/mechanism.png","nist-overview":"nist/split-view/assembly.png",
            "nist-section":"nist/split-view/section.png","openqdd-overview":"openqdd/assembly.png",
            "openqdd-gearset":"openqdd/gearset.png","openqdd-teeth":"openqdd/tooth-detail.png",
            **{"m06-"+n:"m06/split-view/"+n+".png" for n in ("overview","spur","helical")}}
    (out/"models").mkdir(exist_ok=True)
    for name,path in images.items():
        shutil.copyfile(rr/path,out/"models"/(name+".png"))
    shutil.copyfile(RESULT/"moveo/BCN3D-LICENSE.txt",out/"models/BCN3D-LICENSE.txt")
    def metadata(path):
        return json.loads(path.read_text(encoding="utf8"))
    nist=metadata(RESULT/"nist/geometry.json")
    moveo=metadata(RESULT/"moveo/geometry.json")
    qdd=metadata(BUILD/"openqdd/assembly.json")
    parts=metadata(ROOT/"results/aes/cpu-bezier/standalone/offline-parts.json")
    for part in parts:
        actual=BUILD/"m06/published-inputs/cpu-contact/reducer-edge-compact"/part["part"]
        if sha(actual)!=part["sha256"]:
            raise ValueError(f"M06 compiled geometry does not match its original preparation record: {actual}")
    manifest["input_records"]={
        "moveo":{k:moveo[k] for k in ("upstream_commit","archive_sha256","manual","bom","span_m")},
        "nist":{k:nist[k] for k in ("source_url","source_parts","source_sha256","sources_cad_url")},
        "openqdd":{k:qdd[k] for k in ("source","commit","step_sha256","zip_sha256")},
        "m06":dict(parts=parts,commercial_deck_sha256=sha(BUILD/"m06/published-inputs/matched-gmsh.rmd"))}
    manifest["preparation"]={
        "nist_prior_preparation_s":metadata(RESULT/"nist/offline.json"),
        "openqdd_prior_mesh_preparation_s":metadata(RESULT/"openqdd/fixture-coarse.json")["mesh_elapsed_s"],
        "openqdd_prior_source_extraction_s":qdd["elapsed_s"],
        "m06_prior_mesh_preparation_s":metadata(BUILD/"m06/point-mesh/geometry.json")["preprocessing_s"],
        "m06_prior_four_part_compilation_s":sum(p["compile_s"] for p in parts)}
    clocks=[]
    trial_details=[]
    for role,folder in [("server2",rb/"split-trials"),("server2",rb/"split-trials-wrist-constraint"),("workstation",BUILD/"split-trials")]:
        for f in sorted(folder.glob("*/*/*/measurement.json")):
            j=json.loads(f.read_text())
            engine=j["engine"]
            if j["case"]=="moveo" and engine=="mujoco" and folder.name=="split-trials":
                engine="mujoco-matched"
            clocks.append([j["case"],engine,j["trial"],role,j["process_wall_s"],j["frames"],j["trace_sha256"]])
            trial_details.append(dict(j,reported_engine=engine,role=role))
    with (out/"timing.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f);w.writerow(["case","engine","trial","host","launch_to_export_s","frames","source_csv_sha256"]);w.writerows(clocks)
    (out/"provenance.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf8")
    (out/"timing-records.jsonl").write_text("".join(json.dumps(row)+"\n" for row in trial_details),encoding="utf8")
    print(sum(map(len,manifest["traces"].values())),"accepted traces;",len(clocks),"timed trials")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("out","remote","verification"):
        p.add_argument(name,type=Path)
    a=p.parse_args();main(a.out,a.remote,a.verification)
