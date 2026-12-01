"""Summarize measured process clocks, native phases and matched engineering gates."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

PHASES={
    "preprocessing_s","initialization_s","model_initialization_s","model_setup_s","deck_setup_s","prepare_s",
    "integration_s","simulation_s","integrate_s","dynamics_and_observation_s","solver_wall_s","solver_process_wall_s",
    "solver_cpu_s","solver_process_s","solver_and_native_output_s","sample_and_contact_eval_s","export_s",
    "export_and_extraction_s","trace_export_s","csv_export_s","native_channel_decode_s","parse_s",
    "worker_wall_s","in_process_s","launch_to_export_wall_s","process_wall_s"}


def summary(folder):
    load=lambda name:json.loads((folder/name).read_text(encoding="utf8"))
    sources=load("provenance.json")
    outcomes=load("metrics.json")
    refinements=load("refinement.json")
    with (folder/"timing.csv").open(newline="") as f:
        times=list(csv.DictReader(f))
    groups={}
    for r in times:
        groups.setdefault((r["case"],r["engine"],r["host"]),[]).append(r)
    costs={}
    with (folder/"timing-summary.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f)
        w.writerow(["case","engine","host","n","median_s","min_s","max_s","distinct_trace_hashes"])
        for (case,engine,host),rows in sorted(groups.items()):
            values=[float(r["launch_to_export_s"]) for r in rows]
            costs[case,engine]=median(values)
            w.writerow([case,engine,host,len(rows),median(values),min(values),max(values),
                        len({r["source_csv_sha256"] for r in rows})])
    with (folder/"phase-timing.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f)
        w.writerow(["case","engine","host","native_phase","seconds"])
        for case,engines in sources["traces"].items():
            for engine,record in engines.items():
                meta=record["metadata"]
                phases={**meta,**meta.get("native",{})}
                for key,value in phases.items():
                    if key in PHASES and isinstance(value,(int,float)):
                        w.writerow([case,engine,record["host"],key,value])
    gates={"moveo":{},"m06":{}}
    for engine,record in outcomes["moveo"].items():
        tests=[r for r in refinements if r["case"]=="moveo" and r["engine"]==engine]
        fixed=next((r for r in tests if "unchanged" in r["variant"]),None)
        if engine=="cad":fixed=tests[0]
        change=1000*fixed["max_same_time_difference"] if fixed else None
        err=record["max_displacement_difference_vs_reference_um"]
        gates["moveo"][engine]=dict(error_um=err,max_change_um=change,both_bearings_reverse=record["both_bearings_reverse"],
            passed=bool(err<=15 and change is not None and change<=3 and record["both_bearings_reverse"]))
    shared=next(r for r in refinements if r["engine"]=="mujoco-matched")
    gates["moveo"]["mujoco-matched"]=dict(error_um=shared["max_reference_error_um"],
        max_change_um=shared["fixed_mesh_time_refinement_um"],both_bearings_reverse=shared["both_bearings_reverse"],
        passed=bool(shared["max_reference_error_um"]<=15 and shared["fixed_mesh_time_refinement_um"]<=3 and shared["both_bearings_reverse"]))
    if gates["moveo"]["mujoco-matched"]["passed"] and gates["moveo"]["cad"]["passed"]:
        gates["moveo_matched_to_cad_full_process_ratio"]=costs["moveo","mujoco-matched"]/costs["moveo","cad"]
    for engine,row in outcomes["m06"].items():
        residual=row["mean_balance_error_Nm"]
        gates["m06"][engine]=dict(mean_balance_error_Nm=residual,passed=residual<=1.48)
    (folder/"engineering-gates.json").write_text(json.dumps(gates,indent=2)+"\n")
    names={"moveo":"Moveo","nist":"NIST","openqdd":"OpenQDD","m06":"M06"}
    engines=("cad","mujoco","drake","recurdyn")
    table=["# 复用模型的整次运行耗时","",
           "每格为中位数，方括号内为最短与最长时间，单位为秒。计时从启动适配器进程到写完导出文件。包括 Python 解释器、依赖加载及几何就绪后仍在运行中发生的建模工作。","",
           "| 机构 | NurbsCONTACT · server2 | MuJoCo · server2 | Drake · server2 | RecurDyn · Windows |",
           "| --- | ---: | ---: | ---: | ---: |"]
    for case,label in names.items():
        cells=[]
        for e in engines:
            role="workstation" if e=="recurdyn" else "server2"
            v=[float(r["launch_to_export_s"]) for r in groups.get((case,e,role),[])]
            cells.append(f"{median(v):.3f} [{min(v):.3f}, {max(v):.3f}], n={len(v)}" if v else "待实测")
        table.append("| "+" | ".join([label,*cells])+" |")
    table+=["","server2 使用 Intel Core i7-14700K、Linux，重复计时绑定一个逻辑 CPU，数学库单线程。RecurDyn 2023 使用 AMD Ryzen 9 5900X、Windows 和一个逻辑 CPU。两台机器的绝对耗时供运行预算使用。算法耗时比只取同一主机。","",
            "每次完整的启动、导出和输入输出摘要可见 [计时原始值](timing.csv)、[重复统计](timing-summary.csv) 和 [原生阶段](phase-timing.csv)。原生阶段采用各求解器的原字段名，部分阶段互相包含，求和会重复计时。"]
    (folder/"timing.md").write_text("\n".join(table)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    summary(p.parse_args().out)
