#!/usr/bin/env bash
# Run from the migrated checkout, with the private Python environment next to it.
set -euo pipefail
[[ $(hostname -s) == 1110server2 && $(uname -s) == Linux && $(uname -r) != *microsoft* ]] || exit 64
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
export PATH="$(dirname "$root")/env/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg CMAKE_BUILD_PARALLEL_LEVEL=2
suite=benchmarks/aes/robot_comparison
work=build/robot-comparison
if [[ ${1:-} != --worker ]]; then
    exec systemd-run --user --unit=nc-robot-comparison --wait --collect --pipe \
        -p CPUQuota=200% -p MemoryMax=8G -p TasksMax=128 -p Restart=no \
        /bin/bash "$root/$suite/server2_run.sh" --worker
fi
# A directly invoked worker must also be inside the resource-limited unit.
cgroup=$(sed -n 's/^0:://p' /proc/self/cgroup)
[[ $cgroup == */nc-robot-comparison.service ]] || exit 64
limits="/sys/fs/cgroup$cgroup"
# The user service on server2 delegates memory and PID controllers. Bind the
# worker and its children to two allowed CPUs even without CPU delegation.
cpus=$(python -c 'import os;print(",".join(map(str, sorted(os.sched_getaffinity(0))[:2])))')
taskset -pc "$cpus" "$$" >/dev/null
python -c 'import os,sys;sys.exit(not 1 <= len(os.sched_getaffinity(0)) <= 2)'
memory=$(cat "$limits/memory.max")
tasks=$(cat "$limits/pids.max")
[[ $memory =~ ^[0-9]+$ && $tasks =~ ^[0-9]+$ ]] || exit 64
(( memory <= 8589934592 && tasks <= 128 )) || exit 64
printf 'cpu_affinity=%s memory.max=%s pids.max=%s\n' "$cpus" "$memory" "$tasks"
exec 9>"$XDG_RUNTIME_DIR/nc-robot-comparison.lock"
flock -n 9 || exit 75
mkdir -p "$work"
printf 'host=%s boot=%s start=%s\n' "$(hostname -s)" "$(cat /proc/sys/kernel/random/boot_id)" "$(date -Is)"
for case in moveo nist; do
    if [[ $case == moveo ]]; then
        dir="$work/$case/native-build"
        target=moveo_native
    else
        dir="$work/$case/native"
        target=nist_planar
    fi
    cmake -S "$suite/$case" -B "$dir" -G Ninja -DCMAKE_BUILD_TYPE=Release
    cmake --build "$dir" --target "$target" --parallel 2
    if [[ $case == moveo ]]; then
        for engine in native mujoco drake; do
            facets=32
            [[ $engine != native ]] || facets=0
            python "$suite/moveo/run.py" "$engine" --facets "$facets" --dt .00005 --label server2
        done
    else
        python "$suite/nist/run.py" run --case offset030 --dt .00005 --engine cad mujoco drake
    fi
done
