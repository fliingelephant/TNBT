#!/bin/bash
#SBATCH --job-name=qd12-si-ace
#SBATCH --partition=emergency_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=480G
#SBATCH --time=14-00:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load slurm
export ACE_ROOT=/hpc2hdd/home/hzhou361/autoresearch/ACE
export LD_LIBRARY_PATH="/opt/intel/oneapi/mkl/latest/lib/intel64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=64 MKL_NUM_THREADS=64 MKL_DYNAMIC=FALSE OMP_DYNAMIC=FALSE
export ACE_FLOP_JSON="$PWD/mkl-flops.json"
git -C "$ACE_ROOT" diff --quiet HEAD
test "$(git -C "$ACE_ROOT" rev-parse HEAD)" = 49b151e5d89a6ced94136274426432ff2deb6d88
sha256sum -c inputs.sha256
scontrol show job "$SLURM_JOB_ID" > slurm-allocation.txt
srun --exact -N1 -n1 -c64 --cpu-bind=cores bash -eu -o pipefail -c '
    python3 - << "PY"
import ctypes
import json
import os
import socket
from pathlib import Path
cpus = sorted(os.sched_getaffinity(0))
topologies = []
for cpu in cpus:
    path = Path("/sys/devices/system/cpu/cpu%d/topology" % cpu)
    topologies.append(tuple((path / key).read_text().strip() for key in ("physical_package_id", "core_id")))
mkl = ctypes.CDLL("libmkl_rt.so.2")
threads = mkl.MKL_Get_Max_Threads()
model = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
             if line.startswith("model name"))
receipt = dict(host=socket.gethostname(), cpu_model=model, affinity=cpus,
               cpu_count=len(set(topologies)), physical_cores=len(set(topologies)), mkl_max_threads=threads)
Path("thread-allocation.json").write_text(json.dumps(receipt, indent=2))
if receipt["physical_cores"] != 64 or threads != 64:
    raise SystemExit("ACE requires 64 physical cores and MKL threads")
PY
    ldd "$ACE_ROOT/bin/CCTEMPO" > linked-libraries.txt
    /usr/bin/time -v -o ace-time.txt env LD_PRELOAD="$ACE_ROOT/lib/libace_mkl_flops.so" "$ACE_ROOT/bin/CCTEMPO" qd12-si.param | gzip -1 > ace.log.gz
'
test -s mkl-flops.json
test "$(wc -l < occupations.out)" -eq 4451
