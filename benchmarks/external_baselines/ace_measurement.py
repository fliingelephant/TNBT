"""Collect native ACE work and wall time from the executable's Slurm step."""
import json


def read_execution(directory, cpu_model=''):
    allocation = json.loads((directory / 'thread-allocation.json').read_text())
    model = allocation.get('cpu_model') or cpu_model
    if not model:
        raise ValueError(f'Record the processor model from the allocated node {allocation["host"]}.')
    cost = json.loads((directory / 'mkl-flops.json').read_text())
    timing = dict(line.strip().rsplit(': ', 1) for line in (directory / 'ace-time.txt').read_text().splitlines()
                  if ': ' in line)
    elapsed = next(value for key, value in timing.items() if key.startswith('Elapsed (wall clock)'))
    seconds = 0.
    for part in elapsed.split(':'):
        seconds = 60 * seconds + float(part)
    if not cost['total_flops'] or not seconds:
        raise ValueError('The native ACE timing or MKL counter is empty.')
    cpu_seconds = float(timing['User time (seconds)']) + float(timing['System time (seconds)'])
    allocation.update(cpu_model=model, cpu_count=allocation['physical_cores'],
                      upstream_revision=(directory / 'upstream-revision.txt').read_text().strip(),
                      job_id=(directory / 'job.id').read_text().strip(), warm_wall_s=seconds,
                      process_cpu_s=cpu_seconds, average_busy_cores=cpu_seconds / seconds,
                      wall_scope='AOT-compiled native process including setup, propagation, and readout',
                      total_flops=cost['total_flops'],
                      flop_model='Intercepted MKL contraction and decomposition estimates', mkl_counts=cost)
    return allocation
