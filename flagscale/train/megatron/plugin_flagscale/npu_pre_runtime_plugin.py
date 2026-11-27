import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

def _expand_cpu_list(value):
    result = set()
    for part in value.strip().split(','):
        bounds = [int(x) for x in part.split('-')]
        result.update(range(bounds[0], bounds[-1] + 1))
    return result

def _bind_npu_local_numa():
    """Apply and verify process-local placement; no NPU APIs or tensor casts."""

    local_rank = int(os.environ['LOCAL_RANK'])
    visible = os.environ.get('ASCEND_RT_VISIBLE_DEVICES', '')
    device_id = int(visible.split(',')[local_rank]) if visible else local_rank

    # Ascend: query the complete NPU device mapping.
    query = subprocess.run(
        ['npu-smi', 'info', '-m'],
        capture_output=True,
        text=True,
        check=True,
    )
    devices = {
        int(row[2]): int(row[3])
        for row in map(str.split, query.stdout.splitlines())
        if len(row) >= 5 and row[2].isdigit() and row[3].isdigit()
    }
    device_ids = sorted(devices)
    physical_npu = devices[device_id]

    # Ascend: fixed software NUMA mapping.
    numa_root = Path('/sys/devices/system/node')
    nodes = sorted(_expand_cpu_list((numa_root / 'online').read_text()))
    device_index = device_ids.index(device_id)
    node_index = device_index * len(nodes) // len(device_ids)
    node = nodes[node_index]

    cpus = _expand_cpu_list(
        (numa_root / f'node{node}' / 'cpulist').read_text()
    )

    # Ascend: find devices assigned to the same NUMA node.
    node_devices = [
        dev for index, dev in enumerate(device_ids)
        if index * len(nodes) // len(device_ids) == node_index
    ]
    slot = node_devices.index(device_id)

    # Ascend: SMT-aware CPU partitioning (strategy D).
    cpu_root = Path('/sys/devices/system/cpu')
    groups = sorted({
        tuple(sorted(_expand_cpu_list(
            (cpu_root / f'cpu{cpu}' / 'topology' / 'thread_siblings_list').read_text()
        ) & cpus))
        for cpu in cpus
    })

    begin = slot * len(groups) // len(node_devices)
    end = (slot + 1) * len(groups) // len(node_devices)
    cpus = {cpu for group in groups[begin:end] for cpu in group}

    # Original CPU affinity binding.
    original_cpus = os.sched_getaffinity(0)
    selected = cpus & original_cpus
    if not selected:
        raise RuntimeError('NPU-local CPUs are outside the worker CPU allowance')
    os.sched_setaffinity(0, selected)

    # Original NUMA memory binding.
    numa = ctypes.CDLL('libnuma.so.1', use_errno=True)
    numa.numa_allocate_nodemask.restype = ctypes.c_void_p
    numa.numa_bitmask_setbit.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    numa.numa_bitmask_setbit.restype = ctypes.c_void_p
    numa.numa_set_membind.argtypes = [ctypes.c_void_p]
    numa.numa_set_membind.restype = None
    numa.numa_bitmask_free.argtypes = [ctypes.c_void_p]
    numa.numa_bitmask_free.restype = None
    mask = numa.numa_allocate_nodemask()
    if not mask:
        raise RuntimeError('Could not allocate a NUMA policy mask')
    try:
        numa.numa_bitmask_setbit(mask, node)
        numa.numa_set_membind(mask)
    finally:
        numa.numa_bitmask_free(mask)

    policy = subprocess.run(['numactl', '--show'], capture_output=True, text=True, check=True)
    fields = dict(line.split(':', 1) for line in policy.stdout.splitlines() if ':' in line)
    actual_cpus = os.sched_getaffinity(0)
    actual_nodes = [int(x) for x in fields['membind'].split()]
    if actual_cpus != selected or fields['policy'].strip() != 'bind' or actual_nodes != [node]:
        raise RuntimeError(f'CPU/NUMA placement did not apply: {policy.stdout} {policy.stderr}')

    record = dict(
        rank=int(os.environ.get('RANK', '-1')),
        local_rank=local_rank,
        physical_gpu=physical_npu,
        pci=None,
        numa_node=node,
        cpu_count=len(actual_cpus),
        cpus=sorted(actual_cpus),
        memory_policy=fields['policy'].strip(),
        memory_nodes=actual_nodes,
        before_torch_import='torch' not in sys.modules,
    )
    print('[dsv4-gpu-local-numa] ' + json.dumps(record), flush=True)

    return record
