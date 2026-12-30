"""Standalone check for vLLM cuMem returning borrowed references to None."""

import argparse
import sys

import torch
from vllm import cumem_allocator


def check_refs(fn, count):
    fn()  # Warm up before measuring.
    before = sys.getrefcount(None)
    for _ in range(count):
        fn()
    delta = sys.getrefcount(None) - before
    print(f"{fn.__name__} x {count}, None reference count change {delta:+d}")
    if delta:
        raise RuntimeError("Unbalanced None reference count in vLLM cuMem")


def initialize():
    # Run in a fresh process. The native allocator stores global callback pointers.
    cumem_allocator.init_module(id, id)


def check_gpu(cycles):
    from vllm.device_allocator.cumem import CuMemAllocator, create_and_map, unmap_and_release

    allocator = CuMemAllocator.get_instance()
    with allocator.use_memory_pool(tag="weights"):
        weights = torch.arange(1024, device="cuda")
    with allocator.use_memory_pool(tag="kv_cache"):
        cache = torch.empty(1024, device="cuda")
    original = weights.cpu()
    handles = [entry.handle for entry in allocator.pointer_to_data.values() if entry.tag == "kv_cache"]
    if not handles:
        raise RuntimeError("No vLLM KV allocation was registered")
    torch.cuda.synchronize()

    def remap():
        for handle in handles:
            unmap_and_release(handle)
            create_and_map(handle)

    check_refs(remap, cycles)
    for _ in range(10):
        allocator.sleep(offload_tags=("weights",))
        allocator.wake_up(tags=["weights"])
        allocator.wake_up(tags=["kv_cache"])
        if not torch.equal(weights.cpu(), original):
            raise RuntimeError("Weights changed across sleep and wake")
        cache.fill_(1)
        torch.cuda.synchronize()
    print("10 sleep/wake cycles restored the weights and a writable KV cache")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="Also test real CUDA mappings and offload")
    parser.add_argument("--cycles", type=int, default=1000, help="Number of CUDA remapping cycles")
    args = parser.parse_args()
    print(cumem_allocator.__file__)
    check_refs(initialize, 64)
    if args.gpu:
        check_gpu(args.cycles)
