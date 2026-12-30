"""Prepare an isolated WebShop copy of the original vLLM 0.8.5.post1 stack."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import sysconfig
import venv
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.8.5.post1"
URL = f"https://raw.githubusercontent.com/vllm-project/vllm/v{VERSION}/csrc/cumem_allocator.cpp"
SOURCE_SHA256 = "a85f7ad6ab095a97af9fcfa56aea69b78c7e0d40e1662b7370c29d2407400fe6"
PATCH = ROOT / "scripts/vllm_0_8_5_post1_cumem.patch"


def build_allocator(staging, source_path, cuda):
    if source_path:
        source = source_path.read_bytes()
    else:
        with urlopen(URL, timeout=30) as response:
            source = response.read()
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError(f"Expected unmodified vLLM {VERSION} cumem_allocator.cpp")
    (staging / "cumem_allocator.cpp").write_bytes(source)
    subprocess.run(["patch", "--batch", "--fuzz=0", "-p1", "-i", PATCH], cwd=staging, check=True)
    extension = "cumem_allocator" + sysconfig.get_config_var("EXT_SUFFIX")
    subprocess.run([
        os.environ.get("CXX", "g++"), "-std=c++17", "-O2", "-fPIC", "-shared",
        "-I", sysconfig.get_path("include"), "-I", str(cuda),
        "cumem_allocator.cpp", "-lcuda", "-o", "vllm/" + extension,
    ], cwd=staging, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Use a local copy of cumem_allocator.cpp")
    args = parser.parse_args()
    package = distribution("vllm")
    if package.version != VERSION or sys.prefix != sys.base_prefix:
        parser.error(f"Run with the base Conda Python containing vllm=={VERSION}")
    target = ROOT / ".venv/webshop"
    if target.exists():
        parser.error(f"{target} already exists. Use its Python or move it before rebuilding.")

    cuda = distribution("triton").locate_file("triton/backends/nvidia/include")
    if not (cuda / "cuda.h").is_file():
        cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "include"
    target.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        staging = Path(tmp)
        # Only the vLLM package is private. Preserve the original training dependencies.
        clone = staging / "vllm"
        shutil.copytree(package.locate_file("vllm"), clone,
                        ignore=shutil.ignore_patterns("__pycache__", "cumem_allocator*.so"))
        build_allocator(staging, args.source, cuda)
        venv.EnvBuilder(system_site_packages=True, symlinks=True).create(target)
        python = target / "bin/python"
        site = subprocess.check_output(
            [python, "-I", "-c", "import sysconfig; print(sysconfig.get_path('platlib'))"], text=True,
        ).strip()
        clone.rename(Path(site) / "vllm")

    subprocess.run([python, "-I", ROOT / "scripts/check_vllm_cumem.py"], check=True)
    print(f"WebShop Python is ready at {python}")


if __name__ == "__main__":
    main()
