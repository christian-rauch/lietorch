from setuptools import setup
import os
import glob
import subprocess
import sys
import re


# ---------------------------------------------------------------------------
# PyTorch auto-install
#
# lietorch has to be compiled against a PyTorch build that matches the machine's GPU
# (CUDA for NVIDIA, ROCm for AMD, CPU otherwise). Before torch is imported, detect the
# hardware, check the installed torch, and (re)install torch (+ torchvision/torchaudio if
# present) from the matching package index when it is missing or built for another backend.
#   LIETORCH_INSTALL_TORCH=0        never install or replace torch
#   LIETORCH_TORCH_BACKEND=cpu|cuda|rocm   override the detected hardware
#   LIETORCH_TORCH_INDEX_URL=<url>  install torch from this index
# ---------------------------------------------------------------------------
PYTORCH_INDEX = "https://download.pytorch.org/whl/"
AMD_INDEX = "https://repo.amd.com/rocm/whl/"


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return None


def _list_index(url, pattern):
    """Directory names on a simple package index page that match pattern."""
    import urllib.request
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            html = r.read().decode()
    except Exception:
        return []
    return sorted(set(re.findall(r'href="(%s)/?"' % pattern, html)))


def _version_key(name):
    return tuple(int(x) for x in re.findall(r"\d+", name))


def _nvidia_cuda_version():
    """Highest CUDA version supported by the NVIDIA driver, or None without an NVIDIA GPU."""
    out = _run(["nvidia-smi"])
    if out is None or out.returncode != 0:
        return None
    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", out.stdout)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def _amd_gpu_archs():
    """gfx targets of the AMD GPUs visible to the ROCm kernel driver (e.g. ['gfx1201'])."""
    archs = []
    for props in glob.glob("/sys/class/kfd/kfd/topology/nodes/*/properties"):
        try:
            with open(props) as f:
                m = re.search(r"gfx_target_version\s+(\d+)", f.read())
        except OSError:
            continue
        v = int(m.group(1)) if m else 0
        if v:  # 0 = CPU node; encoded as major*10000 + minor*100 + stepping
            archs.append("gfx%d%x%x" % (v // 10000, (v // 100) % 100, v % 100))
    return sorted(set(archs))


def _torch_index_candidates(backend):
    """Package indexes to try for the given backend, best first."""
    if backend == "cpu":
        return [PYTORCH_INDEX + "cpu"]
    if backend == "cuda":
        driver = _nvidia_cuda_version() or (99, 99)
        cus = _list_index(PYTORCH_INDEX, r"cu\d{3}") or ["cu132", "cu130", "cu128", "cu126"]
        ok = [c for c in cus if (int(c[2:-1]), int(c[-1])) <= driver]
        return [PYTORCH_INDEX + c for c in sorted(ok, key=_version_key, reverse=True)]
    # rocm: the newest pytorch.org ROCm index (its wheels bring the matching pip-installed
    # ROCm SDK, so the system ROCm version does not matter), then AMD's per-architecture
    # index for this GPU family (e.g. gfx1201 -> gfx120X-all) as fallback
    rocms = sorted(_list_index(PYTORCH_INDEX, r"rocm[\d.]+"), key=_version_key, reverse=True)
    urls = [PYTORCH_INDEX + r for r in rocms]
    families = _list_index(AMD_INDEX, r"gfx[0-9a-zA-Z]+(?:-[a-z]+)?")
    for arch in _amd_gpu_archs():
        def matches(fam):
            name = fam.split("-")[0]
            return len(name) == len(arch) and all(a == b or a == "X" for a, b in zip(name, arch))
        for fam in sorted(filter(matches, families), key=lambda f: not f.endswith("-all")):
            urls.append(AMD_INDEX + fam + "/")
    return urls


def _installed_torch_backend():
    """'cuda', 'rocm' or 'cpu' for the installed torch, None if torch is not installed."""
    out = _run([sys.executable, "-c",
                "import torch; print(torch.version.hip is not None, torch.version.cuda is not None)"])
    if out is None or out.returncode != 0:
        return None
    hip, cuda = out.stdout.split()[-2:]
    return "rocm" if hip == "True" else "cuda" if cuda == "True" else "cpu"


def ensure_torch():
    if os.environ.get("LIETORCH_INSTALL_TORCH", "1") == "0":
        return
    # in pip's isolated build env, a torch installed here would not end up in the user's env
    if any("pip-build-env" in p for p in sys.path):
        return
    wanted = os.environ.get("LIETORCH_TORCH_BACKEND")
    if not wanted:
        if os.environ.get("LIETORCH_FORCE_CPU", "0") == "1":
            wanted = "cpu"
        elif _nvidia_cuda_version() is not None:
            wanted = "cuda"
        elif _amd_gpu_archs():
            wanted = "rocm"
        else:
            wanted = "cpu"
    installed = _installed_torch_backend()
    # a CUDA/ROCm torch also runs on CPU-only machines: keep it
    if installed == wanted or (installed is not None and wanted == "cpu"):
        return

    from importlib import metadata
    pkgs = ["torch"]
    for p in ("torchvision", "torchaudio"):
        try:
            metadata.version(p)
            pkgs.append(p)
        except metadata.PackageNotFoundError:
            pass

    override = os.environ.get("LIETORCH_TORCH_INDEX_URL")
    candidates = [override] if override else _torch_index_candidates(wanted)
    pip = [sys.executable, "-m", "pip"]
    # PEP 668: if pip got this far in an externally managed (system) Python, the user has
    # overridden the protection (--break-system-packages), which pip does not pass on to us
    import sysconfig
    if sys.prefix == sys.base_prefix and os.path.isfile(
            os.path.join(sysconfig.get_path("stdlib"), "EXTERNALLY-MANAGED")):
        os.environ["PIP_BREAK_SYSTEM_PACKAGES"] = "1"
    # pick the first index that resolves all packages for this Python, before removing anything
    import json
    index, pinned = None, []
    for url in candidates:
        print(f"lietorch: checking {url} for a {wanted.upper()} build of {', '.join(pkgs)}")
        res = _run(pip + ["install", "--dry-run", "--quiet", "--pre", "--no-deps",
                          "--ignore-installed", "--report", "-", "--index-url", url] + pkgs)
        if res is None or res.returncode != 0:
            continue
        try:
            report = json.loads(res.stdout)
            versions = {i["metadata"]["name"].lower(): i["metadata"]["version"]
                        for i in report["install"]}
        except (ValueError, KeyError):
            continue
        if all(p in versions for p in pkgs):
            index = url
            # pin the exact builds (e.g. torch==2.11.0+rocm7.13.0) so PyPI can only supply deps
            pinned = [f"{p}=={versions[p]}" for p in pkgs]
            break
    if index is None:
        raise RuntimeError(
            f"lietorch: no {wanted.upper()} build of {', '.join(pkgs)} found for Python "
            f"{sys.version_info.major}.{sys.version_info.minor} (tried: {', '.join(candidates)}). "
            "Install a matching PyTorch yourself, or set LIETORCH_TORCH_INDEX_URL.")

    print(f"lietorch: installed PyTorch is {installed.upper() if installed else 'missing'}, "
          f"this machine needs {wanted.upper()}: installing {', '.join(pinned)} from {index}")
    if installed is not None:
        subprocess.check_call(pip + ["uninstall", "-y"] + pkgs)
    # --extra-index-url PyPI for dependencies that the torch index does not mirror
    subprocess.check_call(pip + ["install", "--pre", "--index-url", index,
                                 "--extra-index-url", "https://pypi.org/simple"] + pinned)


ensure_torch()

try:
    import torch
except ImportError:
    raise RuntimeError(
        "lietorch must be built against your installed PyTorch (CUDA/ROCm/CPU build), which is not "
        "visible in pip's isolated build environment. Install PyTorch first and rerun pip with "
        "`--no-build-isolation`.") from None
from torch.utils.cpp_extension import BuildExtension, CppExtension, CUDAExtension, CUDA_HOME, ROCM_HOME

ROOT = os.path.dirname(os.path.abspath(__file__))

# Select the GPU backend from the installed PyTorch build and toolkit:
#   ROCm: torch.version.hip is set and ROCM_HOME (hipcc) is available
#   CUDA: torch.version.cuda is set and CUDA_HOME (nvcc) is available
#   CPU:  otherwise
# Set LIETORCH_FORCE_CPU=1 to force a CPU-only build.
# On ROCm, torch's CUDAExtension hipifies the CUDA sources during the build.
FORCE_CPU = os.environ.get("LIETORCH_FORCE_CPU", "0") == "1"
if FORCE_CPU:
    BACKEND = "cpu"
elif getattr(torch.version, "hip", None) is not None and ROCM_HOME is not None:
    BACKEND = "rocm"
elif torch.version.cuda is not None and CUDA_HOME is not None:
    BACKEND = "cuda"
else:
    BACKEND = "cpu"
WITH_GPU = BACKEND in ("cuda", "rocm")
print(f"lietorch: building with {BACKEND.upper()} backend")

include_dirs = [
    os.path.join(ROOT, "lietorch/include"),
    os.path.join(ROOT, "eigen"),
]
sources = [
    "lietorch/src/lietorch.cpp",
    "lietorch/src/lietorch_cpu.cpp",
]

# Package indexes searched (in order) for rocm-sdk-devel; override with LIETORCH_ROCM_INDEX_URL.
ROCM_INDEX_URLS = [
    "https://repo.amd.com/rocm/whl/gfx120X-all/",
    "https://rocm.prereleases.amd.com/whl/gfx120X-all/",
    "https://rocm.nightlies.amd.com/v2/gfx120X-all/",
    "https://stable.repo.amd.com/rocm/whl-next/",
]


def fetch_rocm_headers():
    """Download the rocm-sdk-devel wheel matching the installed ROCm SDK and extract only
    the thrust/rocprim headers into build/rocm_headers (the environment is left untouched)."""
    import tarfile
    import tempfile
    import zipfile
    from importlib import metadata

    target = os.path.join(ROOT, "build", "rocm_headers")
    if os.path.isfile(os.path.join(target, "thrust", "complex.h")):
        return target

    try:
        version = metadata.version("rocm-sdk-core")
    except metadata.PackageNotFoundError:
        version = torch.version.hip.split("-")[0]
    major, minor = version.split(".")[:2]
    spec = f">={major}.{minor}"
    indexes = [u for u in [os.environ.get("LIETORCH_ROCM_INDEX_URL")] if u] or ROCM_INDEX_URLS

    with tempfile.TemporaryDirectory() as tmp:
        wheel = None
        for url in indexes:
            print(f"lietorch: downloading rocm-sdk-devel{spec} from {url}")
            res = subprocess.run(
                [sys.executable, "-m", "pip", "download", f"rocm-sdk-devel{spec}", "--pre",
                 "--no-deps", "--index-url", url, "-d", tmp, "--quiet"])
            wheel = next(iter(glob.glob(os.path.join(tmp, "rocm_sdk_devel-*.whl"))), None)
            if res.returncode == 0 and wheel:
                break
        if not wheel:
            raise RuntimeError(
                f"ROCm build requires the thrust headers (thrust/complex.h) but rocm-sdk-devel{spec} "
                "could not be downloaded. Install the ROCm development files matching your PyTorch "
                "(`pip install rocm[devel]` from the same index as torch), install a system ROCm with "
                "rocthrust, or set LIETORCH_ROCM_INDEX_URL to a package index providing rocm-sdk-devel.")
        with zipfile.ZipFile(wheel) as z:
            z.extract("rocm_sdk_devel/_devel.tar", tmp)
        prefix = "_rocm_sdk_devel/include/"
        with tarfile.open(os.path.join(tmp, "rocm_sdk_devel", "_devel.tar")) as t:
            members = [m for m in t.getmembers()
                       if m.name.startswith((prefix + "thrust/", prefix + "rocprim/"))]
            for m in members:
                m.name = m.name[len(prefix):]
            os.makedirs(target, exist_ok=True)
            t.extractall(target, members=members)
    return target


def rocm_build_paths():
    """Extra include/library dirs needed by pip-installed ROCm SDKs, which ship
    neither thrust headers (rocm-sdk-devel) nor an unversioned libamdhip64.so."""
    include_dirs, library_dirs = [], []
    roots = [ROCM_HOME]
    # rocm-sdk-devel unpacks itself lazily on the first `rocm-sdk path` call
    try:
        out = subprocess.run([sys.executable, "-m", "rocm_sdk", "path", "--root"],
                             capture_output=True, text=True)
        if out.returncode == 0 and out.stdout.strip():
            roots.append(out.stdout.strip().splitlines()[-1])
    except OSError:
        pass
    inc = [os.path.join(r, "include") for r in roots if r]
    inc = [d for d in inc if os.path.isfile(os.path.join(d, "thrust", "complex.h"))]
    if not inc:
        inc = [fetch_rocm_headers()]
    include_dirs.append(inc[0])

    lib_dir = os.path.join(ROCM_HOME, "lib") if ROCM_HOME else None
    if lib_dir and not os.path.exists(os.path.join(lib_dir, "libamdhip64.so")):
        versioned = sorted(glob.glob(os.path.join(lib_dir, "libamdhip64.so.*")))
        if versioned:
            link_dir = os.path.join(ROOT, "build", "rocm_links")
            os.makedirs(link_dir, exist_ok=True)
            link = os.path.join(link_dir, "libamdhip64.so")
            if os.path.lexists(link):
                os.remove(link)
            os.symlink(versioned[0], link)
            library_dirs.append(link_dir)
    return include_dirs, library_dirs


# Let the extensions find torch's libraries (libc10.so, ...) so that they can be imported
# without importing torch first. On ROCm, also the HIP runtime torch uses, instead of an
# older system libamdhip64.
rpaths = [os.path.join(os.path.dirname(torch.__file__), "lib")]
if BACKEND == "rocm" and ROCM_HOME and os.path.isdir(os.path.join(ROCM_HOME, "lib")):
    rpaths.append(os.path.join(ROCM_HOME, "lib"))
link_args = ["-Wl,-rpath," + d for d in rpaths]

if WITH_GPU:
    rocm_includes, rocm_libs = rocm_build_paths() if BACKEND == "rocm" else ([], [])
    include_dirs = include_dirs + rocm_includes
    # PyTorch exposes ROCm devices as torch.device("cuda"), so WITH_CUDA enables
    # the GPU dispatch in both cases; WITH_ROCM additionally marks HIP builds.
    gpu_flags = ["-O2", "-DWITH_CUDA"] + (["-DWITH_ROCM"] if BACKEND == "rocm" else [])
    ext_modules = [
        CUDAExtension("lietorch_backends",
            include_dirs=include_dirs,
            library_dirs=rocm_libs,
            sources=sources + ["lietorch/src/lietorch_gpu.cu"],
            extra_link_args=link_args,
            extra_compile_args={
                "cxx": gpu_flags,
                "nvcc": gpu_flags,  # compiled with hipcc on ROCm
            }),

        CUDAExtension("lietorch_extras",
            include_dirs=include_dirs,
            library_dirs=rocm_libs,
            sources=[
                "lietorch/extras/altcorr_kernel.cu",
                "lietorch/extras/corr_index_kernel.cu",
                "lietorch/extras/se3_builder.cu",
                "lietorch/extras/se3_inplace_builder.cu",
                "lietorch/extras/se3_solver.cu",
                "lietorch/extras/extras.cpp",
            ],
            extra_link_args=link_args,
            extra_compile_args={
                "cxx": gpu_flags,
                "nvcc": gpu_flags,
            }),
    ]
else:
    ext_modules = [
        CppExtension("lietorch_backends",
            include_dirs=include_dirs,
            sources=sources,
            extra_link_args=link_args,
            extra_compile_args={"cxx": ["-O2"]}),
    ]

setup(
    name="lietorch",
    version="0.3",
    description="Lie Groups for PyTorch",
    author="Zachary Teed",
    packages=["lietorch"],
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExtension},
)
