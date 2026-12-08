import importlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

import setuptools
from setuptools.command.build_ext import build_ext

ROOT = Path(__file__).resolve().parent
BACKENDS = ROOT / "comfy_kitchen" / "backends"


def flag(name):
    if name not in sys.argv:
        return False
    sys.argv.remove(name)
    return True


BUILD_NO_CUDA = flag("--no-cuda")
BUILD_HIP = flag("--hip") or os.getenv("COMFY_KITCHEN_BUILD_HIP") == "1"
BUILD_NO_HIP = flag("--no-hip") or os.getenv("COMFY_KITCHEN_BUILD_NO_HIP") == "1"
HIP_ARCHS_CLI = ""
for index, option in enumerate(sys.argv):
    if option.startswith("--hip-archs="):
        HIP_ARCHS_CLI = option.partition("=")[2]
    elif option == "--hip-archs" and index + 1 < len(sys.argv):
        HIP_ARCHS_CLI = sys.argv[index + 1]

if BUILD_NO_CUDA:
    print("\n" + "=" * 80 + "\nCUDA backend disabled (--no-cuda flag)\n" + "=" * 80 + "\n")


def cmake_path(path):
    return os.fspath(path).replace("\\", "/")


def get_cuda_path():
    root = os.getenv("CUDA_HOME")
    candidates = [Path(root) / "bin" / "nvcc"] if root else []
    selected = shutil.which("nvcc")
    if selected:
        candidates.append(Path(selected))
    candidates.append(Path("/usr/local/cuda/bin/nvcc"))
    for compiler in candidates:
        if compiler.is_file():
            return Path(root) if root else compiler.parent.parent, compiler
    return None


class CudaToolkitNotFoundError(RuntimeError):
    pass


def get_cuda_version():
    paths = get_cuda_path()
    if paths is None:
        return None
    _, compiler = paths
    try:
        result = subprocess.run([compiler, "-V"], check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"CUDA toolkit was found, but `{compiler} -V` failed") from exc
    match = re.search(r"release\s*([\d.]+)", result.stdout)
    return tuple(map(int, match[1].split("."))) if match else None


def assert_cuda_version(version):
    minimum = (12, 8)
    if version < minimum:
        raise RuntimeError(
            f"ComfyKitchen CUDA backend requires CUDA {minimum} or newer. "
            f"Got {version}. Install will continue without CUDA backend."
        )


HIP_ARCH_GROUP_NAMES = ("elementwise_only", "wmma_gfx11", "wmma_gfx12")
HIP_ARCH_MANIFEST_PATH = BACKENDS / "hip" / "architectures.json"


def read_hip_arch_groups():
    groups = json.loads(HIP_ARCH_MANIFEST_PATH.read_text(encoding="utf-8"))
    if tuple(groups) != HIP_ARCH_GROUP_NAMES:
        raise RuntimeError(
            f"{HIP_ARCH_MANIFEST_PATH} must contain these groups in order: {', '.join(HIP_ARCH_GROUP_NAMES)}"
        )
    return groups


HIP_ARCH_GROUPS = read_hip_arch_groups()
SUPPORTED_HIP_ARCHS = tuple(arch for group in HIP_ARCH_GROUPS.values() for arch in group)
if not SUPPORTED_HIP_ARCHS or len(set(SUPPORTED_HIP_ARCHS)) != len(SUPPORTED_HIP_ARCHS):
    raise RuntimeError(f"{HIP_ARCH_MANIFEST_PATH} is empty or contains duplicate targets")
DEFAULT_HIP_ARCHS = ";".join(SUPPORTED_HIP_ARCHS)


def hip_arch_supported(arch):
    return arch in SUPPORTED_HIP_ARCHS


def normalize_archs(value):
    stripped = (item.strip().split(":", 1)[0] for item in re.split("[,;]", value))
    return list(dict.fromkeys(filter(None, stripped)))


def get_hip_archs_override():
    value = HIP_ARCHS_CLI or next(
        (os.environ[key] for key in ("COMFY_HIP_ARCHS", "PYTORCH_ROCM_ARCH", "GPU_ARCHS") if os.getenv(key)), ""
    )
    return normalize_archs(value)


def get_torch_gpu_runtime():
    try:
        version = importlib.import_module("torch").version
    except ImportError:
        return None
    return next((name for name in ("hip", "cuda") if getattr(version, name, None)), None)


def detect_hip_archs():
    try:
        torch = importlib.import_module("torch")
        if not getattr(torch.version, "hip", None) or not torch.cuda.is_available():
            return []
        names = [torch.cuda.get_device_properties(i).gcnArchName for i in range(torch.cuda.device_count())]
        return normalize_archs(";".join(filter(None, names)))
    except Exception:
        return []


def rocm_sdk_root():
    try:
        result = subprocess.run(
            [sys.executable, "-m", "rocm_sdk", "path", "--root"], check=True, capture_output=True, text=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    root = result.stdout.strip()
    return root if root and Path(root).exists() else None


def get_rocm_path():
    root = next((p for key in ("ROCM_HOME", "ROCM_PATH") if (p := os.getenv(key)) and Path(p).is_dir()), None)
    if root is None:
        root = rocm_sdk_root()
    if root is None:
        version = f"python{sys.version_info.major}.{sys.version_info.minor}"
        candidates = [Path(sys.prefix) / library / "site-packages" / "_rocm_sdk_devel"
                      for library in ("Lib", f"lib/{version}")]
        if hip_path := os.getenv("HIP_PATH"):
            if Path(hip_path).is_dir():
                candidates.append(Path(hip_path))
        candidates.append(Path("/opt/rocm"))
        root = next((str(path) for path in candidates if path.exists()), None)
    if root:
        for location in ("lib/llvm/bin/clang++", "lib/llvm/bin/clang++.exe",
                         "bin/amdclang++", "bin/clang++.exe", "bin/hipcc"):
            candidate = Path(root) / location
            if candidate.is_file():
                return root, candidate
    for driver in ("amdclang++", "hipcc"):
        if path := shutil.which(driver):
            compiler = Path(path)
            return root or str(compiler.parent.parent), compiler
    if os.name == "nt":
        for folder in filter(None, os.getenv("PATH", "").split(os.pathsep)):
            if path := shutil.which("clang++", path=folder):
                sdk = Path(path).parent.parent
                if (sdk / "include/hip/hip_runtime.h").is_file():
                    return root or str(sdk), Path(path)
    return root, None


def find_rc_compiler(hip_compiler):
    sibling = hip_compiler.with_name("llvm-rc.exe")
    if sibling.is_file():
        return sibling
    if found := shutil.which("rc") or shutil.which("llvm-rc"):
        return Path(found)
    host = "arm64" if platform.machine().lower() in {"arm64", "aarch64"} else "x64"
    candidates = (
        rc for key in ("ProgramFiles(x86)", "ProgramFiles") if (folder := os.getenv(key))
        for rc in (Path(folder) / "Windows Kits/10/bin").glob(f"*/{host}/rc.exe")
    )
    return max(candidates, default=None, key=lambda rc: [
        int(piece) if piece.isdigit() else 0 for piece in rc.parent.parent.name.split(".")
    ])


class CMakeExtension(setuptools.Extension):
    def __init__(self, name, source_dir="", backend="cuda", hip_archs=""):
        super().__init__(name, sources=[])
        self.backend = backend
        self.source_dir = os.path.abspath(source_dir) if source_dir else ""
        self.hip_archs = hip_archs


class CMakeBuildExt(build_ext):
    user_options = build_ext.user_options + [
        ("cuda-archs=", None, 'CUDA architectures to build for (semicolon-separated, e.g., "80;89;90a")'),
        ("hip-archs=", None, 'HIP architectures to build for (semicolon-separated, e.g., "gfx1200;gfx1201")'),
        ("debug-build", None, "Build in debug mode with debug symbols"),
        ("lineinfo", None, "Enable NVCC line information for profiling (adds -lineinfo flag)"),
    ]
    DEFAULT_CUDA_ARCHS_WINDOWS = "75-real;80-real;89;100f;120f"
    DEFAULT_CUDA_ARCHS_LINUX = "75-real;80-real;89;90a-real;100f;120f"

    def initialize_options(self):
        super().initialize_options()
        self.cuda_archs = self.hip_archs = None
        self.debug_build = self.lineinfo = False

    def finalize_options(self):
        super().finalize_options()
        if self.cuda_archs is None:
            default = self.DEFAULT_CUDA_ARCHS_WINDOWS if os.name == "nt" else self.DEFAULT_CUDA_ARCHS_LINUX
            self.cuda_archs = os.getenv("COMFY_CUDA_ARCHS") or default

    def run(self):
        try:
            subprocess.run(["cmake", "--version"], check=True, capture_output=True)
        except (subprocess.CalledProcessError, FileNotFoundError) as exc:
            raise RuntimeError("CMake must be installed to build this package") from exc
        extensions = self.extensions
        regular = []
        for ext in extensions:
            if isinstance(ext, CMakeExtension):
                self.build_cmake(ext)
            else:
                regular.append(ext)
        if regular:
            self.extensions = regular
            try:
                super().run()
            finally:
                self.extensions = extensions

    def build_cmake(self, ext):
        out = Path(self.get_ext_fullpath(ext.name)).resolve().parent
        scratch = Path(self.build_temp).resolve() / ext.backend
        for path in (out, scratch):
            path.mkdir(exist_ok=True, parents=True)
        config = "Debug" if self.debug_build else "Release"
        lineinfo = "ON" if self.lineinfo else "OFF"
        definitions = dict(CMAKE_LIBRARY_OUTPUT_DIRECTORY=cmake_path(out),
                           CMAKE_BUILD_TYPE=config, Python_EXECUTABLE=cmake_path(sys.executable),
                           COMFY_ENABLE_LINEINFO=lineinfo)
        if ext.backend == "hip":
            generator = "Ninja"
            root, compiler = get_rocm_path()
            if compiler is None:
                raise RuntimeError(
                    "HIP extension build requested, but no ROCm compiler could be found. "
                    "Set ROCM_HOME to a valid ROCm install or build with --no-hip."
                )
            definitions.update(CMAKE_HIP_COMPILER=compiler.as_posix(), CMAKE_CXX_COMPILER=compiler.as_posix())
            c_driver = compiler.with_name(compiler.stem.removesuffix("++") + compiler.suffix)
            if c_driver.is_file():
                definitions["CMAKE_C_COMPILER"] = c_driver.as_posix()
            if os.name == "nt" and not os.getenv("RC"):
                if rc := find_rc_compiler(compiler):
                    definitions["CMAKE_RC_COMPILER"] = rc.as_posix()
            if root:
                definitions.update(CMAKE_PREFIX_PATH=cmake_path(root), CMAKE_HIP_COMPILER_ROCM_ROOT=cmake_path(root))
            archs = ";".join(normalize_archs(self.hip_archs or "")) or ext.hip_archs
            if archs:
                definitions["COMFY_HIP_ARCHS"] = archs
        else:
            generator = os.getenv("CMAKE_GENERATOR")
            paths = get_cuda_path()
            if paths is None:
                raise RuntimeError(
                    "CUDA extension build requested, but nvcc could not be found. "
                    "Set CUDA_HOME to a valid CUDA toolkit or build with --no-cuda."
                )
            root, compiler = paths
            definitions.update(COMFY_CUDA_ARCHS=self.cuda_archs, CUDAToolkit_ROOT=cmake_path(root),
                               CMAKE_CUDA_COMPILER=cmake_path(compiler))
            if os.name == "nt" and platform.machine().lower() in {"arm64", "aarch64"}:
                runtime = root / "lib/arm64/cudart.lib"
                if not runtime.is_file():
                    raise RuntimeError(f"Windows ARM64 CUDA runtime library not found: {runtime}")
                definitions.update(CUDA_CUDART=cmake_path(runtime), COMFY_MSVC_PERMISSIVE="ON")
        for lang in (ext.backend.upper(), "CXX"):
            key = f"COMFY_{lang}_COMPILER_LAUNCHER"
            if launcher := os.getenv(key):
                definitions[key] = launcher
        source = cmake_path(ext.source_dir or ROOT)
        print(f"Configuring CMake for {ext.name}...")
        print(f"  Source directory: {source}\n  Build directory: {scratch}\n  Config: {config}")
        print(f"  CUDA architectures: {self.cuda_archs}\n  Line info: {'enabled' if self.lineinfo else 'disabled'}")
        configure = ["cmake", source, *(f"-D{k}={v}" for k, v in definitions.items())]
        if generator:
            configure.extend(["-G", generator])
        try:
            subprocess.run(configure, cwd=scratch, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"CMake configuration failed for {ext.name}") from exc
        print(f"Building {ext.name} with CMake...")
        try:
            subprocess.run(["cmake", "--build", ".", "--config", config, "--parallel", str(os.cpu_count() or 1)],
                           cwd=scratch, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"CMake build failed for {ext.name}") from exc
        print(f"Successfully built {ext.name}")


def banner(message):
    print("=" * 80 + "\n" + message + "\n" + "=" * 80)


def setup_cuda_extension():
    banner("Checking for CUDA availability...")
    if BUILD_NO_CUDA:
        print("CUDA extension disabled by --no-cuda flag")
        return None
    try:
        importlib.import_module("nanobind")
    except ImportError as exc:
        raise ImportError("ERROR: nanobind not found. Install with: pip install nanobind") from exc
    version = get_cuda_version()
    if version is None:
        raise CudaToolkitNotFoundError(
            "ERROR: Could not detect CUDA toolkit (nvcc not found). Install CUDA toolkit and try again."
        )
    print("Found CUDA version: " + ".".join(map(str, version)))
    try:
        assert_cuda_version(version)
    except RuntimeError as exc:
        raise RuntimeError(f"ERROR: {exc}") from exc
    source_dir = BACKENDS / "cuda"
    if not source_dir.exists():
        raise RuntimeError(f"WARNING: CUDA backend directory not found: {source_dir}")
    ext = CMakeExtension("comfy_kitchen.backends.cuda._C", source_dir)
    print(f"Building CUDA extension with CMake + nanobind: {ext.name}")
    print("CUDA extension configured successfully (will be built with CMake)")
    return ext


def setup_hip_extension():
    banner("Checking for HIP/ROCm availability...")
    if BUILD_NO_HIP:
        print("HIP extension disabled by --no-hip flag")
        return None
    root, compiler = get_rocm_path()
    if compiler is None:
        if BUILD_HIP:
            raise RuntimeError(
                "ERROR: --hip requested but no ROCm compiler was found "
                "(looked for clang++/amdclang++/hipcc). Install ROCm or the rocm-sdk wheel."
            )
        print("No ROCm compiler detected; skipping HIP backend")
        return None
    print(f"Found ROCm root: {root or 'auto'}\nFound HIP compiler: {compiler}")
    targets = get_hip_archs_override()
    if targets:
        invalid = [target for target in targets if not hip_arch_supported(target)]
        if invalid:
            raise RuntimeError(f"ERROR: unsupported HIP architecture target(s): {';'.join(invalid)}. "
                               f"Validated targets: {DEFAULT_HIP_ARCHS}")
        print(f"HIP architectures from the override: {';'.join(targets)}")
    elif detected := detect_hip_archs():
        targets = [target for target in detected if hip_arch_supported(target)]
        if not targets:
            message = (f"Visible AMD GPUs ({';'.join(detected)}) are not RDNA2/3/4; "
                       "these kernels would not run on them.")
            if BUILD_HIP:
                raise RuntimeError(f"ERROR: --hip requested but {message}")
            print(f"{message} Skipping the HIP backend.\nSet COMFY_HIP_ARCHS to build for a target anyway.")
            return None
        print(f"Detected supported devices: {';'.join(targets)}")
    else:
        targets = SUPPORTED_HIP_ARCHS
        print(f"No AMD GPU visible; building for the default {DEFAULT_HIP_ARCHS}")
    source_dir = BACKENDS / "hip"
    if not source_dir.exists():
        raise RuntimeError(f"HIP backend directory not found: {source_dir}")
    ext = CMakeExtension("comfy_kitchen.backends.hip._C", source_dir, backend="hip", hip_archs=";".join(targets))
    print(f"Building HIP extension with CMake + nanobind: {ext.name}")
    return ext


def get_extensions():
    extensions = []
    if not BUILD_NO_CUDA:
        try:
            extensions.append(setup_cuda_extension())
        except CudaToolkitNotFoundError as exc:
            if BUILD_NO_HIP or get_rocm_path()[1] is None:
                raise
            if get_torch_gpu_runtime() == "cuda" and not BUILD_HIP:
                raise CudaToolkitNotFoundError(
                    f"{exc} A ROCm compiler was also found, but CUDA PyTorch is installed; "
                    "refusing to replace the missing CUDA backend with a HIP-only build. "
                    "Install nvcc, use --no-cuda for a Python-only build, or explicitly "
                    "request a cross-build with --hip."
                ) from exc
            print(f"\nNo CUDA toolkit ({exc})\nA ROCm toolchain was found, so building the HIP backend instead.\n")
    if BUILD_HIP or (not BUILD_NO_CUDA and not extensions):
        if hip := setup_hip_extension():
            extensions.append(hip)
    if not extensions:
        print()
        banner("Installing comfy_kitchen without a native backend\nAvailable backends: eager, triton (if installed)")
        print()
    return extensions


def get_cmdclass(has_extensions):
    commands = {"build_ext": CMakeBuildExt} if has_extensions else {}
    try:
        from wheel.bdist_wheel import bdist_wheel
    except ImportError as exc:
        print(f"Warning: Could not import wheel.bdist_wheel: {exc}")
    else:
        class StableWheel(bdist_wheel):
            def finalize_options(self):
                super().finalize_options()
                if has_extensions and sys.version_info >= (3, 12):
                    self.py_limited_api = "cp312"

        commands["bdist_wheel"] = StableWheel
    return commands


def get_packages():
    exclude = ["tests*"]
    if BUILD_NO_CUDA:
        exclude.append("comfy_kitchen.backends.cuda*")
    return setuptools.find_packages(where=".", exclude=exclude)


extensions = get_extensions()
setup_kwargs = dict(ext_modules=extensions, cmdclass=get_cmdclass(bool(extensions)))
if BUILD_NO_CUDA and not extensions:
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib
    with (ROOT / "pyproject.toml").open("rb") as stream:
        metadata = tomllib.load(stream).get("project", {})
    setup_kwargs.update(name="comfy-kitchen", version=metadata["version"],
                        description=metadata.get("description", "") + " (CPU-only)",
                        packages=get_packages(), install_requires=["torch>=2.5.0"], include_package_data=False)
    readme = ROOT / "README.md"
    if readme.exists():
        setup_kwargs.update(long_description=readme.read_text(), long_description_content_type="text/markdown")
setuptools.setup(**setup_kwargs)
