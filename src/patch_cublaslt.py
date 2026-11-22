"""
Helper utility to patch NVIDIA's cublasLt64_12.dll for Zen 4 / AMD CPUs on Windows.

Root cause:
AMD Ryzen 7000/8000 (Zen 4) reports AVX-512 in CPUID, but Windows 11 with Hyper-V/VBS
disables AVX-512 state saving in XCR0 (XCR0=0x07, ZMM bits 5-7 are 0).
NVIDIA's cublasLt checks CPUID bit 16 (AVX512F) without validating XCR0 ZMM state,
causing a hardware #UD fault (STATUS_ILLEGAL_INSTRUCTION 0xc000001d) on any GEMM >= 128.

This script patches the CPU feature check in cublasLt64_12.dll to safely fall back
to the AVX2 path, which is fully supported and hardware-accelerated.
"""
from pathlib import Path
import shutil
import sys

PATTERN_ORIGINAL = (
    b'\xb8\x07\x00\x00\x00\x0f\xa2\x89\x44\x24\x20\xf6\xc3\x20\x74\x82'
    b'\x0f\xba\xe3\x10\x72\x08\x44\x8b\xc7\xe9\x74\xff\xff\xff'
    b'\x0f\xba\xe3\x11\x72\x08\x44\x8b\xc7\xe9\x66\xff\xff\xff'
    b'\x0f\xba\xe3\x1e\x72\x08\x44\x8b\xc7\xe9\x58\xff\xff\xff'
    b'\x85\xdb\x78\x08'
)

PATTERN_PATCHED = (
    b'\xb8\x07\x00\x00\x00\x0f\xa2\x89\x44\x24\x20\xf6\xc3\x20\x74\x82'
    b'\x0f\xba\xe3\x10\x90\x90\x44\x8b\xc7\xe9\x74\xff\xff\xff'
    b'\x0f\xba\xe3\x11\x90\x90\x44\x8b\xc7\xe9\x66\xff\xff\xff'
    b'\x0f\xba\xe3\x1e\x90\x90\x44\x8b\xc7\xe9\x58\xff\xff\xff'
    b'\x85\xdb\x90\x90'
)

def ensure_cublaslt_patched() -> bool:
    try:
        import torch
        torch_lib = Path(torch.__file__).parent / "lib"
    except ImportError:
        torch_lib = Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib"

    dll_path = torch_lib / "cublasLt64_12.dll"
    if not dll_path.exists():
        return False

    with open(dll_path, "rb") as f:
        content = f.read()

    if PATTERN_PATCHED in content:
        return True

    if PATTERN_ORIGINAL in content:
        bak_path = dll_path.with_suffix(".dll.bak")
        if not bak_path.exists():
            shutil.copy2(dll_path, bak_path)

        patched_content = content.replace(PATTERN_ORIGINAL, PATTERN_PATCHED, 1)
        with open(dll_path, "wb") as f:
            f.write(patched_content)
        print(f"[cublasLt] Successfully patched {dll_path.name} to prevent AVX-512 crash.")
        return True

    return False

if __name__ == "__main__":
    success = ensure_cublaslt_patched()
    print("cublasLt patch status:", "OK (patched)" if success else "Not needed / pattern not found")
