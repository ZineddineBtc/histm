"""
Verify a HiSTM container: report the active backend, run a forward pass, and
where a GPU is present, check that the CUDA kernels and the pure-PyTorch
fallback agree numerically.

Usage:
    python docker/smoke_test.py
"""

import os
import sys

import torch

import histm
from histm import HiSTM, cuda_mamba_available

TOLERANCE = 2e-3


def report_environment():
    print(f"torch            : {torch.__version__}")
    print(f"cuda available   : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"gpu              : {torch.cuda.get_device_name(0)}")
    print(f"histm backend    : {histm.mamba_backend()}")
    reason = histm.cuda_mamba_import_error()
    if reason is not None:
        print(f"mamba_ssm import : failed, {reason}")


def check_forward():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = HiSTM(device=device).to(device).eval()
    x = torch.randn(4, 6, 11, 11)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (4, 1), f"expected (4, 1), got {tuple(y.shape)}"
    assert torch.isfinite(y).all(), "forward pass produced non-finite values"
    print(f"forward pass     : ok, output {tuple(y.shape)} on {device}")


def check_backends_agree():
    """
    Load one set of weights into both implementations and compare outputs.

    Only meaningful when the CUDA kernels are usable; skipped otherwise.
    """
    if not cuda_mamba_available():
        if torch.cuda.is_available():
            # A visible GPU plus an unusable kernel means the slow path is running
            # where the fast one should be, which is the failure that looks like success.
            print("backend agreement: FAILED, a GPU is visible but the CUDA "
                  "kernels are unusable")
            return False
        print("backend agreement: skipped (no GPU, fallback is expected)")
        return True

    torch.manual_seed(0)
    kernel_model = HiSTM(device="cuda").cuda().eval()

    os.environ["HISTM_FORCE_FALLBACK"] = "1"
    fallback_model = HiSTM(device="cuda").cuda().eval()
    fallback_model.load_state_dict(kernel_model.state_dict(), strict=True)
    del os.environ["HISTM_FORCE_FALLBACK"]

    x = torch.randn(8, 6, 11, 11)
    with torch.no_grad():
        max_diff = (kernel_model(x) - fallback_model(x)).abs().max().item()

    ok = max_diff < TOLERANCE
    print(f"backend agreement: max abs diff {max_diff:.2e} "
          f"({'ok' if ok else 'FAILED'}, tolerance {TOLERANCE:.0e})")
    return ok


def main():
    report_environment()
    check_forward()
    if not check_backends_agree():
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
