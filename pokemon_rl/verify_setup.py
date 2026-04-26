from __future__ import annotations

import socket
import sys
from pathlib import Path

import yaml


def print_result(name: str, passed: bool, detail: str) -> bool:
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name}: {detail}")
    return passed


def load_config(config_path: Path) -> tuple[bool, dict]:
    try:
        with config_path.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        return True, config
    except Exception as exc:  # pragma: no cover - defensive setup check
        print_result("config.yaml validity", False, str(exc))
        return False, {}


def main() -> None:
    overall_pass = True

    python_ok = sys.version_info >= (3, 10)
    overall_pass &= print_result(
        "Python version",
        python_ok,
        f"{sys.version.split()[0]} detected; requires >= 3.10",
    )

    torch_ok = False
    cuda_ok = False
    try:
        import torch

        torch_ok = torch.__version__ == "2.3.1+cpu"
        overall_pass &= print_result(
            "torch import/version",
            torch_ok,
            f"{torch.__version__} detected; requires 2.3.1+cpu",
        )

        # This explicit CUDA check is part of the requested verification step.
        cuda_ok = torch.cuda.is_available() is False
        overall_pass &= print_result(
            "torch CPU-only mode",
            cuda_ok,
            f"torch.cuda.is_available() returned {torch.cuda.is_available()}",
        )
    except Exception as exc:
        overall_pass &= print_result("torch import/version", False, str(exc))
        overall_pass &= print_result("torch CPU-only mode", False, "torch import failed")

    try:
        import stable_baselines3

        sb3_ok = stable_baselines3.__version__ == "2.3.2"
        overall_pass &= print_result(
            "stable_baselines3 import/version",
            sb3_ok,
            f"{stable_baselines3.__version__} detected; requires 2.3.2",
        )
    except Exception as exc:
        overall_pass &= print_result("stable_baselines3 import/version", False, str(exc))

    try:
        import gymnasium

        gym_ok = gymnasium.__version__ == "0.29.1"
        overall_pass &= print_result(
            "gymnasium import/version",
            gym_ok,
            f"{gymnasium.__version__} detected; requires 0.29.1",
        )
    except Exception as exc:
        overall_pass &= print_result("gymnasium import/version", False, str(exc))

    try:
        import wandb

        wandb_ok = wandb.api.api_key is not None
        overall_pass &= print_result(
            "wandb import/auth",
            wandb_ok,
            "authenticated" if wandb_ok else "wandb API key not configured",
        )
    except Exception as exc:
        overall_pass &= print_result("wandb import/auth", False, str(exc))

    config_path = Path(__file__).resolve().parent / "config.yaml"
    config_exists = config_path.exists()
    overall_pass &= print_result(
        "config.yaml existence",
        config_exists,
        str(config_path),
    )

    config_ok = False
    config: dict = {}
    if config_exists:
        config_ok, config = load_config(config_path)
        if config_ok:
            overall_pass &= print_result("config.yaml validity", True, "YAML parsed successfully")
        else:
            overall_pass = False

    save_state_path = None
    if config_ok:
        save_state_path = Path(config["bizhawk"]["save_state_path"])
        save_state_ok = save_state_path.exists()
        overall_pass &= print_result(
            "BizHawk save state file",
            save_state_ok,
            str(save_state_path),
        )
    else:
        overall_pass &= print_result("BizHawk save state file", False, "config unavailable")

    if config_ok:
        host = config["bizhawk"]["host"]
        port = int(config["bizhawk"]["port"])
        timeout = float(config["bizhawk"]["timeout"])
        try:
            with socket.create_connection((host, port), timeout=timeout) as sock:
                ready = sock.recv(1024).decode("utf-8", errors="replace").strip()
            reachable = ready == "READY"
            detail = "BizHawk reachable" if reachable else f"Unexpected handshake: {ready!r}"
            overall_pass &= print_result("BizHawk TCP connection", reachable, detail)
        except Exception as exc:
            overall_pass &= print_result("BizHawk TCP connection", False, f"BizHawk not running: {exc}")
    else:
        overall_pass &= print_result("BizHawk TCP connection", False, "config unavailable")

    print(f"Overall status: {'PASS' if overall_pass else 'FAIL'}")
    if not overall_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
