# Copyright (c) 2025, Kinara, Inc. All rights reserved.
# Copyright 2025-2026 NXP
# SPDX-License-Identifier: Apache-2.0
"""Dynamic loading of the Kinara/NXP ``dvapi`` SDK module."""

import os
import sys
import platform
import importlib.util
from pathlib import Path

sdk_root = os.environ.get("DV_TGT_ROOT")
if not sdk_root:
    sdk_root = os.environ.get("ARAT_ROOT")

if not sdk_root:
    sdk_root = "/usr/share/ara2"

if not os.path.exists(sdk_root):
    raise EnvironmentError(
        f"Default SDK path {sdk_root} does not exist and DV_TGT_ROOT environment variable not set"
    )

# Detect platform architecture
machine = platform.machine().lower()
if machine in ["x86_64", "amd64"]:
    arch = "x86"
elif machine in ["aarch64", "arm64"]:
    arch = "aarch64"
else:
    raise EnvironmentError(
        f"Unsupported architecture: {machine}. Only x86_64, amd64, arm64 and aarch64 are supported."
    )

# dvapi.py lives at one of two layouts:
#   - NXP BSP install:    ${sdk_root}/dvapi.py
#   - Kinara SDK drop:    ${sdk_root}/art/linux/${arch}/include/dvapi.py
# - Kinara SDK r3.1:     ${sdk_root}/${arch}/include/dvapi.py
dvapi_path = None
flat_path = Path(sdk_root) / "dvapi.py"
nested_path = Path(sdk_root) / "art" / "linux" / arch / "include" / "dvapi.py"
r3_1_path = Path(sdk_root) / arch / "include" / "dvapi.py"

if flat_path.exists():
    dvapi_path = flat_path
elif nested_path.exists():
    dvapi_path = nested_path
elif r3_1_path.exists():
    dvapi_path = r3_1_path
else:
    # Find dvapi.py anywhere under sdk_root
    matches = Path(sdk_root).rglob("dvapi.py")
    dvapi_path = next(matches, None)

if not dvapi_path.exists():
    raise FileNotFoundError(f"dvapi.py not found at {flat_path} or {nested_path}")

# Dynamically load dvapi.py as optimum.ara.api.dvapi
spec = importlib.util.spec_from_file_location("optimum.ara.api.dvapi", dvapi_path)
if spec is None:
    raise ImportError(f"Could not create spec for dvapi at {dvapi_path}")
if spec.loader is None:
    raise ImportError(f"Could not get loader for dvapi at {dvapi_path}")
dvapi_module = importlib.util.module_from_spec(spec)
sys.modules["optimum.ara.api.dvapi"] = dvapi_module
sys.modules["dvapi"] = dvapi_module
spec.loader.exec_module(dvapi_module)