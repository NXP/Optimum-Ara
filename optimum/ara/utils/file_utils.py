# Copyright (c) 2025, Kinara, Inc. All rights reserved.
# Copyright 2025-2026 NXP
# SPDX-License-Identifier: Apache-2.0
"""File discovery utilities for locating DVM model files."""

from re import Pattern
import os
import re
from pathlib import Path
from typing import List, Optional, Union
import logging


def find_files_matching_pattern(
    model_name_or_path: Union[str, Path],
    pattern: str,
    glob_pattern: str = "**/*",
    subfolder: str = "",
    revision: Optional[str] = None,
) -> List[Path]:
    """
    Scans either a model repo or a local directory to find filenames matching the pattern.

    Args:
        model_name_or_path (Union[str, Path]): The name of the model repo on the Hugging Face Hub or the path to a
            local directory.
        pattern (str): The pattern to use to look for files.
        glob_pattern (str): The pattern to use to list all the files that need to be checked. Defaults to `"**/*"`.
        subfolder (str): In case the model files are located inside a subfolder of the model directory / repo on the
            Hugging Face Hub, you can specify the subfolder name here. Defaults to `""`.
        revision (Optional[str]): Revision is the specific model version to use. It can be a branch name, a tag
            name, or a commit id. Defaults to `None`.

    Returns:
        List[Path]: The files that match the pattern.

    Raises:
        FileNotFoundError: If no file matching the pattern is found.
    """

    model_path = (
        str(model_name_or_path)
        if isinstance(model_name_or_path, Path)
        else model_name_or_path
    )
    logging.info(
                    f"Searching for DVM file in Dir : {model_path}"
                )
    regex_pattern: Pattern[str] = re.compile((subfolder or "") + pattern)

    logging.info(
                    f"Searching for regex_pattern : {regex_pattern}"
                )

    if os.path.isdir(model_path):
        files = Path(model_path).glob(glob_pattern)
        files = [p for p in files if re.search(regex_pattern, str(p))]
        logging.info(
                    f"Searching for regex_pattern : {files}"
                )
    elif os.path.isfile(model_path) and re.search(regex_pattern, str(model_path)):
        files = [Path(model_path)]
        logging.info(
                    f"Searching for regex_pattern : {files}"
                )
    else:
        raise FileNotFoundError(f"DVM Model not found at {model_path}")

    return files
