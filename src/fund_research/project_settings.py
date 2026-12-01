"""CLI deployment settings. The legacy models module is a frozen policy dependency."""

import tomllib
from pathlib import Path
from typing import Literal

from .models import Runtime, Settings


class DotRuntime(Runtime):
    host: Literal["dot"] = "dot"
    llm_execution: Literal["current_dot_session"] = "current_dot_session"


class ProjectSettings(Settings):
    runtime: Runtime | DotRuntime = Runtime()


def load_settings(path: Path) -> ProjectSettings:
    with path.open("rb") as handle:
        return ProjectSettings.model_validate(tomllib.load(handle))
