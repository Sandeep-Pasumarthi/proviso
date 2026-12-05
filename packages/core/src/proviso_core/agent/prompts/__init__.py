"""Versioned prompt loader for the claims-dispute agent.

Prompts live alongside this module as ``{name}-v{version}.md`` files and are treated as
immutable releases. Never edit prompts in place: a change is a new ``-vN.md`` file so eval
runs remain reproducible and traceable by version and SHA-256 digest.
"""

from __future__ import annotations

import functools
import hashlib
from dataclasses import dataclass
from importlib import resources

from proviso_core.agent.config import PromptRef


@dataclass(frozen=True, slots=True)
class LoadedPrompt:
    """A loaded, versioned prompt together with its UTF-8 content hash.

    Attributes:
        name: Logical prompt name.
        version: Prompt version number.
        text: Decoded UTF-8 prompt text.
        sha256: Hex-encoded SHA-256 digest of the UTF-8 prompt bytes.
    """

    name: str
    version: int
    text: str
    sha256: str


class PromptNotFoundError(LookupError):
    """Raised when a requested versioned prompt file does not exist."""


@functools.cache
def load_prompt(ref: PromptRef) -> LoadedPrompt:
    """Load and cache a versioned prompt file from package resources.

    Never edit prompts in place: a change is a new ``-vN.md`` file, referenced by a bumped
    ``PromptRef``.

    Args:
        ref: Versioned prompt reference identifying ``{name}-v{version}.md``.

    Returns:
        ``LoadedPrompt`` containing the prompt text and the SHA-256 hex digest of its
        UTF-8 bytes.

    Raises:
        PromptNotFoundError: If no matching ``{name}-v{version}.md`` file exists in the
            prompts package.
    """
    filename = f"{ref.name}-v{ref.version}.md"
    package = __package__ if __package__ is not None else __name__
    resource = resources.files(package).joinpath(filename)
    if not resource.is_file():
        raise PromptNotFoundError(
            f"Prompt {ref.name!r} v{ref.version} ({filename}) was not found"
        )
    try:
        raw_bytes = resource.read_bytes()
    except FileNotFoundError as exc:
        raise PromptNotFoundError(
            f"Prompt {ref.name!r} v{ref.version} ({filename}) was not found"
        ) from exc

    return LoadedPrompt(
        name=ref.name,
        version=ref.version,
        text=raw_bytes.decode("utf-8"),
        sha256=hashlib.sha256(raw_bytes).hexdigest(),
    )
