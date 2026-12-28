"""WiseNtry AI environment-variable compatibility.

Canonical names are ``WISENTRY_*``.  The pre-rename ``KNOV_*``
names remain accepted as a fallback so existing Render/host
configuration keeps working until the owner migrates dashboard
variables.  When both are set, the ``WISENTRY_*`` value wins.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, MutableMapping

NEW_PREFIX = "WISENTRY_"
LEGACY_PREFIX = "KNOV_"


def legacy_name(name: str) -> str | None:
    if name.startswith(NEW_PREFIX):
        return LEGACY_PREFIX + name[len(NEW_PREFIX):]
    return None


def env_get(name: str, default=None, env: Mapping | None = None):
    """Read ``name`` with legacy ``KNOV_*`` fallback for WISENTRY_*."""
    source = os.environ if env is None else env
    value = source.get(name)
    if value is not None:
        return value
    legacy = legacy_name(name)
    if legacy is not None:
        value = source.get(legacy)
        if value is not None:
            return value
    return default


def sync_env(env: MutableMapping | None = None) -> None:
    """Mirror WISENTRY_*/KNOV_* pairs (new name wins) in-place.

    Used by shell/container entrypoints and any code that reads
    ``os.environ`` directly.  Values are copied, never printed.
    """
    target = os.environ if env is None else env
    for key in list(target.keys()):
        if key.startswith(NEW_PREFIX):
            target.setdefault(LEGACY_PREFIX + key[len(NEW_PREFIX):],
                              target[key])
        elif key.startswith(LEGACY_PREFIX):
            target.setdefault(NEW_PREFIX + key[len(LEGACY_PREFIX):],
                              target[key])
