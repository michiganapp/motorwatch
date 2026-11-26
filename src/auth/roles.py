"""Server-side role checks for the demo operations console.

Roles are deliberately simple, but enforcement is server-side: the UI may hide a
control, yet every privileged action passes through ``can``.  The prototype
accounts in ``src/ui/mock_data.py`` are not real authentication; Week 4 adds a
password check and hashed storage before deployment.
"""

from __future__ import annotations

from typing import Literal

Role = Literal["viewer", "engineer", "manager", "admin"]

ROLES: tuple[Role, ...] = ("viewer", "engineer", "manager", "admin")

PERMISSIONS: dict[str, tuple[Role, ...]] = {
    "view": ROLES,
    "acknowledge": ("engineer", "manager", "admin"),
    "inject_fault": ("engineer", "admin"),
    "approve_retrain": ("manager", "admin"),
    "manage_users": ("admin",),
}


def can(role: str, action: str) -> bool:
    allowed = PERMISSIONS.get(action)
    return role in allowed if allowed else False


def assert_allowed(role: str, action: str) -> None:
    if not can(role, action):
        raise PermissionError(f"role '{role}' cannot {action}")
