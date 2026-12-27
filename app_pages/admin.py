"""Page 4: Access Control (Admin only) — manage users, RBAC roles, and view audit log."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st
import stx

from auth import VALID_ROLES, AuthError, get_auth_manager
from ui_shared import current_user, ensure_defaults, flash_message, format_short_dt, render_flash_toast


def render_page() -> None:
    ensure_defaults()
    render_flash_toast()
    user = current_user()
    if not user or not user.can("users:manage"):
        st.error("Forbidden: administrator role required.")
        return

    auth = get_auth_manager()
    users = auth.list_users()
    audit = auth.list_audit_events(limit=40)

    st.title("Access Control & Audit Log")
    st.caption("Create accounts, assign RBAC roles (`viewer`, `analyst`, `admin`), and audit security events.")

    user_rows = [
        {
            "id": u.id,
            "username": u.username,
            "email": u.email or "—",
            "role": u.role,
            "active": "Yes" if u.is_active else "No",
            "created": format_short_dt(u.created_at),
        }
        for u in users
    ]
    stx.data_grid(
        user_rows,
        [
            {"key": "username", "label": "Username"},
            {"key": "email", "label": "Email"},
            {"key": "role", "label": "Role"},
            {"key": "active", "label": "Active"},
            {"key": "created", "label": "Created"},
        ],
        title="Registered Users & Roles",
        page_size=8,
        filterable=True,
        selectable=False,
        key="admin_users_grid",
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Create User")
        with st.form("admin_create_user_form", clear_on_submit=True):
            new_username = st.text_input("Username")
            new_email = st.text_input("Email")
            new_password = st.text_input("Initial Password (min 8 chars)", type="password")
            new_role = st.selectbox("Role", options=list(VALID_ROLES), index=1)
            if st.form_submit_button("Create Account", type="primary"):
                try:
                    auth.create_user(
                        username=new_username,
                        password=new_password,
                        email=new_email,
                        role=new_role,
                        actor=user.username,
                    )
                    flash_message(f"Created user '{new_username}' ({new_role})")
                    st.rerun()
                except (AuthError, ValueError) as exc:
                    st.error(str(exc))

    with c2:
        st.subheader("Update Role / Status")
        usernames = [u.username for u in users]
        if usernames:
            with st.form("admin_update_user_form"):
                target = st.selectbox("Target User", options=usernames)
                target_obj = next((u for u in users if u.username == target), users[0])
                upd_role = st.selectbox(
                    "Assign Role",
                    options=list(VALID_ROLES),
                    index=list(VALID_ROLES).index(target_obj.role),
                )
                upd_active = st.checkbox("Account Active", value=target_obj.is_active)
                if st.form_submit_button("Apply Changes"):
                    try:
                        auth.update_user(
                            target,
                            role=upd_role,
                            is_active=upd_active,
                            actor=user.username,
                        )
                        flash_message(f"Updated '{target}' -> {upd_role}")
                        st.rerun()
                    except AuthError as exc:
                        st.error(str(exc))

    audit_rows = [
        {
            "time": format_short_dt(item["timestamp"]),
            "username": item["username"],
            "action": item["action"],
            "detail": item["detail"],
        }
        for item in audit
    ]
    stx.data_grid(
        audit_rows,
        [
            {"key": "time", "label": "Time"},
            {"key": "username", "label": "User"},
            {"key": "action", "label": "Action"},
            {"key": "detail", "label": "Detail"},
        ],
        title="Security & RCA Audit Log",
        page_size=8,
        filterable=True,
        selectable=False,
        key="admin_audit_grid",
    )


render_page()
