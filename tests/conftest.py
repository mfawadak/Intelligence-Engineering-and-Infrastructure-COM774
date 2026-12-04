"""Shared test data: a small synthetic event log with the same 36 columns as the real one."""

import numpy as np
import pandas as pd
import pytest

from incident_sla.preprocess import clean_incidents

N_INCIDENTS = 80


def make_raw_log(n_incidents: int = N_INCIDENTS, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_incidents):
        opened = pd.Timestamp("2016-03-01 08:00") + pd.Timedelta(hours=int(rng.integers(0, 2000)))
        resolved = opened + pd.Timedelta(hours=int(rng.integers(1, 300)))
        if i == 0:
            resolved = opened - pd.Timedelta(hours=5)
        made_sla = bool(rng.random() > 0.4)
        n_events = int(rng.integers(2, 4))
        for e in range(n_events):
            updated = opened + pd.Timedelta(minutes=30 * (e + 1))
            rows.append({
                "number": f"INC{i:07d}",
                "incident_state": "Closed" if e == n_events - 1 else "Active",
                "active": e != n_events - 1,
                "reassignment_count": int(rng.integers(0, 4)),
                "reopen_count": int(rng.integers(0, 2)),
                "sys_mod_count": e,
                "made_sla": made_sla,
                "caller_id": f"Caller {rng.integers(0, 20)}",
                "opened_by": f"Opened by {rng.integers(0, 5)}",
                "opened_at": opened.strftime("%d/%m/%Y %H:%M"),
                "sys_created_by": "?",
                "sys_created_at": "?",
                "sys_updated_by": "Updated by 1",
                "sys_updated_at": updated.strftime("%d/%m/%Y %H:%M"),
                "contact_type": rng.choice(["Phone", "Email"]),
                "location": f"Location {rng.integers(0, 6)}",
                "category": f"Category {rng.integers(0, 14)}",
                "subcategory": rng.choice(["Subcategory 1", "Subcategory 2", "?"]),
                "u_symptom": rng.choice(["Symptom 1", "Symptom 2", "?"]),
                "cmdb_ci": "?",
                "impact": rng.choice(["1 - High", "2 - Medium", "3 - Low"]),
                "urgency": rng.choice(["1 - High", "2 - Medium", "3 - Low"]),
                "priority": rng.choice(["1 - Critical", "2 - High", "3 - Moderate", "4 - Low"]),
                "assignment_group": f"Group {rng.integers(0, 8)}",
                "assigned_to": rng.choice(["Resolver 1", "Resolver 2", "?"]),
                "knowledge": bool(rng.random() > 0.7),
                "u_priority_confirmation": bool(rng.random() > 0.5),
                "notify": rng.choice(["Do Not Notify", "Send Email"], p=[0.95, 0.05]),
                "problem_id": "?",
                "rfc": "?",
                "vendor": "?",
                "caused_by": "?",
                "closed_code": "code 1",
                "resolved_by": "Resolved by 1",
                "resolved_at": resolved.strftime("%d/%m/%Y %H:%M"),
                "closed_at": (resolved + pd.Timedelta(days=5)).strftime("%d/%m/%Y %H:%M"),
            })
    return pd.DataFrame(rows)


@pytest.fixture
def raw_log() -> pd.DataFrame:
    return make_raw_log()


@pytest.fixture
def clean_data(raw_log) -> pd.DataFrame:
    return clean_incidents(raw_log)
