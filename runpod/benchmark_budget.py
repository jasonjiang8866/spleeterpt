"""Read account budget without persisting balances, payment data, or API credentials."""

import json
from datetime import datetime, timezone
from pathlib import Path

from account_budget import amount, read_account

RATE_CAP = 0.69
LEASE_SECONDS = 3600
RESERVE_USD = 1.0
MONTHLY_BUDGET_USD = 500.0


def check(api, *, now=None, reserve=RESERVE_USD):
    now = now or datetime.now(timezone.utc)
    try:
        required = amount(reserve)
    except ValueError:
        raise RuntimeError("Invalid benchmark reserve") from None
    if required < RESERVE_USD:
        raise RuntimeError("Insufficient reserve or monthly budget headroom")
    balance, spend, charged = read_account(api.call, now)
    if balance < required or charged + spend + required > MONTHLY_BUDGET_USD:
        raise RuntimeError("Insufficient reserve or monthly budget headroom")
    return {
        "checked_at_utc": now.isoformat(),
        "month_basis": "UTC",
        "reserve_usd": reserve,
        "monthly_budget_usd": MONTHLY_BUDGET_USD,
        "balance_sufficient": True,
        "month_headroom_sufficient": True,
        "history_scope": "reported account daily charges plus one hour current spend; billing may lag",
        "gpu_rate_cap_usd_per_hour": RATE_CAP,
        "lease_seconds": LEASE_SECONDS,
        "scope": "compute rate/deadline plus reserve; storage/request fees are not an all-in hard cap",
    }


if __name__ == "__main__":
    from control import Runpod, identity

    try:
        identity()
        result = check(Runpod())
        output = Path("runpod-results")
        output.mkdir(exist_ok=True)
        (output / "benchmark-budget.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
    except Exception as error:  # noqa: BLE001 -- no raw account/payment information
        print(f"ERROR: {type(error).__name__}; account budget check incomplete")
        raise SystemExit(1) from None
