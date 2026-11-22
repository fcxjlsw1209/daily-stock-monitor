# Six daily paper accounts through 2026-11-20

This snapshot contains the complete recorded history in the six active
`causal_replay_v3` ledgers through the November 20 close, plus the next
frozen plans dated November 23. It includes the earlier records carried
into v3 and identifies retrospective records by their original statuses
and plan origins. The balances and fills are simulated.

| Account | First recorded session | Daily records | Fills | Closed trades | Frozen plans |
|---|---|---:|---:|---:|---:|
| [Baseline](daily_stock_monitor.json) | 2026-09-22 | 44 | 132 | 65 | 45 |
| [Pressure](pressure_shadow_monitor.json) | 2026-09-22 | 44 | 136 | 67 | 45 |
| [Resilience](resilience_shadow_monitor.json) | 2026-09-28 | 40 | 125 | 62 | 41 |
| [Momentum acceleration 30/20](accel_shadow_monitor.json) | 2026-10-05 | 35 | 15 | 5 | 36 |
| [52-week high](high52_shadow_monitor.json) | 2026-10-05 | 35 | 15 | 5 | 36 |
| [Momentum acceleration 40/10](accel40_shadow_monitor.json) | 2026-10-05 | 35 | 15 | 5 | 36 |

- `sessions[].daily` gives daily equity, cash, exposure, and returns. Each
  `sessions[].state.positions` gives the corresponding end-of-day inventory.
  `open_positions` gives the latest end-of-day inventory.
- `fills` records each simulated buy and sell with quantity, price, and
  fee. `closed_trades` includes realized trade P&L. `corporate_actions`
  preserves the dedicated corporate-action rows.
- `frozen_plans` records each saved plan's actual creation timestamp,
  code hash, snapshot ID, and full decision payload. A plan for an
  unsettled session shows an intended simulated action.
- `snapshot_id` retains the final component of the original source
  reference. Local directory prefixes are omitted. State and plan payload
  digests use UTF-8 JSON serialized with Python `json.dumps`, sorted keys,
  `ensure_ascii=False`, `allow_nan=False`, and default separators.

[MANIFEST.json](MANIFEST.json) records coverage, row counts, and SHA-256
digests for the account exports and their source ledgers. This dated archive
is a read-only export for analysis. Market-data snapshots, original SQLite
files, superseded v2 plans, and runtime configuration are kept locally.
