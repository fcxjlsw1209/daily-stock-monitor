# Monthly momentum research, round 1073

`lower_overlap` is the highest retained candidate in the current monthly research
comparison. Historical results run from 2016-08-17 through 2026-09-24.

| Execution | CAGR | Sharpe | Maximum close drawdown |
| --- | ---: | ---: | ---: |
| Same close, zero transaction cost | **69.48%** | 1.769 | −31.26% |
| Next open, zero transaction cost | 67.52% | 1.733 | −32.44% |
| Next open, 0.05% per side | 66.52% | 1.714 | −32.51% |

The same-close zero-cost target is 70%. That path returned 59.06% annualized
over the first 88 periods and 99.70% over the later 34 periods. The historical
pool uses an estimated Top32 and an assumed 17-ETF list. Prices are
retrospectively adjusted, the research intervals have been reused, and the
same-close result is an idealized execution convention. Round 1074 did not
pass the transfer criterion on its earlier proxy pools. Round 1073 remains an
unadopted research candidate under review.

## Rule and saved evidence

The candidate retains the existing long-momentum core with a 42-session skip,
monthly selection of three equal-weight positions, and fixed intramonth units.
It starts from the round 1061 joint score. When the current eligible-only
auxiliary-to-core slope and the median of 12 preceding monthly slopes are
both positive, subtract half the smaller slope times each eligible name's
centered weighted core from its score. The original registered selector
converts those scores to orders.

- [Registered plan](../outputs/monthly_overlap_consensus1073/PLAN.json),
  [source](../work/monthly_overlap_consensus1073/run.py) and
  [archived orders](../outputs/monthly_overlap_consensus1073/ORDERS.json).
- [First-88-period evidence](../outputs/monthly_overlap_consensus1073/TRAINING.json)
  and [full comparison](../outputs/monthly_overlap_consensus1073/RESULTS.json).
- Candidate daily NAV, simulated fills, holdings and daily positions by execution
  path — [same close](../outputs/monthly_overlap_consensus1073/lower_overlap_same_close_zero.json),
  [next open](../outputs/monthly_overlap_consensus1073/lower_overlap_next_open_zero.json),
  [next open with costs](../outputs/monthly_overlap_consensus1073/lower_overlap_next_open_cost.json).
- [Round 1105 single-period reversion diagnostic](../outputs/monthly_overlap_attribution1105/RESULTS.json).
  Against Local67, round 1073 changed 10 holding periods. Reverting any one still
  leaves a full-period CAGR above Local67 on all three execution paths. All
  changes occurred through December 2020.

The orders preserve the original security ID `research_equity_FB`. The replay
reports that same security as `META` in holdings.

The archived files match the local research artifacts byte for byte. Run
`shasum -a 256 -c docs/MONTHLY_OVERLAP_CONSENSUS1073_SHA256SUMS` from the
repository root to verify the exported files. Full raw-data replay requires the
separate frozen input caches and upstream dependencies pinned in the local
research workspace. The repository archive contains saved outputs and source
for review. This research sync does not change any observer strategy or ledger.
