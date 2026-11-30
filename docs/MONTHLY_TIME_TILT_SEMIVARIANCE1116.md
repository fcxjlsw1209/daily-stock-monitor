# 月度动量研究 1116

`older_day_tilt` 在本轮的原估算股票池上取得最高全期年化收益。回测区间为 2016-08-17 至 2026-09-24，共 2,540 个交易日。

| 回测成交口径 | 年化收益 | Sharpe | 最大日终回撤 |
| --- | ---: | ---: | ---: |
| 同收盘，零成本 | **70.61%** | 1.791 | −31.26% |
| 次日开盘，零成本 | 68.35% | 1.750 | −32.44% |
| 次日开盘，每边 0.05% | 67.35% | 1.731 | −32.51% |

## 策略与验证

沿用 1073 的长期动量主因子，最近 42 个交易日不计入长期动量。月末选三只、等权配置，月内固定持有单位。SPY 过去 63 个交易日回报为负且风险调整动量启用时，计算个股同一窗口的样本方差，并对均值下方的平方偏差加权、上方的平方偏差减权。增减项的时间权重从最早一天的 1.5 线性降到最近一天的 0.5。风险调整后的动量排名与原风险调整排名各占动量主因子的一半，其余规则沿用原策略。

同收盘零成本的前 88 期年化为 59.50%，后 34 期为 103.07%。1116 未通过预登记的前 88 期门槛，1117 的更早股票池迁移验证和持仓回退检查也未通过。原股票池为估算 Top32 加预设 17 只 ETF，行情采用回溯复权，研究区间已被反复使用。1127 的边界敏感性测试中，仅交换 2017-04-28 的 PM 和 CSCO 排位就会将全期同收盘年化降至 69.82%。1128 查阅当时已披露的股数，支持该对股票原有顺序。完整历史股票池仍待核验。策略状态为研究候选，尚未启用。

## 归档

- [预登记](../outputs/monthly_time_tilt_semivariance1116/PLAN.json)、[策略源码](../work/monthly_time_tilt_semivariance1116/run.py)、[逐期订单](../outputs/monthly_time_tilt_semivariance1116/ORDERS.json)、[前 88 期验证](../outputs/monthly_time_tilt_semivariance1116/TRAINING.json)和[全期结果](../outputs/monthly_time_tilt_semivariance1116/RESULTS.json)。
- 每日净值、模拟成交和持仓按成交口径保存，见[同收盘](../outputs/monthly_time_tilt_semivariance1116/older_day_tilt_same_close_zero.json)、[次日开盘](../outputs/monthly_time_tilt_semivariance1116/older_day_tilt_next_open_zero.json)和[次日开盘含成本](../outputs/monthly_time_tilt_semivariance1116/older_day_tilt_next_open_cost.json)。
- [1073 参考策略](MONTHLY_OVERLAP_CONSENSUS1073.md)、[1110 对照](../outputs/monthly_market_return_semivariance1110/RESULTS.json)、[1117 迁移验证](../outputs/monthly_time_tilt_transfer1117/RESULTS.json)、[1127 边界敏感性](../outputs/monthly_boundary_factorial1127/RESULTS.json)、[1128 公告复核](../outputs/monthly_pm_csco_cutoff1128/RESULTS.json)。

在仓库根目录运行 `shasum -a 256 -c docs/MONTHLY_TIME_TILT_SEMIVARIANCE1116_SHA256SUMS` 可核对归档字节。完整重跑需要本地研究环境和登记过的原始数据及上游依赖。归档独立于观察账户。
