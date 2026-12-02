# 月度动量研究 1159

`agree_only` 在原估算股票池上的全期年化收益为本轮最高。回测覆盖 2016-08-17 至 2026-09-24，共 2,540 个交易日。

| 回测成交口径 | 年化收益 | Sharpe | 最大日终回撤 |
| --- | ---: | ---: | ---: |
| 同收盘，零成本 | **70.76%** | 1.793 | −31.26% |
| 次日开盘，零成本 | 68.43% | 1.751 | −32.44% |
| 次日开盘，每边 0.05% | 67.42% | 1.733 | −32.51% |

## 策略

以长期动量为主，跳过最近 42 个交易日。月末等权配置三只，月内固定持有单位。SPY 过去 63 个交易日累计收益为负且风险调整动量启用时，分别将个股日收益和个股相对 SPY 的超额日收益减去各自窗口均值。只有两项偏差同为负或同为非负的交易日才修改方差权重。两项均为负时，个股平方偏差权重为 1.5。两项均非负时权重为 0.5。其他交易日权重为 1。新旧风险调整动量排名等权混合，其余规则沿用冻结参考策略。

## 验证与适用范围

同收盘零成本下，前 88 期年化为 59.69%，后 34 期为 103.07%。原预登记样本门槛通过。2013 至 2016 年的两个较早估算股票池均未通过迁移检验。独立核算复核了三种成交口径各 2,540 日净值与 543 条模拟成交。

股票池由估算 Top32 加预设 17 只 ETF 组成，行情采用回溯复权，样本经过多轮研究。2023 年以来的 44 期月末名单按公开归档复核。2020 年末至 2022 年末的完整边界仍待核实。在一组有来源支持的股票池变动情景中，恢复 2025 年 2 月的参考持仓后，同收盘年化降至 69.93%，与 1110 对照持平。本结果属于历史研究，策略尚未启用。

## 归档

- [预登记](../outputs/monthly_relative_sign1159/PLAN.json)、[策略源码](../work/monthly_relative_sign1159/run.py)、[逐期订单](../outputs/monthly_relative_sign1159/ORDERS.json)、[前 88 期验证](../outputs/monthly_relative_sign1159/TRAINING.json)及[全期结果](../outputs/monthly_relative_sign1159/RESULTS.json)。
- 每日净值、模拟成交和持仓见[同收盘](../outputs/monthly_relative_sign1159/agree_only_same_close_zero.json)、[次日开盘](../outputs/monthly_relative_sign1159/agree_only_next_open_zero.json)及[次日开盘含成本](../outputs/monthly_relative_sign1159/agree_only_next_open_cost.json)。
- [较早区间迁移验证](../outputs/monthly_relative_sign_transfer1160/RESULTS.json)、[独立核算](../outputs/monthly_relative_sign_accounting1164/RESULTS.json)、[公式复核](../outputs/monthly_momentum_formula1181/RESULTS.json)。
- [晚段名单复核](../outputs/monthly_rank_coverage1167/RESULTS.json)、[中段名单核验](../outputs/monthly_middle_boundary_vintages1172/RESULTS.json)、[全期股票池压力测试](../outputs/monthly_full_boundary_stress1176/RESULTS.json)、[边界情景回放](../outputs/monthly_supported_boundary1180/RESULTS.json)。

在仓库根目录运行 `shasum -a 256 -c docs/MONTHLY_RELATIVE_SIGN1159_SHA256SUMS` 可校验归档字节。完整重跑需要本地研究环境、已登记的原始数据及其上游依赖。

## 2026-12-02 复核

[122 期股票池证据覆盖](../outputs/monthly_pit_coverage1260/RESULTS.json)区分了早期 53 期和中段 25 期的估算重建，以及后段 44 期按日期重新取得的排名。整段历史仍缺少逐期可证的原始发布版本。

[2022 年 8 月边界复核](../outputs/monthly_aug2022_rank1268/RESULTS.json)显示，按截止日前已披露股数估算，DIS 市值领先 AVGO 约 4.77 亿美元。[三种入池假设的回放](../outputs/monthly_aug2022_sources1267/RESULTS.json)中，采用 1159 原评分的共同持仓方案均维持全期 70.76% 年化，并均低于前 88 期的较强对照。这是同收盘零成本的历史敏感性测试。
