# MolSol V6 最终报告

## 结论

V6 最终选择 **CatBoostRegressor + Feature F + P0**，目标仍为 `log10(mole fraction)`，部署接口仍是“新溶质 + 已知溶剂 + 温度”。HPO 通过，物性增强没有通过停止规则，CatBoostRanker 没有通过部署门槛；因此不部署 Ranker，也不改动 V5 产物。

V5 与 V6 的正式冷溶质 5-fold 使用相同测试样本逐行配对，V6 RMSE 从 `0.814480` 降到 `0.775229`，改善 `0.039252`，溶质单位 paired bootstrap 95% CI（V6−V5）为 `[-0.048248, -0.030193]`，所以 HPO 状态为 **HPO PASS**。

## 1. 数据、split 与边界

- 数据：`125,433` 行；目标列：`log10_mole_fraction`。
- 正式 split：[`data/splits/cold_solute.json`](/Users/wgj/Desktop/molsol/data/splits/cold_solute.json)，5-fold，分组键为 `solute_id`。
- 开发 HPO 固定使用 [`data/splits/development_cold_solute_fold0.json`](/Users/wgj/Desktop/molsol/data/splits/development_cold_solute_fold0.json) 的 outer-train；outer-test 从未切片、读取或参与优化。
- HPO 内层 split 按溶质分组，inner-train / inner-validation 溶质交集为 0；特征过滤、温度统计只在 inner-train 拟合。
- V5 原始目录、[`reports/final_report.md`](/Users/wgj/Desktop/molsol/reports/final_report.md) 和 [`models/production_model`](/Users/wgj/Desktop/molsol/models/production_model) 均未覆盖。

## 2. CatBoost HPO

运行目录：[`results/v6/hpo/20260916T152855Z-e963c1cc`](/Users/wgj/Desktop/molsol/results/v6/hpo/20260916T152855Z-e963c1cc)。

- 有效完成 trial：`40/40`。
- 搜索空间：depth `4–9`；learning rate `0.015–0.15`（log）；iterations `400–2500`；l2 `1e-2–100`（log）；random strength `0–2`；bagging temperature `0–5`；rsm `0.5–1.0`；border count `{64,128,254}`；固定 RMSE 与 seed；启用 early stopping。
- HPO 资源控制：inner-train 每溶质最多保留 8 行；因此主 `trials.csv` 中需要至少 5 个候选的 screening/Spearman 指标不可估计，记录为 NaN。参数选择依据是 outer-train 内的 capped inner-validation RMSE（本次最佳 RMSE 明确领先，未触发 tie-break）；正式门控才使用完整冷溶质 5-fold，outer-test 没有参与 HPO。
- 冻结参数：

```json
{
  "depth": 9,
  "learning_rate": 0.028827753246590343,
  "iterations": 1563,
  "l2_leaf_reg": 6.240937819597152,
  "random_strength": 1.3404878957384476,
  "bagging_temperature": 2.9900112195487916,
  "rsm": 0.5404316032461921,
  "border_count": 254
}
```

正式配对结果：

| 指标 | V5 | V6 HPO | V6−V5 或改善 |
|---|---:|---:|---:|
| RMSE | 0.814480 | 0.775229 | −0.039252 |
| MAE | 0.632374 | 0.593231 | −0.039143 |
| R² | 0.533266 | 0.577168 | +0.043902 |
| within-solute R² | 0.552242 | 0.627232 | +0.074990 |
| pairwise accuracy Δ≥0.5 | 0.870095 | 0.905978 | +0.035884 |
| Spearman，候选数≥5 | 0.592692 | 0.676744 | +0.084053 |
| top-1 accuracy | 0.512051 | 0.574325 | +0.062274 |
| top-3 mean regret | 0.047316 | 0.038769 | −0.008547 |

配对 bootstrap 结果详见 [`reports/v6/formal_comparison_vs_v5.json`](/Users/wgj/Desktop/molsol/reports/v6/formal_comparison_vs_v5.json) 与 [`reports/v6/hpo_gate.json`](/Users/wgj/Desktop/molsol/reports/v6/hpo_gate.json)。

## 3. 溶剂物性表与分阶段实验

新表只覆盖当前 55 个生产溶剂，主键是唯一的 canonical solvent SMILES；缺失值严格为 NaN，没有近邻填充、温度外推或 ML 估计。表与逐属性 provenance：

- [`data/solvent_physchem_v1.csv`](/Users/wgj/Desktop/molsol/data/solvent_physchem_v1.csv)
- [`data/solvent_physchem_v1_provenance.csv`](/Users/wgj/Desktop/molsol/data/solvent_physchem_v1_provenance.csv)
- [`data/solvent_physchem_v1_coverage.json`](/Users/wgj/Desktop/molsol/data/solvent_physchem_v1_coverage.json)

覆盖率为：dielectric `43/55`，refractive index `43/55`，density `25/55`，dipole 与 Kamlet–Taft 三项各 `17/55`，Hansen D/P/H 各 `15/55`。来源审计基于 [Minnesota Solvent Descriptor Database](https://comp.chem.umn.edu/solvation/mnsddb.pdf)、[Wiley 的 Kamlet–Taft 表摘录](https://catalogimages.wiley.com/images/db/pdf/0471498491.excerpt.pdf)、[University of Hamburg 溶剂表](https://www-archiv.fdm.uni-hamburg.de/b-online/library/newton/Chy251_253/Lectures/Solvents/Solvents.html) 与 [ChemCatChem Hansen 参数论文](https://chemistry-europe.onlinelibrary.wiley.com/doi/10.1002/cctc.202301393)；密度行保留 PubChem 的具体 handbook/CRC provenance。数值参考温度保留在表内，没有把 20–25 °C 数据伪装成任意温度数据。

开发 fold0 结果：

| 阶段 | 额外内容 | RMSE | MAE | pairwise Δ≥0.5 | top-3 mean regret | 决策 |
|---|---|---:|---:|---:|---:|---|
| P0 | 无物性 | 0.726605 | 0.562208 | 0.917408 | 0.030276 | 基线 |
| P1 | dielectric + refractive index + density + dipole | 0.725183 | 0.553146 | 0.914794 | 0.035059 | 未形成筛选收益 |
| P2 | 加 Kamlet–Taft | 0.725183 | 0.553146 | 0.914794 | 0.035059 | coverage 太低，未增益 |
| P3 | 加 Hansen D/P/H | 0.725183 | 0.553146 | 0.914794 | 0.035059 | coverage 太低，未增益 |
| P3+interaction | 仅保留通过过滤的少量交互项 | 0.725452 | 0.561308 | 0.907085 | 0.043229 | 变差，停止 |

没有物性阶段同时显示稳健的回归与 screening 改善，因此按停止规则不做物性 5-fold 正式扩展，也不把物性列放进最终生产模型；物性表作为可审计数据资产保留。

## 4. CatBoostRanker

实现目录：[`results/v6/ranker`](/Users/wgj/Desktop/molsol/results/v6/ranker)。Ranker 只使用 `YetiRankPairwise`；group 是“同一 canonical solute + exact normalized temperature”，同一 solute/温度/solvent 的重复值只在 Ranker 路径按 median collapse，Regression 保留原始行。正式 Ranker 测试组只含至少 3 个溶剂，screening 重点为至少 5 个候选。

开发网格为 `3 × 3 × 3 = 27` 个配置，Feature A、训练组上限 3000 仅用于资源控制；正式 5-fold 使用完整 Ranker groups。正式测试使用与 Regression 完全相同的候选组：`102,506` 行、`11,645` 组、中位候选数 `9`。

| 指标 | Regression ranking | Ranker |
|---|---:|---:|
| pairwise accuracy Δ≥0.5 | 0.905281 | 0.765429 |
| Spearman，候选数≥5 | 0.675959 | 0.461404 |
| top-1 accuracy | 0.587099 | 0.346630 |
| top-3 mean regret | 0.037339 | 0.114988 |
| NDCG@3 | 0.894416 | 0.766393 |
| NDCG@5 | 0.911426 | 0.807502 |

以溶质为 bootstrap 单位，Ranker−Regression 的 top-3 regret 差为 `+0.077649`，95% CI `[+0.061157,+0.093372]`；top-1 为 `−0.235036`，95% CI `[-0.262948,-0.207190]`。结论：**不部署 Ranker**。生产 bundle 只部署 Regression；如果未来加载没有 Ranker 的 bundle，screening 明确以 Regression prediction 做 fallback，fallback 分数仍不命名为 logS。

## 5. 溶剂误差审计

当前 55 个生产溶剂的逐溶剂统计见 [`reports/v6/production_solvent_error.csv`](/Users/wgj/Desktop/molsol/reports/v6/production_solvent_error.csv)。共 13 个溶剂触发 warning；较差项包括 1,2-dichloroethane（RMSE `1.1133`）、diethyl ether（`1.0058`）、chlorobenzene（`0.9966`）、MIBK（`0.9939`）和 cyclohexane（`0.9792`）。这些是风险提示，不是删除溶剂或修改标签的理由。

## 6. 最终候选与生产产物

候选只有四个：V5 Regression、V6-HPO Regression、V6-HPO+Physical Regression、V6 Ranker。最终选择 V6-HPO Regression，P0；Ranker 与物性增强均不进入生产路径。

生产 bundle 目录：[`models/production_model_v6`](/Users/wgj/Desktop/molsol/models/production_model_v6)。模型已用完整 `125,433` 行重新拟合，训练耗时约 `3438 s`，全量 train-only filter 后保留 `5,549` 个特征。生产输出约定为：

- `predicted_log_mole_fraction`：Regression 预测；
- `predicted_mole_fraction`：其 10 的幂；
- `predicted_logS_Lsolvent`：只有调用方提供溶剂密度时才计算；
- `ranking_score`：本版本不生成 CatBoostRanker，若调用 screening 则标记 `regression_fallback`，绝不当作 logS。

正式泛化指标仍以冷溶质 5-fold 测试为准：RMSE `0.775229`、MAE `0.593231`、R² `0.577168`、within-solute R² `0.627232`、pairwise Δ≥0.5 `0.905978`、Spearman≥5 `0.676744`、top-1 `0.574325`、top-3 mean regret `0.038769`。这不是把 full-data fit 在训练集上的分数冒充泛化分数。

生产 bundle 已包含 `regressor.cbm`、schema、特征过滤器、物性表及 provenance 副本、coverage、hashes、README 和 CLI wrapper；[`reports/v6/production_single_smoke.csv`](/Users/wgj/Desktop/molsol/reports/v6/production_single_smoke.csv) 与 [`reports/v6/production_screen_smoke.csv`](/Users/wgj/Desktop/molsol/reports/v6/production_screen_smoke.csv) 验证了单条预测和 screening fallback。V5 bundle 不受影响。

## 7. 验收清单

- [x] HPO 完成 `40/40`。
- [x] outer-test 未访问；inner solute overlap 为 0。
- [x] 正式 folds 使用同一冻结 HPO 参数。
- [x] 55 个溶剂 canonical SMILES 唯一；物性 provenance 完整；缺失值 NaN；无 fabricated values。
- [x] Ranker group 单一 solute、单一温度、solvent 唯一；cold-solute leakage 为 0。
- [x] Ranker score 与 predicted logS 分离；无 Ranker 时 Regression fallback 可用。
- [x] 回归、物性、Ranker、生产回退相关测试共 `29 passed`。

代码入口：[`src/features/physchem.py`](/Users/wgj/Desktop/molsol/src/features/physchem.py)、[`src/evaluation/ranking.py`](/Users/wgj/Desktop/molsol/src/evaluation/ranking.py)、[`src/production_v6.py`](/Users/wgj/Desktop/molsol/src/production_v6.py)、[`scripts/predict_v6.py`](/Users/wgj/Desktop/molsol/scripts/predict_v6.py) 和 [`scripts/predict_screen_v6.py`](/Users/wgj/Desktop/molsol/scripts/predict_screen_v6.py)。
