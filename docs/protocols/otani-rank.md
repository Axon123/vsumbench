# Otani 秩相关评测

在 `EvalConfig.metrics` 中选用 `spearman_rho_otani` 和 `kendall_tau_otani`。每项指标返回一个视频级系数，之后由 Bench 依次平均折内视频和各折。

- TVSum 使用原始 `ydata-tvsum50.mat` 中的 20 份逐帧重要性标注。对每人分别计算 Spearman ρ 和 Kendall τ-b，再取 20 个系数的算术均值。[Otani 正文 §5.1](https://arxiv.org/pdf/1903.11328#page=7)
- SumMe 先平均逐人的二值摘要，得到每帧的人工入选比例，再计算相关。Otani 补充实验计算了 Spearman ρ，本框架在相同参考上也提供 Kendall τ-b。[Otani 补充材料第 13 页](https://arxiv.org/pdf/1903.11328#page=13)

两个数据集都在 `picks` 上对齐预测和标签。对于 canonical eccv16 文件，这相当于从第 0 帧起每 15 帧采样一次，和 [CA-SUM 的 TVSum 实现](https://github.com/e-apostolidis/CA-SUM/blob/main/inference/evaluation_metrics.py) 一致。SumMe 也采用同样的采样惯例。并列分数使用平均秩和 τ-b。未定义系数记为 NaN，写入报告时转成 null。

这组指标使用预算选段前的分数，TVSum 的秩相关取均值与 F1 的 `gt_aggregation` 独立。CLI 的 F1 默认采用 SumMe max 和 TVSum mean。旧 `*_gtscore` 指标仍可用来复算历史报告。

`vsumm download tvsum --annotations` 将官方 MAT 与 canonical h5 放入同一缓存目录。loader 通过官方视频 ID 映射和原始帧数校验对齐，跑分 manifest 会记录 MAT 校验值。SumMe 直接读取 canonical h5 的逐人摘要。
