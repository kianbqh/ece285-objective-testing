# 第二组历史版本与源码核对

上游为 jmrothberg/Diffusers。抽取对象是同一文件 `diffuser_CIFAR_MNIST_Jan_23_25.py` 的相邻版本。打乱标签后，**A** 对应作者修复，**B** 对应直接父版本。两份快照的原文件 SHA-256 与适配代码 SHA-256 写在 `key.json`，其原始字节的 SHA-256 必须等于揭盲前公布的 `0e1123cd66daae187d648cb5675168357150b93c925b6f751e6e721db22f36e7`。[维护者提交](https://github.com/jmrothberg/Diffusers/commit/7ed02a0e11853de8d1eddb72cc44959cbabd22fe) · [直接父版本](https://github.com/jmrothberg/Diffusers/blob/fd20ec844ac2dc7eeaea1f55151a002f0526460c/diffuser_CIFAR_MNIST_Jan_23_25.py#L243-L289)

**具体改动。** 这个文件的全部代码差异都位于 `DiffusionModel.sample`。假设网络预测的干净图像为 x̂₀。B 用 βₜ/√αₜ 和 √αₜ 分别给 x̂₀、xₜ 加权；A 改回 DDPM 后验均值的系数，即 βₜ√ᾱₜ₋₁/(1−ᾱₜ) 和 √αₜ(1−ᾱₜ₋₁)/(1−ᾱₜ)。B 每个非最终步使用方差 βₜ；A 使用 βₜ(1−ᾱₜ₋₁)/(1−ᾱₜ)。作者在这里选择了固定后验方差；其他文献中单独使用 βₜ 也是一种已知建模选择。B 的均值在最终步无法还原 x̂₀，是更直接的公式错误。两个版本以相同方式预测噪声、裁剪 x̂₀、计算 MSE 并训练。上游该次**整个仓库**的提交另含其他文件和文档的改动，本结论限定于这里比对的同一文件。[修复后采样函数](https://github.com/jmrothberg/Diffusers/blob/7ed02a0e11853de8d1eddb72cc44959cbabd22fe/diffuser_CIFAR_MNIST_Jan_23_25.py#L243-L295)

**作者的证据。** README 描述训练 loss 曲线健康，但 CIFAR 的输出残留噪声，还报告真实图像上的已知噪声对照。旧实现约 10 dB PSNR，修复后的已知噪声重建恢复原图。作者另贴了 10 轮 CIFAR 和 218 轮 MNIST 的同权重、同随机种子样本。这些数值、图片由上游作者报告，与本次盲测测量分开记录。作者的质量示例采用该仓库的优化版训练脚本；作者明确指出旧版脚本中的同一采样错误也已一并更正。[作者说明及结果](https://github.com/jmrothberg/Diffusers/blob/6035bc9f6dc61b7d32fc31e2a2d8b413e5d1afe3/README.md#L127-L198) · [同权重 CIFAR 图](https://github.com/jmrothberg/Diffusers/blob/6035bc9f6dc61b7d32fc31e2a2d8b413e5d1afe3/readme_images/cifar10_epoch10_old_sampler_vs_fixed.png)

**本地接口与复核。** 公开接口隔离下载、菜单、模型定义，只加载两个真实版本 `DiffusionModel` 的执行语句及原训练 MSE。构造器将硬编码的 CUDA 放置改为测试指定的 device。可控单步直接从原生采样循环提取，并逐像素复核过与整链入口的等价性。依赖诊断侧选择预测器、数据和优化器；实验范围是上游扩散代码及其采样器。复核脚本会检查揭盲承诺，再从固定提交重新构造并核对两个执行文件。Python 3.10 写出匿名适配源文件，建议使用 3.10 重建以保持 ast.unparse 格式完全一致。

```powershell
python reproduce_second.py
```

可将 `--repo <clone目录>` 用于已有的本地克隆。加上 `--write-missing` 会在上述公共接口需要的项目相对目录安装缺少的、已验证的执行文件。
