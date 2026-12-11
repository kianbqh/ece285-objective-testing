# 匿名版本的共同调用接口

在此目录下从独立 Python 进程调用 `from target_api import load`，再取 `GaussianDiffusion = load('A')` 或 `load('B')`。薄加载器只跳过包顶层对数据下载、评测和训练工具的集中导入，训练模块、张量运算及相对导入的数学库均使用原始版本。CPU、NumPy、PyTorch 即可，无需数据集、联网或权重。

- `GaussianDiffusion(betas, model_mean_type, model_var_type, loss_type)`。betas 为一维 NumPy float64。时间索引从零开始，建议 CPU torch.int64 的 [B] 张量，图片用 BCHW。网络调用 `denoise_fn(x_t, t)`。正常固定方差各预测头输出 C 个通道。
- 模型均值类型 `eps`（预测噪声）、`x_0`（预测干净图）、`mean`（预测逆转移均值）。方差类型 `fixed-small`、`fixed-large`、`learned`。训练目标 `mse`（非批维度上的逐样本均方）、`kl`（变分项，bits/dimension，t=0 的离散化高斯解码 NLL；t>0 的后验 KL）。像素约定为 [-1,1]。MSE 组合排除 learned 方差；KL 原则上有双通道头的 learned 模式。对照选择与故障输出由诊断者独立决定。
- `q_mean_var(x_0,t)` 返回 (mean, variance, log_variance)。`q_sample(x_0,t,noise=None)` 返回加噪图。`q_posterior_mean_var(x_0,x_t,t)` 返回 (posterior_mean, posterior_variance, posterior_log_variance)。方差和对数方差可只保留空间广播维度。
- `p_mean_var(denoise_fn,x_t,t,clip_denoised,return_pred)` 返回 (mean, variance, log_variance)，若 return_pred=True，追加 predicted_x0。clip_denoised 控制是否将预测的干净图截断范围。
- `train_losses(denoise_fn,x_0,t,noise=None)` 返回长度 B 的张量。可传固定干净图、时间和噪声，预测器既可提供可控张量，也可使用小型可训练网络。
- `p_sample_step(denoise_fn,x_t,t,clip_denoised=True,return_pred=False)` 返回一步样本；return_pred=True 时返回 (sample, predicted_x0)。`p_sample(denoise_fn,shape,device,noise=None)` 返回整条采样轨迹的最终图。

盲测期间只使用此文件、加载器和公开数学定义。代码、README、Git 历史及保管目录留到答案封存后查看。
