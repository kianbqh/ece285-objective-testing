# ECE285 实验跟踪表

更新于 2026-11-23。阶段记录和最终材料如下。

| 原任务 | 最终交付 | 状态 |
|---|---|---|
| P201–P202 | [E1 数学参考、关系规则与消融](../phase2/results/e1/e1_cuda_01/coverage_table.md)，鲁棒性扫描 31,360 次 | 完成 |
| P203–P204 | Pythae 与 lucidrains 原始 loss 路径，各 4 类故意注入错误。固定上游版本、冻结适配器、保存逐种子记录。Codex 执行适配 | [完成 AI 辅助迁移案例](../phase2/e2/README.md) |
| P205 | batch 4 的 100 个主探针和 10 个正确 BCE 对照，逐条核对来源与结果。改订协议使用 10 seeds；旧版另提的 batch 1、两人交叉人工工时未采集 | [按冻结方案完成](../phase2/results/e2/external_20261123/audited_table.md) |
| P206 | MLP 与卷积 VAE 配对训练，另含 MNIST DDPM 和优化器对照 | [完成](../phase2/results/e3d/e3d_01/e3d_report.md) |
| P207 | 4 个 coder 输出回放，两个已知错误的现场梯度诊断 | [完成](../outputs/final/demo.py) |
| P208 | 英文报告、投影片、图表、复现命令 | [报告](../outputs/final/report.pdf) · [投影片](../outputs/final/slides.pdf) |
| 三点诊断 | 先冻结估计器，再测试 60 个匿名探针和 70 个外部探针，保留单点、完整数学参考、梯度拟合对照及无法判定的情况 | [本地实测](../phase2/results/extensions/challenge/summary.md) · [外部测试](../phase2/results/extensions/diagnostic/upstream.md) |
| DDIM 采样干预 | 27 次独立的 10,000 张图采样，另有 6 个基于同批生成图片的亮度匹配对照；在 1,000 张验证图片上检查三个时间步的去噪残差 | [结果和重放检查](../phase2/results/extensions/sampling/report.md) |
| 单轮代码修复 | 48 次自然生成／修复调用，加 18 次单独报告的可运行植错程序修复。主要评分使用原输出规范，另保存仅改变输出提取策略的重评 | [自然组](../phase2/results/extensions/repair/report.md) · [受控组](../phase2/results/extensions/repair/controlled/report.md) |

随后增加了三次标量 loss 诊断、DDIM 配对干预和单轮代码修复实验，具体对照见[新增方案](../phase2/extensions/PROTOCOL.md)。实现者与盲测题目作者采用分开的助手角色；独立人工计时仍待测量。下方保留 10 月 21 日的原始任务定义及其当时状态，以便追溯范围变化。

## 已完成的第一周证据

| Run ID | 内容 | 已有结果 | 状态 | 不能外推的内容 |
|---|---|---|---|---|
| R001 | VAE decoder β关系 | 4正确类型无误报，4错误检出1 | COMPLETED_PILOT | 无encoder新规则结果 |
| R002 | DDPM固定xt关系 | 4正确类型无误报，4错误检出3 | COMPLETED_PILOT | 固定目标偏置仍漏检 |
| R003 | 基线与96次受控评估 | 数学参考8/8，8方向gradcheck2/8；各方法0/8正确类型误报 | COMPLETED_CHECKS_ONLY | 不是96个独立错误；无人工成本 |
| R004 | AntixK β-VAE外部适配 | 保留初次失败；确定性修订后通过 | COMPLETED_ADAPTATION_ONLY | 非新留出样本、非外部错误benchmark |
| R005 | 4次本地coder | 1正确、1有限语义错、1非有限值、1运行异常 | COMPLETED_FUNCTION_PILOT | 不代表前沿coder或完整agent程序 |
| W1-TRAIN | 两个正确小模型各200步 | 正常优化与短测速 | COMPLETED_SANITY | 无错误训练对照、无收敛/生成质量结论 |

原始证据位于 `pilot-week1/results/`，保持原样。

## 10 月 21 日的必做计划（历史快照）

| Run ID | 实验 | 工作/设置 | 负责安排 | 主要产物 | 状态 | 前置 |
|---|---|---|---|---|---|---|
| P201 | E1/E2准备 | 固定目标规格、两个仓库commit、公共运行准备与成本口径 | A/B共同 | 规格、版本、分工与空成本表 | PLANNED | 无 |
| P202 | E1 | 新encoder β规则；已有16case开发消融；冻结C1/M | A实现规则，B复核reference/前提 | 规则覆盖与不适用表 | PLANNED | P201的规格 |
| P203 | E2 | Pythae β-VAE，MSE目标，M/C各接入一次 | A做M，B做C | 两份adapter、真实增量成本 | PLANNED | P201、P202 |
| P204 | E2 | lucidrains pred_noise DDPM，M/C各接入一次 | A做C，B做M | 两份adapter、真实增量成本 | PLANNED | P201、P202 |
| P205 | E2 | 2正确＋8错误版本，3种子；B4主探针、B1补充 | A/B交叉检查标签 | 完整覆盖/异常/成本表 | PLANNED | P203、P204结果已冻结或失败已记录 |
| P206 | E3 | 正确/遗漏KL VAE×3seeds，首选5000steps/模型 | A训练，B复核统一指标 | 6次训练、R/KL曲线、样本图 | PLANNED | split与预算锁定、100步资源核验 |
| P207 | E4 | 现有4次自然函数与受控例的诊断demo | A接口，B展示与解释 | 可复现demo | PLANNED | P202，可与E3独立推进 |
| P208 | 交付 | 图表、报告、presentation与复现说明 | A/B共同 | 核心提交材料 | PLANNED | P205–P207的结果或明确未完成边界 |

P203/P204计时开始前不得预先写完方法专属适配。共同准备和规则库开发分别记录。只有实际运行产生对应证据后才更新实验状态。

## 选做

| Run ID | 内容 | 启动条件 | 状态 |
|---|---|---|---|
| O201 | 预固定12次新coder请求，全保留 | 核心结果与报告齐全，预算允许 | OPTIONAL_NOT_STARTED |
| O202 | 增加两个新外部实现，共4个 | 两实现版本已完整报告 | OPTIONAL_NOT_STARTED |
| O203 | 少量公平反馈修复对照 | 能独立验收修复且不挤占核心交付 | OPTIONAL_NOT_STARTED |

## 旧计划如何处理

旧版本保留于 [EXPERIMENT_PLAN_20261021_005254.md](EXPERIMENT_PLAN_20261021_005254.md) 和 [EXPERIMENT_TRACKER_20261021_005254.md](EXPERIMENT_TRACKER_20261021_005254.md)。旧R006–R012均未执行，不能标成已完成。

| 旧Run | v2处理 | 状态 |
|---|---|---|
| R006：40例主benchmark | 收敛为P202已有开发案例＋P205两个外部实现10版本 | SUPERSEDED_UNRUN |
| R007：复用成本 | 由P203/P204接入与P205完整报告承担 | SUPERSEDED_UNRUN |
| R008：大范围规则/探针消融 | 收敛为P202的C0/encoder-only/C1 | SUPERSEDED_UNRUN |
| R009：24次自然样本 | 现有4次支撑demo；新增12次改为O201 | SUPERSEDED_UNRUN |
| R010：4–8错误案例多模型训练 | 收敛为P206一组VAE目标对照、3配对种子 | SUPERSEDED_UNRUN |
| R011：TrainCheck真实复现 | 本版不要求，作为相关工作介绍 | DEFERRED_UNRUN |
| R012：修复反馈价值 | 改为O203选做 | SUPERSEDED_UNRUN |

本轮可接受数学参考最好用的结论；跨实现成本优势与新规则改进均是待验证假设。课程完成要求是可信覆盖分析、工具、迁移记录、生成行为对照及清楚报告，不是必须赢某个baseline。
