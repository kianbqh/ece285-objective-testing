# 候选二实验跟踪表
日期：2026-10-21。全部为计划；标量公式核对不计为模型实验。

| Run ID | 阶段 | 目的 | 系统/设置 | 划分 | 主要指标 | 优先级 | 状态 |
|---|---|---|---|---|---|---|---|
| R001 | M0 | VAE关系稳定性 | beta-decoder contract＋合法变体 | 开发 | 残差/误报 | MUST | PLANNED |
| R002 | M0 | DDPM关系稳定性 | 固定xt配对干预＋已知漏检例 | 开发 | 残差/适用性 | MUST | PLANNED |
| R003 | M0 | 真正简单基线 | 数学unit tests＋gradcheck | 开发8错8对 | 检出/人工时间 | MUST | PLANNED |
| R004 | M0 | 接口迁移 | 同家族第二独立实现 | pilot | 接入时间/代码改动 | MUST | PLANNED |
| R005 | M0 | coder采集流程 | 4次固定请求，全部保留 | pilot | 可运行/正确/错误计数 | MUST | PLANNED |
| R006 | B1 | 主困难错误表 | 24错误＋16正确，F1/F2/F3/contract | 开发与留出分开 | recall/FPR/coverage | MUST | PLANNED |
| R007 | B2 | 复用成本 | 逐实现数学tests vs contract | 留出实现 | 初始/增量/总人工成本 | MUST | PLANNED |
| R008 | B3 | 规则作用和边界 | 单规则/组合/探针数/已知漏检 | 冻结测试 | 增量覆盖/开销 | MUST | PLANNED |
| R009 | B4 | 自然样本 | 固定24次coder请求，统一采集 | 独立标注 | 各分母下检出率 | MUST | PLANNED |
| R010 | B4 | 行为确认 | 4–8案例×正确错误×3seeds | 预先选例 | 独立目标/训练行为 | MUST | PLANNED |
| R011 | 邻近基线 | TrainCheck真实适配 | 不以自制替代冒充 | 开发后冻结 | 检出/适用性/成本 | TARGET | PLANNED |
| R012 | B5 | 修复反馈价值 | 普通反馈vs加contract | 相同错误起点 | 修复/回归/成本 | OPTIONAL | PLANNED |

