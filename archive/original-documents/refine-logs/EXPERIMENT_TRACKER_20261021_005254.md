# 候选二实验跟踪表
更新：2026-10-21。第一周小规模实测完成；完整报告见 outputs/candidate2_week1_results_2026-10-21.md。R006–R012仍未执行。

| Run ID | 阶段 | 目的 | 系统/设置 | 划分 | 主要指标 | 优先级 | 状态 |
|---|---|---|---|---|---|---|---|
| R001 | M0 | VAE关系稳定性 | beta-decoder contract＋合法变体 | 开发 | 4正确类型无误报；4错检出1 | MUST | COMPLETED_PILOT |
| R002 | M0 | DDPM关系稳定性 | 固定xt配对干预＋已知漏检例 | 开发 | 4正确类型无误报；4错检出3，保留target_bias漏检 | MUST | COMPLETED_PILOT |
| R003 | M0 | 真正简单基线 | 数学unit tests＋8方向gradcheck | 开发8错8对；6错通过gradcheck | 数学8/8，gradcheck2/8；未测人工时间 | MUST | COMPLETED_CHECKS_ONLY |
| R004 | M0 | 接口迁移 | AntixK/PyTorch-VAE原始BetaVAE class/loss | 非盲正确实现 | 确定性修订后通过；原代码0修改；人工成本未测 | MUST | COMPLETED_ADAPTATION_ONLY |
| R005 | M0 | coder采集流程 | Qwen2.5-Coder-1.5B，4次loss函数生成，全部保留 | 非盲pilot | 1正确/1有限语义错/1非有限值/1运行报错 | MUST | COMPLETED_FUNCTION_PILOT |
| R006 | B1 | 主困难错误表 | 24错误＋16正确，F1/F2/F3/contract | 开发与留出分开 | recall/FPR/coverage | MUST | PLANNED |
| R007 | B2 | 复用成本 | 逐实现数学tests vs contract | 留出实现 | 初始/增量/总人工成本 | MUST | PLANNED |
| R008 | B3 | 规则作用和边界 | 单规则/组合/探针数/已知漏检 | 冻结测试 | 增量覆盖/开销 | MUST | PLANNED |
| R009 | B4 | 自然样本 | 固定24次coder请求，统一采集 | 独立标注 | 各分母下检出率 | MUST | PLANNED |
| R010 | B4 | 行为确认 | 4–8案例×正确错误×3seeds | 预先选例 | 独立目标/训练行为 | MUST | PLANNED |
| R011 | 邻近基线 | TrainCheck真实适配 | 不以自制替代冒充 | 开发后冻结 | 检出/适用性/成本 | TARGET | PLANNED |
| R012 | B5 | 修复反馈价值 | 普通反馈vs加contract | 相同错误起点 | 修复/回归/成本 | OPTIONAL | PLANNED |

计数边界：16语义case×2个同轮编写、共享目标代码的模型实现×3种子=96 probes，不是96个独立错误。自然样本仅4次单函数生成；B=4主要fixture，B=1边界fixture，均在生成后选定。没有人工成本试验、TrainCheck复现、自然样本主实验或错误模型训练。

判定：工程可行性gate通过，尚无相对直接数学baseline的检出优势；两条contract与gradcheck并用5/8，数学baseline8/8。原冻结规则和已知漏检不改。

