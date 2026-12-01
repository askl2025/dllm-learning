# dllm-learning

我学习扩散语言模型（dLLM）的论文批注和复现代码。点击论文名可以打开带批注的 PDF。

## 论文阅读索引

| 方向 | 论文 | 阅读时关注的问题 |
| --- | --- | --- |
| 扩散基础 | [DDPM](papers/DDPM/DDPM.pdf) | 如何从逐步加噪和反向去噪推导训练目标？ |
| 扩散基础 | [MDLM](papers/MDLM/MDLM.pdf) | 把噪声换成离散掩码后，为什么只对被遮住的位置计算预测损失？ |
| 扩散语言模型 | [LLaDA](papers/LLaDA/LLaDA.pdf) | 怎样用掩码预测预训练语言模型，再做指令微调？ |
| 注意力系统 | [FlashAttention](papers/FlashAttention/FlashAttention.pdf) | 分块计算如何减少显存读写，同时保留精确注意力？ |
| 注意力系统 | [PagedAttention](papers/PagedAttention/PagedAttention.pdf) | KV 缓存如何分页和共享？当 dLLM 的 KV 会跨步变化时，分页还能解决什么问题？ |
| 推理加速 | [Fast-dLLM v1](papers/Fast-dLLM-v1/Fast-dLLM-v1.pdf) | 如何结合 KV 缓存与置信度，在一步里解码多个位置？ |
| 推理加速 | [Fast-dLLM v2](papers/Fast-dLLM-v2/Fast-dLLM-v2.pdf) | 如何把预训练自回归模型适配为块间顺序生成、块内并行的扩散模型？ |
| 推理加速 | [dLLM-Cache](papers/dLLM-Cache/dLLM-Cache.pdf) | 哪些位置需要刷新，哪些可以复用上一步的特征？[代码与测试](code/dLLM-cache/) |
| 推理加速 | [SlowFast Sampling](papers/SlowFast-Sampling/SlowFast-Sampling.pdf) | 怎样判断慢速探索阶段可以结束，并确定快速解码的区间？[代码与测试](code/SlowFast/) |
| 生成顺序与推理 | [The Flexibility Trap](papers/The-Flexibility-Trap/The-Flexibility-Trap.pdf) | 任意顺序解码为什么可能绕过关键推理分叉？JustGRPO 怎样选择训练时的生成顺序？ |
| 同策略蒸馏 | [Rethinking On-Policy Distillation](papers/Rethinking-On-Policy-Distillation/Rethinking-On-Policy-Distillation.pdf) | 师生生成分布是否兼容，会怎样影响学生从教师那里学到的能力？ |
| 同策略蒸馏 | [DOPD](papers/DOPD/DOPD.pdf) | 教师拥有额外提示时，怎样判断哪些 token 的监督对学生有用？ |

两个代码项目的上游仓库见[源码来源](SOURCES.md)。
