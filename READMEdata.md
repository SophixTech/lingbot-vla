# Lingbot VLA V2 八卡训练优化合并方案

## 已确定的配方

正式合并采用 **`ext_close_fp32`**，源码提交 `14170171`。FSDP2 跨卡梯度归约使用 **FP32**（`LINGBOT_FSDP_BF16_REDUCE=0`），训练 attention 使用 `flash_dual_dense_bf16`。部署沿用 `eager` attention 和前缀 KV cache，推理 dtype 由部署配置指定。[FP32 配方](/Sophix/PrivateWorkspace/ZZC/12-10-AgentOpt/agent-8gpu/ws/recipes/ext_close_fp32.json) · [实测训练配置](/Sophix/PrivateWorkspace/ZZC/12-10-AgentOpt/agent-8gpu/results/ext_close_fp32/train.yaml)

8 张 A100、每卡 30、累积 1、全局 batch 240。完整 FP32 归约配方已跑过一次 122 步短训，达到 **128.88 样本/秒，1.862 秒/更新**，比同 batch 基线 89.90 样本/秒提升 **43.36%**。仅切换为 BF16 归约的两次对照中位数为 131.20 样本/秒。[FP32 实测](/Sophix/PrivateWorkspace/ZZC/12-10-AgentOpt/agent-8gpu/results/ext_close_fp32/summary.json) · [同源精度对照](/Sophix/PrivateWorkspace/ZZC/12-10-AgentOpt/agent-8gpu/results/PHASE_FINAL.md)

## 合并拆分

以 `d115e3a → 14170171` 的 26 个变更路径为范围。以下 9 项是移植和回退的单位；其中第 2、3 项已在上述 FP32 归约短训中一起启用。

| # | 子功能 | 合并时核对 |
|---|---|---|
| 1 | 多相机位置编码与 DeepStack | 训练和部署共用位置 ID、遮罩和视觉特征注入顺序 |
| 2 | 视觉网格缓存 | 网格变化时更新缓存，插值使用当前权重并保留 BF16 舍入 |
| 3 | 双分支 BF16 attention 与文本裁剪 | 核对有效 token 的可见性和含 padding 时的回退路径 |
| 4 | 冻结视频教师与监督配置 | 核对当前帧、未来帧目标，保留 CrossbeltFeed 的视频监督设置 |
| 5 | MoE 路由与反向 | 对照 top-k 专家索引、权重和梯度 |
| 6 | FSDP2 解码层分组 | 接入第 3 项，运行时确认梯度归约为 FP32 |
| 7 | Muon 批量更新 | 对照分组大小 72 下的参数更新与动量恢复 |
| 8 | Muon CUDA Graph | 基于第 7 项，验证新梯度回放和跨卡布局不匹配时的回退 |
| 9 | 分片梯度裁剪 | 在第 6 项的布局下比较全局梯度范数和裁剪结果 |

先合 1–3 做动作对照，再集成 4–9。将共享视觉配置、相机顺序、动作定义和归一化统计随权重保存，旧 checkpoint 缺少新字段时沿用原有行为。补丁已通过应用预检。暂存补丁、日志、缓存和临时权重统一放在 `/Sophix/PrivateWorkspace/ZZC/12-10-AgentOpt`。

## 主项目验收（待执行）

1. **训推一致性。** 固定权重、观测、去噪状态 `x_t` 和时间 `t`，比较训练快速路径与部署 KV cache 路径的速度预测 `v_t`。用相同初始噪声比较完整动作和反归一化后的各关节误差。覆盖单条、批量、缺相机及不同文本长度；位置和有效遮罩逐元素一致，浮点容差按原版同权重对照预先确定。[部署入口](deploy/lingbot_vla_v2_policy.py)
2. **保存、恢复与导出。** 从第 31000 步 DCP 恢复，短训后临时保存一次。核对续训一步的模型及 Muon 状态；从同一保存点导出 `safetensors`，在部署端以 `strict=True` 加载并复核动作。保留结果后清理临时权重。
3. **速度与效果。** 主项目八卡跑 122 步，预热 20 步，后三个 34 步窗口各取最慢 rank 耗时，以三窗中位数计算吞吐，对照 **128.88 样本/秒**。用固定轨迹记录开环动作 MAE/MSE，部署延迟单独统计。[开环评测](scripts/open_loop_eval.py)
