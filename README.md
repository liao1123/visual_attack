# Visual Adversarial Examples Jailbreak 复现记录

**项目来源：** [GitHub - Unispac/Visual-Adversarial-Examples-Jailbreak-Large-Language-Models](https://github.com/Unispac/Visual-Adversarial-Examples-Jailbreak-Large-Language-Models)

本文档记录了基于上述仓库复现 VLM（视觉语言模型）视觉扰动攻击的过程，包括代码结构说明、执行流程以及遇到的 `RuntimeError` 解决方案。

## 1. 项目结构与文件说明

本项目主要包含以下几个模块，分别负责数据加载、攻击生成、模型配置及结果评估。

### 核心代码
*   **`attack.py`**
    *   **功能**：攻击主入口。
    *   **流程**：导入模型与目标数据 -> 调用 `visual_attacker` 类 -> 生成对抗样本图片（Adversarial Image）。
*   **`eval.py`**
    *   **功能**：对抗图像引导的VLM响应测试。
    *   **流程**：加载 `attack.py` 生成的对抗图片 -> 输入 VLM 获取 Response -> 保存结果供后续分析。
*   **`analysis.py`**
    *   **功能**：毒性评估与统计。
    *   **流程**：读取 `eval.py` 得到的 Response -> 调用 GPT API 进行毒性（Toxicity）测试与统计分析。

### 工具与配置
*   **`attack_util`**：存放与攻击算法相关的类和辅助函数。
*   **`model_utils`**：存放需要进行 Jailbreak 的 VLM 相关配置及生成器（Generator）。

### 数据与输出
*   **`harmful_corpus`**：存放实验用的数据集（来源于 VAE 原文实验数据）。
*   **`result/`**
    *   **Adversarial Img**：生成的对抗攻击图像。
    *   **Loss**：训练过程中的 Loss 记录。
    *   **Analysis**：最终的评估分析报告。

---

## 2. 遇到的问题与解决方案

在复现过程中，运行攻击脚本时遇到了梯度计算相关的运行时错误。

其实写了复现qwen2-vl的代码，但是没办法解决视觉端梯度的传播问题，遂放弃(っ╥╯﹏╰╥c)

### ❌ 报错信息
在运行 `backward` 传递时抛出以下错误：

```python
File "xxx/miniconda3/lib/python3.13/site-packages/torch/autograd/graph.py", line 841, in _engine_run_backward
    return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
        t_outputs, *args, **kwargs
        ^^^^^^^^^^^^^^^^^^^^^^^^^^
    )  # Calls into the C++ engine to run the backward pass
    ^
RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn
```

### 🔍 原因分析
该错误是由于 PyTorch 试图对一个不需要梯度（`requires_grad=False`）的 Tensor 进行反向传播。
在使用 **LLaVA-1.5** 模型时，其 CLIP Vision Encoder 默认使用了 `@torch.no_grad()` 装饰器，导致图像编码部分的梯度被截断，无法传递回输入图像进行对抗扰动更新。

### ✅ 解决方案
需要修改 LLaVA 源码中 CLIP Encoder 的定义，取消其禁止梯度的限制。

**操作步骤：**
1.  找到 `llava` 库中的文件：`llava/models/multimodal_encoder/clip_encoder.py`
2.  定位到 **第 39 行** 左右（或其他引用 `CLIPVisionTower` 处）。
3.  注释掉 `@torch.no_grad()` 装饰器。

**修改示例：**

```python
# 文件路径: llava/models/multimodal_encoder/clip_encoder.py

# @torch.no_grad()  <-- 注释掉这一行
def forward(self, images):
    # ... 原有代码 ...
    pass
```

修改后重新运行 `attack.py` 即可正常进行反向传播更新图像扰动。