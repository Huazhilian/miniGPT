# 最小 ChatGPT（教学版）

`minimal_chatgpt.py` 用约两百行 PyTorch 代码展示 GPT 的运行主线：

```text
文字 -> token ID -> token embedding + position embedding
     -> 因果自注意力 Transformer -> 每个词表项的下一个 token 概率
     -> 抽样出 token -> 拼回输入 -> 重复生成
```

## 原理讲解

- `docs/principle.md`：逐层拆解，含变量定义、公式推导、手算例子、生活类比和逐行代码对照。
- `minigpt_math_animation.mp4`：配套动画（源码 `TEMP/minigpt_manim.py`），按同一条推理链讲解。

## 运行

```powershell
uv sync
python minimal_chatgpt.py
```

脚本使用一小段内置中文语料，训练约 500 步后从“你好，”开始续写。它的目标是解释机制，不会产生质量可用的对话能力。

## 和真实 ChatGPT 的差异

- 本例按**单字符**分词；真实模型使用更高效的子词 tokenizer。
- 本例只有约十万级参数和数行语料；真实模型的规模与训练数据远大得多。
- 本例只做“预测下一个 token”的预训练；真实聊天模型还会进行指令微调、偏好对齐及安全训练。

尽管规模不同，Transformer 的因果遮罩、下一个 token 预测和自回归生成这三项核心机制是一致的。
