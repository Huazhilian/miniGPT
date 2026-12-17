"""
一个带详细中文注释、可运行的“最小 ChatGPT 原理模型”。

它实现了生成式预训练 Transformer (GPT) 最核心的四件事：
1. 把文字编码成 token ID（这里为易读起见，使用字符级 tokenizer）；
2. 用带因果遮罩的 Transformer 预测“下一个 token”；
3. 用交叉熵损失训练这个预测任务；
4. 每次将刚生成的 token 放回输入，实现自回归文本生成。

这不是生产版 ChatGPT：真实系统还有子词 tokenizer、更大的数据和模型、
指令微调、偏好对齐（例如 RLHF）、安全系统、分布式训练等。但核心生成原理相同。

运行：
    pip install torch
    python minimal_chatgpt.py
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# 为了让每次演示的随机初始化、抽样结果可复现。
torch.manual_seed(42)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# 极小的中文语料。实际 GPT 会用大规模、多领域、高质量清洗过的文本训练。
TEXT = """
你好，我是一个小小的语言模型。
语言模型的任务是根据前面的文字预测下一个文字。
人工智能可以帮助我们学习、写作和思考。
今天的天气很好，我们一起阅读和编程。
""".strip()


class CharacterTokenizer:
    """把每一个出现过的字符映射为整数 ID，反向映射回来。

    生产模型通常采用 BPE / Unigram 等子词 tokenizer，因为它更高效，
    还能处理未见词；字符级方案则最适合展示原理。
    """

    def __init__(self, text: str):
        chars = sorted(set(text))
        self.stoi = {char: index for index, char in enumerate(chars)}
        self.itos = {index: char for char, index in self.stoi.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    def encode(self, text: str) -> list[int]:
        """文字 -> token ID。例如“你好” -> [某个整数, 某个整数]。"""
        return [self.stoi[char] for char in text]

    def decode(self, ids: list[int]) -> str:
        """token ID -> 文字。"""
        return "".join(self.itos[index] for index in ids)


@dataclass
class Config:
    # block_size 是模型一次最多可“看见”的历史 token 数（上下文窗口）。
    block_size: int = 32
    # n_embd 是每个 token 在模型内部的向量维度。
    n_embd: int = 64
    # 注意力头数；n_embd 必须能被它整除。
    n_head: int = 4
    # Transformer Block 的层数。
    n_layer: int = 2
    dropout: float = 0.0


class CausalSelfAttention(nn.Module):
    """多头“因果”自注意力。

    自注意力让位置 t 的 token 根据上下文中各位置的重要性加权汇总信息。
    “因果”表示 t 绝不能看到未来 t+1、t+2……，否则训练时会偷看答案，
    而生成时没有未来文字可看，训练和推理将不一致。
    """

    def __init__(self, config: Config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.head_size = config.n_embd // config.n_head

        # 一次线性变换同时计算 Q（查询）、K（键）、V（值）。
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

        # 下三角为 True：第 t 行只允许关注 [0, t]。
        mask = torch.tril(torch.ones(config.block_size, config.block_size))
        self.register_buffer("causal_mask", mask.view(1, 1, config.block_size, config.block_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x 形状：(B, T, C) = 批大小、序列长度、嵌入维度。
        batch_size, time_steps, channels = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        # 拆成多个头：(B, T, C) -> (B, n_head, T, head_size)。
        def split_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.view(batch_size, time_steps, self.n_head, self.head_size).transpose(1, 2)

        q, k, v = map(split_heads, (q, k, v))

        # QK^T 给出每对位置的相关性；缩放避免数值随维度变大而过大。
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_size)
        # 对未来位置填 -inf，softmax 后这些位置的权重严格为 0。
        scores = scores.masked_fill(self.causal_mask[:, :, :time_steps, :time_steps] == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        # 用注意力权重对 V 加权求和，再合并多个头。
        output = weights @ v
        output = output.transpose(1, 2).contiguous().view(batch_size, time_steps, channels)
        return self.dropout(self.proj(output))


class MLP(nn.Module):
    """逐位置的前馈网络，为每个 token 的表示进行非线性变换。"""

    def __init__(self, config: Config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.GELU(),  # GPT 系列常用的平滑激活函数。
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """一个标准 GPT Block：预归一化 + 注意力/MLP + 残差连接。"""

    def __init__(self, config: Config):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 残差连接保留原始信息，也让深层网络更容易训练。
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    """最小 GPT：token/位置嵌入 -> 多个 Block -> 下一个 token 的概率分布。"""

    def __init__(self, vocab_size: int, config: Config):
        super().__init__()
        self.config = config
        # token embedding 表示“这个字符是什么”；position embedding 表示“它在哪”。
        self.token_embedding = nn.Embedding(vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.Sequential(*[TransformerBlock(config) for _ in range(config.n_layer)])
        self.ln_final = nn.LayerNorm(config.n_embd)
        # 每个位置输出 vocab_size 个 logits（未归一化的下一个 token 分数）。
        self.lm_head = nn.Linear(config.n_embd, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, targets: torch.Tensor | None = None):
        batch_size, time_steps = input_ids.shape
        assert time_steps <= self.config.block_size, "输入超过上下文窗口"

        positions = torch.arange(time_steps, device=input_ids.device)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.blocks(x)
        logits = self.lm_head(self.ln_final(x))  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # 第 t 个输入的预测目标，是原文本的第 t+1 个 token。
            # 交叉熵会奖励目标 token 概率高、惩罚其概率低。
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int, temperature: float = 0.8) -> torch.Tensor:
        """自回归生成：预测一个 token，再把它接回输入，重复执行。"""
        for _ in range(max_new_tokens):
            # 若内容超过窗口，只保留最新的 block_size 个 token。
            context = input_ids[:, -self.config.block_size :]
            logits, _ = self(context)
            # 只取最后一个位置：它是“给定当前上下文后的下一个 token”预测。
            next_logits = logits[:, -1, :] / temperature
            probabilities = F.softmax(next_logits, dim=-1)
            # multinomial 按概率抽样；若改成 argmax 则每次选概率最大的 token。
            next_id = torch.multinomial(probabilities, num_samples=1)
            input_ids = torch.cat((input_ids, next_id), dim=1)
        return input_ids


def get_batch(data: torch.Tensor, config: Config, batch_size: int = 16):
    """随机抽取训练片段，并构造错开一位的输入 x 和标签 y。"""
    starts = torch.randint(len(data) - config.block_size - 1, (batch_size,))
    x = torch.stack([data[start : start + config.block_size] for start in starts])
    y = torch.stack([data[start + 1 : start + config.block_size + 1] for start in starts])
    return x.to(DEVICE), y.to(DEVICE)


def main():
    tokenizer = CharacterTokenizer(TEXT)
    config = Config()
    data = torch.tensor(tokenizer.encode(TEXT), dtype=torch.long)

    model = MiniGPT(tokenizer.vocab_size, config).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    print(f"设备：{DEVICE}；词表大小：{tokenizer.vocab_size}；参数量：{sum(p.numel() for p in model.parameters()):,}")

    # 在很小的语料上训练，目的是演示损失下降及生成链路，并非训练有用的聊天机器人。
    model.train()
    for step in range(500):
        x, y = get_batch(data, config)
        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()       # 反向传播：计算每个参数对误差的影响。
        optimizer.step()      # 优化器：沿着降低误差的方向更新参数。
        if step % 100 == 0:
            print(f"step {step:>3} | loss = {loss.item():.4f}")

    model.eval()
    prompt = "你好，"
    prompt_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=DEVICE)
    result_ids = model.generate(prompt_ids, max_new_tokens=80, temperature=0.7)[0].tolist()
    print("\n--- 自回归生成结果 ---")
    print(tokenizer.decode(result_ids))


if __name__ == "__main__":
    main()
