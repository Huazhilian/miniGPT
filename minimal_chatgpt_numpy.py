"""
最小 ChatGPT 原理模型 —— 纯 NumPy 实现（不使用 PyTorch / TensorFlow）。

与 minimal_chatgpt.py 等价，只依赖 numpy 做矩阵运算，
手动推导并实现每一层的前向传播与反向传播（梯度），
并实现 AdamW 优化器。这样可以看清 Transformer 的每一步数学原理。

运行：
    pip install numpy
    python minimal_chatgpt_numpy.py
"""

import math
from dataclasses import dataclass

import numpy as np


# 固定随机种子，保证每次演示可复现。
np.random.seed(42)


# 极小的中文语料。与原脚本保持一致。
TEXT = """
你好，我是一个小小的语言模型。
语言模型的任务是根据前面的文字预测下一个文字。
人工智能可以帮助我们学习、写作和思考。
今天的天气很好，我们一起阅读和编程。
""".strip()


# ---------------------------------------------------------------------------
# Tokenizer：与原脚本完全一致，纯 Python 实现。
# ---------------------------------------------------------------------------
class CharacterTokenizer:
    """字符级 tokenizer：字符 <-> 整数 ID。"""

    def __init__(self, text: str):
        chars = sorted(set(text))
        self.stoi = {char: index for index, char in enumerate(chars)}
        self.itos = {index: char for char, index in self.stoi.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[char] for char in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[index] for index in ids)


@dataclass
class Config:
    block_size: int = 32
    n_embd: int = 64
    n_head: int = 4
    n_layer: int = 2
    dropout: float = 0.0


# ---------------------------------------------------------------------------
# 基础数学函数：前向 + 反向（手动推导梯度）。
# ---------------------------------------------------------------------------
def gelu(x: np.ndarray) -> np.ndarray:
    """GELU 激活（tanh 近似，与 PyTorch nn.GELU 默认一致）。"""
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def gelu_backward(x: np.ndarray, dout: np.ndarray) -> np.ndarray:
    """GELU 的反向传播。"""
    c = math.sqrt(2.0 / math.pi)
    inner = c * (x + 0.044715 * x ** 3)
    tanh_val = np.tanh(inner)
    sech2 = 1.0 - tanh_val ** 2
    d_inner = c * (1.0 + 3.0 * 0.044715 * x ** 2)
    d_gelu = 0.5 * (1.0 + tanh_val) + 0.5 * x * sech2 * d_inner
    return dout * d_gelu


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """数值稳定的 softmax。"""
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def softmax_backward(dout: np.ndarray, s: np.ndarray, axis: int = -1) -> np.ndarray:
    """softmax 的反向传播。s 是 softmax 的输出。"""
    sum_term = np.sum(dout * s, axis=axis, keepdims=True)
    return s * (dout - sum_term)


# ---------------------------------------------------------------------------
# 基础层：每个层实现 forward / backward / params。
# ---------------------------------------------------------------------------
class Linear:
    """全连接层 y = x @ W + b。"""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        # 与 PyTorch nn.Linear 默认初始化一致：U(-1/sqrt(fan_in), 1/sqrt(fan_in))。
        bound = 1.0 / math.sqrt(in_features)
        self.W = np.random.uniform(-bound, bound, (in_features, out_features))
        self.b = np.random.uniform(-bound, bound, out_features) if bias else None
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b) if bias else None
        self._x = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        out = x @ self.W
        if self.b is not None:
            out = out + self.b
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        x = self._x
        x_flat = x.reshape(-1, x.shape[-1])
        dout_flat = dout.reshape(-1, dout.shape[-1])
        self.dW += x_flat.T @ dout_flat
        if self.b is not None:
            self.db += np.sum(dout_flat, axis=0)
        dx = dout_flat @ self.W.T
        return dx.reshape(x.shape)

    def params(self) -> list[tuple[np.ndarray, np.ndarray]]:
        if self.b is not None:
            return [(self.W, self.dW), (self.b, self.db)]
        return [(self.W, self.dW)]


class Embedding:
    """嵌入层：根据 ID 查表。"""

    def __init__(self, num_embeddings: int, embedding_dim: int):
        # 与 PyTorch nn.Embedding 默认初始化一致：N(0, 1)。
        self.W = np.random.randn(num_embeddings, embedding_dim)
        self.dW = np.zeros_like(self.W)
        self._ids = None

    def forward(self, ids: np.ndarray) -> np.ndarray:
        self._ids = ids
        return self.W[ids]

    def backward(self, dout: np.ndarray) -> None:
        # token embedding: ids (B, T), dout (B, T, C) —— 直接索引即可。
        # position embedding: ids (T,), dout (B, T, C) —— 需先对 batch 维求和。
        if self._ids.ndim < dout.ndim - 1:
            axes = tuple(range(dout.ndim - self._ids.ndim - 1))
            dout = np.sum(dout, axis=axes)
        np.add.at(self.dW, self._ids, dout)
        return None

    def params(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(self.W, self.dW)]


class LayerNorm:
    """层归一化。"""

    def __init__(self, dim: int, eps: float = 1e-5):
        self.gamma = np.ones(dim)
        self.beta = np.zeros(dim)
        self.dgamma = np.zeros_like(self.gamma)
        self.dbeta = np.zeros_like(self.beta)
        self.eps = eps
        self._cache = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        x_hat = (x - mean) / np.sqrt(var + self.eps)
        self._cache = (x, mean, var, x_hat)
        return x_hat * self.gamma + self.beta

    def backward(self, dout: np.ndarray) -> np.ndarray:
        x, mean, var, x_hat = self._cache
        n = x.shape[-1]

        self.dgamma += np.sum(dout * x_hat, axis=tuple(range(dout.ndim - 1)))
        self.dbeta += np.sum(dout, axis=tuple(range(dout.ndim - 1)))

        dx_hat = dout * self.gamma
        dvar = np.sum(dx_hat * (x - mean) * -0.5 * (var + self.eps) ** (-1.5), axis=-1, keepdims=True)
        dmean = (
            np.sum(dx_hat * -1.0 / np.sqrt(var + self.eps), axis=-1, keepdims=True)
            + dvar * np.mean(-2.0 * (x - mean), axis=-1, keepdims=True)
        )
        dx = dx_hat / np.sqrt(var + self.eps) + dvar * 2.0 * (x - mean) / n + dmean / n
        return dx

    def params(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(self.gamma, self.dgamma), (self.beta, self.dbeta)]


# ---------------------------------------------------------------------------
# 多头因果自注意力：手动实现前向与反向。
# ---------------------------------------------------------------------------
class CausalSelfAttention:
    def __init__(self, config: Config):
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.head_size = config.n_embd // config.n_head
        self.qkv = Linear(config.n_embd, 3 * config.n_embd)
        self.proj = Linear(config.n_embd, config.n_embd)
        self._cache = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        b, t, c = x.shape
        qkv = self.qkv.forward(x)  # (B, T, 3C)
        q, k, v = np.split(qkv, 3, axis=-1)

        # (B, T, C) -> (B, n_head, T, head_size)
        def split_heads(tensor: np.ndarray) -> np.ndarray:
            return tensor.reshape(b, t, self.n_head, self.head_size).transpose(0, 2, 1, 3)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)

        scores = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(self.head_size)  # (B, nH, T, T)
        # 因果遮罩：第 t 行只能看到 [0, t]。
        mask = np.tril(np.ones((t, t)))
        scores = np.where(mask == 0, -1e10, scores)
        weights = softmax(scores, axis=-1)  # (B, nH, T, T)

        out = weights @ v  # (B, nH, T, head_size)
        out = out.transpose(0, 2, 1, 3).reshape(b, t, c)
        out = self.proj.forward(out)

        self._cache = (x, q, k, v, weights, mask)
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        x, q, k, v, weights, mask = self._cache
        b, t, c = x.shape

        # proj 层反向
        d_out = self.proj.backward(dout)  # (B, T, C)
        d_out = d_out.reshape(b, t, self.n_head, self.head_size).transpose(0, 2, 1, 3)

        # out = weights @ v 的反向
        dv = weights.transpose(0, 1, 3, 2) @ d_out
        d_weights = d_out @ v.transpose(0, 1, 3, 2)

        # softmax 反向
        d_scores = softmax_backward(d_weights, weights, axis=-1)
        # 被遮罩的位置梯度置零
        d_scores = np.where(mask == 0, 0.0, d_scores)
        # 缩放因子反向
        d_scores = d_scores / math.sqrt(self.head_size)

        # scores = q @ k^T 的反向
        dq = d_scores @ k
        dk = d_scores.transpose(0, 1, 3, 2) @ q

        # 合并多头：(B, nH, T, head_size) -> (B, T, C)
        def merge_heads(tensor: np.ndarray) -> np.ndarray:
            return tensor.transpose(0, 2, 1, 3).reshape(b, t, c)

        dq, dk, dv = merge_heads(dq), merge_heads(dk), merge_heads(dv)

        # qkv 线性层反向
        dqkv = np.concatenate([dq, dk, dv], axis=-1)
        dx = self.qkv.backward(dqkv)
        return dx

    def params(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return self.qkv.params() + self.proj.params()


# ---------------------------------------------------------------------------
# MLP、TransformerBlock、MiniGPT。
# ---------------------------------------------------------------------------
class MLP:
    def __init__(self, config: Config):
        self.fc1 = Linear(config.n_embd, 4 * config.n_embd)
        self.fc2 = Linear(4 * config.n_embd, config.n_embd)
        self._x = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        h = gelu(self.fc1.forward(x))
        return self.fc2.forward(h)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        dh = self.fc2.backward(dout)
        # fc1 的输出经过 GELU，需要 GELU 反向
        h_pre = self.fc1.forward(self._x)  # 重新计算 GELU 输入（已缓存则更佳，这里直接重算）
        dx = self.fc1.backward(gelu_backward(h_pre, dh))
        return dx

    def params(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return self.fc1.params() + self.fc2.params()


class TransformerBlock:
    """预归一化 + 注意力/MLP + 残差连接。"""

    def __init__(self, config: Config):
        self.ln1 = LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln2 = LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = x + self.attn.forward(self.ln1.forward(x))
        x = x + self.mlp.forward(self.ln2.forward(x))
        return x

    def backward(self, dout: np.ndarray) -> np.ndarray:
        # x = x + mlp(ln2(x))
        dx_mlp = self.mlp.backward(dout)
        dx = self.ln2.backward(dx_mlp) + dout
        # x = x + attn(ln1(x))
        dx_attn = self.attn.backward(dx)
        dx = self.ln1.backward(dx_attn) + dx
        return dx

    def params(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return self.ln1.params() + self.attn.params() + self.ln2.params() + self.mlp.params()


class MiniGPT:
    def __init__(self, vocab_size: int, config: Config):
        self.config = config
        self.token_embedding = Embedding(vocab_size, config.n_embd)
        self.position_embedding = Embedding(config.block_size, config.n_embd)
        self.blocks = [TransformerBlock(config) for _ in range(config.n_layer)]
        self.ln_final = LayerNorm(config.n_embd)
        self.lm_head = Linear(config.n_embd, vocab_size, bias=False)

    def forward(self, input_ids: np.ndarray, targets: np.ndarray | None = None):
        b, t = input_ids.shape
        assert t <= self.config.block_size, "输入超过上下文窗口"

        positions = np.arange(t)
        x = self.token_embedding.forward(input_ids) + self.position_embedding.forward(positions)
        for block in self.blocks:
            x = block.forward(x)
        x = self.ln_final.forward(x)
        logits = self.lm_head.forward(x)  # (B, T, V)

        loss = None
        if targets is not None:
            loss, dlogits = cross_entropy(logits, targets)
            # 反向传播
            dx = self.lm_head.backward(dlogits)
            dx = self.ln_final.backward(dx)
            for block in reversed(self.blocks):
                dx = block.backward(dx)
            self.position_embedding.backward(dx)
            self.token_embedding.backward(dx)

        return logits, loss

    def generate(self, input_ids: np.ndarray, max_new_tokens: int, temperature: float = 0.8) -> np.ndarray:
        """自回归生成。"""
        for _ in range(max_new_tokens):
            context = input_ids[:, -self.config.block_size:]
            logits, _ = self.forward(context)
            next_logits = logits[:, -1, :] / temperature
            probs = softmax(next_logits, axis=-1)[0]
            next_id = np.random.choice(len(probs), p=probs)
            input_ids = np.concatenate([input_ids, np.array([[next_id]])], axis=1)
        return input_ids

    def params(self) -> list[tuple[np.ndarray, np.ndarray]]:
        params = self.token_embedding.params() + self.position_embedding.params()
        for block in self.blocks:
            params += block.params()
        params += self.ln_final.params() + self.lm_head.params()
        return params


# ---------------------------------------------------------------------------
# 损失函数：交叉熵（前向 + 梯度）。
# ---------------------------------------------------------------------------
def cross_entropy(logits: np.ndarray, targets: np.ndarray):
    """
    logits: (B, T, V)
    targets: (B, T)
    返回 (loss, dlogits)
    """
    b, t, v = logits.shape
    logits_flat = logits.reshape(-1, v)
    targets_flat = targets.reshape(-1)

    probs = softmax(logits_flat, axis=-1)
    n = len(targets_flat)
    loss = -np.mean(np.log(probs[np.arange(n), targets_flat] + 1e-10))

    # 梯度：softmax(logits) - one_hot(targets)，再除以样本数
    dlogits = probs.copy()
    dlogits[np.arange(n), targets_flat] -= 1.0
    dlogits = dlogits / n
    return loss, dlogits.reshape(b, t, v)


# ---------------------------------------------------------------------------
# AdamW 优化器。
# ---------------------------------------------------------------------------
class AdamW:
    def __init__(self, params: list[tuple[np.ndarray, np.ndarray]], lr: float = 3e-3,
                 betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.01):
        self.params = params
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = [np.zeros_like(p) for p, _ in params]
        self.v = [np.zeros_like(p) for p, _ in params]
        self.t = 0

    def zero_grad(self):
        for _, dp in self.params:
            dp.fill(0.0)

    def step(self):
        self.t += 1
        for i, (p, dp) in enumerate(self.params):
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * dp
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (dp ** 2)
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            p -= self.lr * (m_hat / (np.sqrt(v_hat) + self.eps) + self.weight_decay * p)


# ---------------------------------------------------------------------------
# 数据批次。
# ---------------------------------------------------------------------------
def get_batch(data: np.ndarray, config: Config, batch_size: int = 16):
    starts = np.random.randint(0, len(data) - config.block_size - 1, size=batch_size)
    x = np.stack([data[start:start + config.block_size] for start in starts])
    y = np.stack([data[start + 1:start + config.block_size + 1] for start in starts])
    return x, y


# ---------------------------------------------------------------------------
# 主函数。
# ---------------------------------------------------------------------------
def main():
    tokenizer = CharacterTokenizer(TEXT)
    config = Config()
    data = np.array(tokenizer.encode(TEXT), dtype=np.int64)

    model = MiniGPT(tokenizer.vocab_size, config)
    optimizer = AdamW(model.params(), lr=3e-3)

    num_params = sum(p.size for p, _ in model.params())
    print(f"词表大小：{tokenizer.vocab_size}；参数量：{num_params:,}")

    for step in range(500):
        x, y = get_batch(data, config)
        _, loss = model.forward(x, y)
        optimizer.step()
        optimizer.zero_grad()
        if step % 100 == 0:
            print(f"step {step:>3} | loss = {loss:.4f}")

    prompt = "你好，"
    prompt_ids = np.array([tokenizer.encode(prompt)], dtype=np.int64)
    result_ids = model.generate(prompt_ids, max_new_tokens=80, temperature=0.7)[0].tolist()
    print("\n--- 自回归生成结果 ---")
    print(tokenizer.decode(result_ids))


if __name__ == "__main__":
    main()
