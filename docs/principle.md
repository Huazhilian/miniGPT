# 最小 GPT 原理详解：从字符到下一个字

这份文档回答一个问题：**一段文字送进 GPT 之后，究竟发生了什么，才变成"下一个 token 的概率"？**

讲解对象是本仓库的两个可运行实现：

- `minimal_chatgpt.py`：PyTorch 版，`loss.backward()` 自动求梯度；
- `minimal_chatgpt_numpy.py`：纯 NumPy 版，每一层的梯度都手写。

## 目录

- [0. 整体地图](#sec0)：一句话任务、完整流水线、推理链条总览
- [1. 符号表](#sec1)：维度符号、张量符号、索引约定
- [2. 数据与分词](#sec2)：文字 → 整数 ID、训练样本如何切
- [3. Embedding](#sec3)：身份卡 + 座位号、查表层的梯度
- [4. QKV](#sec4)：每个字分饰三角、多头拆分
- [5. 缩放点积注意力](#sec5)：打分 → 遮罩 → softmax → 加权求和、手算小例子
- [6. MLP 与 GELU](#sec6)：逐位置非线性加工、GELU 梯度
- [7. Transformer Block](#sec7)：残差 + 预归一化
- [8. LayerNorm](#sec8)：标准化与反向推导
- [9. 输出层与交叉熵](#sec9)：logits、概率、损失的梯度
- [10. 反向传播](#sec10)：误差如何从终点流回起点、注意力反传逐步推导
- [11. AdamW](#sec11)：惯性、刹车与权重衰减
- [12. 自回归生成](#sec12)：一个字一个字地往外吐
- [13. 代码地图](#sec13)：概念 → 两个实现的精确行号 · [实例化走查](#sec13-1)：真实数据从头走到尾
- [14. 超参数速查](#sec14)
- [15. 常见疑问与误区汇总](#sec15)
- [16. 自检清单](#sec16)

---

<a id="sec0"></a>

## 0. 整体地图：我们要造一台什么机器

### 0.1 一句话任务

> **看到前面的字，猜下一个字。**

例如输入 `你 好 ，`，模型要输出一个概率表：

```
"我" 0.21   "们" 0.13   "的" 0.09   "天" 0.04   ...  （所有字符概率加起来 = 1）
```

抽样取一个字（比如"我"），把它接回输入，再猜下一个 —— 这就是 ChatGPT 生成文字的基本循环。

### 0.2 完整流水线

```text
① 文字串
   │  字符级 tokenizer：每个字符 → 一个整数 ID
   ▼
② token ID 序列                     形状 (B, T)
   │  查两张"字典"：这个字是什么 + 它在第几位
   ▼
③ 向量序列 x                        形状 (B, T, d)
   │  ┌──────── Transformer Block × N ────────┐
   │  │  x = x + Attention(LayerNorm(x))       │  让每个位置"看向"允许看到的历史
   │  │  x = x + MLP(LayerNorm(x))             │  对每个位置单独做非线性加工
   │  └────────────────────────────────────────┘
   ▼
④ 最后的 LayerNorm + 线性头           每个位置 → V 个分数（logits），形状 (B, T, V)
   │  softmax：把分数变成概率
   ▼
⑤ 取最后一个位置，按概率抽样 → 下一个 token → 拼回输入 → 回到 ①
```

训练时多一件事：把"正确答案"（输入整体右移一位）交给交叉熵损失，算出"猜得有多离谱"，再把这份误差沿原路回传，微调所有参数。

### 0.3 推理链条（每一步为什么非要存在）

| 步骤 | 没有它会怎样 | 解决方式 |
|---|---|---|
| 分词 | 神经网络只能算数字，不能直接算汉字 | 字符 → 整数 ID |
| Embedding | ID 只是编号，`7` 和 `8` 并不真的"相近" | 每个 ID 学一个 d 维向量 |
| 位置编码 | "你好"和"好你"用的字一样，模型分不清顺序 | 加上位置向量 `p_t` |
| 自注意力 | 每个字孤立理解，不知道"它"指谁、"的"后面接什么 | 用 Q/K/V 做相关性加权汇总 |
| 因果遮罩 | 训练时能偷看答案，生成时却没有未来可看 → 训练和推理不一致 | 位置 t 只能看 `0…t` |
| 多头 | 一个子空间同时装语法、语义、位置，互相打架 | 拆成 h 个头分开看 |
| MLP | 注意力只是加权平均（线性），堆叠再多也近似线性 | 逐位置非线性变换 |
| 残差 | 深层网络梯度容易消失，退化 | `x = x + f(x)` 开一条梯度高速路 |
| LayerNorm | 中间数值越堆越大 / 越来越小，训练不稳 | 归一化到均值 0、方差 1 |
| 输出层 + softmax | 需要"词表里每个字的概率"这种统一接口 | d 维 → V 维 logits → 概率 |
| 交叉熵 + 反向传播 | 模型不知道该怎么改参数 | 误差回传，算出每个参数的贡献 |
| AdamW | 只知道方向不知道怎么迈步 | 自适应步长 + 权重衰减 |

**类比**：把整个模型想成一条**流水线上的阅卷组**。
分词 = 把汉字编号；Embedding = 给每个字发一张"身份卡"；位置编码 = 写上座位号；注意力 = 每个学生按题目需要翻看前面同学的笔记（但不许看后面同学的）；MLP = 各自消化整理；残差 = 原始笔记始终保留；LayerNorm = 统一笔记的书写格式；输出层 = 最后填一张"下一个字概率表"；损失 + 反向传播 = 老师批卷并把"哪里错了"逐级传回每个环节。

---

<a id="sec1"></a>

## 1. 符号表：先把所有变量定义清楚

后面所有公式只用这一套符号。遇到陌生字母，回这里查。

### 1.1 维度符号

| 符号 | 名称 | 本例取值 | 含义 |
|---|---|---|---|
| `B` | batch size | 16 | 一次训练取多少段文字 |
| `T` | 序列长度 / 上下文窗口 | 32（`block_size`） | 一次最多看多少个 token |
| `d` / `C` | `n_embd` | 64 | 每个 token 的内部向量维度 |
| `h` | `n_head` | 4 | 注意力头数 |
| `d_k` | `head_size` | `d / h = 16` | 每个头分到的维度 |
| `V` | `vocab_size` | 语料中不同字符数 | 词表大小，也是输出 logits 的维度 |
| `N` | 参与损失的位置数 | `B × T` | 交叉熵平均时的分母 |
| `L` | `n_layer` | 2 | Transformer Block 堆叠层数 |

代码入口：`Config`（`minimal_chatgpt.py:65-75`、`minimal_chatgpt_numpy.py:54-60`）。

### 1.2 张量符号

| 符号 | 形状 | 含义 |
|---|---|---|
| `ids` / `x_id` | `(B, T)` | 输入的 token ID 矩阵 |
| `y` | `(B, T)` | 目标 token ID（`x_id` 整体右移一位） |
| `W_tok` | `(V, d)` | token 嵌入查表 |
| `W_pos` | `(T, d)` | 位置嵌入查表（最多 `block_size` 行） |
| `e_t`, `p_t`, `x_t` | `(d,)` | 第 t 个位置的字面向量、位置向量、两者之和 |
| `X` | `(B, T, d)` | 整个序列的隐状态 |
| `W_Q, W_K, W_V` | `(d, d)` | 三个投影矩阵；代码里 fused 成一个 `(d, 3d)` |
| `Q, K, V` | `(B, h, T, d_k)` | 拆头之后的查询、键、值 |
| `S` | `(B, h, T, T)` | 原始/缩放后的相关性分数矩阵 |
| `M` | `(T, T)` | 因果遮罩：下三角为 1 |
| `A` | `(B, h, T, T)` | softmax 权重，`A[b,h,i,j]` = 位置 i 该从 j 取多少信息 |
| `O` | `(B, h, T, d_k)` | 每个头的加权求和结果 |
| `W_O` | `(d, d)` | 注意力输出投影（代码里带偏置） |
| `h_1` | `(B, T, 4d)` | MLP 隐藏层（GELU 之前） |
| `z` | `(B, T, V)` | logits，未归一化的分数 |
| `p` | `(B, T, V)` | `softmax(z)`，预测概率 |
| `dL/dz` | `(B, T, V)` | 损失对 logits 的梯度 |
| `θ` | 任意 | 所有可学习参数的统称 |
| `g_t` | 与 `θ` 同形 | 第 t 步的梯度 |
| `m_t, v_t` | 与 `θ` 同形 | AdamW 的一阶、二阶动量 |
| `η, λ, β₁, β₂, ε` | 标量 | 学习率、权重衰减、动量系数、数值稳定项 |

### 1.3 索引约定

- `b`：批次里的第几条样本；`i`：被预测的位置（第 i 行）；`j`：被关注的位置（第 j 列）。
- **行 i 看列 j**，`A[i,j]` 表示"我在 i 位置，从 j 位置取多少信息"。
- 遮罩规则：`j ≤ i` 允许，`j > i` 禁止（未来）。对角线 `j = i` 允许，表示看自己。
- "梯度"统一用 `d + 变量` 表示，例如 `dX` 表示 `∂L/∂X`；文献里的 `dout` 表示上游传来的梯度。

### 1.4 两个容易混的"V"

大写 `V` 是词表大小（字符种类数）；注意力里的 `V` 是 Value（值向量）。二者无关。文档里词表大小写作 `V_vocab` 以免混淆时，会特别说明。

---

<a id="sec2"></a>

## 2. 数据与分词：把文字变成整数

### 2.1 要解决什么

神经网络做的是矩阵乘法，输入必须是数字。汉字无法直接乘。

### 2.2 类比

给班上每个同学发一个学号。学号只是编号，不代表"1 号和 2 号更像"——这一点后面要靠 Embedding 解决。

### 2.3 做法

```python
chars = sorted(set(text))                       # 语料里出现过的所有不同字符，排序
stoi = {char: i for i, char in enumerate(chars)} # 字符 → ID 的字典
itos = {i: char for char, i in stoi.items()}     # ID → 字符 的反向字典
```

- `encode("你好")` → `[stoi["你"], stoi["好"]]`
- `decode([...])` → 拼回字符串

**代码对照**：`minimal_chatgpt.py:40-62`、`minimal_chatgpt_numpy.py:35-51`（两个版本完全相同）。

### 2.4 训练样本怎么切

```python
x = data[start : start + block_size]        # 输入：32 个字
y = data[start + 1 : start + block_size + 1] # 目标：整体右移一位
```

**为什么右移一位**：输入第 t 个字符时，答案就是原文本第 t+1 个字符。这样 32 个位置**同时**产生 32 个训练样本，效率很高。这个过程叫 **teacher forcing**（训练时直接给正确答案作为输入）。

**代码对照**：`get_batch`：`minimal_chatgpt.py:203-208`、`minimal_chatgpt_numpy.py:432-436`。

### 2.5 常见误区

- 字符级只是教学简化。真实 GPT 用 BPE / Unigram 子词切分，一个 token 可能是一个词或词的一部分。
- 语料里没出现过的字符，字符级 tokenizer 无法编码 —— 这是教学版的局限，不是 Transformer 的局限。

---

<a id="sec3"></a>

## 3. Embedding：给编号赋予"意义"和"顺序"

### 3.1 要解决什么

ID `7` 和 `8` 在数轴上接近，但对应的字可能毫无关系；而且同一个字出现在开头和结尾，意思可能不同。

### 3.2 类比

- Token Embedding = **身份卡**：每个字带一张 d 维的档案，内容由训练学会。
- Position Embedding = **座位号**：同一张身份卡，坐在第 1 排还是第 20 排，加了不同的座位向量。

### 3.3 公式与定义

$$
e_t = W_{\text{tok}}[\,\text{id}_t\,], \quad W_{\text{tok}} \in \mathbb{R}^{V_{\text{vocab}}\times d}
$$

$$
p_t = W_{\text{pos}}[t], \quad W_{\text{pos}} \in \mathbb{R}^{T\times d}
$$

$$
x_t = e_t + p_t
$$

为什么用**加法**而不是拼接：加法不增加维度，且"身份 + 位置"正好可以理解为在同一个向量空间里把身份向量按位置平移。位置向量也是**可学习参数**，不是手写死的公式。

### 3.4 代码对照

PyTorch 版 `minimal_chatgpt.py:164-165, 175-176`：

```python
self.token_embedding = nn.Embedding(vocab_size, config.n_embd)        # (V, d)
self.position_embedding = nn.Embedding(config.block_size, config.n_embd)  # (T, d)
positions = torch.arange(time_steps, device=input_ids.device)        # [0,1,...,T-1]
x = self.token_embedding(input_ids) + self.position_embedding(positions)
```

NumPy 版 `minimal_chatgpt_numpy.py:142-144, 336-337`：

```python
def forward(self, ids):
    self._ids = ids
    return self.W[ids]                      # 查表就是 fancy indexing
positions = np.arange(t)
x = self.token_embedding.forward(input_ids) + self.position_embedding.forward(positions)
```

### 3.5 反向传播：查表层怎么求梯度

查表等价于"把上游梯度按 ID 累加回对应行"：

$$
\frac{\partial L}{\partial W_{\text{tok}}[\text{id}_t]} \mathrel{+}= \frac{\partial L}{\partial x_t}
$$

注意是**累加**（`+=`）而不是覆盖，因为同一个字可能在序列里出现多次。

代码：`np.add.at(self.dW, self._ids, dout)`（`minimal_chatgpt_numpy.py:146-153`）。这里还有一个细节：

- token embedding 的 `ids` 形状是 `(B, T)`，和 `dout` 的 `(B, T, d)` "对齐"，可直接累加；
- position embedding 的 `ids` 只有 `(T,)`，少了一个 batch 维，所以先 `np.sum(dout, axis=0)` 把 B 个样本的梯度加起来，再累加到 `(T, d)` 的行上（`minimal_chatgpt_numpy.py:149-152`）。

PyTorch 版的 `nn.Embedding.backward()` 内部做了同样的事。

### 3.6 小例子

设 `d = 3`，`（简化）`：

```text
"你" → e = [0.2, -1.1, 0.7]，座位号 t=0 → p = [0.0, 0.1, -0.3]
                   x_0 = [0.2, -1.0, 0.4]
"好" → e = [0.5,  0.3, 0.1]，座位号 t=1 → p = [0.1, 0.2,  0.0]
                   x_1 = [0.6,  0.5, 0.1]
```

同一个"好"若出现在 t=0，得到的 `x` 会不同 —— 顺序信息就是这样进去的。

---

<a id="sec4"></a>

## 4. QKV：每个字分饰三角

### 4.1 要解决什么

想让"它"知道前面指的是"猫"，需要一种机制：让每个位置主动去**查询**别的位置，并判断谁跟自己相关。

### 4.2 类比：图书馆查资料

- **Q（Query，查询）** = 你脑子里的问题："我要找跟'它'指代有关的东西"。
- **K（Key，键）** = 每本书书脊上的标签："我是猫 / 我是狗 / 我是桌子"。
- **V（Value，值）** = 书里真正的内容。

流程：拿你的问题去和所有标签比对（内积算相关度），相关度高的书多翻一点内容，最后把翻到的内容按比例混合。

### 4.3 公式与维度推导

$$
Q = X W_Q + b_Q,\quad K = X W_K + b_K,\quad V = X W_V + b_V
$$

其中 `X ∈ ℝ^{T×d}`，`W_Q,W_K,W_V ∈ ℝ^{d×d}`，所以 `Q,K,V ∈ ℝ^{T×d}`。

**代码里是融合实现**：一个线性层同时算出三份：

$$
\text{qkv} = X W_{\text{qkv}} + b_{\text{qkv}},\quad W_{\text{qkv}}\in\mathbb{R}^{d\times 3d}
$$

然后沿最后一维切成三块（`chunk(3, dim=-1)` / `np.split(..., 3, axis=-1)`），每块形状 `(B, T, d)`。

> 旧版文档把 QKV 和 output 投影写成无偏置的 `XW`，与实际代码不符；实际 `nn.Linear` / `Linear` 默认 `bias=True`。偏置不参与注意力的核心机制，但确实存在。

**多头拆分**：

$$
(B,T,d) \rightarrow (B,T,h,d_k) \xrightarrow{\text{转置}} (B,h,T,d_k),\quad d_k = d/h = 16
$$

为什么转置：让"头"成为独立批次维，每个头都有一张自己的 `(T, T)` 相关表。

### 4.4 代码对照

PyTorch `minimal_chatgpt.py:92-95, 101-110`：

```python
self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd)   # (d, 3d)，带偏置
self.proj = nn.Linear(config.n_embd, config.n_embd)      # 输出投影，带偏置
q, k, v = self.qkv(x).chunk(3, dim=-1)
def split_heads(t):
    return t.view(B, T, self.n_head, self.head_size).transpose(1, 2)
q, k, v = map(split_heads, (q, k, v))
```

NumPy `minimal_chatgpt_numpy.py:205, 209-218`：

```python
self.qkv = Linear(config.n_embd, 3 * config.n_embd)
qkv = self.qkv.forward(x)                 # (B, T, 3C)
q, k, v = np.split(qkv, 3, axis=-1)
return tensor.reshape(b, t, self.n_head, self.head_size).transpose(0, 2, 1, 3)
```

`view` / `reshape` 只改变"怎么看这块内存"，不改变数据本身；`transpose(1,2)` 才真正交换了 head 和 T 两个轴。

### 4.5 常见误区

- Q/K/V **不是三个独立的网络**，代码里是一个 `(d, 3d)` 线性层切开，学习效率更高。
- "头"不是把 token 切开，而是把每个 token 的 **d 维向量切成 h 段**，每段 `d_k` 维。

---

<a id="sec5"></a>

## 5. 缩放点积注意力：算相关、归一化、取内容

这一节是整篇的核心。公式看着多，其实就是四步：**打分 → 遮罩 → 归一化 → 加权求和**。

### 5.1 第一步：打分

$$
S^{\text{raw}}_{ij} = Q_i \cdot K_j = \sum_{a=1}^{d_k} Q_{i,a}K_{j,a}
$$

内积越大，说明"第 i 个位置的问题"和"第 j 个位置的标签"越契合。

**为什么要除以 $\sqrt{d_k}$**：

若 `Q, K` 的各分量近似独立、均值为 0 方差为 1，则内积 `Q·K = Σ_{a=1}^{d_k} Q_a K_a` 的方差约为 `d_k`。`d_k=16` 时标准差约 4，`d_k=128` 时约 11。分数一大，softmax 会逼近 one-hot，梯度几乎为 0（饱和）。所以：

$$
S^{\text{scaled}}_{ij} = \frac{Q_i\cdot K_j}{\sqrt{d_k}}
$$

把分数拉回"标准差约 1"的量级。

**代码对照**：`scores = (q @ k.transpose(-2,-1)) / math.sqrt(self.head_size)`（`minimal_chatgpt.py:113`；NumPy 版 `minimal_chatgpt_numpy.py:220`）。

### 5.2 第二步：因果遮罩

$$
S_{ij} = \begin{cases} S^{\text{scaled}}_{ij}, & j \le i \\ -\infty, & j > i \end{cases}
$$

**为什么必须遮**：训练时第 i 个位置的正确答案就在第 i+1 个位置，如果不遮，模型直接抄答案，损失很低但什么都没学到；生成时根本没有未来 token，模型会"懵"。遮罩保证训练和推理看到的信息完全一致。

代码细节：

- PyTorch：`scores.masked_fill(mask == 0, float("-inf"))`（`minimal_chatgpt.py:115`）；
- NumPy：`np.where(mask == 0, -1e10, scores)`（`minimal_chatgpt_numpy.py:222-223`）——用 `-1e10` 代替 `-∞`，因为 `exp(-∞)=0` 数值上一样，但有限数更安全。

`mask = np.tril(np.ones((t,t)))` 生成下三角矩阵：第 i 行前 i+1 列为 1，后面为 0。

### 5.3 第三步：softmax 变成权重

$$
A_{ij} = \frac{\exp(S_{ij})}{\sum_{k=0}^{i}\exp(S_{ik})}
$$

注意求和只到 `i`：未来位置是 `-∞`，其指数为 0，自动不参与。

**生活类比**：一场考试有若干加分项，先把每项分数取指数放大差距，再除以总分，得到"每项贡献占比"，全部占比加起来正好是 1。权重为 0.8 就表示"这个位置的信息我拿八成"。

**数值稳定技巧**：实现里先减最大值 `x = x - max(x)`（`minimal_chatgpt_numpy.py:82-86`）。因为 `exp(x - m) / Σ exp(x_k - m)` 与原式完全相等，但避免了 `exp(1000)` 溢出。

### 5.4 第四步：加权求和 + 合并多头

$$
O_i = \sum_{j=0}^{i} A_{ij} V_j
$$

矩阵写法：`O = A @ V`，形状 `(B,h,T,d_k)`。

然后转置回 `(B,T,h,d_k)` 并 `reshape` 成 `(B,T,d)`，拼回完整的 d 维，再过输出投影：

$$
\text{out} = O\,W_O + b_O
$$

**多头类比**：一个头专门盯"语法搭配"，一个头盯"指代关系"，一个头盯"位置邻近"，各看各的子空间，最后把笔记合并。

### 5.5 一个能用手算的例子（关键！）

设 `T=3`，`d_k=2`（为了能手算），只看第 2 个位置 `i=1`（允许看 j=0,1）：

```text
Q₁ = (1, 0)
K₀ = (1, 0)  K₁ = (0, 1)  K₂ = (1, 1)     ← K₂ 是未来，会被遮掉
V₀ = (1, 2)  V₁ = (3, 1)
```

1. 内积：`Q₁·K₀ = 1`，`Q₁·K₁ = 0`，`Q₁·K₂ = 1`
2. 缩放（`/√2 ≈ /1.414`）：`0.707, 0, 0.707`
3. 遮罩：`j=2` 置 `-∞` → `0.707, 0, -∞`
4. softmax：`exp(0.707)=2.03`，`exp(0)=1`，`exp(-∞)=0`；权重 `2.03/3.03 ≈ 0.67`，`1/3.03 ≈ 0.33`，`0`
5. 加权求和：`O₁ = 0.67×(1,2) + 0.33×(3,1) ≈ (1.66, 1.67)`

**这就是注意力的全部**：没有神秘的"理解"，只有"按相关度把历史内容加权混合"。参数 `W_Q/W_K/W_V/W_O` 都是训练学出来的，所以"相关度"是学出来的，不是人写的规则。

### 5.6 代码对照（完整前向，NumPy 版 `minimal_chatgpt_numpy.py:209-231`）

```python
scores = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(self.head_size)  # 打分 + 缩放
mask = np.tril(np.ones((t, t)))                                     # 下三角遮罩
scores = np.where(mask == 0, -1e10, scores)                         # 遮未来
weights = softmax(scores, axis=-1)                                  # 每行和为 1
out = weights @ v                                                   # 加权求和
out = out.transpose(0, 2, 1, 3).reshape(b, t, c)                    # 合并多头
out = self.proj.forward(out)                                        # 输出投影
```

PyTorch 版同段在 `minimal_chatgpt.py:113-121`，多了 `dropout` 两行（本例 `dropout=0`，不起作用）。

### 5.7 常见误区

- `A[i,j]` 的方向：行是被预测位置，列是被关注位置，**不要反过来读**。
- 因果遮罩的 `-∞` 在反向传播时对应梯度为 0（`minimal_chatgpt_numpy.py:248`），不是"很大的负梯度"。
- softmax 是按**行**做的（`axis=-1`），每一行独立归一化。

---

<a id="sec6"></a>

## 6. MLP 与 GELU：逐位置加工

### 6.1 要解决什么

注意力的核心运算是"加权平均"，本质是线性的。只堆注意力，模型表达能力受限。需要在每个位置插入非线性。

### 6.2 类比

注意力像是"收集各方意见"，MLP 像是"每个人消化意见后形成自己的判断"。它**不跨位置**交换信息，只看当前位置这一个向量。

### 6.3 公式与维度

$$
\text{MLP}(x) = W_2\,\text{GELU}(W_1 x + b_1) + b_2
$$

`W_1 ∈ ℝ^{d×4d}`，`W_2 ∈ ℝ^{4d×d}`。本例 `d=64`，中间层 `4d=256`，先升维再降维。

GELU（Gaussian Error Linear Unit，GPT 系列默认激活）的 tanh 近似：

$$
\text{GELU}(x) = 0.5x\Big(1 + \tanh\big(c(x + 0.044715x^3)\big)\Big),\quad c=\sqrt{\tfrac{2}{\pi}}\approx 0.7979
$$

**与 ReLU 的区别**：ReLU 在 0 处硬拐弯、负数全变 0；GELU 是平滑的，负区间仍保留一点点负值。可以想成"更柔和的开关"。

### 6.4 GELU 梯度推导

令 `u = c(x + 0.044715x³)`，`t = tanh(u)`：

$$
\frac{d\,\text{GELU}}{dx}
= 0.5(1+t) + 0.5x\,(1-t^2)\cdot c\,(1 + 3\times0.044715x^2)
$$

其中 `1 - t² = sech²(u)`。代码（`minimal_chatgpt_numpy.py:71-79`）：

```python
c = math.sqrt(2.0 / math.pi)
inner = c * (x + 0.044715 * x ** 3)
tanh_val = np.tanh(inner)
sech2 = 1.0 - tanh_val ** 2
d_inner = c * (1.0 + 3.0 * 0.044715 * x ** 2)
d_gelu = 0.5 * (1.0 + tanh_val) + 0.5 * x * sech2 * d_inner
return dout * d_gelu                 # 链式法则：乘上游梯度
```

PyTorch 版用 `nn.GELU()`（`minimal_chatgpt.py:131`），梯度由 autograd 自动算，公式与此一致。

### 6.5 代码对照

```python
# minimal_chatgpt.py:129-134
self.net = nn.Sequential(
    nn.Linear(config.n_embd, 4 * config.n_embd),
    nn.GELU(),
    nn.Linear(4 * config.n_embd, config.n_embd),
    nn.Dropout(config.dropout),
)
```

NumPy 版 `MLP.forward/backward` 在 `minimal_chatgpt_numpy.py:280-290`。注意 `backward` 里重新调了一次 `self.fc1.forward(self._x)` 拿到 GELU 的输入 `h_pre`（注释也承认"已缓存则更佳"）；功能正确，只是多做了一次矩阵乘法。

---

<a id="sec7"></a>

## 7. Transformer Block：残差 + 预归一化

### 7.1 公式

$$
x \leftarrow x + \text{Attention}(\text{LayerNorm}(x))
$$
$$
x \leftarrow x + \text{MLP}(\text{LayerNorm}(x))
$$

### 7.2 两个设计的类比

- **残差连接** `x = x + f(x)`：像复印原始草稿再在旁边写修改意见。即使修改意见写砸了，原稿还在；反向传播时梯度还能走"原稿"这条直达通道，不会在深层消失。
- **Pre-LN（先归一化再进子层）**：像进车间前先把材料统一规格，机器不用反复适应忽大忽小的输入，训练更稳。GPT 采用这种顺序。

### 7.3 代码对照

PyTorch `minimal_chatgpt.py:150-154` / NumPy `minimal_chatgpt_numpy.py:305-308` 完全相同（除了类名）：

```python
x = x + self.attn(self.ln1(x))
x = x + self.mlp(self.ln2(x))
```

反向传播见 `minimal_chatgpt_numpy.py:310-317`，关键点：

```python
dx_mlp = self.mlp.backward(dout)
dx = self.ln2.backward(dx_mlp) + dout      # "+ dout" 就是残差直通
dx_attn = self.attn.backward(dx)
dx = self.ln1.backward(dx_attn) + dx       # 同样 "+ dx"
```

**为什么加的是 `dout` 而不是别的**：因为 `y = x + f(x)` 时 `∂y/∂x = I + ∂f/∂x`，所以梯度一份直通、一份走子层。多层 Block 的回传顺序在 `minimal_chatgpt_numpy.py:349-350`：`for block in reversed(self.blocks)` —— 前向顺序反过来。

---

<a id="sec8"></a>

## 8. LayerNorm：把向量"标准化"

### 8.1 要解决什么

几十层乘加之后，向量数值可能越来越大或越来越小，导致训练不稳定。

### 8.2 类比

考试原始分有难有易，先换算成**standard score（均值 0、标准差 1）**，再乘一个可学习的缩放 `γ`、加一个可学习的平移 `β`。这样既稳定，又不剥夺模型调整分布的权利。

### 8.3 前向公式

对最后一个维度 `d` 上的 `d` 个数 `x_1…x_d`：

$$
\mu = \frac{1}{d}\sum_{i=1}^d x_i,\qquad
\sigma^2 = \frac{1}{d}\sum_{i=1}^d (x_i-\mu)^2
$$

$$
\hat{x}_i = \frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}},\qquad
y_i = \gamma_i\hat{x}_i + \beta_i
$$

`ε=1e-5` 防止方差为 0 时除零；`γ,β` 初始为 1 和 0（`minimal_chatgpt_numpy.py:163-164`）。

### 8.4 反向推导（逐项拆，别怕）

已知上游 `dy_i = ∂L/∂y_i`，按链式法则倒推：

1. 缩放平移：`dγ = Σ_i dy_i x̂_i`，`dβ = Σ_i dy_i`，`dx̂_i = dy_i γ_i`
2. 对标准差：`dσ² = Σ_i dx̂_i (x_i-μ) · (-½)(σ²+ε)^{-3/2}`
3. 对均值：`dμ = Σ_i dx̂_i · (-1/√(σ²+ε)) + dσ² · (1/d)Σ_i(-2)(x_i-μ)`；因为 `x̂` 和 `σ²` 都依赖 `μ`
4. 对输入：

$$
dx_i = \frac{d\hat{x}_i}{\sqrt{\sigma^2+\epsilon}} + \frac{2(x_i-\mu)}{d}\,d\sigma^2 + \frac{d\mu}{d}
$$

代码完全照抄这套推导（`minimal_chatgpt_numpy.py:177-191`）：

```python
dvar = np.sum(dx_hat * (x - mean) * -0.5 * (var + eps) ** (-1.5), axis=-1, keepdims=True)
dmean = (np.sum(dx_hat * -1.0 / np.sqrt(var + eps), axis=-1, keepdims=True)
         + dvar * np.mean(-2.0 * (x - mean), axis=-1, keepdims=True))
dx = dx_hat / np.sqrt(var + eps) + dvar * 2.0 * (x - mean) / n + dmean / n
```

`np.mean(-2*(x-mean)) = 0`（中心化后均值为 0），所以那一项在数学上可以省；保留它是为了推导结构清晰、与通用公式一致。

### 8.5 常见误区

LayerNorm 是对**每个样本、每个位置、沿特征维 d** 归一化；BatchNorm 才是沿 batch 维。Transformer 不用 BatchNorm，因为序列长度和批次统计不稳定。

---

<a id="sec9"></a>

## 9. 输出层与交叉熵：把"猜得有多差"变成一个数字

### 9.1 输出投影

经过 L 个 Block 和最后的 LayerNorm，取每个位置的 d 维向量，乘一个无偏置线性层投到 V 维：

$$
z = X W_{\text{head}},\quad W_{\text{head}}\in\mathbb{R}^{d\times V_{\text{vocab}}}
$$

`z` 叫 **logits**：未归一化的分数，可正可负，不要求和为 1。

**代码**：`minimal_chatgpt.py:167-169, 178`；`minimal_chatgpt_numpy.py:330, 341`。注意 `lm_head` 明确 `bias=False`，这和 QKV/proj 不一样。

### 9.2 softmax 把分数变概率

$$
p_i = \frac{e^{z_i}}{\sum_k e^{z_k}}
$$

### 9.3 交叉熵损失

目标 token 是 `y`（one-hot 记作 `1[i=y]`）：

$$
L = -\log p_y = -\frac{1}{N}\sum_{n=1}^{N}\log p_{n,y_n}
$$

**类比**：答对时给 `-log(接近1) ≈ 0` 的惩罚；答错且还自信（概率很小）时给 `-log(很小) = 很大` 的惩罚。所以模型既要想答对，还别乱自信。

### 9.4 梯度推导（一条漂亮的简化）

把 `L = -z_y + \log\sum_k e^{z_k}` 对 `z_i` 求导：

$$
\frac{\partial L}{\partial z_i} = -\mathbb{1}[i=y] + \frac{e^{z_i}}{\sum_k e^{z_k}} = p_i - \mathbb{1}[i=y]
$$

再除以样本数 `N`：

$$
\frac{\partial L}{\partial z_i} = \frac{1}{N}\left(p_i - \mathbb{1}[i=y]\right)
$$

**直觉**：梯度 = "预测分布 − 正确答案分布"。哪个字的概率比答案该有的高，就往下压；低的往上提。这就是训练信号，简洁得惊人。

**代码**：`minimal_chatgpt_numpy.py:378-396`：

```python
probs = softmax(logits_flat, axis=-1)
loss = -np.mean(np.log(probs[np.arange(n), targets_flat] + 1e-10))
dlogits = probs.copy()
dlogits[np.arange(n), targets_flat] -= 1.0    # 减 one-hot = 减 1
dlogits = dlogits / n                          # 取平均
```

PyTorch 版一行 `F.cross_entropy(...)`（`minimal_chatgpt.py:184`）内部实现了同样的操作（事实上它 fused 了 log-softmax 与负对数似然，数值更稳）。

### 9.5 小例子

三个字的 logits `z = [2.0, 1.0, 0.1]`：

```text
exp: [7.39, 2.72, 1.11]，和 = 11.22
p  = [0.659, 0.242, 0.099]
若正确答案是第 2 个（索引 1），损失 = -log(0.242) ≈ 1.42
梯度 = [0.659, 0.242-1, 0.099] / N = [0.659, -0.758, 0.099] / N
```

第 1 类梯度为负 → 它的 logit 会被推高；另外两类为正 → 被压低。

---

<a id="sec10"></a>

## 10. 反向传播：误差如何从终点流回起点

### 10.1 总链条

```text
loss
 └─ dlogits                     cross_entropy
     └─ dx                      lm_head.backward
         └─ dx                  ln_final.backward
             └─ dx              block[L-1].backward … block[0].backward（倒序）
                 ├─ ln2 → mlp → ln1 → attn → ln1
                 └─ 残差分支：每步 "+ dout"
                 └─ token_embedding.backward（按 ID 累加）
                 └─ position_embedding.backward（先对 batch 求和，再累加）
```

### 10.2 注意力反传逐步推导

记上游 `dout` 是 `∂L/∂out`。

**① 输出投影反传**（线性层通用规则 `dW = Xᵀ·dout`，`dX = dout·Wᵀ`）：

```python
d_out = self.proj.backward(dout)
d_out = d_out.reshape(b, t, n_head, d_k).transpose(0, 2, 1, 3)
```

**② `O = A V` 反传**（矩阵求导基本模式）：

$$
dV = A^\top dO,\qquad dA = dO\,V^\top
$$

代码：`dv = weights.transpose(0,1,3,2) @ d_out`；`d_weights = d_out @ v.transpose(0,1,3,2)`。

**③ softmax 反传**（推导见下）：

$$
dS = A \odot \left(dA - \sum_j dA_j A_j\right)
$$

推导：`A_i = e^{S_i}/Σ_k e^{S_k}`，则 `∂A_i/∂S_j = A_i(δ_{ij} - A_j)`，于是

$$
dS_j = \sum_i dA_i \frac{\partial A_i}{\partial S_j}
     = A_j\,dA_j - A_j\sum_i dA_i A_i
$$

代码 `softmax_backward` 的 `sum_term = np.sum(dout*s, axis=-1, keepdims=True)` 就是 `Σ_i dA_i A_i`。

**④ 遮罩反传**：被遮位置从未来拿到了 `-∞`，但那些位置的输出恒为 0，对 loss 没有贡献，梯度应为 0：

```python
d_scores = np.where(mask == 0, 0.0, d_scores)
```

**⑤ 缩放反传**：`S_scaled = S_raw / √d_k`，所以

$$
dS_{\text{raw}} = \frac{dS_{\text{scaled}}}{\sqrt{d_k}}
$$

代码：`d_scores = d_scores / math.sqrt(self.head_size)`（`minimal_chatgpt_numpy.py:250`）。

> **勘误**：旧版文档在 `dQ/dK` 那一步写的是 `dQ = dS·K, dK = dSᵀ·Q`，却没有交代 `dS` 是否已经是"除以 √d_k 之后"的梯度 —— 与代码字面不一致。正确链条是：
> `dA →(softmax 反传) dS_after_mask →(遮罩置零) dS_scaled →(÷√d_k) dS_raw → dQ = dS_raw·K, dK = dS_rawᵀ·Q`。
> 动画中的反传表也按这个顺序展示。

**⑥ `S_raw = Q Kᵀ` 反传**：

$$
dQ = dS_{\text{raw}}K,\qquad dK = dS_{\text{raw}}^\top Q
$$

**⑦ 合并多头 + 回传融合线性层**：

```python
dq, dk, dv = merge_heads(dq), merge_heads(dk), merge_heads(dv)
dqkv = np.concatenate([dq, dk, dv], axis=-1)   # (B, T, 3d)
dx = self.qkv.backward(dqkv)                    # 一个线性层吃掉三份梯度
```

完整代码在 `minimal_chatgpt_numpy.py:233-265`。

### 10.3 通用线性层反传（值得记牢的四个公式）

对 `Y = XW + b`：

$$
dW = X^\top dY,\qquad db = \sum_{\text{所有非特征维}} dY,\qquad dX = dY W^\top
$$

代码 `Linear.backward`（`minimal_chatgpt_numpy.py:117-125`）先把多维张量 `reshape(-1, d)` 拉平，做完矩阵乘再 `reshape` 回去 —— 这就是"批量矩阵求导"的标准技巧。偏置的梯度对所有 batch 和位置求和，因为偏置被所有位置共用。

### 10.4 为什么 NumPy 版值得看

PyTorch 的 `loss.backward()` 把这一切藏起来了。NumPy 版把每一层的 `backward()` 显式写出来，且每层都在 `forward()` 里缓存输入/中间量（如 `self._x`、`self._cache`），因为反向要用它们。读它就是读一份"手写的计算图"。

---

<a id="sec11"></a>

## 11. AdamW：怎么把梯度变成参数更新

### 11.1 要解决什么

只有梯度 `g` 还不够：不同参数的梯度量级差很多；有的参数梯度方向来回震荡。需要"自适应步长"。

### 11.2 类比

- 一阶动量 `m`：像**惯性**，记住最近一直往哪边走，抑制来回抖。
- 二阶动量 `v`：像**刹车**，某个参数历史梯度一直很大，就把步长调小；一直很小就放大步子。
- 权重衰减：像**定期瘦身**，防止参数无限变大、过拟合。

### 11.3 公式

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t
$$
$$
v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2
$$
$$
\hat m_t = \frac{m_t}{1-\beta_1^t},\qquad
\hat v_t = \frac{v_t}{1-\beta_2^t}
$$
$$
\theta_t = \theta_{t-1} - \eta\left(\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon} + \lambda\theta_{t-1}\right)
$$

**偏置校正为什么必要**：`m, v` 初始为 0，前几步会偏小；除以 `1-β^t` 把它们放大回合理量级。`t` 是优化步数，不是训练循环里的 step 变量名（代码里 `self.t += 1`）。

**解耦权重衰减**：`λθ` 直接加在更新式里，**不**塞进 `g_t` 再被动量/二阶矩改写，这就是 AdamW 与 Adam+L2 的区别。

默认：`η=3e-3`、`β₁=0.9`、`β₂=0.999`、`ε=1e-8`、`λ=0.01`。

### 11.4 代码对照

`minimal_chatgpt_numpy.py:419-426`：

```python
self.t += 1
for i, (p, dp) in enumerate(self.params):
    self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * dp
    self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (dp ** 2)
    m_hat = self.m[i] / (1 - self.beta1 ** self.t)
    v_hat = self.v[i] / (1 - self.beta2 ** self.t)
    p -= self.lr * (m_hat / (np.sqrt(v_hat) + self.eps) + self.weight_decay * p)
```

PyTorch 版一行 `torch.optim.AdamW(model.parameters(), lr=3e-3)`（`minimal_chatgpt.py:217`）。

### 11.5 一次完整训练迭代（对照主循环）

```python
x, y = get_batch(data, config)          # 取一批，y 右移一位
_, loss = model.forward(x, y)           # 前向 + 梯度已算好（NumPy 版）
optimizer.step()                        # 用梯度更新参数
optimizer.zero_grad()                   # 清空梯度，准备下一批
```

PyTorch 版顺序是 `loss = model(x,y)` → `zero_grad()` → `loss.backward()` → `step()`（`minimal_chatgpt.py:222-227`）。两个版本梯度数值应一致，只是求梯度的方式不同。

---

<a id="sec12"></a>

## 12. 自回归生成：一次一个字

### 12.1 训练与生成的差别

训练时句子是完整的，可以并行算所有位置（teacher forcing）；生成时只有开头几个字，必须**一个一个**来。

### 12.2 公式与代码

给定上下文 `context = [c_0 … c_{T-1}]`：

$$
z = \text{model}(\text{context})[-1] \in \mathbb{R}^{V},\qquad
p = \text{softmax}(z / T_{\text{temp}}),\qquad
c_{T} \sim p
$$

`T_temp` 是温度（`temperature`），**与序列长度 T 是不同的量**：

- `T_temp < 1`：指数放大差距，分布更尖锐，输出更确定但更死板；
- `T_temp > 1`：分布更平坦，更有创意但更容易胡说；
- `T_temp = 1`：原样。

**代码对照** `minimal_chatgpt.py:187-200` / `minimal_chatgpt_numpy.py:356-365`：

```python
context = input_ids[:, -block_size:]             # 超出窗口只留最近的
logits, _ = self(context)
next_logits = logits[:, -1, :] / temperature     # 只取最后一个位置！
probs = softmax(next_logits, axis=-1)
next_id = np.random.choice(len(probs), p=probs)  # 按概率抽样
input_ids = np.concatenate([input_ids, [[next_id]]], axis=1)
```

**为什么只取 `logits[:, -1, :]`**：位置 i 的输出是"给定前 i 个字后，第 i+1 个字"的预测。最后一个位置正好对应"接在整段后面的字"。

**抽样 vs argmax**：`argmax` 每次选最大概率，容易陷入"的的的的"循环；按概率抽样更像真实语言，但也可能选到低概率字。生产系统还会用 top-k / nucleus(top-p) 采样和重复惩罚。

---

<a id="sec13"></a>

## 13. 代码地图：概念 → 两个实现的精确位置

> 行号以本仓库当前版本为准。读代码时建议左右开两个窗口：左边 PyTorch，右边 NumPy。

| 概念 | `minimal_chatgpt.py` | `minimal_chatgpt_numpy.py` |
|---|---|---|
| 语料 / 配置 | 32-37 / 65-75 | 24-29 / 54-60 |
| Tokenizer | 40-62 | 35-51 |
| GELU 及梯度 | `nn.GELU()` 131 | 66-79 |
| softmax 及梯度 | `F.softmax` 116,196 | 82-92 |
| 线性层及梯度 | `nn.Linear` | 98-130 |
| 嵌入层及梯度 | 164-165,176 | 133-156,337 |
| 多头拆分 | 101-110 | 209-218 |
| 打分 + 缩放 | 113 | 220 |
| 因果遮罩 | 98-99,115 | 222-223,248 |
| 注意力权重 / 汇总 | 116-121 | 224-228 |
| 注意力反传 | autograd | 233-265 |
| MLP | 124-137 | 274-293 |
| Block 前向 / 反传 | 150-154 | 305-317 |
| 最终 LN + 输出头 | 167-169,178 | 329-330,340-341 |
| 交叉熵及梯度 | 184 | 378-396 |
| 整体前向 + 反传 | 171-185 | 332-354 |
| AdamW | 217 | 402-426 |
| 采样批次 | 203-208 | 432-436 |
| 自回归生成 | 187-200 | 356-365 |
| 训练主循环 | 211-236 | 442-465 |

<a id="sec13-1"></a>

### 13.1 实例化走查：用现有代码的一段真实数据走一遍

下面所有数字都是从本仓库的 `minimal_chatgpt_numpy.py` 真实跑出来的（随机种子 42），不是编的。想复现就执行：

```python
import numpy as np
import minimal_chatgpt_numpy as m

np.random.seed(42)
tok = m.CharacterTokenizer(m.TEXT)
cfg = m.Config()
data = np.array(tok.encode(m.TEXT), dtype=np.int64)

model = m.MiniGPT(tok.vocab_size, cfg)       # 与 main() 一致：先建模型
x, y = m.get_batch(data, cfg, batch_size=1)  # 只取 1 条样本，方便观察
logits, loss = model.forward(x, y)
```

> 说明：`main()` 用 `batch_size=16`；这里改成 1 只是为了让打印结果短一点，流程完全一样。

**① 词表与参数规模**

```text
vocab_size = 52        参数总量 = 108,800
encode("你好，") = [13, 22, 51]
TEXT 前 12 个 ID = [13,22,51,30,33,3,5,25,25,39,45,44]
decode 回来       = "你好，我是一个小小的语言"
```

这里就能验证第 2 节的两个映射：字符 → ID → 字符，完全可逆。

**② 一个真实批次：`get_batch` 把输入右移一位**

```text
x.shape = (1, 32)      y.shape = (1, 32)
x[0] 前 8 个 ID = [51,30,33,3,5,25,25,39]   → "，我是一个小小的"
y[0] 前 8 个 ID = [30,33,3,5,25,25,39,45]   → "我是一个小小的语"
```

对照着看：`x[0,0] = 51`（"，"），而 `y[0,0] = 30`（"我"）。**输入第 t 位的答案就是 y 的第 t 位**，这正是 `get_batch`（`minimal_chatgpt_numpy.py:432-436`）里 `y = data[start+1 : start+block_size+1]` 的效果。32 个位置同时给出 32 个训练样本。

**③ 嵌入层：一个 ID 变成 64 维向量**

```text
x[0,0] = 51  →  e_0 = W_tok[51]  形状 (64,)
              p_0 = W_pos[0]     形状 (64,)
              x_0 = e_0 + p_0    形状 (64,)
整个 X 的形状 = (1, 32, 64)
```

注意这里没有"算出"某个具体数字：这两张表是**随机初始化、可学习**的参数。训练过程中唯一在变的就是这些数字。

**④ 注意力权重：因果遮罩确实生效**

取第 0 个 Block、第 0 个头、位置 `i=2`（当前字是"是"）的一行注意力权重：

```text
A[0, 0, 2, :6] = [0.3888, 0.3165, 0.2947, 0.0000, 0.0000, 0.0000, ...]
                     ↑       ↑       ↑       ↑       ↑       ↑
                    "，"    "我"    "是"   未来    未来    未来
这一行的和 = 1.000000
```

前三个允许看的位置拿到了全部权重（约 0.39 / 0.32 / 0.29），第 3 位及以后严格为 0 —— 这就是 `np.where(mask == 0, -1e10, scores)` 的效果。注意此时模型**还没训练**，这些权重只反映随机初始化，不代表任何语义理解。

**⑤ 输出层：logits → 概率 → 损失**

```text
logits[0, 0, :6] = [-0.431, 0.321, -0.671, 0.056, 0.555, 0.096]   # 形状 (1, 32, 52)
softmax 后概率   = [0.0118, 0.0250, 0.0093, 0.0192, 0.0317, 0.0200]
目标 y[0,0] = 30（"我"），它的概率 = 0.0162
loss = 4.0667
概率最高的三个 = "务" 0.046，"好" 0.039，"们" 0.036
```

随机猜 52 类时的理论损失是 `-ln(1/52) ≈ 3.95`，实测 4.07 正好在这一带：未训练时输出几乎均匀。训练 500 步后损失会下降，概率分布才会向正确答案集中。

**⑥ 梯度：交叉熵给出的训练信号**

`dlogits` 形状同样是 `(1, 32, 52)`。位置 0 的目标是 ID 30，所以：

```text
dlogits[0, 0, 30] = (0.0162 - 1) / 32 ≈ -0.0307   ← 负值：更新后"我"的 logit 会升高
其他类别          = p_i / 32 ≈ +0.0004            ← 正值：其余类别被压低
```

分母 32 = `B × T`，对应交叉熵里对 `N` 个位置取平均。这一条梯度就是第 9.4 节公式 `p - onehot` 的真实数值版本，之后它会沿第 10 节的链条一路回传。

**⑦ 生成：把预测接回输入**

提示词 `"你好，"` 编码为 `[13, 22, 51]`。`generate`（`minimal_chatgpt_numpy.py:356-365`）每次取 `logits[:, -1, :]` 抽样一个 ID 拼到末尾；未训练时抽到的是近似随机的字，训练后才会逐渐连贯。

**这一实例对应文档的哪些节**：①→第 2 节；③→第 3 节；④→第 5 节；⑤→第 9 节；⑥→第 10 节；⑦→第 12 节。

---

<a id="sec14"></a>

## 14. 超参数速查

| 参数 | 值 | 含义 |
|---|---|---|
| `block_size` | 32 | 上下文窗口 T |
| `n_embd` | 64 | 嵌入维度 d |
| `n_head` | 4 | 头数 h，必须整除 d |
| `n_layer` | 2 | Block 层数 L |
| `head_size` | 16 | d / h |
| `dropout` | 0.0 | 教学版关闭 |
| `batch_size` | 16 | 每批片段数 |
| 学习率 η | 3e-3 | AdamW |
| 训练步数 | 500 | 演示用，远不充分 |
| 生成温度 | 0.7 | 演示用 |

---

<a id="sec15"></a>

## 15. 常见疑问与误区汇总

1. **"注意力是不是理解了语义？"** 不是。它只算内积相关度并加权求和；"语义"来自训练后 `W_Q/W_K/W_V` 的数值。
2. **"为什么 QKV 是一个矩阵？"** 三个 `(d,d)` 拼成一个 `(d,3d)`，一次矩阵乘更省算力，梯度反传时再切开。
3. **"为什么遮罩用 `-∞` 或 `-1e10`？"** 让 `exp` 变 0，softmax 后权重严格为 0，梯度也是 0。
4. **"为什么生成时只取最后一个位置？"** 第 i 位的输出预测第 i+1 位；最后一位才是"下一个"。
5. **"LayerNorm 的 γ、β 初始为什么是 1 和 0？"** 这样初始时 `y = x̂`，不改变分布，训练再慢慢学。
6. **"Residual 的 `+` 为什么梯度是 `+ dout`？"** 因为 `∂(x+f(x))/∂x = I + f'(x)`。
7. **"交叉熵梯度为什么是 `p - onehot`？"** 见 9.4 的推导：`logΣexp` 的导数是 `p`。
8. **"NumPy 版算出的结果和 PyTorch 一样吗？"** 初始化分布一致（线性层均匀、嵌入正态），种子同为 42；反传公式一致，数值上应高度接近，浮点细节可能略有差异。
9. **"temperature 和 T（序列长度）是一个东西吗？"** 不是。前者控制采样随机性，后者是上下文长度。
10. **"这个模型能聊天吗？"** 不能。语料只有几行、训练 500 步、字符级分词；它只用来演示机制。真实 ChatGPT 还差子词分词、海量数据、更大模型、指令微调、偏好对齐和安全系统。

---

<a id="sec16"></a>

## 16. 自检清单（学完能答上来就懂了）

- [ ] 说出 `B/T/d/h/d_k/V` 分别是什么，以及 Q/K/V、S、A、O 的形状。
- [ ] 不查资料解释：为什么注意力要除以 `√d_k`、为什么要因果遮罩、为什么多头。
- [ ] 手算一遍第 5.5 节的例子。
- [ ] 写出 `softmax` 和交叉熵的梯度公式，并说明它们为什么长这样。
- [ ] 在代码里指出残差连接、`+ dout` 的对应位置。
- [ ] 说清 AdamW 的 m、v、偏置校正、解耦权重衰减各自的作用。
- [ ] 说清训练和生成在"输入是否完整"上的差别。
- [ ] 解释 temperature 改变的是哪一步。
- [ ] 对照代码地图，在两个版本里找到同一个概念的实现。

---

## 参考资料

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Transformer 原论文
- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) — GPT-2
- [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) — AdamW
- [Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415) — GELU
- 本仓库源码：`minimal_chatgpt.py`、`minimal_chatgpt_numpy.py`
- 配套动画：`minigpt_math_animation.mp4`（源码 `TEMP/minigpt_manim.py`）
