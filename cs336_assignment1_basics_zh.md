# CS336 作业 1（基础篇）：从零构建 Transformer 语言模型

**版本**：26.0.3  
**作者**：CS336 课程组（CS336 Staff）  
**学期**：2026 年春季（Spring 2026）

---

## 1 作业概述（Assignment Overview）

在本次作业中，你将从零开始构建训练一个标准 Transformer 语言模型（Language Model, LM）所需的全部组件，并训练若干模型。

### 你需要实现的组件（What you will implement）

1. 字节对编码（Byte-Pair Encoding, BPE）分词器（Tokenizer）（第 2 节）
2. Transformer 语言模型（LM）（第 3 节）
3. 交叉熵（Cross-Entropy）损失函数与 AdamW 优化器（第 4 节）
4. 训练循环（Training Loop），支持模型和优化器状态的序列化保存与加载（第 5 节）

### 你需要运行的任务（What you will run）

1. 在 TinyStories 数据集上训练 BPE 分词器。
2. 使用训练好的分词器对数据集进行编码，将其转换为整数 ID 序列。
3. 在 TinyStories 数据集上训练 Transformer 语言模型。
4. 使用训练好的 Transformer 语言模型生成文本样本并评估困惑度（Perplexity）。
5. 在 OpenWebText 上训练模型，并将你获得的困惑度结果提交至排行榜（Leaderboard）。

### 允许使用的库与工具（What you can use）

我们希望你从零开始构建每一个组件。特别地，除了以下几项之外，你**不得**使用 `torch.nn`、`torch.nn.functional` 或 `torch.optim` 中的任何定义：

- `torch.nn.Parameter`
- `torch.nn` 中的容器类（例如 `Module`、`ModuleList`、`Sequential` 等）[^1]
- `torch.optim.Optimizer` 基类

你可以使用 PyTorch 中的任何其他定义。如果你想使用某个函数或类但不确定是否被允许，欢迎在 Slack 上提问。若有疑问，请思考使用它是否违背了本作业“从零实现（from-scratch）”的核心精神。

[^1]: 完整列表请参见 `https://pytorch.org/docs/stable/nn.html#containers`。

### 关于 AI 工具的声明（Statement on AI tools）

AI 能够高度自主地完成作业中的许多部分，但这会让你更难深入参与并真正学到课程内容。

允许使用 AI 工具来回答高层次的概念性问题，或查询底层的编程文档（如函数签名和库 API）。但**禁止**使用 AI 工具来实现作业的任何部分，这既包括编程智能体（如 Cursor Agents、Codex、Claude Code），也包括 AI 自动补全（如 Cursor Tab、GitHub Copilot）。如果使用 AI 智能体，请确保它遵循仓库中提供的 `AGENTS.md` 文件；如果使用聊天机器人，也应附上所使用的提示词（prompt）。

我们强烈建议你在完成作业时关闭 IDE 中的 AI 自动补全功能（例如 Cursor Tab、GitHub Copilot；但非 AI 的常规代码补全，如函数名自动补全，完全没有问题）。往届学生反馈，关闭 AI 自动补全能让他们更深入地理解课程材料。

完整 AI 使用政策请参见课程文档。

### 代码结构说明（What the code looks like）

作业代码及本说明文档均托管在 GitHub 上：

`https://github.com/stanford-cs336/assignment1-basics`

请使用 `git clone` 克隆该仓库。如有更新，我们会通知你，以便你通过 `git pull` 获取最新版本。

1. `cs336_basics/*`：这是你编写代码的地方。注意其中原本没有实现代码——你可以完全从零自由组织实现！
2. `adapters.py`：你的代码必须提供一组规定好的功能。对于每一项功能（例如 scaled dot-product attention），请在对应的适配器函数（例如 `run_scaled_dot_product_attention`）中直接调用你自己的实现。**注意**：你在 `adapters.py` 中的修改不应包含实质性逻辑，它仅作为胶水代码（glue code）。
3. `test_*.py`：包含你必须通过的所有单元测试（例如 `test_scaled_dot_product_attention`），这些测试会调用 `adapters.py` 中定义的钩子函数。**请勿编辑测试文件。**

### 如何提交（How to submit）

提交时，请运行 `make_submission.sh` 以生成提交用的压缩包。如果你在目录中存放了大型数据文件或检查点（checkpoints）且不希望将它们打入提交压缩包，请务必将其添加到该脚本的排除列表中。

你需要向 Gradescope 提交以下文件：
- `writeup.pdf`：回答所有书面问题，请排版整洁。
- `code.zip`：包含你编写的全部代码。

如需提交至排行榜，请向以下仓库提交 Pull Request（PR）：

`https://github.com/stanford-cs336/assignment1-basics-leaderboard`

详细提交说明请参见排行榜仓库中的 `README.md`。

### 数据集获取方式（Where to get datasets）

本作业使用两个预处理好的数据集：TinyStories [R. Eldan et al., 2023] 和 OpenWebText [A. Gokaslan et al., 2019]。这两个数据集均为单个大型纯文本文件。

- 如果你是选修本课程的在校学生，可在计算资源指南（compute guide）中找到下载数据集的说明。
- 如果你是自学跟进本课程的同学，可以按照仓库中 `README.md` 里的命令下载这些文件。

> [!TIP]
> **低资源提示（Low-Resource Tip）：初始化（Init）**
>
> 在整个课程的作业说明中，我们都会提供在 GPU 资源较少甚至没有 GPU 的情况下完成部分作业的建议。例如，我们有时会建议缩小（**downscaling**）数据集或模型规模，或者说明如何在 Mac 集成 GPU 或 CPU 上运行训练代码。这些“低资源提示”会以提示框的形式呈现。即使你是可以使用课程服务器的斯坦福在校生，这些技巧也有助于更快迭代、节省时间，因此建议一并阅读！

> [!TIP]
> **低资源提示（Low-Resource Tip）：在 Apple Silicon 或 CPU 上完成作业 1**
>
> 使用课程组的参考实现代码，我们在配备 36 GB 内存的 Apple M4 Max 芯片上训练一个能生成较流畅文本的语言模型，在 Metal GPU（MPS）上只需不到 5 分钟，使用 CPU 也只需约 30 分钟。如果这些术语对你来说还比较陌生，不必担心！你只需要知道：只要你有一台较新的笔记本电脑，并且你的实现正确且高效，你就能够训练出一个能生成较流畅简单儿童故事的小型语言模型。
>
> 在后续章节中，我们会详细说明在 CPU 或 MPS 上需要做哪些调整。

---

## 2 字节对编码（BPE）分词器（Byte-Pair Encoding Tokenizer）

在作业的第一部分，我们将实现并训练一个字节级（byte-level）BPE 分词器 [R. Sennrich et al., 2016; C. Wang et al., 2019]。具体来说，我们会将任意（Unicode）字符串表示为字节序列，并在该字节序列上训练 BPE 分词器。随后，我们将使用该分词器把文本（字符串）编码为 token（整数序列），供语言模型使用。

### 2.1 Unicode 标准（The Unicode Standard）

Unicode 是一种文本编码标准，它将字符映射到整数类型的**码点（code points）**。截至 Unicode 17.0（2025 年 9 月发布），该标准共定义了涵盖 172 种文字系统的 159,801 个字符。例如，字符 `"s"` 的码点是 115（通常记作 `U+0073`，其中 `U+` 为约定前缀，`0073` 是 115 的十六进制表示），字符 `"牛"` 的码点是 29275。在 Python 中，可以使用 `ord()` 函数将单个 Unicode 字符转换为其整数码点；`chr()` 函数则将整数 Unicode 码点转换为对应字符的字符串：

```python
>>> ord('牛')
29275
>>> chr(29275)
'牛'
```

> [!IMPORTANT]
> **Problem (`unicode1`)：理解 Unicode（1 分）**
>
> (a) `chr(0)` 返回的是什么 Unicode 字符？  
> **提交要求（Deliverable）**：一句话回答。
>
> (b) 该字符的字符串表示（`__repr__()`）与其打印输出（printed representation）有何不同？  
> **提交要求（Deliverable）**：一句话回答。
>
> (c) 当该字符出现在文本中时会发生什么？你可以在 Python 解释器中尝试运行以下代码，看看结果是否符合你的预期：
> ```python
> >>> chr(0)
> >>> print(chr(0))
> >>> "this is a test" + chr(0) + "string"
> >>> print("this is a test" + chr(0) + "string")
> ```
> **提交要求（Deliverable）**：一句话回答。

### 2.2 Unicode 编码（Unicode Encodings）

尽管 Unicode 标准定义了字符到整数码点的映射，但直接在 Unicode 码点上训练分词器并不现实，因为词表会过于庞大（约 15 万项）且极其稀疏（许多字符非常罕见）。因此，我们会使用 **Unicode 编码（Unicode encoding）**，将 Unicode 字符转换为字节序列。Unicode 标准本身定义了三种编码：UTF-8、UTF-16 和 UTF-32，其中 UTF-8 是互联网上的主导编码（超过 98% 的网页使用 UTF-8）。

在 Python 中，可以使用 `encode()` 将 Unicode 字符串编码为 UTF-8。要获取 Python `bytes` 对象底层的字节值，可以对其进行迭代（例如调用 `list()`）。最后，可以使用 `decode()` 将 UTF-8 字节串解码回 Unicode 字符串：

```python
>>> test_string = "hello! こんにちは!"
>>> utf8_encoded = test_string.encode("utf-8")
>>> print(utf8_encoded)
b'hello! \xe3\x81\x93\xe3\x82\x93\xe3\x81\xab\xe3\x81\xa1\xe3\x81\xaf!'
>>> print(type(utf8_encoded))
<class 'bytes'>
>>> # Get the byte values for the encoded string (integers from 0 to 255).
>>> list(utf8_encoded)
[104, 101, 108, 108, 111, 33, 32, 227, 129, 147, 227, 130, 147, 227, 129, 171, 227, 129,
161, 227, 129, 175, 33]
>>> # One byte does not necessarily correspond to one Unicode character!
>>> print(len(test_string))
13
>>> print(len(utf8_encoded))
23
>>> print(utf8_encoded.decode("utf-8"))
hello! こんにちは!
```

通过将 Unicode 码点转换为字节序列（例如通过 UTF-8 编码），我们本质上是把码点序列（具有 159,801 个有效值的 21 位整数）转换成了字节值序列（范围在 0 到 255 之间的整数）。长度为 256 的字节词表要易于管理**得多**。使用字节级分词时，我们完全无需担心词表外（out-of-vocabulary, OOV）token 的问题，因为任何输入文本都可以表示为 0 到 255 的整数序列。

> [!IMPORTANT]
> **Problem (`unicode2`)：Unicode 编码（3 分）**
>
> (a) 为什么更倾向于在 UTF-8 编码的字节上训练分词器，而不是在 UTF-16 或 UTF-32 上？对比不同输入字符串在这些编码下的输出结果可能会有所帮助。  
> **提交要求（Deliverable）**：一到两句话回答。
>
> (b) 考虑下面这个（错误的）函数，它的意图是将 UTF-8 字节串解码为 Unicode 字符串。为什么该函数是错误的？请提供一个会使该函数产生错误结果的输入字节串示例。
> ```python
> def decode_utf8_bytes_to_str_wrong(bytestring: bytes):
>     return "".join([bytes([b]).decode("utf-8") for b in bytestring])
>
> >>> decode_utf8_bytes_to_str_wrong("hello".encode("utf-8"))
> 'hello'
> ```
> **提交要求（Deliverable）**：给出一个使 `decode_utf8_bytes_to_str_wrong` 产生错误结果的输入字节串示例，并用一句话解释该函数为何错误。
>
> (c) 请给出一个无法解码为任何 Unicode 字符的双字节序列（two-byte sequence）。  
> **提交要求（Deliverable）**：一个示例，附一句话解释。

### 2.3 子词分词（Subword Tokenization）

虽然字节级分词可以缓解词级（word-level）分词器面临的 OOV 问题，但将文本直接切分为字节会导致输入序列极长。这会拖慢模型训练速度：一个包含 10 个词的句子在词级语言模型中可能只有 10 个 token 长，但在字符级/字节级模型中可能长达 50 个甚至更多 token（取决于词长）。处理更长的序列在模型的每一步都需要更多计算量；此外，在字节序列上进行语言建模也更困难，因为更长的输入序列会在数据中引入更长距离的依赖关系。

**子词分词（Subword tokenization）**是词级分词器与字节级分词器之间的折中方案。注意到字节级分词器的词表有 256 个条目（字节值 0 到 255）。子词分词器以更大的词表规模换取对输入字节序列更高的压缩率。例如，如果字节序列 `b'the'` 在原始训练文本中频繁出现，为其分配一个词表项就可以将这个 3-token 序列压缩为单个 token。

我们如何选择要加入词表的子词单元？R. Sennrich et al. [3] 提出使用**字节对编码（Byte-Pair Encoding, BPE; P. Gage [5]）**——一种迭代地将最频繁出现的相邻字节对替换（“合并 / merge”）为一个新的未使用索引的压缩算法。注意，该算法通过向词表添加子词 token 来最大化输入序列的压缩程度：只要某个词在输入文本中出现得足够频繁，它最终就会被表示为一个单独的子词单元。

词表由 BPE 构建而成的子词分词器通常称为 **BPE 分词器（BPE tokenizer）**。在本次作业中，我们将实现一个**字节级 BPE 分词器（byte-level BPE tokenizer）**，其词表项由单个字节或合并后的字节序列组成，从而兼顾 OOV 处理能力与可控的输入序列长度。构建 BPE 分词器词表的过程称为“训练（training）”BPE 分词器。

### 2.4 BPE 分词器训练（BPE Tokenizer Training）

BPE 分词器的训练流程包含三个主要步骤。

#### 词表初始化（Vocabulary initialization）
分词器词表是字节串 token 到整数 ID 的一对一映射。由于我们训练的是字节级 BPE 分词器，初始词表就是所有单字节的集合。因为共有 256 种可能的字节值，所以初始词表大小为 256。

#### 预分词（Pre-tokenization）
有了初始词表后，原则上你可以直接统计文本中相邻字节出现的频次，并从频次最高的字节对开始合并。然而，这样做在计算上非常昂贵，因为每次合并都需要遍历整个语料库。此外，直接在整个语料库上跨边界合并字节，可能会产生仅在标点符号上有差异的 token（例如 `dog!` 与 `dog.`）。这些 token 会被分配完全不同的 token ID，尽管它们语义高度相似（仅相差一个标点）。

为避免这些问题，我们对语料库进行**预分词（pre-tokenization）**。你可以将其理解为对语料库做一次粗粒度切分，从而帮助我们高效统计字符对的出现次数。例如，单词 `'text'` 可能是一个出现了 10 次的 pre-token。统计 `'t'` 和 `'e'` 相邻出现的次数时，我们只需看到 `'text'` 中 `'t'` 与 `'e'` 相邻，便可以直接将它们的计数加上 10，而无需反复扫描整个语料库。由于我们训练的是字节级 BPE 模型，每个 pre-token 都表示为 UTF-8 字节序列。

R. Sennrich et al. [3] 的原始 BPE 实现仅通过按空格切分（即 `s.split(" ")`）来进行预分词。这种方式在基于 SentencePiece 的分词器中仍然常见（例如 Llama 1 和 Llama 2 的分词器）。

大多数现代分词器采用基于正则表达式（regex-based）的预分词器，这一做法源自 GPT-2（A. Radford et al. [6]）。我们将使用原始正则的一个稍加美化的版本，取自 `github.com/openai/tiktoken/pull/234/files`：

```python
>>> PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
```

你可以交互式地用这个预分词器切分一些文本，以直观了解其行为：

```python
>>> # requires `regex` package
>>> import regex as re
>>> re.findall(PAT, "some text that i'll pre-tokenize")
['some', ' text', ' that', ' i', "'ll", ' pre', '-', 'tokenize']
```

不过在你编写正式代码时，应该使用 `re.finditer`，以避免在构建 pre-token 到频次的映射表时把所有切分出的词一次性全部存入内存。

#### 计算 BPE 合并（Compute BPE merges）
将输入文本切分为 pre-token 并将每个 pre-token 表示为 UTF-8 字节序列后，我们就可以计算 BPE 合并（即训练 BPE 分词器）。从高层次看，BPE 算法迭代地统计每一对相邻字节的频次，找出频次最高的字节对 `("A", "B")`，并将所有出现的该高频字节对 `("A", "B")` 合并（merge），即替换为新 token `"AB"`。这个新合并的 token 会被加入词表；因此，BPE 训练完成后的最终词表大小等于初始词表大小（本作业中为 256）加上训练期间执行的 BPE 合并次数（以及特殊 token 数量）。出于训练效率考虑，我们**不考虑跨越 pre-token 边界的字节对**[^2]。

在计算合并时，如果多个字节对的频次并列最高，则**确定性地选择字典序更大（lexicographically greater）的字节对**来打破平局。例如，如果 `("A", "B")`、`("A", "C")`、`("B", "ZZ")` 和 `("BA", "A")` 的频次并列最高，我们应合并 `("BA", "A")`：

```python
>>> max([("A", "B"), ("A", "C"), ("B", "ZZ"), ("BA", "A")])
('BA', 'A')
```

[^2]: 注意，R. Sennrich et al. [3] 的原始 BPE 公式中要求包含一个词尾标记（end-of-word token）。在训练字节级 BPE 模型时我们不添加词尾标记，因为所有字节（包括空白符和标点符号）都已经包含在模型词表中；由于显式表示了空格和标点，学到的 BPE 合并会自然地体现词边界。

#### 特殊 Token（Special tokens）
通常会有一些字符串（例如 `<|endoftext|>`）用于编码元数据（例如文档之间的边界）。编码文本时，往往希望将这些字符串视为“特殊 token（special tokens）”，永远不要将它们拆分成多个 token（即始终保留为单个 token）。例如，序列结束标记 `<|endoftext|>` 应当始终作为单个 token（单个整数 ID）保留，这样我们才知道语言模型何时应该停止生成。这些特殊 token 必须被添加到词表中，以便拥有固定的对应 token ID。

R. Sennrich et al. [3] 中的 Algorithm 1 给出了一个低效版本的 BPE 分词器训练实现（基本就是按照上述步骤实现的）。作为第一个练习，你可以先实现并测试这一版本，以检验自己的理解。

> [!NOTE]
> **Example (`bpe_example`)：BPE 训练示例**
>
> 以下是来自 R. Sennrich et al. [3] 的一个简化示例。假设语料库包含以下文本：
> ```text
> low low low low low
> lower lower widest widest widest
> newest newest newest newest newest newest
> ```
> 且词表包含一个特殊 token `<|endoftext|>`。
>
> **词表（Vocabulary）**  
> 我们用特殊 token `<|endoftext|>` 和 256 个字节值初始化词表。
>
> **预分词（Pre-tokenization）**  
> 为简化起见并聚焦于合并过程，本例假设预分词仅按空格切分。预分词并计数后，我们得到频次表：
> ```text
> {low: 5, lower: 2, widest: 3, newest: 6}
> ```
> 将其表示为 `dict[tuple[bytes, ...], int]` 会很方便，例如 `{(l,o,w): 5, ...}`。注意，在 Python 中即便是单个字节也是一个 `bytes` 对象——Python 中没有表示单个字节的 `byte` 类型，正如没有表示单个字符的 `char` 类型一样。
>
> **合并（Merges）**  
> 首先查看每一对相邻字节，并对它们所在词的频次求和，得到：
> `{lo: 7, ow: 7, we: 8, er: 2, wi: 3, id: 3, de: 3, es: 9, st: 9, ne: 6, ew: 6}`。
> 其中 `('e', 's')` 和 `('s', 't')` 频次并列为 9，因此我们选择字典序更大的字节对 `('s', 't')`。接着合并各 pre-token，得到：
> `{(l,o,w): 5, (l,o,w,e,r): 2, (w,i,d,e,st): 3, (n,e,w,e,st): 6}`。
>
> 第二轮中，`(e, st)` 是最常见的字节对（计数为 9），合并后得到：
> `{(l,o,w): 5, (l,o,w,e,r): 2, (w,i,d,est): 3, (n,e,w,est): 6}`。
> 如此继续，最终得到的合并序列为：
> `['s t', 'e st', 'o w', 'l ow', 'w est', 'n e', 'ne west', 'w i', 'wi d', 'wid est', 'low e', 'lowe r']`。
>
> 如果我们只执行 6 次合并，则合并列表为 `['s t', 'e st', 'o w', 'l ow', 'w est', 'n e']`，词表元素为：
> `[<|endoftext|>, [...256 BYTE CHARS], st, est, ow, low, west, ne]`。
>
> 使用该词表和合并列表，单词 `newest` 将被分词为 `[ne, west]`。

### 2.5 BPE 分词器训练实验（Experimenting with BPE Tokenizer Training）

接下来，我们在 TinyStories 数据集上训练一个字节级 BPE 分词器。获取/下载数据集的说明见第 1 节。在动手之前，建议先查看一下 TinyStories 数据集的内容，对数据有个直观认识。

#### 并行化预分词（Parallelizing pre-tokenization）
你会发现预分词步骤是一个主要性能瓶颈。你可以使用 Python 内置的 `multiprocessing` 库来并行加速预分词。具体而言，我们建议在并行实现预分词时，对语料库进行分块（chunk），并确保分块边界恰好位于某个特殊 token 的起始位置。你可以直接原样使用以下链接中的起始代码来获取分块边界，然后将各块分发给不同进程处理：

`https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_basics/pretokenization_example.py`

这种分块方式总是合法的，因为我们绝不希望跨越文档边界进行合并。在本作业范围内，你始终可以按这种方式切分，无需担心遇到不包含 `<|endoftext|>` 的超大语料库这类边界情况。

#### 预分词前移除特殊 Token（Removing special tokens before pre-tokenization）
在用正则表达式（配合 `re.finditer`）运行预分词之前，应先从语料库（或并行实现中的每个分块）中剔除所有特殊 token。请务必**按特殊 token 进行切分（split）**，确保它们所分隔的文本之间不会发生跨边界合并。例如，如果语料库（或分块）形如 `[Doc 1]<|endoftext|>[Doc 2]`，你应该在 `<|endoftext|>` 处切分，然后分别对 `[Doc 1]` 和 `[Doc 2]` 进行预分词，从而避免跨文档边界合并。换言之，特殊 token 在训练期间定义了硬性的切分边界，但它们本身不应参与合并频次统计。这可以通过 `re.split` 配合 `"|".join(special_tokens)` 作为分隔符来实现（注意要谨慎使用 `re.escape`，因为特殊 token 中可能包含 `|` 字符）。测试 `test_train_bpe_special_tokens` 会对此进行检验。

#### 优化合并步骤（Optimizing the merging step）
前面简化示例中的朴素 BPE 训练实现之所以慢，是因为每次合并都要遍历所有字节对以找出频次最高的字节对。但实际上，每次合并后，只有与被合并字节对**重叠**的那些字节对的计数会发生变化。因此，可以通过为所有字节对的计数建立索引并在每次合并后增量更新这些计数，而不是每次都重新遍历所有字节对来统计频次，从而大幅提升 BPE 训练速度。这种缓存/增量更新策略能带来显著加速，不过需要注意：BPE 训练的合并部分在 Python 中是**不可**并行化的。

> [!TIP]
> **低资源提示（Low-Resource Tip）：性能分析（Profiling）**
>
> 你应该使用 `cProfile` 或 `py-spy` 等性能分析工具来定位实现中的瓶颈，并集中精力优化这些瓶颈。

> [!TIP]
> **低资源提示（Low-Resource Tip）：“降维调试（Downscaling）”**
>
> 不要一上来就在完整的 TinyStories 数据集上训练分词器，我们建议先在一小部分数据（“调试数据集 / debug dataset”）上进行训练。例如，可以先在 TinyStories 验证集上训练，它只包含 2.2 万篇文档，而不是完整训练集的 212 万篇。这体现了开发过程中尽可能“降维（downscaling）”以加快迭代速度的通用策略：比如使用更小的数据集、更小的模型等。选择调试数据集规模或超参数配置时需要仔细权衡：调试集既要大到足以复现完整配置中的相同瓶颈（从而使你的优化能够泛化），又不能大到跑一次要花太长时间。

> [!IMPORTANT]
> **Problem (`train_bpe`)：BPE 分词器训练（15 分）**
>
> **提交要求（Deliverable）**：编写一个函数，给定输入文本文件的路径，训练一个（字节级）BPE 分词器。你的 BPE 训练函数至少应接受以下输入参数：
>
> **输入（Input）**
> - `input_path: str`：包含 BPE 分词器训练数据的文本文件路径。
> - `vocab_size: int`：正整数，定义最终词表的最大容量（包含初始字节词表、合并产生的新词表项以及所有特殊 token）。
> - `special_tokens: list[str]`：要加入词表的特殊字符串列表。训练期间，将其视为硬性边界以防止跨特殊 token 合并，且在统计合并频次时不包含它们。
>
> 你的 BPE 训练函数应返回生成的词表和合并列表：
>
> **输出（Output）**
> - `vocab: dict[int, bytes]`：分词器词表，从 `int`（词表中的 token ID）映射到 `bytes`（token 字节串）。
> - `merges: list[tuple[bytes, bytes]]`：训练产生的 BPE 合并列表。列表中的每一项是一个字节二元组 `(<token1>, <token2>)`，表示 `<token1>` 与 `<token2>` 进行了合并。合并列表应按创建顺序排列。
>
> 要用我们提供的测试验证你的 BPE 训练函数，需先实现测试适配器 `[adapters.run_train_bpe]`，然后运行 `uv run pytest tests/test_train_bpe.py`。你的实现应能通过全部测试。
>
> （可选，但这可能耗时较多）你也可以用系统级语言实现训练方法的关键部分，例如 C++（可考虑 `cppyy` 或 `nanobind`）或 Rust（使用 `PyO3`）。如果这样做，请注意哪些操作需要拷贝数据、哪些可以直接读取 Python 内存，并务必留下编译说明或确保仅通过 `pyproject.toml` 即可构建。另外请注意，GPT-2 的正则表达式在大多数正则引擎中支持不佳，且在支持的引擎中往往过慢。经验证，Oniguruma 速度尚可且支持负向前瞻（negative lookahead），但 Python 中的 `regex` 包甚至还要更快。

> [!IMPORTANT]
> **Problem (`train_bpe_tinystories`)：在 TinyStories 上训练 BPE（2 分）**
>
> (a) 在 TinyStories 数据集上训练一个字节级 BPE 分词器，最大词表大小设为 10,000。请确保将 TinyStories 的 `<|endoftext|>` 特殊 token 加入词表。将生成的词表和合并列表序列化保存到磁盘以便进一步检查。训练耗时和内存占用分别是多少？词表中最长的 token 是什么？它合理吗？  
> **资源要求**：$\le 30$ 分钟（无 GPU），$\le 30\text{ GB}$ 内存  
> **提示（Hint）**：在预分词阶段使用 `multiprocessing`，并利用以下两个事实，你应该能够在 2 分钟以内完成 BPE 训练：
> 1. `<|endoftext|>` token 用于分隔数据文件中的文档。
> 2. 在应用 BPE 合并之前，将 `<|endoftext|>` 作为特殊情况单独处理。
>
> **提交要求（Deliverable）**：一到两句话回答。
>
> (b) 对你的代码进行性能分析（profile）。分词器训练过程中哪一部分耗时最多？  
> **提交要求（Deliverable）**：一到两句话回答。

接下来，我们将在 OpenWebText 数据集上尝试训练字节级 BPE 分词器。同样，建议先浏览一下数据集以了解其内容。

> [!IMPORTANT]
> **Problem (`train_bpe_expts_owt`)：在 OpenWebText 上训练 BPE（2 分）**
>
> (a) 在 OpenWebText 数据集上训练一个字节级 BPE 分词器，最大词表大小设为 32,000。将生成的词表和合并列表序列化保存到磁盘以便进一步检查。词表中最长的 token 是什么？它合理吗？  
> **资源要求**：$\le 12$ 小时（无 GPU），$\le 100\text{ GB}$ 内存  
> **提交要求（Deliverable）**：一到两句话回答。
>
> (b) 比较并对比在 TinyStories 与 OpenWebText 上训练得到的分词器。  
> **提交要求（Deliverable）**：一到两句话回答。

### 2.6 BPE 分词器：编码与解码（BPE Tokenizer: Encoding and Decoding）

在上一部分中，我们实现了在输入文本上训练 BPE 分词器的函数，得到了词表和 BPE 合并列表。现在，我们将实现一个 BPE 分词器类，它能够加载给定的词表与合并列表，并用它们实现文本与 token ID 之间的编码和解码。

#### 2.6.1 文本编码（Encoding text）
使用 BPE 对文本进行编码的过程与训练 BPE 词表的过程相呼应，主要包含以下步骤：

- **步骤 1：预分词（Pre-tokenize）**。首先对输入序列进行预分词，并将每个 pre-token 表示为 UTF-8 字节序列，与 BPE 训练时一致。我们将在每个 pre-token 内部将这些字节合并为词表元素，彼此独立处理（不跨 pre-token 边界合并）。
- **步骤 2：应用合并（Apply the merges）**。随后取出 BPE 训练阶段生成的词表元素合并序列，**严格按照创建顺序**依次应用到各 pre-token 上。

> [!NOTE]
> **Example (`bpe_encoding`)：BPE 编码示例**
>
> 例如，假设输入字符串为 `'the cat ate'`，词表为 `{0: b' ', 1: b'a', 2: b'c', 3: b'e', 4: b'h', 5: b't', 6: b'th', 7: b' c', 8: b' a', 9: b'the', 10: b' at'}`，学到的合并列表为 `[(b't', b'h'), (b' ', b'c'), (b' ', b'a'), (b'th', b'e'), (b' a', b't')]`。首先，预分词器会将该字符串切分为 `['the', ' cat', ' ate']`，然后我们对每个 pre-token 依次应用 BPE 合并。
>
> 第一个 pre-token `'the'` 初始表示为 `[b't', b'h', b'e']`。查看合并列表，找到第一个可应用的合并 `(b't', b'h')`，将其变为 `[b'th', b'e']`。接着回到合并列表，找到下一个可应用的合并 `(b'th', b'e')`，将其变为 `[b'the']`。最后再检查合并列表，没有更多可应用的合并（整个 pre-token 已合并为单个 token），合并结束。对应的整数序列为 `[9]`。
>
> 对剩余 pre-token 重复此过程：`' cat'` 合并后变为 `[b' c', b'a', b't']`，对应整数序列 `[7, 1, 5]`；最后一个 pre-token `' ate'` 合并后变为 `[b' at', b'e']`，对应整数序列 `[10, 3]`。因此，输入字符串最终的编码结果为 `[9, 7, 1, 5, 10, 3]`。

#### 特殊 Token（Special tokens）
你的分词器在编码文本时应能正确处理用户自定义的特殊 token（在构造分词器时传入）。

#### 内存考量（Memory considerations）
假设我们要对一个无法一次性装入内存的大型文本文件进行分词。为了高效处理这种大文件（或任何其他数据流），需要将其分成可管理的小块并逐块处理，使内存复杂度保持为常数级，而非与文本大小成线性关系。在此过程中，必须确保不会把一个 token 截断在块边界两侧，否则得到的分词结果将与一次性读入内存的朴素方法不一致。

#### 2.6.2 文本解码（Decoding text）
要将整数 token ID 序列解码回原始文本，只需查找每个 ID 在词表中对应的条目（字节序列），将它们拼接在一起，再把字节串解码为 Unicode 字符串即可。注意，输入的 ID 序列并不一定能映射为合法的 Unicode 字符串（因为用户可能传入任意整数 ID 序列）。当输入的 token ID 无法构成合法的 Unicode 字符串时，应当使用官方的 Unicode 替换字符 `U+FFFD` 来替换损坏的字节[^3]。`bytes.decode` 的 `errors` 参数控制如何处理 Unicode 解码错误，使用 `errors='replace'` 会自动将非法字节替换为替换字符。

[^3]: 关于 Unicode 替换字符的更多信息，请参见 `https://en.wikipedia.org/wiki/Specials_(Unicode_block)#Replacement_character`。

> [!IMPORTANT]
> **Problem (`tokenizer`)：实现分词器（15 分）**
>
> **提交要求（Deliverable）**：实现一个 `Tokenizer` 类，给定词表和合并列表，能够将文本编码为整数 ID，并将整数 ID 解码回文本。你的分词器还应支持用户提供的特殊 token（如果它们尚未在词表中，则追加到词表末尾）。我们推荐如下接口：
>
> - `def __init__(self, vocab, merges, special_tokens=None)`：根据给定的词表、合并列表以及（可选的）特殊 token 列表构造分词器。接受以下参数：
>   - `vocab: dict[int, bytes]`
>   - `merges: list[tuple[bytes, bytes]]`
>   - `special_tokens: list[str] | None = None`
> - `def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None)`：类方法，从序列化的词表文件和合并列表文件（格式与你的 BPE 训练代码输出一致）以及（可选的）特殊 token 列表构造并返回一个 `Tokenizer`。接受以下额外参数：
>   - `vocab_filepath: str`
>   - `merges_filepath: str`
>   - `special_tokens: list[str] | None = None`
> - `def encode(self, text: str) -> list[int]`：将输入文本编码为 token ID 序列。
> - `def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]`：给定一个字符串可迭代对象（例如 Python 文件句柄），返回一个惰性生成（lazily yields）token ID 的生成器。这是对无法直接装入内存的大文件进行内存高效分词所必需的。
> - `def decode(self, ids: list[int]) -> str`：将 token ID 序列解码为文本。
>
> 要测试你的 `Tokenizer`，请先实现测试适配器 `[adapters.get_tokenizer]`，然后运行 `uv run pytest tests/test_tokenizer.py`。你的实现应能通过所有测试。

### 2.7 实验（Experiments）

> [!IMPORTANT]
> **Problem (`tokenizer_experiments`)：分词器实验（4 分）**
>
> (a) 分别从 TinyStories 和 OpenWebText 中随机采样 10 篇文档。使用你之前训练好的 TinyStories（词表大小 10K）和 OpenWebText（词表大小 32K）分词器，将各自采样的文档编码为整数 ID。两个分词器的压缩率（compression ratio，单位：bytes/token）分别是多少？  
> **提交要求（Deliverable）**：一到两句话回答。
>
> (b) 如果用 TinyStories 分词器去对 OpenWebText 的采样文档进行分词，会发生什么？对比压缩率并/或定性描述所发生的现象。  
> **提交要求（Deliverable）**：一到两句话回答。
>
> (c) 估算你实现的分词器的吞吐量（throughput，例如单位：bytes/second）。用它对 The Pile 数据集（825GB 文本）进行分词需要多长时间？  
> **提交要求（Deliverable）**：一到两句话回答。
>
> (d) 使用你的 TinyStories 和 OpenWebText 分词器，分别将对应的训练集和验证集（development datasets）编码为整数 token ID 序列，供后续训练语言模型使用。我们建议将 token ID 序列化为数据类型为 `uint16` 的 NumPy 数组。为什么 `uint16` 是一个合适的选择？  
> **提交要求（Deliverable）**：一到两句话回答。

---

## 3 Transformer 语言模型架构（Transformer Language Model Architecture）

语言模型接收一批整数 token ID 序列作为输入（即形状为 `(batch_size, sequence_length)` 的 `torch.Tensor`），并返回词表上的（批量）归一化概率分布（即形状为 `(batch_size, sequence_length, vocab_size)` 的 PyTorch Tensor），其中每个输入 token 位置对应的是对**下一个词**的预测分布。训练语言模型时，我们利用这些下一词预测来计算真实下一词与预测下一词之间的交叉熵损失。推理（inference）生成文本时，我们取最后一个时间步（即序列最后一项）的下一词预测分布来生成下一个 token（例如取概率最大的 token、按分布采样等），将生成的 token 追加到输入序列末尾，如此循环。

在作业的这一部分，你将从零构建这一 Transformer 语言模型。我们先从高层次介绍模型整体结构，再逐步展开各个组件的实现细节。

### 3.1 Transformer LM

给定一个 token ID 序列，Transformer 语言模型先通过输入嵌入层（input embedding）将 token ID 转换为稠密向量，接着将嵌入后的 token 依次送入 `num_layers` 个 Transformer 块（Transformer blocks），最后通过最终归一化层和一个可学习的线性投影层（“output embedding” 或 “LM head”）生成预测下一 token 的 logits。整体结构示意如图 1 所示。

```mermaid
flowchart BT
    Inputs["Inputs"] --> Emb["Token Embedding"]
    Emb --> B1["Transformer Block 1"]
    B1 --> Dots["... (num_layers Transformer Blocks)"]
    Dots --> BN["Transformer Block N"]
    BN --> Norm["Norm"]
    Norm --> Linear["Linear (Output Embedding)"]
    Linear --> Softmax["Softmax"]
    Softmax --> Out["Output Probabilities"]
```
*图 1：Transformer 语言模型整体架构示意图。*

```mermaid
flowchart BT
    In["Input tensor (batch_size, seq_len, d_model)"] --> Norm1["Norm"]
    Norm1 --> Attn["Causal Multi-Head Self-Attention w/ RoPE"]
    In --> Add1["Add"]
    Attn --> Add1
    Add1 --> Norm2["Norm"]
    Norm2 --> FFN["Position-Wise Feed-Forward"]
    Add1 --> Add2["Add"]
    FFN --> Add2
    Add2 --> Out["Output tensor (batch_size, seq_len, d_model)"]
```
*图 2：Pre-norm Transformer 块结构示意图。*

#### Token 嵌入（Token Embeddings）
第一步，Transformer 将（批量）token ID 序列**嵌入（embed）**为包含 token 身份信息的向量序列（图 1 中的 `Token Embedding` 模块）。

具体而言，给定 token ID 序列，Transformer 语言模型使用 token 嵌入层生成向量序列。嵌入层接收形状为 `(batch_size, sequence_length)` 的整数张量，输出形状为 `(batch_size, sequence_length, d_model)` 的向量序列。

#### Pre-norm Transformer 块（Pre-norm Transformer Block）
嵌入之后，激活值会经过若干结构完全相同的神经网络层。标准的仅解码器（decoder-only）Transformer 语言模型由 `num_layers` 个相同层（通常称为 Transformer “块 / blocks”）堆叠而成。每个 Transformer 块接收形状为 `(batch_size, sequence_length, d_model)` 的输入，并返回同样形状 `(batch_size, sequence_length, d_model)` 的输出。每个块内部先沿序列维度聚合信息（通过自注意力机制 self-attention），再对其进行非线性变换（通过前馈网络 feed-forward layers）。

经过 `num_layers` 个 Transformer 块后，我们将最终的激活值转换为词表上的概率分布。

我们将实现 **“pre-norm” Transformer 块**（详见第 3.4 节），它额外要求在最后一个 Transformer 块之后再施加一次层归一化（layer normalization，详见下文），以确保输出具有恰当的数值尺度。

完成这一最终归一化后，我们使用标准的可学习线性变换将 Transformer 块的输出转换为预测下一 token 的 logits（参见例如 A. Radford et al. [7] 公式 2）。

### 3.2 附注：批处理、Einsum 与高效计算（Remark: Batching, Einsum and Efficient Computation）

在整个 Transformer 中，我们会反复对许多“类批量（batch-like）”输入执行相同的计算。以下是几个常见例子：

- **批量样本（Elements of a batch）**：对批次中的每个样本执行相同的 Transformer 前向操作。
- **序列长度（Sequence length）**：诸如 RMSNorm 和前馈网络等“逐位置（position-wise）”操作在序列的每个位置上执行完全相同的计算。
- **注意力头（Attention heads）**：在“多头（multi-headed）”注意力中，注意力计算在各个注意力头上批量并行执行。

拥有一种既能充分利用 GPU、又清晰易读的写法来表达这类操作非常有帮助。许多 PyTorch 操作都支持在张量最前面带有额外的“类批量”维度，并能高效地跨这些维度重复/广播计算。

例如，假设我们要执行一个逐位置的批量操作：有一个形状为 `(batch_size, sequence_length, d_model)` 的“数据张量” $D$，希望与一个形状为 `(d_model, d_model)` 的矩阵 $A$ 做批量向量-矩阵乘法。此时直接写 `D @ A` 就会执行批量矩阵乘法（PyTorch 中的高效原语），自动在 `(batch_size, sequence_length)` 维度上进行批处理。

因此，在编写函数时，最好始终假设输入可能带有任意数量的前置类批量维度，并将这些维度保留在 PyTorch 张量形状的最前面。为了把张量整理成适合这种批处理的形状，往往需要多次调用 `view`、`reshape` 和 `transpose`，这既繁琐又容易让代码和张量形状变得难以阅读。

更优雅的做法是使用 `torch.einsum` 中的 **einsum 记法**，或者直接使用框架无关的库如 `einops` 或 `einx`。其中的两个核心操作是：
- `einsum`：可以对任意维度的输入张量执行张量缩并（tensor contractions）；
- `rearrange`：可以对任意维度进行重排、拼接和拆分。

事实上，机器学习中几乎所有操作都是维度变换（dimension juggling）与张量缩并的组合，偶尔穿插一些（通常是逐元素的）非线性函数。这意味着使用 einsum 记法可以让你的代码更具可读性和灵活性。

我们**强烈建议**在本课程中学习并使用 einsum 记法。此前未接触过 einsum 的同学可以先使用 `einops`，已经熟悉 `einops` 的同学可以学习更通用的 `einx`[^4]。这两个包均已预装在我们提供的环境中。

下面给出几个 einsum 记法的使用示例（作为 `einops` 官方文档的补充，建议先阅读官方文档）。

[^4]: 值得注意的是，虽然 `einops` 社区支持非常完善，但 `einx` 尚未经过同等程度的实战检验。如果你在 `einx` 中遇到任何限制或 bug，可以随时退回到 `einops` 搭配常规 PyTorch 写法。

> [!NOTE]
> **Example (`einstein_example1`)：使用 `einops.einsum` 进行批量矩阵乘法**
>
> ```python
> import torch
> from einops import rearrange, einsum
>
> ## Basic implementation
> Y = D @ A.T
> # Hard to tell the input and output shapes and what they mean.
> # What shapes can D and A have, and do any of these have unexpected behavior?
>
> ## Einsum is self-documenting and robust
> #               D                        A           ->           Y
> Y = einsum(D, A, "batch sequence d_in, d_out d_in -> batch sequence d_out")
>
> ## Or, a batched version where D can have any leading dimensions but A is constrained.
> Y = einsum(D, A, "... d_in, d_out d_in -> ... d_out")
> ```

> [!NOTE]
> **Example (`einstein_example2`)：使用 `einops.rearrange` 进行广播操作**
>
> 假设有一批图像，我们希望根据一组缩放因子为每张图像生成 10 个不同暗度的版本：
>
> ```python
> images = torch.randn(64, 128, 128, 3) # (batch, height, width, channel)
> dim_by = torch.linspace(start=0.0, end=1.0, steps=10)
>
> ## Reshape and multiply
> dim_value = rearrange(dim_by, "dim_value -> 1 dim_value 1 1 1")
> images_rearr = rearrange(images, "b height width channel -> b 1 height width channel")
> dimmed_images = images_rearr * dim_value
>
> ## Or in one go:
> dimmed_images = einsum(
>     images, dim_by,
>     "batch height width channel, dim_value -> batch dim_value height width channel"
> )
> ```

> [!NOTE]
> **Example (`einstein_example3`)：使用 `einops.rearrange` 进行像素混合（Pixel mixing）**
>
> 假设有一批图像表示为形状 `(batch, height, width, channel)` 的张量，我们希望在图像的所有像素之间做一次线性变换，但各通道之间彼此独立。该线性变换由形状为 `(height * width, height * width)` 的矩阵 $B$ 表示：
>
> ```python
> channels_last = torch.randn(64, 32, 32, 3) # (batch, height, width, channel)
> B = torch.randn(32*32, 32*32)
>
> ## Rearrange an image tensor for mixing across all pixels
> channels_last_flat = channels_last.view(
>     -1, channels_last.size(1) * channels_last.size(2), channels_last.size(3)
> )
> channels_first_flat = channels_last_flat.transpose(1, 2)
> channels_first_flat_transformed = channels_first_flat @ B.T
> channels_last_flat_transformed = channels_first_flat_transformed.transpose(1, 2)
> channels_last_transformed = channels_last_flat_transformed.view(*channels_last.shape)
> ```
>
> 改用 `einops`：
> ```python
> height = width = 32
> ## Rearrange replaces clunky torch view + transpose
> channels_first = rearrange(
>     channels_last,
>     "batch height width channel -> batch channel (height width)"
> )
> channels_first_transformed = einsum(
>     channels_first, B,
>     "batch channel pixel_in, pixel_out pixel_in -> batch channel pixel_out"
> )
> channels_last_transformed = rearrange(
>     channels_first_transformed,
>     "batch channel (height width) -> batch height width channel",
>     height=height, width=width
> )
> ```
>
> 或者，如果你想一步到位，可以使用 `einx.dot`（`einx` 中等价于 `einops.einsum` 的操作）：
> ```python
> height = width = 32
> channels_last_transformed = einx.dot(
>     "batch row_in col_in channel, (row_out col_out) (row_in col_in)"
>     "-> batch row_out col_out channel",
>     channels_last, B,
>     col_in=width, col_out=width
> )
> ```
>
> 第一种写法虽然可以通过前后加注释来说明输入输出形状，但既笨拙又容易出 bug。使用 einsum 记法，**文档即实现（documentation is implementation）**！

Einsum 记法不仅能处理任意输入批量维度，还具备**自文档化（self-documenting）**的关键优势——代码中各输入输出张量的形状一目了然。对于其余张量，你还可以考虑使用张量类型注解，例如 `jaxtyping` 库（并不局限于 JAX）。

我们会在作业 2 中深入讨论 einsum 记法的性能影响，但现在只需记住：它几乎总是优于替代写法！

#### 3.2.1 数学记法与内存排布（Mathematical Notation and Memory Ordering）
许多机器学习论文在记法上使用**行向量（row vectors）**，这种表示与 NumPy 和 PyTorch 默认采用的**行主序（row-major）**内存排布非常契合。采用行向量时，线性变换写作：

$$y = x W^\top \tag{1}$$

其中行主序矩阵 $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$，行向量 $x \in \mathbb{R}^{1 \times d_{\text{in}}}$。可以看到，这样只需扩展 $x$ 的最外层维度即可实现批处理，即将向量输入 $x$ 替换为矩阵输入 $X \in \mathbb{R}^{\text{batch} \times d_{\text{in}}}$。

而在传统线性代数中，更常见的是使用**列向量（column vectors）**，此时线性变换写作：

$$y = W x \tag{2}$$

其中行主序矩阵 $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$，列向量 $x \in \mathbb{R}^{d_{\text{in}}}$。在这种写法下，如果要对输入做批处理，批量维度必须放在最后，即将 $x$ 替换为矩阵 $\tilde{X} \in \mathbb{R}^{d_{\text{in}} \times \text{batch}}$。

**本作业的数学记法主要采用列向量**，因为数学推导通常遵循这一惯例。请牢记：如果你在代码中使用普通矩阵乘法，由于 PyTorch 采用行主序内存排布，你需要像公式 (1) 的行向量约定那样对权重矩阵做转置；而如果你使用 `einsum` 进行线性代数运算，只要正确标注轴名，这完全不是问题。顺带一提，Matlab、Julia 和 Fortran 等其他语言/线性代数库采用列主序（column-major）内存排布（批量维度在最后），而 Python 及相关生态则遵循 C 语言标准的行主序排布。

### 3.3 基础构建模块：Linear 与 Embedding 模块（Basic Building Blocks: Linear and Embedding Modules）

#### 3.3.1 参数初始化（Parameter Initialization）
有效训练神经网络通常需要谨慎初始化模型参数——糟糕的初始化可能导致梯度消失或梯度爆炸等不良现象。虽然 Pre-norm Transformer 对初始化异常鲁棒，但初始化仍会显著影响训练速度与收敛效果。鉴于本作业已经很长，我们把初始化细节留到作业 3 展开，这里直接给出一组在大多数情况下表现良好的近似初始化方案。当前请使用：

- **线性层权重（Linear weights）**：$\mathcal{N}\left(\mu = 0, \sigma^2 = \frac{2}{d_{\text{in}} + d_{\text{out}}}\right)$，截断于 $[-3\sigma, 3\sigma]$。
- **嵌入层（Embedding）**：$\mathcal{N}(\mu = 0, \sigma^2 = 1)$，截断于 $[-3, 3]$。
- **RMSNorm**：全 1 向量 $\mathbb{1}$。

你应该使用 `torch.nn.init.trunc_normal_` 来初始化上述截断正态分布权重。

#### 3.3.2 Linear 模块（Linear Module）
线性层是 Transformer乃至各类神经网络的基础构建块。首先，你将实现继承自 `torch.nn.Module` 的自定义 `Linear` 类，执行如下线性变换：

$$y = Wx. \tag{3}$$

遵循大多数现代大语言模型的做法，这里**不包含偏置项（bias term）**。

> [!IMPORTANT]
> **Problem (`linear`)：实现 Linear 模块（1 分）**
>
> **提交要求（Deliverable）**：实现一个继承自 `torch.nn.Module` 的 `Linear` 类以执行线性变换。你的实现应遵循 PyTorch 内置 `nn.Linear` 模块的接口，但不包含 `bias` 参数或偏置权重。推荐接口如下：
>
> - `def __init__(self, in_features, out_features, device=None, dtype=None)`：构造线性变换模块，接受以下参数：
>   - `in_features: int`：输入的最后一维大小
>   - `out_features: int`：输出的最后一维大小
>   - `device: torch.device | None = None`：存放参数的设备
>   - `dtype: torch.dtype | None = None`：参数的数据类型
> - `def forward(self, x: torch.Tensor) -> torch.Tensor`：对输入施加线性变换。
>
> 请务必做到：
> - 继承自 `nn.Module`
> - 调用父类构造函数
> - 将参数构造并存储为 $W$（而不是 $W^\top$），并包装在 `nn.Parameter` 中
> - 当然，不得使用 `nn.Linear` 或 `nn.functional.linear`
>
> 初始化请使用上文给定的设置并调用 `torch.nn.init.trunc_normal_`。
>
> 要测试你的 `Linear` 模块，请实现测试适配器 `[adapters.run_linear]`。该适配器应将给定的权重加载到你的 `Linear` 模块中（可使用 `Module.load_state_dict`）。然后运行 `uv run pytest -k test_linear`。

#### 3.3.3 Embedding 模块（Embedding Module）
如前所述，Transformer 的第一层是嵌入层，它将整数 token ID 映射到维度为 `d_model` 的向量空间。我们将实现一个继承自 `torch.nn.Module` 的自定义 `Embedding` 类（因此不得使用 `nn.Embedding`）。其 `forward` 方法应使用形状为 `(batch_size, sequence_length)` 的 `torch.LongTensor` token ID 对形状为 `(vocab_size, d_model)` 的嵌入矩阵进行索引，选出每个 token ID 对应的嵌入向量。

> [!IMPORTANT]
> **Problem (`embedding`)：实现 Embedding 模块（1 分）**
>
> **提交要求（Deliverable）**：实现继承自 `torch.nn.Module` 的 `Embedding` 类以执行嵌入查表（embedding lookup）。接口应遵循 PyTorch 内置的 `nn.Embedding`。推荐接口如下：
>
> - `def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None)`：构造嵌入模块，接受以下参数：
>   - `num_embeddings: int`：词表大小
>   - `embedding_dim: int`：嵌入向量维度，即 $d_{\text{model}}$
>   - `device: torch.device | None = None`：存放参数的设备
>   - `dtype: torch.dtype | None = None`：参数的数据类型
> - `def forward(self, token_ids: torch.Tensor) -> torch.Tensor`：查询给定 token ID 对应的嵌入向量。
>
> 请务必做到：
> - 继承自 `nn.Module`
> - 调用父类构造函数
> - 将嵌入矩阵初始化为 `nn.Parameter`
> - 存储嵌入矩阵时确保 `d_model` 为最后一维
> - 当然，不得使用 `nn.Embedding` 或 `nn.functional.embedding`
>
> 同样，请使用前文的初始化设置和 `torch.nn.init.trunc_normal_` 初始化权重。
>
> 要测试你的实现，请完成测试适配器 `[adapters.run_embedding]`，然后运行 `uv run pytest -k test_embedding`。

### 3.4 Pre-Norm Transformer 块（Pre-Norm Transformer Block）

每个 Transformer 块包含两个子层（sub-layers）：一个多头自注意力机制（multi-head self-attention）和一个逐位置前馈网络（position-wise feed-forward network）（[A. Vaswani et al., 2017]，第 3.1 节）。

在原始 Transformer 论文中，模型在两个子层外围各自加上残差连接（residual connection），然后再做层归一化（layer normalization）。这种架构通常称为 **“post-norm” Transformer**，因为层归一化施加在子层输出之后。然而，大量研究表明，将层归一化从子层输出移至子层输入处（并在最后一个 Transformer 块之后再加一次层归一化）能显著提升 Transformer 的训练稳定性 [T. Q. Nguyen et al., 2019; R. Xiong et al., 2020]——参见图 2 所示的 **“pre-norm” Transformer 块**。随后，每个子层的输出通过残差连接加回到该子层的输入上（A. Vaswani et al. [8]，第 5.4 节）。Pre-norm 的一个直观解释是：从输入嵌入到 Transformer 最终输出之间存在一条未经任何归一化的干净“残差流（residual stream）”，这被认为有助于改善梯度流动。如今 pre-norm Transformer 已成为主流语言模型（如 GPT-3、LLaMA、PaLM 等）的标准架构，因此我们将实现这一变体。下面我们依次介绍并实现 pre-norm Transformer 块的各个组件。

#### 3.4.1 均方根层归一化（Root Mean Square Layer Normalization, RMSNorm）
A. Vaswani et al. [8] 的原始 Transformer 使用层归一化（Layer Normalization [J. L. Ba et al., 2016]）来归一化激活值。遵循 H. Touvron et al. [12]，我们将使用**均方根层归一化（RMSNorm; B. Zhang et al. [13]，公式 4）**。给定激活向量 $a \in \mathbb{R}^{d_{\text{model}}}$，RMSNorm 按如下方式重新缩放每个元素 $a_i$：

$$\text{RMSNorm}(a_i) = \frac{a_i}{\text{RMS}(a)} g_i, \tag{4}$$

其中：

$$\text{RMS}(a) = \sqrt{\frac{1}{d_{\text{model}}} \sum_{i=1}^{d_{\text{model}}} a_i^2 + \varepsilon}.$$

这里 $g_i$ 是可学习的“增益（gain）”参数（共有 `d_model` 个），$\varepsilon$ 是为数值稳定性设置的超参数，通常固定为 `1e-5`。

为防止对输入求平方时发生数值溢出，你应当先将输入向上转换（upcast）为 `torch.float32`。整体上，你的 `forward` 方法应形如：

```python
in_dtype = x.dtype
x = x.to(torch.float32)

# Your code here performing RMSNorm
...
result = ...

# Return the result in the original dtype
return result.to(in_dtype)
```

> [!IMPORTANT]
> **Problem (`rmsnorm`)：均方根层归一化（1 分）**
>
> **提交要求（Deliverable）**：将 `RMSNorm` 实现为一个 `torch.nn.Module`。推荐接口如下：
>
> - `def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None)`：构造 RMSNorm 模块，接受以下参数：
>   - `d_model: int`：模型隐藏层维度
>   - `eps: float = 1e-5`：用于数值稳定性的 $\varepsilon$
>   - `device: torch.device | None = None`：存放参数的设备
>   - `dtype: torch.dtype | None = None`：参数的数据类型
> - `def forward(self, x: torch.Tensor) -> torch.Tensor`：处理形状为 `(batch_size, sequence_length, d_model)` 的输入张量，并返回相同形状的张量。
>
> **注意**：如上所述，请务必在归一化前将输入 upcast 为 `torch.float32`（计算完成后再 downcast 回原始数据类型）。
>
> 要测试你的实现，请完成测试适配器 `[adapters.run_rmsnorm]`，然后运行 `uv run pytest -k test_rmsnorm`。

#### 3.4.2 逐位置前馈网络（Position-Wise Feed-Forward Network）
*（原文档图 3 展示了 SiLU、Identity $f(x)=x$ 与 ReLU $f(x)=\max(0, x)$ 激活函数曲线的对比：SiLU 与 ReLU 形态相似，但在 0 点处平滑可导，且在负半轴略低于 0。）*

在原始 Transformer 论文（A. Vaswani et al. [8] 第 3.3 节）中，前馈网络由两个线性变换及夹在中间的 ReLU 激活函数（$\text{ReLU}(x) = \max(0, x)$）组成，且中间隐藏层维度通常为输入维度的 4 倍。

然而，现代语言模型通常在原始设计上做了两项主要改进：更换激活函数，并引入门控机制（gating mechanism）。具体而言，我们将实现 Llama 3 [A. Grattafiori et al., 2024] 和 Qwen 2.5 [A. Yang et al., 2024] 等大模型所采用的 **“SwiGLU”** 激活函数，它将 SiLU（常称 Swish）激活与门控线性单元（Gated Linear Unit, GLU）结合在一起。同时，遵循 PaLM [A. Chowdhery et al., 2022] 和 LLaMA [H. Touvron et al., 2023] 以来大多数现代大模型的做法，我们省略线性层中的偏置项。

SiLU（或 Swish）激活函数 [D. Hendrycks et al., 2016; S. Elfwing et al., 2017] 定义如下：

$$\text{SiLU}(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}} \tag{5}$$

如原文档图 3 所示，SiLU 与 ReLU 类似，但在零点处是平滑的。

门控线性单元（GLU）最初由 Y. N. Dauphin et al. [19] 定义为一个经过 sigmoid 函数的线性变换与另一个线性变换的逐元素乘积：

$$\text{GLU}(x, W_1, W_2) = \sigma(W_1 x) \odot W_2 x, \tag{6}$$

其中 $\odot$ 表示逐元素乘法（element-wise multiplication）。GLU 被认为能够“通过为梯度提供一条线性通路，在保留非线性表达能力的同时缓解深层架构的梯度消失问题”。

将 SiLU/Swish 与 GLU 结合，即得到我们将用于前馈网络的 **SwiGLU**：

$$\text{FFN}(x) = \text{SwiGLU}(x, W_1, W_2, W_3) = W_2(\text{SiLU}(W_1 x) \odot W_3 x), \tag{7}$$

其中 $x \in \mathbb{R}^{d_{\text{model}}}$，$W_1, W_3 \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$，$W_2 \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$，标准设定为 $d_{\text{ff}} = \frac{8}{3} d_{\text{model}}$。在实际实现中，为了硬件计算效率，将其向上或向下取整到附近的 64 的倍数是完全可以的。

N. Shazeer [20] 首次提出将 SiLU/Swish 激活与 GLU 结合，并通过实验表明 SwiGLU 在语言建模任务上优于 ReLU 和（无门控的）SiLU 等基线。在作业后面你也将对比 SwiGLU 与 SiLU。虽然我们前面提到了这些组件的一些启发式理由（相关论文也给出了更多支持证据），但保持实证视角非常重要——Shazeer 论文中有一句广为流传的名言：

> “我们对这些架构为何有效不作任何解释；我们将它们的成功，如同世间万物一样，归功于神明的仁慈。”  
> *(“We offer no explanation as to why these architectures seem to work; we attribute their success, as all else, to divine benevolence.”)*

> [!IMPORTANT]
> **Problem (`positionwise_feedforward`)：实现逐位置前馈网络（2 分）**
>
> **提交要求（Deliverable）**：实现由 SiLU 激活函数与 GLU 组成的 SwiGLU 前馈网络。
>
> **注意**：在此特定情况下，出于数值稳定性考虑，可以自由使用 `torch.sigmoid`。
>
> 你应在实现中将 $d_{\text{ff}}$ 设为约 $\frac{8}{3} \times d_{\text{model}}$，同时确保前馈网络内部层维度为 64 的倍数，以充分利用硬件性能。要测试你的实现，请完成测试适配器 `[adapters.run_swiglu]`，然后运行 `uv run pytest -k test_swiglu`。

#### 3.4.3 相对位置编码（Relative Positional Embeddings）
为了向模型注入位置信息，我们将实现**旋转位置编码（Rotary Position Embeddings, RoPE; J. Su et al., 2021）**。对于位于位置 $i$ 的查询向量 $q^{(i)} = W_q x^{(i)} \in \mathbb{R}^d$，我们对其施加一个成对旋转矩阵 $R^i$，得到 $q'^{(i)} = R^i q^{(i)} = R^i W_q x^{(i)}$。其中 $R^i$ 将嵌入向量中的相邻元素对 $q^{(i)}_{2k-1:2k}$ 视作二维向量，旋转角度为：

$$\theta_{i,k} = \frac{i}{\Theta^{(2k-2)/d}}, \quad k \in \{1, \dots, d/2\}$$

其中 $\Theta$ 为常数。因此，$R^i$ 可视为一个 $d \times d$ 的块对角矩阵，其对角块 $R^i_k$（$k \in \{1, \dots, \frac{d}{2}\}$）为：

$$R^i_k = \begin{pmatrix} \cos(\theta_{i,k}) & -\sin(\theta_{i,k}) \\ \sin(\theta_{i,k}) & \cos(\theta_{i,k}) \end{pmatrix} \tag{8}$$

从而完整的旋转矩阵为：

$$R^i = \begin{pmatrix} R^i_1 & 0 & 0 & \cdots & 0 \\ 0 & R^i_2 & 0 & \cdots & 0 \\ 0 & 0 & R^i_3 & \cdots & 0 \\ \vdots & \vdots & \vdots & \ddots & \vdots \\ 0 & 0 & 0 & \cdots & R^i_{d/2} \end{pmatrix}, \tag{9}$$

其中的 $0$ 表示 $2 \times 2$ 零矩阵。虽然可以直接构造完整的 $d \times d$ 矩阵，但好的实现应当利用该矩阵的结构特性以更高效地完成变换。由于我们只关心给定序列内 token 之间的相对旋转，因此可以跨层、跨批次复用预先计算好的 $\cos(\theta_{i,k})$ 和 $\sin(\theta_{i,k})$ 值。如果你想进一步优化，可以让所有层共享同一个 RoPE 模块，并在初始化时用 `self.register_buffer(..., persistent=False)` 创建二维预计算 sin/cos 缓存，而不是用 `nn.Parameter`（因为我们不希望学习这些固定的正余弦值）。对 $q^{(i)}$ 所做的旋转过程同样施加于 $k^{(j)}$（乘以对应的 $R^j$）。注意该层没有可学习参数。

> [!IMPORTANT]
> **Problem (`rope`)：实现 RoPE（2 分）**
>
> **提交要求（Deliverable）**：实现一个 `RotaryPositionalEmbedding` 类，对输入张量施加 RoPE。推荐接口如下：
>
> - `def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None)`：构造 RoPE 模块并在需要时创建缓存。
>   - `theta: float`：RoPE 的 $\Theta$ 值
>   - `d_k: int`：query 和 key 向量的维度
>   - `max_seq_len: int`：输入的最大序列长度
>   - `device: torch.device | None = None`：存放缓存的设备
> - `def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor`：处理形状为 `(..., seq_len, d_k)` 的输入张量并返回相同形状的张量。注意你应当兼容带有任意数量批量维度的 $x$。假设 `token_positions` 是形状为 `(..., seq_len)` 的张量，指定了 $x$ 沿序列维度的 token 位置。
>
> 你应使用 `token_positions` 沿序列维度对（可能已预计算的）`cos` 和 `sin` 张量进行切片索引。
>
> 要测试你的实现，请完成 `[adapters.run_rope]` 并确保通过 `uv run pytest -k test_rope`。

#### 3.4.4 缩放点积注意力（Scaled Dot-Product Attention）
接下来我们按照 A. Vaswani et al. [8]（第 3.2.1 节）实现缩放点积注意力。作为前置步骤，注意力运算需要用到 `softmax`，它将未归一化的分数向量转换为归一化概率分布：

$$\text{softmax}(v)_i = \frac{\exp(v_i)}{\sum_{j=1}^n \exp(v_j)}. \tag{10}$$

注意，当数值较大时 $\exp(v_i)$ 可能溢出为 `inf`（进而导致 $\frac{\text{inf}}{\text{inf}} = \text{NaN}$）。利用 softmax 对所有输入同时加上任意常数 $c$ 保持不变的性质，可以避免这一数值问题——通常做法是从 $v$ 的所有元素中减去 $v$ 的最大值，从而使新的最大元素变为 0。请使用这一数值稳定性技巧实现 softmax。

> [!IMPORTANT]
> **Problem (`softmax`)：实现 softmax（1 分）**
>
> **提交要求（Deliverable）**：编写一个对张量执行 softmax 操作的函数。该函数接收两个参数：一个张量和一个维度索引 $i$，并对输入张量的第 $i$ 维施加 softmax。输出张量应与输入张量形状相同，但其第 $i$ 维变为归一化的概率分布。请使用“减去第 $i$ 维最大值”的技巧以避免数值稳定性问题。
>
> 要测试你的实现，请完成 `[adapters.run_softmax]` 并确保通过 `uv run pytest -k test_softmax_matches_pytorch`。

现在我们可以从数学上定义 Attention 运算：

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V \tag{11}$$

其中 $Q \in \mathbb{R}^{n \times d_k}$，$K \in \mathbb{R}^{m \times d_k}$，$V \in \mathbb{R}^{m \times d_v}$。这里的 $Q, K, V$ 都是该运算的输入——注意它们不是可学习参数。

**掩码（Masking）**：有时需要对注意力运算的输出施加掩码。掩码应具有形状 $M \in \{\text{True}, \text{False}\}^{n \times m}$，该布尔矩阵的第 $i$ 行指示第 $i$ 个 query 应当关注哪些 keys。按照惯例（虽然略显容易混淆），位置 $(i, j)$ 为 `True` 表示 query $i$ **会**关注 key $j$，为 `False` 表示**不**关注该 key。换言之，“信息流动”发生在值为 `True` 的 $(i, j)$ 位置上。例如，考虑 $1 \times 3$ 掩码矩阵 `[[True, True, False]]`，单个 query 向量仅关注前两个 keys。

在计算上，使用掩码比分别在子序列上计算注意力高效得多：只需在 softmax 之前的值（$Q K^\top / \sqrt{d_k}$）中，将掩码矩阵为 `False` 的位置加上 $-\infty$ 即可。

> [!IMPORTANT]
> **Problem (`scaled_dot_product_attention`)：实现缩放点积注意力（5 分）**
>
> **提交要求（Deliverable）**：实现缩放点积注意力函数。你的实现应能处理形状为 `(batch_size, ..., seq_len, d_k)` 的 keys 和 queries，以及形状为 `(batch_size, ..., seq_len, d_v)` 的 values，其中 `...` 表示任意数量的其他类批量维度（如有）。输出形状应为 `(batch_size, ..., seq_len, d_v)`（关于类批量维度的讨论见第 3.2 节）。
>
> 你的实现还应支持一个可选的用户提供布尔掩码，形状为 `(seq_len, seq_len)`。掩码值为 `True` 的位置对应的注意力概率之和应为 1，掩码值为 `False` 的位置对应的注意力概率应为 0。
>
> 要测试你的实现，请完成测试适配器 `[adapters.run_scaled_dot_product_attention]`。运行 `uv run pytest -k test_scaled_dot_product_attention` 可测试三维输入张量，运行 `uv run pytest -k test_4d_scaled_dot_product_attention` 可测试四维输入张量。

#### 3.4.5 因果多头自注意力（Causal Multi-Head Self-Attention）
我们将按照 A. Vaswani et al. [8] 第 3.2.2 节实现多头自注意力。回顾其数学定义：

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) \tag{12}$$

$$\text{for } \text{head}_i = \text{Attention}(Q_i, K_i, V_i) \tag{13}$$

其中 $Q_i, K_i, V_i$ 分别是 $Q, K, V$ 沿嵌入维度切分出的第 $i \in \{1, \dots, h\}$ 份切片（大小为 $d_k$ 或 $d_v$），$\text{Attention}$ 是第 3.4.4 节定义的缩放点积注意力。由此可构造多头**自**注意力操作：

$$\text{MultiHeadSelfAttention}(x) = W_O \text{MultiHead}(W_Q x, W_K x, W_V x) \tag{14}$$

其中可学习参数为 $W_Q \in \mathbb{R}^{h d_k \times d_{\text{model}}}$，$W_K \in \mathbb{R}^{h d_k \times d_{\text{model}}}$，$W_V \in \mathbb{R}^{h d_v \times d_{\text{model}}}$，以及 $W_O \in \mathbb{R}^{d_{\text{model}} \times h d_v}$。由于在多头注意力中 $Q, K, V$ 会被切片，我们可以把 $W_Q, W_K, W_V$ 沿输出维度视作按各个头分开排列。当你实现正确后，计算 key、value 和 query 投影总共只需要三次矩阵乘法[^5]。

[^5]: 作为进阶挑战，可以尝试将 key、query 和 value 的投影合并为一个大权重矩阵，这样只需一次矩阵乘法即可完成。

**因果掩码（Causal masking）**  
你的实现应当防止模型关注序列中未来的 token。换言之，若模型输入 token 序列 $t_1, \dots, t_n$，我们要计算前缀 $t_1, \dots, t_i$（$i < n$）的下一词预测，模型**绝不能**访问（关注）位置 $t_{i+1}, \dots, t_n$ 的 token 表示——因为在推理生成文本时它看不到这些未来 token（而且这些未来 token 会直接泄露真实下一词的身份，使语言模型预训练目标失效）。对于长度为 $n$ 的输入序列，朴素做法是运行 $n$ 次多头自注意力（对应 $n$ 个不同前缀）；取而代之，我们使用**因果注意力掩码（causal attention masking）**，只允许位置 $i$ 的 token 关注所有满足 $j \le i$ 的位置 $j$。你可以使用 `torch.triu` 或广播索引比较来构造该掩码，并直接复用第 3.4.4 节中已经支持注意力掩码的缩放点积注意力实现。

**应用 RoPE（Applying RoPE）**  
RoPE 应当施加在 query 和 key 向量上，**不要**施加在 value 向量上。此外，注意力头维度应作为批量维度处理，因为在多头注意力中每个头独立计算注意力——这意味着每个头的 query 和 key 向量都施加完全相同的 RoPE 旋转。

> [!IMPORTANT]
> **Problem (`multihead_self_attention`)：实现因果多头自注意力（5 分）**
>
> **提交要求（Deliverable）**：将因果多头自注意力实现为一个 `torch.nn.Module`。你的实现至少应接受以下参数：
> - `d_model: int`：Transformer 块输入的维度。
> - `num_heads: int`：多头自注意力中使用的头数。
>
> 遵循 A. Vaswani et al. [8]，设置 $d_k = d_v = \frac{d_{\text{model}}}{h}$。要测试你的实现，请完成测试适配器 `[adapters.run_multihead_self_attention]`，然后运行 `uv run pytest -k test_multihead_self_attention`。

### 3.5 完整的 Transformer LM（The Full Transformer LM）

现在我们来组装 Transformer 块（可对照图 2）。一个 Transformer 块包含两个“子层”：一个用于多头自注意力，另一个用于 SwiGLU 前馈网络。在每个子层中，我们先执行 RMSNorm，再执行核心操作（MHA / FFN），最后加上残差连接。

具体而言，Transformer 块的前半部分（第一个“子层”）对输入 $x$ 执行如下更新得到输出 $y$：

$$y = x + \text{MultiHeadSelfAttention}(\text{RMSNorm}(x)). \tag{15}$$

> [!IMPORTANT]
> **Problem (`transformer_block`)：实现 Transformer 块（3 分）**
>
> 按照第 3.4 节描述和图 2 所示实现 pre-norm Transformer 块。你的 Transformer 块至少应接受以下参数：
> - `d_model: int`：Transformer 块输入的维度。
> - `num_heads: int`：多头自注意力使用的头数。
> - `d_ff: int`：逐位置前馈网络内部层的维度。
>
> 要测试你的实现，请完成适配器 `[adapters.run_transformer_block]`，然后运行 `uv run pytest -k test_transformer_block`。
>
> **提交要求（Deliverable）**：通过所提供测试的 Transformer 块代码。

现在，按照图 1 的高层次结构图把所有模块拼装起来：按照第 3.1 节的说明实现嵌入层，将其输出送入 `num_layers` 个 Transformer 块，再送入最终的层归一化（final layer norm）和 LM head，得到词表上的未归一化分布（即 logits）。

> [!IMPORTANT]
> **Problem (`transformer_lm`)：实现 Transformer LM（3 分）**
>
> 是时候把所有模块整合起来了！按照第 3.1 节描述和图 1 所示实现 Transformer 语言模型。你的实现至少应接受前面提到的 Transformer 块的所有构造参数，以及以下额外参数：
> - `vocab_size: int`：词表大小，用于确定 token 嵌入矩阵的维度。
> - `context_length: int`：最大上下文长度，用于确定 RoPE sin/cos 缓存的维度。
> - `num_layers: int`：使用的 Transformer 块数量。
>
> 要测试你的实现，请先完成测试适配器 `[adapters.run_transformer_lm]`，然后运行 `uv run pytest -k test_transformer_lm`。
>
> **提交要求（Deliverable）**：通过上述测试的 Transformer LM 模块。

#### 资源核算（Resource accounting）
理解 Transformer 各个部分如何消耗计算量与显存非常有价值。下面我们将进行基本的 **“FLOPs 核算（FLOPs accounting）”**。Transformer 中**绝大多数** FLOPs 来自矩阵乘法，因此核心方法很简单：

1. 列出 Transformer 单次前向传播中的所有矩阵乘法。
2. 将每个矩阵乘法换算为所需的 FLOPs。

对于第二步，下面这条规则很有用：

> **规则（Rule）**：给定 $A \in \mathbb{R}^{m \times n}$ 和 $B \in \mathbb{R}^{n \times p}$，矩阵乘法 $AB$ 需要 $2mnp$ 次浮点运算（FLOPs）。

原因很直观：$(AB)[i, j] = A[i, :] \cdot B[:, j]$，该点积需要 $n$ 次加法和 $n$ 次乘法（共 $2n$ FLOPs）；而乘积矩阵 $AB$ 共有 $m \times p$ 个元素，因此总 FLOPs 为 $(2n)(mp) = 2mnp$。

在做下一道题之前，建议先逐一梳理 Transformer 块和整个 Transformer LM 的每个组件，列出所有矩阵乘法及其对应的 FLOPs 开销。

> [!IMPORTANT]
> **Problem (`transformer_accounting`)：Transformer LM 资源核算（5 分）**
>
> (a) 考虑一个采用本作业架构的 GPT-2 XL 规模模型，配置如下：
> - `vocab_size`: 50,257
> - `context_length`: 1,024
> - `num_layers`: 48
> - `d_model`: 1,600
> - `num_heads`: 25
> - `d_ff`: 4,288（最接近 $\frac{8}{3} \times 1,600$ 的 64 的倍数）
>
> 假设按该配置构造模型：该模型共有多少可训练参数？假设每个参数用单精度浮点数（float32）表示，仅加载该模型需要多少内存？  
> **提交要求（Deliverable）**：一到两句话回答。
>
> (b) 列出完成该 GPT-2 XL 规模模型一次前向传播所需的全部矩阵乘法。这些矩阵乘法总共需要多少 FLOPs？假设输入序列长度为 `context_length` 个 token。  
> **提交要求（Deliverable）**：矩阵乘法清单（附说明）以及总 FLOPs 数。
>
> (c) 基于上述分析，模型的哪些部分消耗的 FLOPs 最多？  
> **提交要求（Deliverable）**：一到两句话回答。
>
> (d) 对 GPT-2 small（12 层，`d_model=768`，12 头）、GPT-2 medium（24 层，`d_model=1024`，16 头）和 GPT-2 large（36 层，`d_model=1280`，20 头）重复上述分析。随着模型规模增大，Transformer LM 的哪些部分在总 FLOPs 中的占比上升，哪些部分下降？  
> **提交要求（Deliverable）**：对每个模型给出各组件的 FLOPs 占比明细（占单次前向传播总 FLOPs 的比例），并用一到两句话说明模型规模变化如何影响各组件的 FLOPs 占比。
>
> (e) 将 GPT-2 XL 的上下文长度增大到 16,384。单次前向传播的总 FLOPs 会如何变化？各模型组件的 FLOPs 相对贡献又会如何变化？  
> **提交要求（Deliverable）**：一到两句话回答。

---

## 4 训练 Transformer 语言模型（Training a Transformer LM）

至此，我们已经具备了数据预处理（分词器）和模型本体（Transformer）。接下来需要构建支持训练的全部代码，包括以下三个部分：

- **损失函数（Loss）**：定义交叉熵（cross-entropy）损失函数。
- **优化器（Optimizer）**：定义用于最小化该损失的优化器（AdamW）。
- **训练循环（Training loop）**：构建用于加载数据、保存检查点和管理训练过程的全部基础设施。

### 4.1 交叉熵损失（Cross-entropy loss）

回顾一下，对于长度为 $m+1$ 的每个序列 $x$ 以及位置 $i = 1, \dots, m$，Transformer 语言模型定义了条件分布 $p_\theta(x_{i+1} \mid x_{1:i})$。给定由长度为 $m+1$ 的序列构成的训练集 $D$，标准交叉熵（负对数似然，negative log-likelihood）损失函数定义为：

$$\ell(\theta; D) = \frac{1}{|D| m} \sum_{x \in D} \sum_{i=1}^{m} -\log p_\theta(x_{i+1} \mid x_{1:i}). \tag{16}$$

（注意：Transformer 单次前向传播即可同时得到所有 $i = 1, \dots, m$ 对应的 $p_\theta(x_{i+1} \mid x_{1:i})$。）

具体而言，Transformer 为每个位置 $i$ 计算 logits 向量 $o_i \in \mathbb{R}^{\text{vocab\_size}}$，从而有[^6]：

$$p(x_{i+1} \mid x_{1:i}) = \text{softmax}(o_i)[x_{i+1}] = \frac{\exp(o_i[x_{i+1}])}{\sum_{a=1}^{\text{vocab\_size}} \exp(o_i[a])}. \tag{17}$$

交叉熵损失通常针对 logits 向量 $o_i \in \mathbb{R}^{\text{vocab\_size}}$ 和目标 $x_{i+1}$ 来定义[^7]。

[^6]: 注意 $o_i[k]$ 表示向量 $o_i$ 中索引为 $k$ 的元素值。
[^7]: 这对应于目标 $x_{i+1}$ 上的 Dirac delta 分布与预测分布 $\text{softmax}(o_i)$ 之间的交叉熵。

与 softmax 一样，实现交叉熵损失也需要特别注意数值稳定性问题。

> [!IMPORTANT]
> **Problem (`cross_entropy`)：实现交叉熵损失（1 分）**
>
> **提交要求（Deliverable）**：编写一个计算交叉熵损失的函数，输入预测 logits（$o_i$）和目标（$x_{i+1}$），计算交叉熵 $\ell_i = -\log \text{softmax}(o_i)[x_{i+1}]$。你的函数应满足以下要求：
> - 减去最大元素以保证数值稳定性。
> - 尽可能化简抵消 $\log$ 和 $\exp$。
> - 支持任意额外的批量维度，并返回整个批次的**平均值**。与第 3.2 节一致，假设所有类批量维度始终位于词表维度之前。
>
> 请完成 `[adapters.run_cross_entropy]`，然后运行 `uv run pytest -k test_cross_entropy` 测试你的实现。

#### 困惑度（Perplexity）
交叉熵用于训练已经足够，但在评估模型时我们通常还会报告**困惑度（perplexity）**。对于长度为 $m$、各位置交叉熵损失为 $\ell_1, \dots, \ell_m$ 的序列：

$$\text{perplexity} = \exp\left(\frac{1}{m} \sum_{i=1}^{m} \ell_i\right). \tag{18}$$

### 4.2 SGD 优化器（The SGD Optimizer）

有了损失函数之后，我们开始探索优化器。最简单的基于梯度的优化器是随机梯度下降（Stochastic Gradient Descent, SGD）。我们从随机初始化的参数 $\theta_0$ 出发，然后在每一步 $t = 0, \dots, T-1$ 执行如下更新：

$$\theta_{t+1} \leftarrow \theta_t - \alpha_t \nabla L(\theta_t; B_t), \tag{19}$$

其中 $B_t$ 是从数据集 $D$ 中随机采样的一个批次，**学习率（learning rate）** $\alpha_t$ 和**批次大小（batch size）** $|B_t|$ 是超参数。

#### 4.2.1 在 PyTorch 中实现 SGD（Implementing SGD in PyTorch）
我们将通过继承 PyTorch 的 `torch.optim.Optimizer` 类来实现自定义优化器。`Optimizer` 子类必须实现两个方法：

- `def __init__(self, params, ...)`：初始化优化器。其中 `params` 是待优化参数的集合（或参数组，便于用户对模型不同部分设置不同的超参数，如不同的学习率）。务必将 `params` 传给基类的 `__init__` 方法，基类会将其保存供 `step` 使用。你可以根据优化器需要接收额外参数（例如学习率），并以字典形式传给基类构造函数（字典的键为你自定义的超参数名称字符串）。
- `def step(self)`：执行一次参数更新。在训练循环中，该方法会在反向传播（backward pass）之后调用，因此可以读取当前批次的梯度。该方法应遍历每个参数张量 `p`，并根据其梯度 `p.grad`（如果存在，表示损失对该参数的梯度）**原地（in place）**修改参数张量 `p.data`。

PyTorch 优化器 API 有一些细节，通过示例说明最为直观。为了让示例更完整，我们实现一个带学习率衰减的 SGD 变体：从初始学习率 $\alpha$ 开始，随训练步数增加逐步缩小步长：

$$\theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{t + 1}} \nabla L(\theta_t; B_t) \tag{20}$$

以下是该版本 SGD 作为 PyTorch `Optimizer` 的实现示例：

```python
from collections.abc import Callable, Iterable
from typing import Optional
import torch
import math

class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"] # Get the learning rate.
            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p] # Get state associated with p.
                t = state.get("t", 0) # Get iteration number from the state, or 0.
                grad = p.grad.data # Get the gradient of loss with respect to p.
                p.data -= lr / math.sqrt(t + 1) * grad # Update weight tensor in-place.
                state["t"] = t + 1 # Increment iteration number.

        return loss
```

在 `__init__` 中，我们将参数和默认超参数传给基类构造函数（参数可能分成多组，每组有不同超参数；如果传入的只是单个 `torch.nn.Parameter` 集合，基类构造函数会自动创建一个参数组并赋予默认超参数）。在 `step` 中，我们遍历每个参数组及其中的每个参数，应用公式 (20)。这里我们将迭代步数作为与每个参数关联的状态（`self.state[p]`）保存：先读取该值用于更新，再递增保存。API 还允许用户传入可调用对象 `closure` 以在优化器更新前重新计算损失；我们这里用不到它，但为了符合 PyTorch API 规范仍予以保留。

下面用一段极简的训练循环示例来验证其运行效果：

```python
weights = torch.nn.Parameter(5 * torch.randn((10, 10)))
opt = SGD([weights], lr=1)

for t in range(100):
    opt.zero_grad() # Reset the gradients for all learnable parameters.
    loss = (weights**2).mean() # Compute a scalar loss value.
    print(loss.cpu().item())
    loss.backward() # Run backward pass, which computes gradients.
    opt.step() # Run optimizer step.
```

这就是典型的训练循环结构：每次迭代计算损失、反向传播，并执行一步优化器更新。训练语言模型时，可学习参数来自模型本身（在 PyTorch 中通过 `m.parameters()` 获取），损失则是在采样的数据批次上计算的，但训练循环的基本骨架完全一致。

> [!IMPORTANT]
> **Problem (`learning_rate_tuning`)：调节学习率（1 分）**
>
> 正如后面会看到的，学习率是对训练影响最大的超参数之一。让我们在上面的玩具示例中亲自体验一下：将学习率分别设为 `1e1`、`1e2` 和 `1e3`，仅运行 10 次训练迭代。每个学习率下损失表现如何？是衰减更快、更慢，还是发散（即随训练进行反而增大）？  
> **提交要求（Deliverable）**：一到两句话描述你观察到的现象。

### 4.3 AdamW

现代语言模型通常使用比 SGD 更先进的优化器，近年来主流优化器大多衍生自 Adam [D. P. Kingma et al., 2015]。我们将使用当前广泛采用的 **AdamW** [I. Loshchilov et al., 2019]。AdamW 对 Adam 做了改进：以与梯度更新**解耦（decoupled）**的方式引入**权重衰减（weight decay）**（每次迭代将参数向 0 拉近），从而改善正则化效果。我们将按照 I. Loshchilov et al. [23] 中的 Algorithm 2 来实现 AdamW。

AdamW 是**有状态的（stateful）**：对于每个参数，它都会维护一阶矩（first moment）和二阶矩（second moment）的滑动估计。因此，AdamW 以额外的显存开销换取更高的训练稳定性与更好的收敛性。除了学习率 $\alpha$ 之外，AdamW 还有一对控制矩估计更新的超参数 $(\beta_1, \beta_2)$，以及权重衰减率 $\lambda$。常规任务通常将 $(\beta_1, \beta_2)$ 设为 $(0.9, 0.999)$，但 LLaMA [H. Touvron et al., 2023] 和 GPT-3 [T. B. Brown et al., 2020] 等大语言模型常使用 $(0.9, 0.95)$。算法伪代码如下所示，其中 $\varepsilon$ 是一个极小常数（例如 $10^{-8}$），用于在 $v$ 极小时保持数值稳定：

> **Algorithm 1: AdamW 优化器伪代码**
> 1. $\text{init}(\theta)$ &emsp; $\triangleright$ 初始化可学习参数
> 2. $m \leftarrow 0$ &emsp; $\triangleright$ 一阶矩向量初值，与 $\theta$ 同形
> 3. $v \leftarrow 0$ &emsp; $\triangleright$ 二阶矩向量初值，与 $\theta$ 同形
> 4. **for** $t = 1, \dots, T$ **do**
> 5. &emsp; 采样数据批次 $B_t$
> 6. &emsp; $g \leftarrow \nabla_\theta \ell(\theta; B_t)$ &emsp; $\triangleright$ 计算损失梯度
> 7. &emsp; $\alpha_t \leftarrow \alpha \frac{\sqrt{1 - \beta_2^t}}{1 - \beta_1^t}$ &emsp; $\triangleright$ 计算第 $t$ 步的修正学习率 $\alpha_t$
> 8. &emsp; $\theta \leftarrow \theta - \alpha \lambda \theta$ &emsp; $\triangleright$ 施加权重衰减
> 9. &emsp; $m \leftarrow \beta_1 m + (1 - \beta_1) g$ &emsp; $\triangleright$ 更新一阶矩估计
> 10. &emsp; $v \leftarrow \beta_2 v + (1 - \beta_2) g^2$ &emsp; $\triangleright$ 更新二阶矩估计
> 11. &emsp; $\theta \leftarrow \theta - \alpha_t \frac{m}{\sqrt{v} + \varepsilon}$ &emsp; $\triangleright$ 施加经矩估计调整的权重更新
> 12. **end for**

注意这里的步数 $t$ **从 1 开始**。接下来你将实现该优化器。

> [!IMPORTANT]
> **Problem (`adamw`)：实现 AdamW（2 分）**
>
> **提交要求（Deliverable）**：将 `AdamW` 优化器实现为 `torch.optim.Optimizer` 的子类。你的类应在 `__init__` 中接收学习率 $\alpha$，以及 $\beta$、$\varepsilon$ 和 $\lambda$ 超参数。为方便维护状态，基类 `Optimizer` 提供了字典 `self.state`，它将每个 `nn.Parameter` 映射到存放该参数所需信息的字典（对 AdamW 而言即一阶、二阶矩估计等）。请完成 `[adapters.get_adamw_cls]` 并确保通过 `uv run pytest -k test_adamw`。

> [!IMPORTANT]
> **Problem (`adamw_accounting`)：使用 AdamW 训练的资源核算（2 分）**
>
> 让我们计算运行 AdamW 所需的显存和计算量。假设所有张量均采用 `float32`。
>
> (a) 运行 AdamW 需要多少峰值显存？请按**参数（parameters）**、**激活值（activations）**、**梯度（gradients）**和**优化器状态（optimizer state）**四个部分分别展开，并用 `batch_size` 和模型超参数（`vocab_size`、`context_length`、`num_layers`、`d_model`、`num_heads`）表示你的答案。假设 $d_{\text{ff}} = \frac{8}{3} \times d_{\text{model}}$。
>
> 为简化计算，估算激活值显存时仅考虑以下组件：
> - Transformer 块：
>   - RMSNorm(s)
>   - 多头自注意力子层：$QKV$ 投影、$QK^\top$ 矩阵乘法、softmax、value 加权求和、输出投影
>   - 逐位置前馈网络（SwiGLU）：$W_1$、$W_2$、门控分支上的 SiLU、逐元素乘积、$W_3$
> - 最终 RMSNorm（final RMSNorm）
> - 输出嵌入（output embedding）
> - logits 上的交叉熵（cross-entropy on logits）
>
> **提交要求（Deliverable）**：分别给出参数、激活值、梯度、优化器状态以及总显存的代数表达式。
>
> (b) 将你的公式代入 GPT-2 XL 规模模型，得到仅依赖于 `batch_size` 的表达式。在不超过 80GB 显存的前提下，能使用的最大 `batch_size` 是多少？  
> **提交要求（Deliverable）**：形如 $a \cdot \text{batch\_size} + b$ 的数值表达式（给出 $a, b$），以及最大 `batch_size` 数值。
>
> (c) 运行一步 AdamW 更新需要多少 FLOPs？  
> **提交要求（Deliverable）**：代数表达式及简要说明。
>
> (d) **模型 FLOPs 利用率（Model FLOPs Utilization, MFU）**定义为实际观测吞吐量（tokens/秒）与硬件理论峰值 FLOP 吞吐量之比 [A. Chowdhery et al., 2022]。单张 NVIDIA H100 GPU 在 “float32”（实为 TensorFloat-32，本质是 “bfloat19”）运算上的理论峰值为 495 teraFLOP/s。假设你能达到 50% MFU，在单张 H100 上以 `batch_size = 1024` 训练 GPT-2 XL 共 400K 步需要多长时间？遵循 J. Kaplan et al. [25] 和 J. Hoffmann et al. [26]，假设反向传播的 FLOPs 是前向传播的两倍。  
> **提交要求（Deliverable）**：训练所需的小时数及简要推导说明。

### 4.4 学习率调度（Learning rate scheduling）

能让损失最快下降的最优学习率往往随训练进程而变化。在训练 Transformer 时，通常会使用**学习率调度（learning rate schedule）**：初期使用较大的学习率以快速更新参数，随着训练推进再逐步衰减至较小值[^8]。本作业中，我们将实现 LLaMA [H. Touvron et al., 2023] 所使用的**余弦退火调度（cosine annealing schedule）**。

[^8]: 有时也会使用带重启（restarts）的学习率调度，让学习率周期性地重新升高以帮助跳出局部极小值。

调度器本质上就是一个函数：接收当前步数 $t$ 及其他相关参数（如初始和最终学习率），返回第 $t$ 步梯度更新应使用的学习率。最简单的调度是常数函数，对任意 $t$ 返回相同学习率。

余弦退火学习率调度接收五个参数：(i) 当前迭代步数 $t$，(ii) 最大学习率 $\alpha_{\max}$，(iii) 最小（最终）学习率 $\alpha_{\min}$，(iv) 预热（warm-up）迭代步数 $T_w$，以及 (v) 余弦退火结束的迭代步数 $T_c$。第 $t$ 步的学习率定义如下：

- **预热阶段（Warm-up）**：若 $t < T_w$，则
  $$\alpha_t = \frac{t}{T_w} \alpha_{\max}.$$
- **余弦退火阶段（Cosine annealing）**：若 $T_w \le t \le T_c$，则
  $$\alpha_t = \alpha_{\min} + \frac{1}{2}\left(1 + \cos\left(\frac{t - T_w}{T_c - T_w} \pi\right)\right)(\alpha_{\max} - \alpha_{\min}).$$
- **退火后阶段（Post-annealing）**：若 $t > T_c$，则
  $$\alpha_t = \alpha_{\min}.$$

> [!IMPORTANT]
> **Problem (`learning_rate_schedule`)：实现带预热的余弦学习率调度（1 分）**
>
> 编写一个函数，接收 $t, \alpha_{\max}, \alpha_{\min}, T_w, T_c$，按上述定义返回学习率 $\alpha_t$。然后完成 `[adapters.get_lr_cosine_schedule]` 并确保通过 `uv run pytest -k test_get_lr_cosine_schedule`。

### 4.5 梯度裁剪（Gradient clipping）

训练过程中有时会遇到产生极大梯度的样本，从而导致训练不稳定。为缓解此问题，实践中常用**梯度裁剪（gradient clipping）**技术：在每次反向传播之后、优化器更新之前，强制限制梯度的范数大小。

给定（所有参数的整体）梯度 $g$，我们计算其 $\ell_2$ 范数 $\|g\|_2$。如果该范数小于最大阈值 $M$，则保持 $g$ 不变；否则将 $g$ 按比例缩小，缩放因子为 $\frac{M}{\|g\|_2 + \varepsilon}$（其中加入极小值 $\varepsilon$ 如 $10^{-6}$ 以保证数值稳定）。注意缩放后的梯度范数会略小于 $M$。

> [!IMPORTANT]
> **Problem (`gradient_clipping`)：实现梯度裁剪（1 分）**
>
> 编写一个实现梯度裁剪的函数，接收参数列表和最大 $\ell_2$ 范数，并**原地（in place）**修改每个参数的梯度。请使用 $\varepsilon = 10^{-6}$（PyTorch 默认值）。然后完成适配器 `[adapters.run_gradient_clipping]` 并确保通过 `uv run pytest -k test_gradient_clipping`。

---

## 5 训练循环（Training loop）

现在我们终于可以把前面构建好的核心组件组装在一起：分词后的数据、模型以及优化器。

### 5.1 数据加载器（Data Loader）

经过分词的数据（例如你在 `tokenizer_experiments` 中准备好的数据）是一条长 token 序列 $x = (x_1, \dots, x_n)$。尽管原始语料由彼此独立的文档（如不同网页或源代码文件）组成，但常见做法是将所有文档拼接成单一 token 序列，并在文档之间插入分隔符（如 `<|endoftext|>`）。

**数据加载器（data loader）**将其转化为批次流（stream of batches），每个批次包含 $B$ 条长度为 $m$ 的输入序列，以及与之配对、同样长度为 $m$ 的下一 token 目标序列。例如，当 $B=1, m=3$ 时，`([x_2, x_3, x_4], [x_3, x_4, x_5])` 就是一个合法的批次。

这种加载方式从多个方面简化了训练：首先，任意 $1 \le i \le n - m$ 都对应一条合法训练序列，采样极其简单；其次，由于所有训练序列长度相同，不需要填充（padding），既提高了硬件利用率（也便于增大批次大小 $B$）；最后，采样时无需将整个数据集全部载入内存，便于处理无法装入内存的大型数据集。

> [!IMPORTANT]
> **Problem (`data_loading`)：实现数据加载（2 分）**
>
> **提交要求（Deliverable）**：编写一个函数，接收 NumPy 数组 $x$（包含 token ID 的整数数组）、`batch_size`、`context_length` 以及 PyTorch 设备字符串（例如 `'cpu'` 或 `'cuda:0'`），返回一对张量：采样得到的输入序列及其对应的下一 token 目标。两个张量都应具有形状 `(batch_size, context_length)`，包含 token ID，且都放置在指定的设备上。
>
> 要测试你的实现，请完成测试适配器 `[adapters.run_get_batch]`，然后运行 `uv run pytest -k test_get_batch`。

> [!TIP]
> **低资源提示（Low-Resource Tip）：在 CPU 或 Apple Silicon 上加载数据**
>
> 如果你计划在 CPU 或 Apple Silicon 上训练语言模型，需要将数据移动到正确的设备（后续模型也应放在同一设备上）。
> - 在 CPU 上，使用设备字符串 `'cpu'`；
> - 在 Apple Silicon（M 系列芯片）上，使用设备字符串 `'mps'`。
>
> 关于 MPS 的更多资料：
> - `https://docs.pytorch.org/docs/stable/mps.html`
> - `https://docs.pytorch.org/docs/stable/notes/mps.html`
> - `https://developer.apple.com/documentation/metalperformanceshaders`

如果数据集大到无法装入内存怎么办？我们可以使用 Unix 系统调用 `mmap`，它将磁盘文件映射到虚拟内存，并在访问对应内存地址时按需惰性加载文件内容，从而让你可以“假装”整个数据集都在内存中。NumPy 通过 `np.memmap`（或者如果你原本是用 `np.save` 保存的，则在 `np.load` 中传入 `mmap_mode='r'`）实现了这一机制，返回一个类似 NumPy 数组的对象，仅在访问时按需读取条目。**在训练期间从数据集（即 NumPy 数组）采样时，请务必以内存映射模式加载数据集**（根据保存方式使用 `np.memmap` 或 `np.load(..., mmap_mode='r')`），并确保指定的 `dtype` 与所加载数组一致。建议显式校验内存映射后的数据是否正确（例如检查其中是否包含超出预期词表大小的值）。

### 5.2 检查点保存与加载（Checkpointing）

除了加载数据，我们还需要在训练过程中保存模型。运行训练任务时，经常需要从中断处恢复训练（例如任务超时、机器故障等）。即使一切顺利，我们也常常希望保留中间模型（例如事后分析训练动态、对不同训练阶段的模型进行采样对比等）。

一个检查点应包含恢复训练所需的全部状态：至少要能恢复模型权重；如果使用有状态的优化器（如 AdamW），还需保存优化器状态（对 AdamW 即矩估计）；最后，为了恢复学习率调度，还需记录停止时的迭代步数。PyTorch 让这一切变得很简单：每个 `nn.Module` 都有 `state_dict()` 方法返回包含全部可学习权重的字典，并可通过配对的 `load_state_dict()` 恢复；任何 `torch.optim.Optimizer` 亦然。最后，`torch.save(obj, dest)` 可以将对象（例如既包含张量又包含普通 Python 整数的字典）保存到文件路径或类文件对象中，之后可用 `torch.load(src)` 重新加载回内存。

> [!IMPORTANT]
> **Problem (`checkpointing`)：实现模型检查点（1 分）**
>
> 实现以下两个函数用于保存和加载检查点：
>
> - `def save_checkpoint(model, optimizer, iteration, out)`：将 `model`、`optimizer` 和 `iteration` 的所有状态保存到类文件对象或路径 `out` 中。你可以调用模型和优化器的 `state_dict` 方法获取状态，并用 `torch.save(obj, out)` 写入 `out`（PyTorch 同时支持路径和类文件对象）。常见做法是将 `obj` 组织为字典，但只要能正确加载回来，格式不限。
>   - `model: torch.nn.Module`
>   - `optimizer: torch.optim.Optimizer`
>   - `iteration: int`
>   - `out: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]`
> - `def load_checkpoint(src, model, optimizer)`：从 `src`（路径或类文件对象）加载检查点，恢复模型和优化器状态，并返回检查点中保存的迭代步数 `iteration`。可使用 `torch.load(src)` 读取内容，并调用模型和优化器的 `load_state_dict` 方法恢复状态。
>   - `src: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]`
>   - `model: torch.nn.Module`
>   - `optimizer: torch.optim.Optimizer`
>
> 请完成 `[adapters.run_save_checkpoint]` 和 `[adapters.run_load_checkpoint]` 适配器，并确保通过 `uv run pytest -k test_checkpointing`。

### 5.3 训练循环脚本（Training loop）

现在终于可以把你实现的全部组件整合进主训练脚本了。让脚本能够方便地使用不同超参数启动训练（例如通过命令行参数传入）会带来极大便利，因为后续你将多次运行实验以研究不同选择对训练的影响。

> [!IMPORTANT]
> **Problem (`training_together`)：整合训练循环（4 分）**
>
> **提交要求（Deliverable）**：编写一个训练脚本，根据用户输入运行完整的训练循环。我们建议你的训练脚本至少支持以下功能：
> - 能够灵活配置和控制各种模型与优化器超参数。
> - 使用 `np.memmap` 高效加载大型训练集和验证集。
> - 将检查点序列化保存到用户指定的路径。
> - 定期记录训练集和验证集的性能指标（例如输出到控制台，和/或记录到 Weights & Biases 等外部服务[^9]）。

[^9]: `https://wandb.ai`

---

## 6 文本生成（Generating text）

既然已经能够训练模型，最后一块拼图就是让模型生成文本。回顾一下，语言模型接收一个（可能带批次维度的）长度为 `sequence_length` 的整数序列，输出一个大小为 `(sequence_length, vocab_size)` 的矩阵，其中序列中每个位置对应预测该位置之后下一个 token 的分布。下面我们将编写几个函数，将其转化为新序列的采样方案。

### Softmax
按照标准约定，语言模型的输出是最后一层线性层的输出（即 “logits”），因此需要通过前面公式 (10) 中的 softmax 运算将其转化为归一化概率分布。

### 解码（Decoding）
为了从模型生成文本（解码），我们向模型提供一段前缀 token 序列（“提示词 / prompt”），让模型给出词表上预测下一个 token 的概率分布，然后从该分布中采样得到下一个输出 token。

具体而言，解码的单步过程接收序列 $x_{1\dots t}$，并按如下公式返回下一个 token $x_{t+1}$：

$$P(x_{t+1} = i \mid x_{1\dots t}) = \frac{\exp(v_i)}{\sum_j \exp(v_j)} \tag{21}$$

$$v = \text{TransformerLM}(x_{1\dots t})_t \in \mathbb{R}^{\text{vocab\_size}} \tag{22}$$

其中 `TransformerLM` 接收长度为 `sequence_length` 的序列并输出 `(sequence_length, vocab_size)` 的矩阵；我们取该矩阵的最后一个元素，因为我们需要的是第 $t$ 个位置对下一个 token 的预测。

反复从上述单步条件分布中采样（每一步把刚刚生成的输出 token 追加到下一步解码的输入末尾），直到生成序列结束标记 `<|endoftext|>`（或达到用户指定的最大生成 token 数），即可得到一个基础解码器。

### 解码技巧（Decoder tricks）
我们将使用较小规模的模型进行实验，而小模型有时会生成质量很低的文本。两个简单的解码技巧可以显著改善这一问题：

1. **温度缩放（Temperature scaling）**：引入温度参数 $\tau$ 来调整 softmax：
   $$\text{softmax}(v, \tau)_i = \frac{\exp(v_i / \tau)}{\sum_{j=1}^{\text{vocab\_size}} \exp(v_j / \tau)}. \tag{23}$$
   注意当 $\tau \to 0$ 时，$v$ 中的最大元素会占主导地位，softmax 输出趋近于集中在最大元素位置上的 one-hot 向量。

2. **核采样 / Top-$p$ 采样（Nucleus or top-$p$ sampling）**：通过截断低概率 token 来修正采样分布。设 $q$ 为经过（温度缩放后的）softmax 得到的长度为 `vocab_size` 的概率分布，带超参数 $p$ 的核采样按如下公式生成下一个 token：
   $$P(x_{t+1} = i \mid q) = \begin{cases} \dfrac{q_i}{\sum_{j \in V(p)} q_j} & \text{if } i \in V(p) \\ 0 & \text{otherwise} \end{cases} \tag{24}$$
   其中 $V(p)$ 是满足 $\sum_{j \in V(p)} q_j \ge p$ 的**最小**索引集合。计算方法很简单：先将概率分布 $q$ 按概率从大到小排序，依次选取概率最大的词表元素，直到累积概率达到目标阈值 $p$。

> [!IMPORTANT]
> **Problem (`decoding`)：解码生成（3 分）**
>
> **提交要求（Deliverable）**：实现一个从语言模型进行解码的函数，建议支持以下功能：
> - 根据用户提供的提示词生成补全文本（即输入 $x_{1\dots t}$ 并不断采样，直到遇到 `<|endoftext|>` token）。
> - 允许用户控制生成的最大 token 数量。
> - 给定温度值 $\tau$，在采样前对预测的下一 token 分布应用 softmax 温度缩放。
> - 给定用户指定的阈值 $p$，支持 Top-$p$ 采样（[A. Holtzman et al., 2020]，又称 nucleus sampling）。

---

## 7 实验（Experiments）

现在是时候把一切整合起来，在预训练数据集上训练（小型）语言模型了。

### 7.1 如何开展实验与提交要求（How to Run Experiments and Deliverables）

理解 Transformer 各架构组件背后原理的最佳方式，就是亲自动手修改并运行它——动手实践无可替代。

为此，你需要能够**快速、一致地开展实验，并做好完整记录**。为了快速迭代，我们将在小规模模型（总参数量约 17M）和简单数据集（TinyStories）上运行大量实验；为了保持一致性，你将系统地消融（ablate）各个组件并调整超参数；为了留存记录，我们要求你提交一份实验日志以及每次实验对应的学习曲线（learning curves）。

为了能够提交损失曲线，**请务必定期评估验证集损失，并同时记录梯度步数（steps）和实际耗时（wall-clock time）**。使用 Weights & Biases 等日志记录工具会非常有帮助。

> [!IMPORTANT]
> **Problem (`experiment_log`)：实验日志（3 分）**
>
> 为你的训练和评估代码搭建实验追踪基础设施，使你能够按梯度步数和实际耗时（wall-clock time）追踪各项实验及其损失曲线。
>
> **提交要求（Deliverable）**：实验日志记录基础设施代码，以及针对本节后续所有作业问题的实验日志（一份记录你所尝试过的所有实验的文档）。

### 7.2 TinyStories

我们首先从非常简单的数据集 TinyStories [R. Eldan et al., 2023] 入手，在其上模型训练很快，且能观察到许多有趣的现象。数据集获取说明见第 1 节。下面是该数据集的一条示例：

> [!NOTE]
> **Example (`tinystories_example`)：TinyStories 数据集示例**
>
> Once upon a time there was a little boy named Ben. Ben loved to explore the world around him. He saw many amazing things, like beautiful vases that were on display in a store. One day, Ben was walking through the store when he came across a very special vase. When Ben saw it he was amazed! He said, “Wow, that is a really amazing vase! Can I buy it?” The shopkeeper smiled and said, “Of course you can. You can take it home and show all your friends how amazing it is!” So Ben took the vase home and he was so proud of it! He called his friends over and showed them the amazing vase. All his friends thought the vase was beautiful and couldn’t believe how lucky Ben was. And that’s how Ben found an amazing vase in the store!

#### 7.2.1 超参数调优（Hyperparameter tuning）
我们先给出一些基础起步超参数，其余超参数需要你自行探索合适的设置：

- **词表大小（`vocab_size`）**：`10000`。常见词表大小在数万到数十万之间，你可以尝试调整它并观察词表和模型行为的变化。
- **上下文长度（`context_length`）**：`256`。像 TinyStories 这样简单的数据集可能不需要很长的序列长度，但在后续的 OpenWebText 上你可能需要调整它。可以尝试改变该值，观察其对单步运行时间和最终困惑度的影响。
- **`d_model`**：`512`。略小于许多小型 Transformer 论文中常用的 768，但能加快训练速度。
- **`d_ff`**：`1344`。约等于 $\frac{8}{3} d_{\text{model}}$ 且为 64 的倍数，有利于 GPU 性能发挥。
- **RoPE 参数 $\Theta$**：`10000`。
- **层数与注意力头数**：`4` 层，`16` 头。组合起来大约有 17M 非嵌入层参数，是一个相当小巧的 Transformer。
- **总处理 token 数**：`327,680,000`（你的 $\text{batch\_size} \times \text{total\_steps} \times \text{context\_length}$ 应大致等于该数值）。

你需要通过反复试验，为以下其余超参数找到合适的默认值：**学习率（learning rate）**、**学习率预热（learning rate warmup）**、**其他 AdamW 超参数（$\beta_1, \beta_2, \varepsilon$）**以及**权重衰减（weight decay）**。典型取值可参考 D. P. Kingma et al. [22]。

#### 7.2.2 整合运行（Putting it together）
现在你可以把训练好的 BPE 分词器、分词后的训练数据集以及你编写的训练循环整合起来运行。**重要提示**：如果你的实现正确且高效，上述超参数在单张 B200 GPU 上的总运行时间大约为 20–30 分钟。如果耗时远超于此，请检查数据加载、检查点保存或验证损失计算代码是否存在性能瓶颈，并确认实现已正确批处理。

#### 7.2.3 调试模型架构的技巧（Tips and tricks for debugging model architectures）
我们强烈建议熟练使用 IDE 内置的调试器（如 VSCode / Zed），这比用 `print` 语句调试省时得多；如果你使用纯文本编辑器，可以使用 `ipdb` 等工具。调试模型架构时的几个实用习惯：
- 开发任何神经网络架构时，常见的第一步是**在单个 minibatch 上过拟合**。如果你的实现正确，应当能迅速将训练损失降到接近 0。
- 在模型各组件中设置断点，检查中间张量的形状是否符合预期。
- 监控激活值、模型权重和梯度的范数，确保没有出现梯度爆炸或梯度消失。

> [!IMPORTANT]
> **Problem (`learning_rate`)：调节学习率（预计 2 B200 小时）（3 分）**
>
> 学习率是最关键的待调超参数之一。基于你训练的基础模型，回答以下问题：
>
> (a) 对学习率进行超参数扫描（hyperparameter sweep），并报告最终损失（如果优化器发散则注明发散）。  
> **提交要求（Deliverable）**：不同学习率对应的学习曲线，并说明你的超参数搜索策略。  
> **提交要求（Deliverable）**：一个在 TinyStories 上逐 token 验证集损失**不超过 1.45** 的模型。
>
> > [!TIP]
> > **低资源提示（Low-Resource Tip）：在 CPU 或 Apple Silicon 上减少训练步数**
> >
> > 如果你在 `cpu` 或 `mps` 上运行，可以将总处理 token 数降至 $40,000,000$，这已足以生成较为流畅的文本；同时目标验证集损失可从 `1.45` 放宽至 `2.00`。
> >
> > 在配备 36 GB 内存的 M4 Max 芯片上运行课程组参考代码并使用调优后的学习率，采用 $\text{batch\_size} \times \text{total\_steps} \times \text{context\_length} = 32 \times 5000 \times 256 = 40,960,000$ tokens，在 `cpu` 上耗时 1 小时 22 分钟，在 `mps` 上耗时 36 分钟，在第 5000 步达到 `1.80` 的验证集损失。
> >
> > 额外建议：
> > - 使用 $N$ 步训练时，建议将余弦学习率衰减调度调整为恰好在第 $N$ 步衰减到最小学习率。
> > - 使用 `mps` 时，**不要**启用 TF32 kernel，即**不要**像在 `cuda` 上那样设置：
> >   ```python
> >   torch.set_float32_matmul_precision('high')
> >   ```
> >   我们在 `mps`（PyTorch 2.9.0）上尝试启用 TF32 kernel 时发现，后端有时会静默使用有缺陷的 kernel，导致训练不稳定。
> > - 可以通过 `torch.compile` 进行 JIT 编译来加速训练：
> >   - 在 `cpu` 上：
> >     ```python
> >     model = torch.compile(model)
> >     ```
> >   - 在 `mps` 上，可以通过以下方式对反向传播做一定优化（截至 PyTorch 2.9.0，`mps` 尚不支持 Inductor 编译）：
> >     ```python
> >     model = torch.compile(model, backend="aot_eager")
> >     ```
>
> (b) 经验法则常说最优学习率位于“稳定性边缘（at the edge of stability）”。请探究学习率开始发散的临界点与你的最优学习率之间的关系。  
> **提交要求（Deliverable）**：学习率逐步增大的学习曲线（至少包含一次发散的实验），以及关于这与收敛速度关系的分析。

接下来，我们改变批次大小（batch size）并观察训练变化。批次大小很重要——它通过更大的矩阵乘法让我们更充分地利用 GPU，但批次大小总是越大越好吗？让我们通过实验来寻找答案。

> [!IMPORTANT]
> **Problem (`batch_size_experiment`)：批次大小变化实验（预计 1 B200 小时）（1 分）**
>
> 将 `batch_size` 从 1 一直变化到 GPU 显存上限，并在中间至少尝试若干个不同取值（包括 64 和 128 等常见大小）。
>
> **提交要求（Deliverable）**：不同批次大小对应的学习曲线（如有必要，请重新优化学习率）。  
> **提交要求（Deliverable）**：用几句话讨论你关于批次大小及其对训练影响的发现。

有了自己的解码器之后，我们现在就可以生成文本了！让我们从模型中采样并看看效果如何。作为参考，你得到的输出质量至少应达到下面示例的水平：

> [!NOTE]
> **Example (`ts_generate_example`)：TinyStories 语言模型采样输出示例**
>
> Once upon a time, there was a pretty girl named Lily. She loved to eat gum, especially the big black one. One day, Lily’s mom asked her to help cook dinner. Lily was so excited! She loved to help her mom. Lily’s mom made a big pot of soup for dinner. Lily was so happy and said, “Thank you, Mommy! I love you.” She helped her mom pour the soup into a big bowl. After dinner, Lily’s mom made some yummy soup. Lily loved it! She said, “Thank you, Mommy! This soup is so yummy!” Her mom smiled and said, “I’m glad you like it, Lily.” They finished cooking and continued to cook together. The end.

> [!TIP]
> **低资源提示（Low-Resource Tip）：在 CPU 或 Apple Silicon 上生成文本**
>
> 如果你采用的是总计处理 40M tokens 的低资源配置，模型生成的文本仍然会像英语，但流畅度不如上面示例。以下是我们在 40M tokens 上训练的 TinyStories 模型生成的参考样本：
>
> Once upon a time, there was a little girl named Sue. Sue had a tooth that she loved very much. It was his best head. One day, Sue went for a walk and met a ladybug! They became good friends and played on the path together.
>
> “Hey, Polly! Let’s go out!” said Tim. Sue looked at the sky and saw that it was difficult to find a way to dance shining. She smiled and agreed to help the talking!“
>
> As Sue watched the sky moved, what it was. She

以下是该问题的具体要求：

> [!IMPORTANT]
> **Problem (`generate`)：生成文本（1 分）**
>
> 使用你的解码器和训练好的检查点，报告模型生成的文本。你可能需要调节解码器参数（temperature、top-$p$ 等）以获得流畅输出。
>
> **提交要求（Deliverable）**：至少 256 个 token 的生成文本（或直到第一个 `<|endoftext|>` token），并对输出流畅度做简短评价，同时指出至少两个影响生成质量好坏的因素。

### 7.3 消融实验与架构修改（Ablations and architecture modification）

理解 Transformer 的最好方式是亲自动手修改它并观察行为变化。下面我们将进行几项简单的消融和修改实验。

#### 消融 1：层归一化（Ablation 1: layer normalization）
人们常说层归一化对 Transformer 的训练稳定性至关重要。但也许我们想“冒险一试”：把每个 Transformer 块中的 RMSNorm 全部去掉，看看会发生什么。

> [!IMPORTANT]
> **Problem (`layer_norm_ablation`)：移除 RMSNorm 并训练（预计 0.5 B200 小时）（1 分）**
>
> 移除 Transformer 中的所有 RMSNorm 并重新训练。在之前的最优学习率下会发生什么？降低学习率后能否恢复稳定？
>
> **提交要求（Deliverable）**：移除 RMSNorm 后的训练学习曲线，以及（调整后）最佳学习率对应的学习曲线。  
> **提交要求（Deliverable）**：用几句话评述 RMSNorm 的作用。

接下来我们考察另一个乍看似乎颇为随意的层归一化设计选择。**Pre-norm** Transformer 块定义为：

$$z = x + \text{MultiHeadSelfAttention}(\text{RMSNorm}(x)) \tag{25}$$

$$y = z + \text{FFN}(\text{RMSNorm}(z)). \tag{26}$$

这是对原始 Transformer 架构为数不多的“共识性”改进之一；原始 Transformer 采用的是 **post-norm** 方式：

$$z = \text{RMSNorm}(x + \text{MultiHeadSelfAttention}(x)) \tag{27}$$

$$y = \text{RMSNorm}(z + \text{FFN}(z)). \tag{28}$$

让我们改回 post-norm，看看效果如何。

> [!IMPORTANT]
> **Problem (`pre_norm_ablation`)：实现 post-norm 并训练（预计 0.5 B200 小时）（1 分）**
>
> 将你的 pre-norm Transformer 修改为 post-norm 版本并训练，观察结果。
>
> **提交要求（Deliverable）**：post-norm Transformer 与 pre-norm Transformer 对比的学习曲线。

由此可见，层归一化对 Transformer 的行为有着重大影响，甚至连层归一化放置的位置都至关重要。

#### 消融 2：位置编码（Ablation 2: position embeddings）
接下来我们探究位置编码对模型性能的影响。具体来说，将基础模型（带 RoPE）与完全不包含任何位置编码的模型（**NoPE**）进行对比。研究表明，带因果掩码的 decoder-only Transformer（正是我们实现的这种）在理论上即使不显式提供位置编码，也能隐式推断出相对或绝对位置信息 [Y.-H. H. Tsai et al., 2019; A. Kazemnejad et al., 2023]。现在我们从实验上检验 NoPE 与 RoPE 相比表现如何。

> [!IMPORTANT]
> **Problem (`no_pos_emb`)：实现 NoPE（预计 0.5 B200 小时）（1 分）**
>
> 修改带 RoPE 的 Transformer 实现，完全移除位置编码信息，观察结果。
>
> **提交要求（Deliverable）**：对比 RoPE 与 NoPE 性能的学习曲线。

#### 消融 3：SwiGLU 与 SiLU 对比（Ablation 3: SwiGLU vs. SiLU）
接下来，我们效仿 N. Shazeer [20]，检验前馈网络中门控机制的重要性：将 SwiGLU 前馈网络与仅使用 SiLU 激活、不含门控线性单元（GLU）的前馈网络进行对比：

$$\text{FFN}_{\text{SiLU}}(x) = W_2 \, \text{SiLU}(W_1 x). \tag{29}$$

回顾在 SwiGLU 实现中，我们将前馈网络内部维度设为约 $d_{\text{ff}} = \frac{8}{3} d_{\text{model}}$（同时满足 $d_{\text{ff}} \bmod 64 = 0$ 以利用 GPU Tensor Cores）。在该消融基线中，你的 $\text{FFN}_{\text{SiLU}}$ 实现应改为 $d_{\text{ff}} = 4 \times d_{\text{model}}$，以近似匹配默认 SwiGLU 前馈网络（包含三个而非两个权重矩阵）的参数量。

> [!IMPORTANT]
> **Problem (`swiglu_ablation`)：SwiGLU vs. SiLU（预计 0.5 B200 小时）（1 分）**
>
> **提交要求（Deliverable）**：在近似匹配参数量的条件下，对比 SwiGLU 与 SiLU 前馈网络性能的学习曲线。  
> **提交要求（Deliverable）**：用几句话讨论你的实验发现。

> [!TIP]
> **低资源提示（Low-Resource Tip）：GPU 资源有限的在线学习者可在 TinyStories 上继续测试改进**
>
> 在作业剩余部分，我们将转向规模更大、噪声更多的网页数据集（OpenWebText），尝试架构改进并（可选）向课程排行榜提交结果。
>
> 在 OpenWebText 上将语言模型训练到流畅需要较长时间，因此建议 GPU 资源有限的自学同学继续在 TinyStories 上测试架构改进（以验证集损失作为评估指标）。

### 7.4 在 OpenWebText 上运行（Running on OpenWebText）

现在我们转向一个更标准的、来自网页抓取的预训练数据集。我们同样提供了 OpenWebText [A. Gokaslan et al., 2019] 的一个子集作为单个纯文本文件，获取方式见第 1 节。

以下是 OpenWebText 中的一条文本示例。可以看到，文本内容更加真实、复杂且多样。建议你浏览一下训练集，直观了解网页抓取语料的特点：

> [!NOTE]
> **Example (`owt_example`)：OpenWebText 数据集示例**
>
> Baseball Prospectus director of technology Harry Pavlidis took a risk when he hired Jonathan Judge.
>
> Pavlidis knew that, as Alan Schwarz wrote in The Numbers Game, “no corner of American culture is more precisely counted, more passionately quantified, than performances of baseball players.” With a few clicks here and there, you can find out that Noah Syndergaard’s fastball revolves more than 2,100 times per minute on its way to the plate, that Nelson Cruz had the game’s highest average exit velocity among qualified hitters in 2016 and myriad other tidbits that seem ripped from a video game or science fiction novel. The rising ocean of data has empowered an increasingly important actor in baseball’s culture: the analytical hobbyist.
>
> That empowerment comes with added scrutiny – on the measurements, but also on the people and publications behind them. With Baseball Prospectus, Pavlidis knew all about the backlash that accompanies quantitative imperfection. He also knew the site’s catching metrics needed to be reworked, and that it would take a learned mind – someone who could tackle complex statistical modeling problems – to complete the job.
>
> “He freaks us out.” Harry Pavlidis
>
> Pavlidis had a hunch that Judge “got it” based on the latter’s writing and their interaction at a site-sponsored ballpark event. […]

**注意**：在本实验中，你可能需要重新调节学习率或批次大小等超参数。

> [!IMPORTANT]
> **Problem (`main_experiment`)：OpenWebText 实验（预计 2 B200 小时）（2 分）**
>
> 使用与 TinyStories 相同的模型架构和总训练迭代步数，在 OpenWebText 上训练你的语言模型。该模型表现如何？
>
> **提交要求（Deliverable）**：OpenWebText 上语言模型的学习曲线。描述其与 TinyStories 损失的差异——应如何理解这些损失值？  
> **提交要求（Deliverable）**：与 TinyStories 相同格式的 OpenWebText 语言模型生成文本。该文本流畅度如何？为什么在相同模型规模与计算预算下，输出质量比 TinyStories 差？

### 7.5 自主改进 + 排行榜（Your own modification + leaderboard）

恭喜你走到这一步，马上就大功告成了！现在你将尝试改进 Transformer 架构，看看你的超参数和架构设计在全班同学中表现如何。

#### 排行榜规则（Rules for the leaderboard）
除以下两条外没有任何限制：
- **运行时间（Runtime）**：在单张 B200 上运行时间不得超过 **45 分钟**。如果使用 SLURM 或 Modal，建议在提交脚本中强制限制运行时间。
- **数据（Data）**：只能使用我们提供的 OpenWebText 训练数据集。

除此之外，你可以自由发挥任何想法！

如果你在寻找改进灵感，可以参考以下资源：
- 最先进的开源大语言模型家族，如 Llama 3 [A. Grattafiori et al., 2024] 或 Qwen 2.5 [A. Yang et al., 2024]。
- NanoGPT 速通仓库（`https://github.com/KellerJordan/modded-nanogpt`），社区成员在其中分享了许多面向小规模语言模型预训练“速通（speedrunning）”的有趣改进。例如，一个可追溯到原始 Transformer 论文的常见改动是**共享输入与输出嵌入层的权重（weight tying）**（参见 A. Vaswani et al. [8] 第 3.4 节和 A. Chowdhery et al. [16] 第 2 节）。如果尝试权重共享，你可能需要减小嵌入层/LM head 初始化的标准差。

在正式运行完整的 45 分钟训练前，建议先在 OpenWebText 的小子集或 TinyStories 上验证这些改动。

需要提醒的是：你在本次排行榜中发现的一些有效改动，未必都能泛化到更大规模的预训练中。我们会在课程的缩放定律（Scaling Laws）单元进一步探讨这一问题。

> [!IMPORTANT]
> **Problem (`leaderboard`)：排行榜挑战（预计 10 B200 小时）（6 分）**
>
> 按照上述排行榜规则训练模型，目标是在 **0.75 B200 小时（45 分钟）**内尽可能降低语言模型的验证集损失。
>
> **提交要求（Deliverable）**：记录到的最终验证集损失、横轴清晰标明实际耗时（wall-clock time，小于 45 分钟）的对应学习曲线，以及你所做改进的说明。排行榜提交至少应击败 `5.0` 损失的朴素基线。请在此处提交排行榜：`https://github.com/stanford-cs336/assignment1-basics-leaderboard`。

---

## 参考文献（Bibliography）

[1] R. Eldan and Y. Li, “TinyStories: How Small Can Language Models Be and Still Speak Coherent English?,” 2023.  
[2] A. Gokaslan, V. Cohen, E. Pavlick, and S. Tellex, “OpenWebText corpus,” 2019.  
[3] R. Sennrich, B. Haddow, and A. Birch, “Neural Machine Translation of Rare Words with Subword Units,” in *Proc. of ACL*, 2016.  
[4] C. Wang, K. Cho, and J. Gu, “Neural Machine Translation with Byte-Level Subwords,” 2019.  
[5] P. Gage, “A new algorithm for data compression,” *C Users Journal*, vol. 12, no. 2, pp. 23–38, Feb. 1994.  
[6] A. Radford, J. Wu, R. Child, D. Luan, D. Amodei, and I. Sutskever, “Language Models are Unsupervised Multitask Learners,” 2019.  
[7] A. Radford, K. Narasimhan, T. Salimans, and I. Sutskever, “Improving Language Understanding by Generative Pre-Training,” 2018.  
[8] A. Vaswani *et al.*, “Attention is All you Need,” in *Proc. of NeurIPS*, 2017.  
[9] T. Q. Nguyen and J. Salazar, “Transformers without Tears: Improving the Normalization of Self-Attention,” in *Proc. of IWSWLT*, 2019.  
[10] R. Xiong *et al.*, “On Layer Normalization in the Transformer Architecture,” in *Proc. of ICML*, 2020.  
[11] J. L. Ba, J. R. Kiros, and G. E. Hinton, “Layer Normalization,” 2016.  
[12] H. Touvron *et al.*, “LLaMA: Open and Efficient Foundation Language Models,” 2023.  
[13] B. Zhang and R. Sennrich, “Root Mean Square Layer Normalization,” in *Proc. of NeurIPS*, 2019.  
[14] A. Grattafiori *et al.*, “The Llama 3 Herd of Models.” [Online]. Available: `https://arxiv.org/abs/2407.21783`  
[15] A. Yang *et al.*, “Qwen2.5 Technical Report,” *arXiv preprint arXiv:2412.15115*, 2024.  
[16] A. Chowdhery *et al.*, “PaLM: Scaling Language Modeling with Pathways,” 2022.  
[17] D. Hendrycks and K. Gimpel, “Bridging Nonlinearities and Stochastic Regularizers with Gaussian Error Linear Units,” 2016.  
[18] S. Elfwing, E. Uchibe, and K. Doya, “Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning.” [Online]. Available: `https://arxiv.org/abs/1702.03118`  
[19] Y. N. Dauphin, A. Fan, M. Auli, and D. Grangier, “Language Modeling with Gated Convolutional Networks.” [Online]. Available: `https://arxiv.org/abs/1612.08083`  
[20] N. Shazeer, “GLU Variants Improve Transformer,” 2020.  
[21] J. Su, Y. Lu, S. Pan, B. Wen, and Y. Liu, “RoFormer: Enhanced Transformer with Rotary Position Embedding,” 2021.  
[22] D. P. Kingma and J. Ba, “Adam: A Method for Stochastic Optimization,” in *Proc. of ICLR*, 2015.  
[23] I. Loshchilov and F. Hutter, “Decoupled Weight Decay Regularization,” in *Proc. of ICLR*, 2019.  
[24] T. B. Brown *et al.*, “Language Models are Few-Shot Learners,” in *Proc. of NeurIPS*, 2020.  
[25] J. Kaplan *et al.*, “Scaling Laws for Neural Language Models,” 2020.  
[26] J. Hoffmann *et al.*, “Training Compute-Optimal Large Language Models,” 2022.  
[27] A. Holtzman, J. Buys, L. Du, M. Forbes, and Y. Choi, “The Curious Case of Neural Text Degeneration,” in *Proc. of ICLR*, 2020.  
[28] Y.-H. H. Tsai, S. Bai, M. Yamada, L.-P. Morency, and R. Salakhutdinov, “Transformer Dissection: An Unified Understanding for Transformer's Attention via the Lens of Kernel,” in *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)*, K. Inui, J. Jiang, V. Ng, and X. Wan, Eds., Hong Kong, China: Association for Computational Linguistics, Nov. 2019, pp. 4344–4353. doi: `10.18653/v1/D19-1443`.  
[29] A. Kazemnejad, I. Padhi, K. Natesan, P. Das, and S. Reddy, “The Impact of Positional Encoding on Length Generalization in Transformers,” in *Thirty-seventh Conference on Neural Information Processing Systems*, 2023. [Online]. Available: `https://openreview.net/forum?id=Drrl2gcjzl`
