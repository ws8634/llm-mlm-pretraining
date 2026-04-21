import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import math
import random


class SimpleTokenizer:
    def __init__(self, vocab_size=5000):
        self.vocab_size = vocab_size
        self.PAD_IDX = 0
        self.CLS_IDX = 1
        self.SEP_IDX = 2
        self.MASK_IDX = 3
        self.UNK_IDX = 4
        
        self.word2idx = {
            '[PAD]': self.PAD_IDX,
            '<[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]>': self.CLS_IDX,
            '[SEP]': self.SEP_IDX,
            '[MASK]': self.MASK_IDX,
            '[UNK]': self.UNK_IDX
        }
        self.idx2word = {v: k for k, v in self.word2idx.items()}
        self.next_idx = 5
    
    def build_vocab(self, sentences):
        for sentence in sentences:
            for word in sentence.split():
                if word not in self.word2idx and self.next_idx < self.vocab_size:
                    self.word2idx[word] = self.next_idx
                    self.idx2word[self.next_idx] = word
                    self.next_idx += 1
    
    def tokenize(self, sentence):
        tokens = ['<[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]>']
        tokens.extend(sentence.split())
        tokens.append('[SEP]')
        return tokens
    
    def convert_tokens_to_ids(self, tokens):
        ids = []
        for token in tokens:
            if token in self.word2idx:
                ids.append(self.word2idx[token])
            else:
                ids.append(self.UNK_IDX)
        return ids
    
    def convert_ids_to_tokens(self, ids):
        tokens = []
        for idx in ids:
            if idx in self.idx2word:
                tokens.append(self.idx2word[idx])
            else:
                tokens.append('[UNK]')
        return tokens


class SimpleMLMDataset(Dataset):
    def __init__(self, sentences, tokenizer, max_len=32, mask_prob=0.15):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.mask_prob = mask_prob
        self.examples = []
        
        for sentence in sentences:
            tokens = tokenizer.tokenize(sentence)
            if len(tokens) > max_len:
                tokens = tokens[:max_len]
            input_ids = tokenizer.convert_tokens_to_ids(tokens)
            self.examples.append(input_ids)
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        input_ids = self.examples[idx]
        
        input_ids, attention_mask, labels = self.mask_tokens(input_ids)
        
        input_ids = self.pad_or_truncate(input_ids, self.max_len, self.tokenizer.word2idx['[PAD]'])
        attention_mask = self.pad_or_truncate(attention_mask, self.max_len, 0)
        labels = self.pad_or_truncate(labels, self.max_len, -100)
        
        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
            'labels': torch.tensor(labels, dtype=torch.long)
        }
    
    def mask_tokens(self, input_ids):
        input_ids = input_ids.copy()
        labels = [-100] * len(input_ids)
        attention_mask = [1] * len(input_ids)
        
        special_tokens = {0, 1, 2}
        
        candidate_positions = [i for i, token_id in enumerate(input_ids) 
                               if token_id not in special_tokens]
        
        if not candidate_positions:
            return input_ids, attention_mask, labels
        
        num_to_mask = max(1, int(len(candidate_positions) * self.mask_prob))
        
        random.shuffle(candidate_positions)
        mask_positions = candidate_positions[:num_to_mask]
        
        for pos in mask_positions:
            labels[pos] = input_ids[pos]
            
            rand = random.random()
            if rand < 0.8:
                input_ids[pos] = self.tokenizer.word2idx['[MASK]']
            elif rand < 0.9:
                vocab_size = len(self.tokenizer.word2idx)
                special_token_ids = set(special_tokens)
                while True:
                    random_token = random.randint(0, vocab_size - 1)
                    if random_token not in special_token_ids:
                        input_ids[pos] = random_token
                        break
        
        return input_ids, attention_mask, labels
    
    def pad_or_truncate(self, sequence, max_len, pad_value):
        if len(sequence) > max_len:
            return sequence[:max_len]
        else:
            return sequence + [pad_value] * (max_len - len(sequence))


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class SimpleTransformerEncoder(nn.Module):
    def __init__(
        self,
        vocab_size,
        d_model=128,
        nhead=2,
        num_encoder_layers=2,
        dim_feedforward=512,
        max_len=32,
        dropout=0.1
    ):
        super().__init__()
        
        self.d_model = d_model
        self.vocab_size = vocab_size
        
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_len, dropout)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        
        self.lm_head = nn.Linear(d_model, vocab_size)
        
        self._init_weights()
    
    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, input_ids, attention_mask=None, labels=None):
        x = self.embedding(input_ids) * math.sqrt(self.d_model)
        x = self.positional_encoding(x)
        
        if attention_mask is not None:
            key_padding_mask = ~attention_mask.bool()
        else:
            key_padding_mask = None
        
        outputs = self.transformer_encoder(x, src_key_padding_mask=key_padding_mask)
        
        logits = self.lm_head(outputs)
        
        loss = None
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fn(logits.view(-1, self.vocab_size), labels.view(-1))
        
        return {
            'logits': logits,
            'loss': loss
        }


def generate_sample_sentences():
    sentences = [
        "深度学习 是 机器学习 的 一个 分支",
        "神经网络 可以 从 数据 中 学习 特征",
        "自然语言处理 让 计算机 理解 人类 语言",
        "计算机视觉 帮助 机器 识别 图像",
        "强化学习 通过 试错 来 优化 策略",
        "人工智能 正在 改变 我们 的 生活 方式",
        "机器学习 模型 需要 大量 数据 进行 训练",
        "特征工程 是 传统 机器学习 的 重要 步骤",
        "表示学习 自动 从 数据 中 提取 有用 特征",
        "预训练 模型 在 NLP 领域 取得 巨大 成功",
        "Transformer 架构 成为 NLP 的 主流 选择",
        "注意力 机制 让 模型 关注 重要 信息",
        "多头 注意力 增强 模型 的 表达 能力",
        "位置 编码 为 序列 提供 顺序 信息",
        "残差 连接 帮助 训练 深层 网络",
        "层 归一化 稳定 训练 过程",
        "前馈 神经网络 增强 模型 非线性",
        "dropout 防止 模型 过拟合",
        "Adam 优化器 广泛 用于 深度学习",
        "学习率 调度器 帮助 模型 收敛",
        "批量 标准化 加速 训练 过程",
        "交叉熵 损失 常用 于 分类 任务",
        "均方 误差 损失 用于 回归 任务",
        "梯度 下降 是 最 基本 的 优化 方法",
        "随机 梯度 下降 每次 只 使用 一个 样本",
        "小批量 梯度 下降 平衡 效率 和 稳定性",
        "动量 项 加速 梯度 下降 的 收敛",
        "RMSProp 自 适应 调整 学习率",
        "早停 策略 防止 过拟合",
        "验证集 用于 调整 超 参数",
        "测试集 评估 最终 模型 性能",
        "混淆 矩阵 展示 分类 结果",
        "精确率 和 召回率 评估 分类 质量",
        "F1 分数 综合 精确率 和 召回率",
        "ROC 曲线 展示 分类器 性能",
        "AUC 值 量化 分类器 整体 性能",
        "过拟合 模型 在 训练集 表现 好 泛化 差",
        "欠拟合 模型 无法 学习 数据 规律",
        "正则化 方法 控制 模型 复杂度",
        "L1 正则化 产生 稀疏 解",
        "L2 正则化 防止 权重 过大",
        "集成 方法 结合 多个 模型",
        "bagging 通过 自助 采样 构建 多个 模型",
        "boosting 逐步 改进 模型",
        "stacking 组合 多个 基 模型",
        "随机 森林 是 bagging 的 代表",
        "GBDT 是 boosting 的 代表",
        "XGBoost 在 竞赛 中 表现 优异",
        "LightGBM 更快 更 高效",
        "CatBoost 自动 处理 类别 特征",
        "SVM 通过 核 函数 处理 非线性",
        "决策树 直观 可 解释",
        "朴素 贝叶斯 基于 贝叶斯 定理",
        "K 近邻 懒惰 学习 方法",
        "K 均值 无 监督 聚类",
        "层次 聚类 自底向上 或 自顶向下",
        "DBSCAN 基于 密度 的 聚类",
        "PCA 主 成分 分析 降维",
        "t-SNE 可视化 高 维 数据",
        "UMAP 保持 局部 和 全局 结构",
        "AutoML 自动 化 机器 学习 流程",
        "神经 架构 搜索 自动 设计 网络",
        "迁移 学习 重用 已有 知识",
        "领域 适应 适应 不同 分布",
        "多 任务 学习 同时 学习 多个 任务",
        "元 学习 学习 如何 学习",
        "小 样本 学习 从 少量 样本 学习",
        "零 样本 学习 从 未见 类别 泛化",
        "对比 学习 学习 相似性 表示",
        "自 监督 学习 利用 数据 本身 监督",
        "生成 模型 学习 数据 分布",
        "GAN 生成 对抗 网络",
        "VAE 变分 自 编码器",
        "扩散 模型 逐步 去噪",
        "自 回归 模型 逐次 生成",
        "语言 模型 预测 下 一个 词",
        "N-gram 简单 的 统计 语言 模型",
        "RNN 循环 神经网络 处理 序列",
        "LSTM 长 短期 记忆 网络",
        "GRU 门 控 循环 单元",
        "双向 RNN 同时 看 前后",
        "Seq2Seq 序列 到 序列 模型",
        "注意力 机制 的 Seq2Seq",
        "Transformer 完全 基于 注意力",
        "编码器 处理 输入 序列",
        "解码器 生成 输出 序列",
        "自 注意力 每个 位置 关注 所有 位置",
        "缩放 点积 注意力 计算 相似度",
        "查询 键 值 三个 向量",
        "掩码 注意力 防止 看 未来",
        "padding mask 忽略 填充",
        "look-ahead mask 只 看 过去",
        "多头 不同 的 注意力 头",
        "concatenate 合并 多头 结果",
        "线性 投影 变换 维度",
        "残差 连接 加 原始 输入",
        "LayerNorm 对 每 一层 归一化",
        "FeedForward 两 层 线性 加 激活",
        "GELU 激活 函数",
        "ReLU 简单 常用",
        "LeakyReLU 缓解 ReLU 死亡",
        "ELU 指数 线性 单元",
        "Swish 谷歌 提出",
        "Softmax 归一化 为 概率",
        "Sigmoid 二 分类 输出",
        "Tanh 双 曲 正切",
        "Softplus 平滑 ReLU",
        "激活 函数 引入 非线性",
        "损失 函数 衡量 预测 与 真实 差距",
        "优化器 更新 参数 最小化 损失",
        "反向 传播 计算 梯度",
        "梯度 下降 更新 参数",
        "学习率 控制 更新 步长",
        "学习率 预热 逐步 增加",
        "学习率 衰减 逐步 减少",
        "余弦 退火 平滑 衰减",
        "warmup 预热 阶段",
        "batch size 批量 大小",
        "epoch 遍历 一 次 数据集",
        "iteration 一 个 批量 的 训练",
        "梯度 累积 累积 多个 批量 梯度",
        "混合 精度 训练 半 精度 浮点",
        "FP16 减少 显存 占用",
        "FP32 保持 精度",
        "梯度 裁剪 防止 梯度 爆炸",
        "梯度 消失 深层 网络 问题",
        "梯度 爆炸 梯度 过大",
        "权重 初始化 影响 训练",
        "Xavier 初始化 适合 tanh",
        "He 初始化 适合 ReLU",
        "正交 初始化 稳定 循环 网络",
        "批量 归一化 BN",
        "层 归一化 LN",
        "实例 归一化 IN",
        "组 归一化 GN",
        "归一化 方法 各 有 优劣",
        "Dropout 随机 失活",
        "DropPath 随机 丢弃 路径",
        "StochasticDepth 随机 深度",
        "Label Smoothing 标签 平滑",
        "正则化 技术 防止 过拟合",
        "数据 扩充 增加 训练 数据",
        "水平 翻转 图像 增强",
        "随机 裁剪 图像 增强",
        "颜色 抖动 图像 增强",
        "随机 擦除 图像 增强",
        "Mixup 混合 样本",
        "Cutout 随机 遮挡",
        "CutMix 混合 遮挡",
        "图像 增强 技术",
        "文本 增强 技术",
        "回译 翻译 再 翻译",
        "同义词 替换",
        "随机 插入 删除",
        "EDA 简单 数据 增强",
        "数据 增强 提升 泛化",
        "模型 评估 指标",
        "分类 任务 指标",
        "回归 任务 指标",
        "排序 任务 指标",
        "信息 检索 指标",
        "MRR 平均 倒数 排名",
        "MAP 平均 精度 均值",
        "NDCG 归一化 折损 累计 增益",
        "BLEU 机器 翻译 指标",
        "ROUGE 摘要 评估",
        "METEOR 考虑 同义词",
        "Perplexity 困惑度",
        "困惑度 衡量 语言 模型",
        "困惑度 越 低 越 好",
        "PPL = 2^(-log2(P))",
        "评估 模型 性能",
        "基线 模型 对比",
        "消融 实验 验证 组件",
        "ablation study",
        "控制 变量 法",
        "实验 设计 原则",
        "可 复现性",
        "随机 种子 固定",
        "多次 实验 取 平均",
        "统计 显著性 检验",
        "t 检验",
        "置信 区间",
        "p 值",
        "实验 分析",
        "错误 分析",
        "bad case 分析",
        "模型 改进 方向",
        "深度 学习 研究 方法",
        "读 论文 复现 实验",
        "提出 新 想法 验证",
        "论文 写作",
        "实验 结果 展示",
        "图表 设计",
        "可视化 技术",
        "TensorBoard",
        "WandB",
        "实验 记录",
        "代码 管理",
        "Git 版本 控制",
        "实验 脚本",
        "配置 文件",
        "超 参数 搜索",
        "网格 搜索",
        "随机 搜索",
        "贝叶斯 优化",
        "Optuna",
        "Hyperopt",
        "自动 化 调参",
        "模型 部署",
        "模型 导出",
        "ONNX",
        "TensorRT",
        "模型 量化",
        "模型 蒸馏",
        "模型 压缩",
        "推理 加速",
        "生产 环境 部署",
        "API 服务",
        "微 服务 架构",
        "容器 化 部署",
        "Docker",
        "Kubernetes",
        "模型 监控",
        "A/B 测试",
        "持续 集成",
        "持续 部署",
        "MLOps",
        "机器 学习 工程",
        "数据 工程",
        "特征 存储",
        "数据 管道",
        "ETL 流程",
        "数据 质量",
        "数据 治理",
        "数据 版本 控制",
        "DVC",
        "机器 学习 生命 周期",
        "从 数据 到 模型",
        "从 模型 到 产品",
        "迭代 优化",
        "闭环 系统",
        "用户 反馈",
        "在线 学习",
        "增量 学习",
        "终身 学习",
        "持续 学习",
        "概念 漂移",
        "模型 更新",
        "模型 退化",
        "模型 维护",
        "AI 系统",
        "人机 协作",
        "可 解释 AI",
        "模型 可 解释性",
        "SHAP",
        "LIME",
        "attention 可视化",
        "特征 重要性",
        "样本 重要性",
        "对抗 样本",
        "鲁棒性",
        "安全性",
        "隐私 保护",
        "联邦 学习",
        "差分 隐私",
        "数据 加密",
        "模型 水印",
        "版权 保护",
        "AI 伦理",
        "公平性",
        "偏见 检测",
        "偏见 缓解",
        "透明度",
        "问责制",
        "AI 治理",
        "技术 向善",
        "社会 责任",
    ]
    return sentences


def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    sentences = generate_sample_sentences()
    print(f"Number of sentences: {len(sentences)}")
    
    tokenizer = SimpleTokenizer(vocab_size=2000)
    tokenizer.build_vocab(sentences)
    print(f"Vocabulary size: {len(tokenizer.word2idx)}")
    
    max_len = 32
    dataset = SimpleMLMDataset(sentences, tokenizer, max_len=max_len, mask_prob=0.15)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)
    
    vocab_size = len(tokenizer.word2idx)
    model = SimpleTransformerEncoder(
        vocab_size=vocab_size,
        d_model=128,
        nhead=2,
        num_encoder_layers=2,
        dim_feedforward=512,
        max_len=max_len,
        dropout=0.1
    ).to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    
    print("\nStarting MLM training...")
    print("=" * 50)
    
    num_epochs = 20
    total_steps = 0
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        num_batches = 0
        
        for batch_idx, batch in enumerate(dataloader):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            optimizer.zero_grad()
            
            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs['loss']
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            total_steps += 1
            
            if (batch_idx + 1) % 5 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}], Batch [{batch_idx+1}/{len(dataloader)}], Loss: {loss.item():.4f}")
        
        avg_loss = total_loss / num_batches
        print(f"\nEpoch [{epoch+1}/{num_epochs}] Average Loss: {avg_loss:.4f}")
        
        if (epoch + 1) % 5 == 0:
            print("\n" + "=" * 50)
            print("Testing MLM prediction...")
            print("=" * 50)
            test_mlm_prediction(model, tokenizer, device, dataset, max_len)
            print("=" * 50 + "\n")
    
    print("\nTraining completed!")
    return model, tokenizer


def test_mlm_prediction(model, tokenizer, device, dataset, max_len):
    model.eval()
    
    sample_idx = random.randint(0, len(dataset) - 1)
    sample = dataset[sample_idx]
    
    input_ids = sample['input_ids'].unsqueeze(0).to(device)
    attention_mask = sample['attention_mask'].unsqueeze(0).to(device)
    labels = sample['labels']
    
    input_tokens = tokenizer.convert_ids_to_tokens(input_ids[0].cpu().numpy())
    label_tokens = []
    for idx in labels.numpy():
        if idx == -100:
            label_tokens.append('[IGNORE]')
        else:
            label_tokens.append(tokenizer.idx2word.get(idx, '[UNK]'))
    
    print(f"\nOriginal input tokens:")
    for i, (tok, lbl) in enumerate(zip(input_tokens, label_tokens)):
        if lbl != '[IGNORE]':
            print(f"  Position {i}: {tok} -> {lbl}")
    
    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)
        logits = outputs['logits']
        
        predictions = torch.argmax(logits, dim=-1)[0].cpu().numpy()
    
    predicted_tokens = tokenizer.convert_ids_to_tokens(predictions)
    
    print(f"\nPredictions for masked positions:")
    correct = 0
    total_masked = 0
    
    for i, (input_tok, label_tok, pred_tok) in enumerate(zip(input_tokens, label_tokens, predicted_tokens)):
        if label_tok != '[IGNORE]':
            total_masked += 1
            is_correct = label_tok == pred_tok
            if is_correct:
                correct += 1
            status = "✓" if is_correct else "✗"
            print(f"  {status} Position {i}: Input='{input_tok}', True='{label_tok}', Predicted='{pred_tok}'")
    
    if total_masked > 0:
        accuracy = correct / total_masked * 100
        print(f"\n  Masked token accuracy: {accuracy:.1f}% ({correct}/{total_masked})")


if __name__ == "__main__":
    random.seed(42)
    torch.manual_seed(42)
    train()
