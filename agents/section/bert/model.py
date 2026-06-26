"""
bert_section/model.py

PatentBERT + 正交初始化分类头 的多标签排序模型

架构：
  anferico/bert-for-patents (BERT-base, 110M 参数)
       ↓  [CLS] token 向量 (768 维)
       ↓  Dropout(0.1)
  Linear(768 → 8)  ← 正交初始化权重（A-H，不含 Y）
       ↓
  Sigmoid → 每个 Section 的独立得分（用于排序）

【分类头初始化：正交初始化】
  原方案：用 PatentBERT [CLS] 编码 Section 描述，取余弦相似度矩阵初始化权重。
  问题：PatentBERT 存在各向异性（Anisotropy）问题，任意两段文本的 [CLS]
        余弦相似度均在 0.6~0.9，8 个 Section 的嵌入向量几乎平行，
        导致分类头的 8 个权重向量从同一起点出发，梯度信号相互干扰。
  新方案：nn.init.orthogonal_ 正交初始化
        8 个权重向量两两正交（点积为 0），每个节点从独立方向开始学习。
        这是多类分类头的理论最优初始化，不依赖任何外部嵌入模型。

【损失函数：排序 + 聚集 + BCE 三项联合】
  loss = ranking_lambda  × Pairwise Margin Ranking Loss  （主：真实标签排名靠前）
       + compact_lambda  × Compactness Loss               （新：多标签得分聚集）
       + (1 - ranking_lambda - compact_lambda) × BCE      （辅：稳定 logit 幅度）

  Compactness Loss 解决的问题：
    Ranking Loss 只约束"真实 Section 得分 > 非真实 Section 得分"，
    对多个真实 Section 之间的得分差距没有任何约束。
    这导致双标签专利（如 A+G）可能输出 A=0.92、G=0.45，
    两者都高于非真实 Section，排序正确，但差距达到 0.47，
    远超任何合理的 margin 阈值，动态 K 截断因此失效。
    Compactness Loss 要求同一专利所有真实 Section 得分尽量接近，
    使动态 margin 策略能够可靠地识别多标签专利。

显存适配（vGPU 32GB）：
  BERT-base bf16 约 220MB，batch=32 max_len=512 激活约 6~8GB
  总显存占用 ≈ 10~14GB
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel
from agents.section.bert.dataset import SECTION_LABELS, NUM_LABELS


class PatentSectionClassifier(nn.Module):
    """
    基于 PatentBERT 的 CPC Section 多标签排序分类器。

    Args:
        model_name    : HuggingFace 模型名或本地路径
        num_labels    : 输出类别数，默认 9（A-H, Y）
        dropout       : 分类头前的 Dropout 概率
        freeze_layers : 冻结 BERT 底部 N 层（0 = 全量微调）
    """

    def __init__(
        self,
        model_name: str = "anferico/bert-for-patents",
        num_labels: int = NUM_LABELS,
        dropout: float = 0.1,
        freeze_layers: int = 0,
    ):
        super().__init__()
        self.num_labels = num_labels
        self.bert       = BertModel.from_pretrained(model_name)
        hidden_size     = self.bert.config.hidden_size  # 768
        self.dropout    = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels, bias=True)

        # 正交初始化：8 个权重向量两两正交，梯度信号从第一步就互不干扰
        self._init_orthogonal_classifier()

        if freeze_layers > 0:
            self._freeze_bottom_layers(freeze_layers)

        n_params  = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(
            f"[PatentSectionClassifier] "
            f"backbone={model_name} | hidden={hidden_size} | "
            f"labels={num_labels} | freeze_layers={freeze_layers} | "
            f"classifier_init=orthogonal | trainable_params={n_params/1e6:.1f}M"
        )

    def _init_orthogonal_classifier(self):
        """
        正交初始化分类头权重。

        nn.init.orthogonal_ 产生一个行向量两两正交的矩阵(shape: num_labels × hidden)
        对于 9 个 Section，9 个权重向量在 768 维空间中两两正交（点积为 0），
        这是多类分类头的理论最优初始化：
          - 每个 Section 对应一个独立的判别方向
          - 初始梯度信号互不干扰
          - 不依赖任何外部嵌入模型，规避 BERT 各向异性问题

        bias 初始化为 -2.0（sigmoid(-2) ≈ 0.12），鼓励稀疏预测
        """
        with torch.no_grad():
            nn.init.orthogonal_(self.classifier.weight)
            nn.init.constant_(self.classifier.bias, -2.0)
        print("[PatentSectionClassifier] Classifier initialized: orthogonal weights + bias=-2.0")

    def _freeze_bottom_layers(self, n: int):
        """冻结 embedding 层 + 前 n 个 Transformer 层。"""
        for param in self.bert.embeddings.parameters():
            param.requires_grad = False

        total_layers = len(self.bert.encoder.layer)
        n = min(n, total_layers)
        for i in range(n):
            for param in self.bert.encoder.layer[i].parameters():
                param.requires_grad = False

        frozen = sum(1 for p in self.parameters() if not p.requires_grad)
        total  = sum(1 for p in self.parameters())
        print(f"[PatentSectionClassifier] Frozen {frozen}/{total} parameter groups.")

    def forward(
        self,
        input_ids: torch.Tensor,          # (batch, seq_len)
        attention_mask: torch.Tensor,     # (batch, seq_len)
        labels: torch.Tensor = None,      # (batch, num_labels)，支持软标签
        pos_weight: torch.Tensor = None,
        ranking_margin: float = 1.0,
        ranking_lambda: float = 0.8,
        compact_margin: float = 0.3,
        compact_lambda: float = 0.1,
    ) -> dict:
        """
        Returns:
            dict with keys:
              "loss"          : scalar（仅 labels 不为 None 时）
              "ranking_loss"  : scalar  排序损失分量（调试用）
              "compact_loss"  : scalar  聚集损失分量（调试用）
              "bce_loss"      : scalar  BCE 损失分量（调试用）
              "logits"        : (batch, num_labels)
              "probs"         : (batch, num_labels)

        【损失设计：排序 + 聚集 + BCE 三项联合】
          loss = ranking_lambda  * RankingLoss    （主：优化排序）
               + compact_lambda  * CompactLoss    （新：多标签得分聚集）
               + bce_lambda      * BCE            （辅：稳定概率幅度）

          其中 bce_lambda = 1 - ranking_lambda - compact_lambda
          三项权重之和恒为 1.0，默认值为 0.8 + 0.1 + 0.1 = 1.0

          Pairwise Margin Ranking Loss：
            对每条样本的所有 (正例, 负例) 配对施加约束：
              logit_pos - logit_neg >= ranking_margin
            违反则产生 ReLU(ranking_margin - (logit_pos - logit_neg)) 的惩罚

          Compactness Loss：
            对每条样本的所有 (正例_i, 正例_j) 配对施加约束：
              |logit_i - logit_j| <= compact_margin
            违反则产生 ReLU(|logit_i - logit_j| - compact_margin) 的惩罚
            单标签专利无正例对，compact_loss = 0，不受影响
        """
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        cls_output = outputs.last_hidden_state[:, 0, :]  # (batch, hidden)
        cls_output = self.dropout(cls_output)

        logits = self.classifier(cls_output)  # (batch, num_labels)
        probs  = torch.sigmoid(logits)        # (batch, num_labels)

        result = {"logits": logits, "probs": probs}

        if labels is not None:
            hard = (labels >= 0.5)   # (batch, num_labels) bool

            # ── Pairwise Margin Ranking Loss（主目标）─────────────
            batch_rank_losses = []
            for b in range(logits.size(0)):
                pos_mask = hard[b]
                neg_mask = ~pos_mask
                if pos_mask.any() and neg_mask.any():
                    pos_scores = logits[b][pos_mask]    # (n_pos,)
                    neg_scores = logits[b][neg_mask]    # (n_neg,)
                    diff = pos_scores.unsqueeze(1) - neg_scores.unsqueeze(0)
                    batch_rank_losses.append(F.relu(ranking_margin - diff).mean())

            rank_loss = (
                torch.stack(batch_rank_losses).mean()
                if batch_rank_losses
                else torch.tensor(0.0, device=logits.device)
            )

            # ── Compactness Loss（新增：多标签聚集）──────────────
            # 约束同一专利所有真实 Section 的得分尽量接近，
            # 使动态 margin 截断策略能可靠识别多标签专利。
            # 单标签专利（n_pos=1）无正例对，自动跳过，不受影响。
            batch_compact_losses = []
            for b in range(logits.size(0)):
                pos_indices = torch.where(hard[b])[0]
                if len(pos_indices) >= 2:
                    pos_logits = logits[b][pos_indices]          # (n_pos,)
                    # 所有正例对之间的得分差绝对值矩阵 (n_pos, n_pos)
                    diff = pos_logits.unsqueeze(0) - pos_logits.unsqueeze(1)
                    batch_compact_losses.append(
                        F.relu(diff.abs() - compact_margin).mean()
                    )

            compact_loss = (
                torch.stack(batch_compact_losses).mean()
                if batch_compact_losses
                else torch.tensor(0.0, device=logits.device)
            )

            # ── BCE Loss（辅助正则）───────────────────────────────
            bce_fn   = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            bce_loss = bce_fn(logits, labels.float())

            # 三项联合损失，权重之和恒为 1.0
            bce_lambda = 1.0 - ranking_lambda - compact_lambda
            loss = (
                ranking_lambda * rank_loss
                + compact_lambda * compact_loss
                + bce_lambda * bce_loss
            )

            result["loss"]         = loss
            result["ranking_loss"] = rank_loss.detach()
            result["compact_loss"] = compact_loss.detach()
            result["bce_loss"]     = bce_loss.detach()

        return result

    @torch.no_grad()
    def predict_sections(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> list[list[str]]:
        """
        推理接口：返回所有 Section（A-H）按得分从高到低的完整排名。

        训练目标是排序（真实标签靠前），推理也直接输出排名，
        由下游（sectionAgent_bert）按动态 margin 策略截取，不在模型层做截断。

        Returns:
            每条样本一个列表，包含所有 8 个 Section（A-H），按 logit 降序排列。
            例：['G', 'H', 'A', 'F', 'C', 'B', 'E', 'D']
        """
        self.eval()
        outputs = self.forward(input_ids, attention_mask)
        probs = outputs["probs"]   # (batch, 9)

        results = []
        for row in probs:
            ranked = sorted(
                range(self.num_labels),
                key=lambda i: row[i].item(),
                reverse=True,
            )
            results.append([SECTION_LABELS[i] for i in ranked])

        return results



# 正样本权重（缓解类别不平衡）
def compute_pos_weight(dataset, device: str = "cpu") -> torch.Tensor:
    """
    计算每个 Section 的正样本权重：pos_weight[i] = 负样本数 / 正样本数

    注意：语义软标签下，"正样本数" 用标签值之和来估计（而非计数 >0 的样本数），
    这样能更准确反映每个 Section 的有效训练信号量。
    """
    pos_counts = torch.zeros(NUM_LABELS)
    total = 0

    for sample in dataset:
        labels = sample["labels"]   # (9,) 软标签，值在 [0,1]
        pos_counts += labels        # 累加软标签值（而非硬计数）
        total += 1

    neg_counts = total - pos_counts
    pos_weight = neg_counts / (pos_counts + 1e-8)

    print("[compute_pos_weight]")
    for i, s in enumerate(SECTION_LABELS):
        print(
            f"  {s}: effective_pos={pos_counts[i]:.1f} | "
            f"neg={neg_counts[i]:.1f} | weight={pos_weight[i]:.2f}"
        )

    return pos_weight.to(device)