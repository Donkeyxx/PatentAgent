"""
agents/baseline/model.py
════════════════════════════════════════════════════════════════
PatentBERT + 线性分类头（625 类多标签分类）

损失函数：BCEWithLogitsLoss + pos_weight
  直接优化每个类别的二值概率，与 threshold=0.5 二值化后的
  Micro/Macro P/R/F1 目标完全对齐。

  不再使用 Pairwise Ranking Loss：该损失优化的是相对排序
  （正例分数 > 负例分数 + margin），与 threshold-based 分类
  指标的优化目标不一致，在本任务中是多余的干扰项。
"""

import logging

import torch
import torch.nn as nn
from transformers import BertModel

logger = logging.getLogger(__name__)


class SubclassClassifier(nn.Module):
    """
    anferico/bert-for-patents → [CLS](768) → Dropout → Linear(768→N) → Sigmoid

    分类头初始化：
      weight : 正交初始化（625 ≤ 768，行向量两两正交，每个 Subclass
               从独立的判别方向出发，梯度信号互不干扰）
      bias   : 常数 -2.0，sigmoid(-2) ≈ 0.12，促进初始稀疏预测，
               避免模型在训练早期对所有类别输出 0.5 附近的模糊概率
    """

    def __init__(
        self,
        model_name:    str   = "anferico/bert-for-patents",
        num_labels:    int   = 625,
        dropout:       float = 0.1,
        freeze_layers: int   = 0,
    ):
        super().__init__()
        self.num_labels = num_labels
        self.bert       = BertModel.from_pretrained(model_name)
        hidden          = self.bert.config.hidden_size  # 768

        self.dropout    = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, num_labels, bias=True)

        with torch.no_grad():
            nn.init.orthogonal_(self.classifier.weight)
            nn.init.constant_(self.classifier.bias, -2.0)

        if freeze_layers > 0:
            for p in self.bert.embeddings.parameters():
                p.requires_grad = False
            n_layers = len(self.bert.encoder.layer)
            for i in range(min(freeze_layers, n_layers)):
                for p in self.bert.encoder.layer[i].parameters():
                    p.requires_grad = False

        n_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(
            f"SubclassClassifier 初始化完成 | backbone={model_name} | "
            f"num_labels={num_labels} | trainable={n_trainable / 1e6:.1f}M params"
        )

    def forward(
        self,
        input_ids:      torch.Tensor,           # (B, seq_len)
        attention_mask: torch.Tensor,           # (B, seq_len)
        labels:         torch.Tensor = None,    # (B, N)  多热向量
        pos_weight:     torch.Tensor = None,    # (N,)    正样本权重
    ) -> dict:
        """
        Returns:
            logits : (B, N)  未经 sigmoid 的原始输出（用于 BCEWithLogitsLoss）
            probs  : (B, N)  sigmoid 后的概率（用于推理/评估）
            loss   : scalar  BCEWithLogitsLoss（仅 labels 不为 None 时存在）
        """
        bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls      = self.dropout(bert_out.last_hidden_state[:, 0, :])  # (B, 768)
        logits   = self.classifier(cls)                                # (B, N)
        probs    = torch.sigmoid(logits)

        result = {"logits": logits, "probs": probs}

        if labels is not None:
            loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)(logits, labels.float())
            result["loss"] = loss

        return result
