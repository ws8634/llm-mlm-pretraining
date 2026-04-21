import math
from typing import Optional, Dict
import torch
import torch.nn as nn
from config import ModelConfig


class PositionalEncoding(nn.Module):
    def __init__(
        self,
        d_model: int,
        max_len: int = 512,
        dropout: float = 0.1
    ):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class SimpleTransformerEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        nhead: int = 2,
        num_encoder_layers: int = 2,
        dim_feedforward: int = 512,
        max_len: int = 32,
        dropout: float = 0.1,
        ignore_index: int = -100
    ):
        super().__init__()
        
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.ignore_index = ignore_index
        
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_len, dropout)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers
        )
        
        self.lm_head = nn.Linear(d_model, vocab_size)
        
        self._init_weights()
    
    def _init_weights(self) -> None:
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None
    ) -> Dict[str, Optional[torch.Tensor]]:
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
            loss = self._compute_loss(logits, labels)
        
        return {
            'logits': logits,
            'loss': loss
        }
    
    def _compute_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        loss_fn = nn.CrossEntropyLoss(ignore_index=self.ignore_index)
        return loss_fn(logits.view(-1, self.vocab_size), labels.view(-1))


def create_transformer_encoder(
    vocab_size: int,
    config: Optional[ModelConfig] = None,
    ignore_index: int = -100
) -> SimpleTransformerEncoder:
    config = config or ModelConfig()
    return SimpleTransformerEncoder(
        vocab_size=vocab_size,
        d_model=config.d_model,
        nhead=config.nhead,
        num_encoder_layers=config.num_encoder_layers,
        dim_feedforward=config.dim_feedforward,
        max_len=config.max_len,
        dropout=config.dropout,
        ignore_index=ignore_index
    )
