from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TokenizerConfig:
    vocab_size: int = 5000
    pad_token: str = '[PAD]'
    cls_token: str = '<[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]>'
    sep_token: str = '[SEP]'
    mask_token: str = '[MASK]'
    unk_token: str = '[UNK]'
    pad_idx: int = 0
    cls_idx: int = 1
    sep_idx: int = 2
    mask_idx: int = 3
    unk_idx: int = 4


@dataclass
class MaskerConfig:
    mask_prob: float = 0.15
    replace_with_mask_prob: float = 0.8
    replace_with_random_prob: float = 0.1
    keep_original_prob: float = 0.1


@dataclass
class DatasetConfig:
    max_len: int = 32
    mask_prob: float = 0.15
    ignore_index: int = -100


@dataclass
class ModelConfig:
    vocab_size: int = 2000
    d_model: int = 128
    nhead: int = 2
    num_encoder_layers: int = 2
    dim_feedforward: int = 512
    max_len: int = 32
    dropout: float = 0.1


@dataclass
class TrainingConfig:
    batch_size: int = 8
    num_epochs: int = 20
    learning_rate: float = 5e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    log_interval: int = 5
    eval_interval: int = 5
    seed: int = 42
    device: Optional[str] = None


@dataclass
class Config:
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    masker: MaskerConfig = field(default_factory=MaskerConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


def get_default_config() -> Config:
    return Config()
