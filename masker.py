from typing import List, Tuple, Optional
import random
from dataclasses import dataclass
from config import MaskerConfig


@dataclass
class MaskResult:
    masked_input_ids: List[int]
    labels: List[int]
    attention_mask: List[int]
    masked_positions: List[int]
    original_tokens: List[int]


class MLMMasker:
    def __init__(
        self,
        config: Optional[MaskerConfig] = None,
        mask_idx: int = 3,
        vocab_size: Optional[int] = None,
        special_token_ids: Optional[List[int]] = None
    ):
        self.config = config or MaskerConfig()
        self.mask_idx = mask_idx
        self.vocab_size = vocab_size
        self.special_token_ids = special_token_ids or [0, 1, 2, 3, 4]
    
    def mask(
        self,
        input_ids: List[int],
        vocab_size: Optional[int] = None,
        special_token_ids: Optional[List[int]] = None
    ) -> MaskResult:
        vocab_size = vocab_size or self.vocab_size
        special_token_ids = special_token_ids or self.special_token_ids
        
        if vocab_size is None:
            raise ValueError("vocab_size must be provided either in __init__ or mask() method")
        
        input_ids = input_ids.copy()
        labels = [-100] * len(input_ids)
        attention_mask = [1] * len(input_ids)
        
        candidate_positions = [
            i for i, token_id in enumerate(input_ids)
            if token_id not in special_token_ids
        ]
        
        if not candidate_positions:
            return MaskResult(
                masked_input_ids=input_ids,
                labels=labels,
                attention_mask=attention_mask,
                masked_positions=[],
                original_tokens=[]
            )
        
        num_to_mask = max(1, int(len(candidate_positions) * self.config.mask_prob))
        
        random.shuffle(candidate_positions)
        mask_positions = candidate_positions[:num_to_mask]
        original_tokens = [input_ids[pos] for pos in mask_positions]
        
        for pos in mask_positions:
            labels[pos] = input_ids[pos]
            
            rand = random.random()
            if rand < self.config.replace_with_mask_prob:
                input_ids[pos] = self.mask_idx
            elif rand < (self.config.replace_with_mask_prob + 
                        self.config.replace_with_random_prob):
                while True:
                    random_token = random.randint(0, vocab_size - 1)
                    if random_token not in special_token_ids:
                        input_ids[pos] = random_token
                        break
        
        return MaskResult(
            masked_input_ids=input_ids,
            labels=labels,
            attention_mask=attention_mask,
            masked_positions=mask_positions,
            original_tokens=original_tokens
        )
    
    def __call__(
        self,
        input_ids: List[int],
        vocab_size: Optional[int] = None,
        special_token_ids: Optional[List[int]] = None
    ) -> MaskResult:
        return self.mask(input_ids, vocab_size, special_token_ids)


def create_mlm_masker(
    mask_prob: float = 0.15,
    mask_idx: int = 3,
    vocab_size: Optional[int] = None
) -> MLMMasker:
    config = MaskerConfig(mask_prob=mask_prob)
    return MLMMasker(config=config, mask_idx=mask_idx, vocab_size=vocab_size)
