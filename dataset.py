from typing import List, Dict, Optional
from torch.utils.data import Dataset
import torch
from config import DatasetConfig, MaskerConfig
from tokenizer import SimpleTokenizer
from masker import MLMMasker


class SimpleMLMDataset(Dataset):
    def __init__(
        self,
        sentences: List[str],
        tokenizer: SimpleTokenizer,
        config: Optional[DatasetConfig] = None,
        masker: Optional[MLMMasker] = None
    ):
        self.tokenizer = tokenizer
        self.config = config or DatasetConfig()
        self.max_len = self.config.max_len
        self.ignore_index = self.config.ignore_index
        
        masker_config = MaskerConfig(mask_prob=self.config.mask_prob)
        self.masker = masker or MLMMasker(
            config=masker_config,
            mask_idx=tokenizer.MASK_IDX
        )
        
        self.examples = self._process_sentences(sentences)
    
    def _process_sentences(self, sentences: List[str]) -> List[List[int]]:
        examples = []
        for sentence in sentences:
            tokens = self.tokenizer.tokenize(sentence)
            if len(tokens) > self.max_len:
                tokens = tokens[:self.max_len]
            input_ids = self.tokenizer.convert_tokens_to_ids(tokens)
            examples.append(input_ids)
        return examples
    
    def __len__(self) -> int:
        return len(self.examples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        input_ids = self.examples[idx]
        
        vocab_size = len(self.tokenizer)
        special_token_ids = self.tokenizer.special_token_ids
        
        mask_result = self.masker.mask(
            input_ids,
            vocab_size=vocab_size,
            special_token_ids=special_token_ids
        )
        
        input_ids = mask_result.masked_input_ids
        attention_mask = mask_result.attention_mask
        labels = mask_result.labels
        
        input_ids = self._pad_or_truncate(input_ids, self.max_len, self.tokenizer.PAD_IDX)
        attention_mask = self._pad_or_truncate(attention_mask, self.max_len, 0)
        labels = self._pad_or_truncate(labels, self.max_len, self.ignore_index)
        
        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
            'labels': torch.tensor(labels, dtype=torch.long)
        }
    
    def _pad_or_truncate(
        self,
        sequence: List[int],
        max_len: int,
        pad_value: int
    ) -> List[int]:
        if len(sequence) > max_len:
            return sequence[:max_len]
        else:
            return sequence + [pad_value] * (max_len - len(sequence))


def create_mlm_dataset(
    sentences: List[str],
    tokenizer: SimpleTokenizer,
    max_len: int = 32,
    mask_prob: float = 0.15
) -> SimpleMLMDataset:
    config = DatasetConfig(max_len=max_len, mask_prob=mask_prob)
    return SimpleMLMDataset(sentences, tokenizer, config=config)
