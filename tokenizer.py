from typing import List, Dict, Optional
from config import TokenizerConfig


class SimpleTokenizer:
    def __init__(self, config: Optional[TokenizerConfig] = None):
        self.config = config or TokenizerConfig()
        
        self.PAD_IDX = self.config.pad_idx
        self.CLS_IDX = self.config.cls_idx
        self.SEP_IDX = self.config.sep_idx
        self.MASK_IDX = self.config.mask_idx
        self.UNK_IDX = self.config.unk_idx
        
        self.PAD_TOKEN = self.config.pad_token
        self.CLS_TOKEN = self.config.cls_token
        self.SEP_TOKEN = self.config.sep_token
        self.MASK_TOKEN = self.config.mask_token
        self.UNK_TOKEN = self.config.unk_token
        
        self.word2idx: Dict[str, int] = {
            self.PAD_TOKEN: self.PAD_IDX,
            self.CLS_TOKEN: self.CLS_IDX,
            self.SEP_TOKEN: self.SEP_IDX,
            self.MASK_TOKEN: self.MASK_IDX,
            self.UNK_TOKEN: self.UNK_IDX
        }
        
        self.idx2word: Dict[int, str] = {
            v: k for k, v in self.word2idx.items()
        }
        
        self.next_idx = max(self.word2idx.values()) + 1
        self._vocab_size = self.config.vocab_size
    
    @property
    def vocab_size(self) -> int:
        return len(self.word2idx)
    
    @property
    def special_tokens(self) -> List[str]:
        return [
            self.PAD_TOKEN,
            self.CLS_TOKEN,
            self.SEP_TOKEN,
            self.MASK_TOKEN,
            self.UNK_TOKEN
        ]
    
    @property
    def special_token_ids(self) -> List[int]:
        return [
            self.PAD_IDX,
            self.CLS_IDX,
            self.SEP_IDX,
            self.MASK_IDX,
            self.UNK_IDX
        ]
    
    def build_vocab(self, sentences: List[str]) -> None:
        for sentence in sentences:
            for word in sentence.split():
                if self._can_add_to_vocab(word):
                    self._add_word(word)
    
    def _can_add_to_vocab(self, word: str) -> bool:
        return (
            word not in self.word2idx and 
            self.next_idx < self._vocab_size
        )
    
    def _add_word(self, word: str) -> None:
        self.word2idx[word] = self.next_idx
        self.idx2word[self.next_idx] = word
        self.next_idx += 1
    
    def tokenize(self, sentence: str) -> List[str]:
        tokens = [self.CLS_TOKEN]
        tokens.extend(sentence.split())
        tokens.append(self.SEP_TOKEN)
        return tokens
    
    def convert_tokens_to_ids(self, tokens: List[str]) -> List[int]:
        ids = []
        for token in tokens:
            if token in self.word2idx:
                ids.append(self.word2idx[token])
            else:
                ids.append(self.UNK_IDX)
        return ids
    
    def convert_ids_to_tokens(self, ids: List[int]) -> List[str]:
        tokens = []
        for idx in ids:
            if idx in self.idx2word:
                tokens.append(self.idx2word[idx])
            else:
                tokens.append(self.UNK_TOKEN)
        return tokens
    
    def encode(self, sentence: str) -> List[int]:
        tokens = self.tokenize(sentence)
        return self.convert_tokens_to_ids(tokens)
    
    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        tokens = self.convert_ids_to_tokens(ids)
        if skip_special_tokens:
            tokens = [t for t in tokens if t not in self.special_tokens]
        return ' '.join(tokens)
    
    def __len__(self) -> int:
        return len(self.word2idx)
