from typing import Optional, List, Tuple
import random
import torch
from config import Config, get_default_config
from tokenizer import SimpleTokenizer
from dataset import SimpleMLMDataset
from model import SimpleTransformerEncoder
from utils import set_seed, get_device


def test_mlm_prediction(
    model: SimpleTransformerEncoder,
    tokenizer: SimpleTokenizer,
    dataset: SimpleMLMDataset,
    device: torch.device,
    sample_idx: Optional[int] = None,
    verbose: bool = True
) -> Tuple[List[int], List[int], float]:
    model.eval()
    
    if sample_idx is None:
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
            label_tokens.append(tokenizer.idx2word.get(idx, tokenizer.UNK_TOKEN))
    
    if verbose:
        print(f"\nSample index: {sample_idx}")
        print(f"Input tokens: {' '.join(input_tokens)}")
        
        print(f"\nMasked positions (Input -> True):")
        for i, (tok, lbl) in enumerate(zip(input_tokens, label_tokens)):
            if lbl != '[IGNORE]':
                print(f"  Position {i}: {tok} -> {lbl}")
    
    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)
        logits = outputs['logits']
        
        predictions = torch.argmax(logits, dim=-1)[0].cpu().numpy()
    
    predicted_tokens = tokenizer.convert_ids_to_tokens(predictions)
    
    if verbose:
        print(f"\nPredictions for masked positions:")
    
    correct = 0
    total_masked = 0
    masked_positions = []
    original_tokens = []
    
    for i, (input_tok, label_tok, pred_tok) in enumerate(zip(input_tokens, label_tokens, predicted_tokens)):
        if label_tok != '[IGNORE]':
            total_masked += 1
            masked_positions.append(i)
            original_tokens.append(
                tokenizer.word2idx[label_tok] if label_tok in tokenizer.word2idx else tokenizer.UNK_IDX
            )
            
            is_correct = label_tok == pred_tok
            if is_correct:
                correct += 1
            status = "✓" if is_correct else "✗"
            
            if verbose:
                print(f"  {status} Position {i}: Input='{input_tok}', True='{label_tok}', Predicted='{pred_tok}'")
    
    accuracy = 0.0
    if total_masked > 0:
        accuracy = correct / total_masked * 100
        if verbose:
            print(f"\n  Masked token accuracy: {accuracy:.1f}% ({correct}/{total_masked})")
    
    return masked_positions, original_tokens, accuracy


def run_full_test(
    config: Optional[Config] = None,
    num_samples: int = 5,
    verbose: bool = True
) -> float:
    from train import setup_training
    
    config = config or get_default_config()
    set_seed(config.training.seed)
    
    if verbose:
        print("=" * 50)
        print("Setting up MLM test...")
        print("=" * 50)
    
    tokenizer, dataset, dataloader, model, optimizer, device = setup_training(config)
    
    if verbose:
        print(f"Device: {device}")
        print(f"Number of samples: {len(dataset)}")
        print(f"Vocabulary size: {len(tokenizer)}")
    
    total_accuracy = 0.0
    
    for i in range(num_samples):
        if verbose:
            print(f"\n{'=' * 50}")
            print(f"Test Sample {i + 1}/{num_samples}")
            print("=" * 50)
        
        _, _, accuracy = test_mlm_prediction(
            model=model,
            tokenizer=tokenizer,
            dataset=dataset,
            device=device,
            sample_idx=None,
            verbose=verbose
        )
        total_accuracy += accuracy
    
    avg_accuracy = total_accuracy / num_samples
    
    if verbose:
        print(f"\n{'=' * 50}")
        print(f"Average accuracy over {num_samples} samples: {avg_accuracy:.1f}%")
        print("=" * 50)
    
    return avg_accuracy


if __name__ == "__main__":
    config = get_default_config()
    config.training.seed = 42
    
    run_full_test(config, num_samples=3, verbose=True)
