from typing import Optional, Tuple
import torch
from torch.utils.data import DataLoader
from config import Config, get_default_config
from tokenizer import SimpleTokenizer
from dataset import SimpleMLMDataset
from model import SimpleTransformerEncoder, create_transformer_encoder
from utils import set_seed, get_device, generate_sample_sentences


def setup_training(
    config: Optional[Config] = None
) -> Tuple[
    SimpleTokenizer,
    SimpleMLMDataset,
    DataLoader,
    SimpleTransformerEncoder,
    torch.optim.Optimizer,
    torch.device
]:
    config = config or get_default_config()
    
    set_seed(config.training.seed)
    device = get_device(config.training.device)
    
    sentences = generate_sample_sentences()
    
    tokenizer = SimpleTokenizer(config.tokenizer)
    tokenizer.build_vocab(sentences)
    
    dataset = SimpleMLMDataset(
        sentences=sentences,
        tokenizer=tokenizer,
        config=config.dataset
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=config.training.batch_size,
        shuffle=True
    )
    
    vocab_size = len(tokenizer)
    config.model.vocab_size = vocab_size
    
    model = create_transformer_encoder(
        vocab_size=vocab_size,
        config=config.model,
        ignore_index=config.dataset.ignore_index
    ).to(device)
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay
    )
    
    return tokenizer, dataset, dataloader, model, optimizer, device


def train_epoch(
    model: SimpleTransformerEncoder,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    config: Config
) -> float:
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    for batch_idx, batch in enumerate(dataloader):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        optimizer.zero_grad()
        
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        
        loss = outputs['loss']
        assert loss is not None
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=config.training.max_grad_norm
        )
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
        
        if (batch_idx + 1) % config.training.log_interval == 0:
            print(
                f"  Batch [{batch_idx+1}/{len(dataloader)}], "
                f"Loss: {loss.item():.4f}"
            )
    
    return total_loss / num_batches if num_batches > 0 else 0.0


def train(
    config: Optional[Config] = None,
    verbose: bool = True
) -> Tuple[SimpleTransformerEncoder, SimpleTokenizer]:
    config = config or get_default_config()
    
    if verbose:
        print("=" * 50)
        print("Setting up MLM training...")
        print("=" * 50)
    
    tokenizer, dataset, dataloader, model, optimizer, device = setup_training(config)
    
    if verbose:
        print(f"Device: {device}")
        print(f"Number of sentences: {len(dataset)}")
        print(f"Vocabulary size: {len(tokenizer)}")
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        print("\n" + "=" * 50)
        print("Starting training...")
        print("=" * 50)
    
    for epoch in range(config.training.num_epochs):
        if verbose:
            print(f"\nEpoch [{epoch+1}/{config.training.num_epochs}]")
        
        avg_loss = train_epoch(
            model=model,
            dataloader=dataloader,
            optimizer=optimizer,
            device=device,
            config=config
        )
        
        if verbose:
            print(f"\n  Average Loss: {avg_loss:.4f}")
    
    if verbose:
        print("\n" + "=" * 50)
        print("Training completed!")
        print("=" * 50)
    
    return model, tokenizer


if __name__ == "__main__":
    config = get_default_config()
    config.training.num_epochs = 20
    config.training.batch_size = 8
    
    model, tokenizer = train(config)
