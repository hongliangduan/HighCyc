"""Domain-adaptive MLM continued pretraining adapted from dapt.py."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
from transformers import AutoModel, AutoTokenizer
from torch.optim.lr_scheduler import LambdaLR
from rdkit import Chem
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .utils import create_run, close_logger, resolve_device, init_csv, append_row, write_json

def apply_span_mask(input_ids: torch.Tensor, mask_id: int,
                    mask_ratio: float = 0.15,
                    span_mean: float = 3.5,
                    span_std: float = 1.0):

    input_ids = input_ids.clone()
    labels    = input_ids.clone()

    seq_len     = input_ids.size(0)
    num_to_mask = max(1, int(seq_len * mask_ratio))

    masked_positions = set()
    max_tries = seq_len * 10

    tries = 0
    while len(masked_positions) < num_to_mask and tries < max_tries:
        tries += 1

        span_len = max(1, int(np.random.normal(span_mean, span_std)))
        span_len = min(span_len, num_to_mask - len(masked_positions))

        start = np.random.randint(0, seq_len - span_len + 1)
        end   = start + span_len

        if any(p in masked_positions for p in range(start, end)):
            continue

        masked_positions.update(range(start, end))

    for pos in masked_positions:
        input_ids[pos] = mask_id

    mask_tensor = torch.zeros(seq_len, dtype=torch.bool)
    for pos in masked_positions:
        mask_tensor[pos] = True
    labels[~mask_tensor] = -100

    return input_ids, labels

class MLMDataset(Dataset):
    def __init__(self, smiles, tokenizer, max_len, mask_ratio,
                 span_mean=3.5, span_std=1.0):
        self.mols       = []
        self.raw_smiles = []
        for s in smiles:
            if not isinstance(s, str):
                continue
            mol = Chem.MolFromSmiles(s)
            if mol:
                self.mols.append(mol)
                self.raw_smiles.append(s)

        self.tokenizer  = tokenizer
        self.max_len    = max_len
        self.mask_ratio = mask_ratio
        self.span_mean  = span_mean
        self.span_std   = span_std
        self.mask_id    = tokenizer.mask_token_id
        self.pad_id     = tokenizer.pad_token_id

        print(f"Valid SMILES loaded: {len(self.mols)}")

    def __len__(self):
        return len(self.mols)

    def __getitem__(self, idx):
        smi = self.raw_smiles[idx]

        enc = self.tokenizer(
            smi,
            return_tensors='pt',
            max_length=self.max_len,
            truncation=True,
            padding='max_length',
        )

        input_ids      = enc['input_ids'].squeeze(0)
        attention_mask = enc['attention_mask'].squeeze(0)

        active_len = attention_mask.sum().item()
        middle_ids = input_ids[1:active_len - 1].clone()

        middle_ids, middle_labels = apply_span_mask(
            middle_ids,
            mask_id    = self.mask_id,
            mask_ratio = self.mask_ratio,
            span_mean  = self.span_mean,
            span_std   = self.span_std,
        )

        if active_len <= 2:
            raise ValueError("SMILES has no non-special tokens to mask")

        full_input  = input_ids.clone()
        full_labels = torch.full_like(input_ids, -100)

        full_input[1:active_len - 1]  = middle_ids
        full_labels[1:active_len - 1] = middle_labels

        return {
            'input_ids':      full_input,
            'attention_mask': attention_mask,
            'labels':         full_labels,
        }

def plot_loss_curve(train_losses, val_losses, save_path):
    epochs = range(1, len(train_losses) + 1)

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(epochs, train_losses, 'b-o', markersize=4, label='Train Loss')
    ax.plot(epochs, val_losses,   'r-o', markersize=4, label='Val Loss')

    # Mark the epoch with the lowest validation loss.
    best_epoch = val_losses.index(min(val_losses)) + 1
    best_loss  = min(val_losses)
    ax.axvline(x=best_epoch, color='gray', linestyle='--', alpha=0.6)
    ax.annotate(f'Best: {best_loss:.4f}\n(epoch {best_epoch})',
                xy=(best_epoch, best_loss),
                xytext=(best_epoch + 0.5, best_loss + 0.01),
                fontsize=9, color='red')

    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('DAPT Loss Curve')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  -> loss curve saved to {save_path}")


def run(args):
    CSV_PATH, MODEL_PATH = args.csv_path, args.model_path
    MAX_LEN, BATCH_SIZE = args.max_len, args.batch_size
    MASK_RATIO, SPAN_MEAN, SPAN_STD = args.mask_ratio, args.span_mean, args.span_std
    EPOCHS, LR, PATIENCE = args.epochs, args.lr, args.patience
    DEVICE = resolve_device(args.device)
    df = pd.read_csv(CSV_PATH, encoding=args.encoding)
    if args.smiles_column not in df:
        raise ValueError(f'Missing SMILES column: {args.smiles_column}')
    smiles_list = df[args.smiles_column].tolist()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    RUN_DIR, started_at, logger = create_run(args.output_dir, 'dapt')
    log = logger.info
    SAVE_PATH = RUN_DIR / 'model'
    SAVE_PATH.mkdir()
    PLOT_PATH = RUN_DIR / 'loss_curve.png'
    write_json(RUN_DIR / 'run_config.json', {'started_at': started_at.isoformat(), 'arguments': vars(args)})
    init_csv(RUN_DIR / 'training_epoch_log.csv', ['epoch', 'train_loss', 'val_loss', 'lr'])
    log(f'Device: {DEVICE}; input SMILES: {len(smiles_list)}')
    dataset = MLMDataset(
        smiles_list, tokenizer, MAX_LEN, MASK_RATIO,
        span_mean=SPAN_MEAN, span_std=SPAN_STD
    )

    if len(dataset) < 2:
        raise ValueError('DAPT requires at least two valid SMILES')
    val_size   = max(1, int(args.val_fraction * len(dataset)))
    train_size = len(dataset) - val_size

    train_ds, val_ds = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(args.split_seed)
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              shuffle=True,  num_workers=args.workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=args.workers, pin_memory=True)

    log(f"Train size: {train_size}  Val size: {val_size}")


    # ══════════════════════════════════════════
    # Model
    # ══════════════════════════════════════════
    backbone = AutoModel.from_pretrained(MODEL_PATH, trust_remote_code=True).to(DEVICE)
    for p in backbone.parameters():
        p.requires_grad = True

    dummy_ids  = torch.zeros(1, 10, dtype=torch.long).to(DEVICE)
    dummy_mask = torch.ones(1, 10, dtype=torch.long).to(DEVICE)
    with torch.no_grad():
        dummy_out = backbone(input_ids=dummy_ids, attention_mask=dummy_mask)
    log(f"Model output keys: {dummy_out.keys()}")
    if 'last_hidden_state' in dummy_out:
        HIDDEN_KEY = 'last_hidden_state'
    elif 'last_layer' in dummy_out:
        HIDDEN_KEY = 'last_layer'
    else:
        raise ValueError('DAPT backbone must return last_hidden_state or last_layer')

    embed_dim = backbone.config.embed_dim
    mlm_head = nn.Sequential(
        nn.Linear(embed_dim, embed_dim),
        nn.GELU(),
        nn.LayerNorm(embed_dim),
        nn.Linear(embed_dim, backbone.config.vocab_size)
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        list(backbone.parameters()) + list(mlm_head.parameters()),
        lr=LR, weight_decay=1e-2
    )

    total_steps  = EPOCHS * len(train_loader)
    warmup_steps = min(500, int(0.05 * total_steps))
    log(f"Total steps: {total_steps}  Warmup steps: {warmup_steps}")

    def get_scheduler_with_warmup(optimizer, warmup_steps, total_steps):
        def lr_lambda(current_step):
            if current_step < warmup_steps:
                return current_step / max(1, warmup_steps)
            progress = (current_step - warmup_steps) / max(1, total_steps - warmup_steps)
            return max(0.1, 0.5 * (1 + np.cos(np.pi * progress)))
        return LambdaLR(optimizer, lr_lambda)

    scheduler = get_scheduler_with_warmup(optimizer, warmup_steps, total_steps)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)


    # ══════════════════════════════════════════
    # Training loop
    # ══════════════════════════════════════════
    best_val_loss    = float('inf')
    patience_counter = 0
    global_step      = 0
    train_loss_list  = []
    val_loss_list    = []

    for epoch in range(1, EPOCHS + 1):

        # --- train ---
        backbone.train()
        mlm_head.train()
        tr_loss = 0.0

        for batch in train_loader:
            input_ids      = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels         = batch['labels'].to(DEVICE)

            outputs = backbone(input_ids=input_ids, attention_mask=attention_mask)
            logits  = mlm_head(outputs[HIDDEN_KEY])
            loss    = criterion(
                logits.view(-1, logits.size(-1)),
                labels.view(-1)
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(backbone.parameters()) + list(mlm_head.parameters()), 0.1
            )
            optimizer.step()
            scheduler.step()
            global_step += 1
            tr_loss += loss.item()

        # --- val ---
        backbone.eval()
        mlm_head.eval()
        vl_loss = 0.0

        with torch.no_grad():
            for batch in val_loader:
                input_ids      = batch['input_ids'].to(DEVICE)
                attention_mask = batch['attention_mask'].to(DEVICE)
                labels         = batch['labels'].to(DEVICE)

                outputs = backbone(input_ids=input_ids, attention_mask=attention_mask)
                logits  = mlm_head(outputs[HIDDEN_KEY])
                vl_loss += criterion(
                    logits.view(-1, logits.size(-1)),
                    labels.view(-1)
                ).item()

        tr_loss /= len(train_loader)
        vl_loss /= len(val_loader)

        # Record training and validation losses.
        train_loss_list.append(tr_loss)
        val_loss_list.append(vl_loss)

        log(f"Epoch {epoch:03d}/{EPOCHS}  "
              f"train_loss={tr_loss:.4f}  val_loss={vl_loss:.4f}  "
              f"lr={scheduler.get_last_lr()[0]:.2e}")

        append_row(RUN_DIR / 'training_epoch_log.csv', ['epoch', 'train_loss', 'val_loss', 'lr'],
                   dict(epoch=epoch, train_loss=tr_loss, val_loss=vl_loss, lr=scheduler.get_last_lr()[0]))

        # --- early stopping & save ---
        if vl_loss < best_val_loss:
            best_val_loss    = vl_loss
            patience_counter = 0
            backbone.save_pretrained(SAVE_PATH)
            tokenizer.save_pretrained(SAVE_PATH)
            torch.save({'state_dict': mlm_head.state_dict(), 'embed_dim': embed_dim,
                        'vocab_size': backbone.config.vocab_size}, SAVE_PATH / 'mlm_head.pt')
            write_json(SAVE_PATH / 'training_metadata.json',
                       {'best_epoch': epoch, 'val_loss': vl_loss, 'arguments': vars(args)})
            log(f"  -> saved  best_val_loss={best_val_loss:.4f}")
        else:
            patience_counter += 1
            log(f"  -> no improvement ({patience_counter}/{PATIENCE})")
            if patience_counter >= PATIENCE:
                log(f"Early stopping triggered at epoch {epoch}")
                break

        # Update the loss plot after each epoch.
        plot_loss_curve(train_loss_list, val_loss_list, PLOT_PATH)

    log(f"\nDAPT done. Best val_loss: {best_val_loss:.4f}")
    log(f"Use MODEL_PATH = '{SAVE_PATH}' in your finetuning script")
    close_logger(logger)
    return RUN_DIR
