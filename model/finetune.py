"""Ten-fold fine-tuning adapted from testmodel5.py; training is explicit, never on import."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer
from sklearn.model_selection import KFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, matthews_corrcoef, confusion_matrix)
from .utils import (append_row as _append_row, init_csv as _init_csv,
                    write_json as _write_json, create_run, close_logger, resolve_device)

EPOCH_COLS = [
    'fold', 'epoch',
    'train_loss', 'train_acc', 'train_pre', 'train_rec',
    'train_f1', 'train_auc', 'train_mcc',
    'train_tn', 'train_fp', 'train_fn', 'train_tp',
    'val_loss', 'val_acc', 'val_pre', 'val_rec',
    'val_f1', 'val_auc', 'val_mcc',
    'val_tn', 'val_fp', 'val_fn', 'val_tp',
    'is_best',
]

FOLD_COLS = [
    'fold',
    'best_epoch',
    'val_acc', 'val_pre', 'val_rec',
    'val_f1', 'val_auc', 'val_mcc',
    'val_tn', 'val_fp', 'val_fn', 'val_tp',
]

def compute_metrics(labels_all, preds_all, probs_all):
    acc = accuracy_score(labels_all, preds_all)
    pre = precision_score(labels_all, preds_all, zero_division=0)
    rec = recall_score(labels_all, preds_all, zero_division=0)
    f1  = f1_score(labels_all, preds_all, zero_division=0)
    mcc = matthews_corrcoef(labels_all, preds_all)

    cm = confusion_matrix(labels_all, preds_all, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    try:
        auc = roc_auc_score(labels_all, probs_all)
    except ValueError:
        auc = float('nan')

    return dict(
        acc=acc,
        pre=pre,
        rec=rec,
        f1=f1,
        auc=auc,
        mcc=mcc,
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
    )

class PeptideDataset(Dataset):
    def __init__(self, smiles, labels, tokenizer, max_len):
        self.smiles    = smiles
        self.labels    = labels
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.smiles[idx],
            return_tensors='pt',
            max_length=self.max_len,
            truncation=True,
            padding='max_length',
        )

        token_type_ids = enc.get(
            'token_type_ids',
            torch.zeros(self.max_len, dtype=torch.long)
        ).squeeze(0)

        return {
            'input_ids':      enc['input_ids'].squeeze(0),
            'attention_mask': enc['attention_mask'].squeeze(0),
            'token_type_ids': token_type_ids,
            'label': torch.tensor(self.labels[idx], dtype=torch.long),
        }

class PeptideClassifier(nn.Module):
    def __init__(
        self,
        model_path,
        reduced_dim=128,
        hidden_dim=128,
        dropout=0.4,
        num_classes=2,
        unfreeze_layers=0,
    ):
        super().__init__()

        self.backbone = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True
        )

        # Freeze all pretrained backbone parameters.
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Unfreeze only the last unfreeze_layers Transformer blocks.
        if unfreeze_layers > 0:
            blocks = self.backbone.model.transformer.blocks
            if unfreeze_layers > len(blocks):
                raise ValueError("unfreeze_layers exceeds the number of Transformer blocks")
            for block in blocks[-unfreeze_layers:]:
                for param in block.parameters():
                    param.requires_grad = True

        backbone_dim = self.backbone.config.embed_dim

        # ====================================================
        # Combine dimensionality reduction and classification in one MLP.
        # backbone_dim -> reduced_dim -> hidden_dim -> hidden_dim//2 -> num_classes
        # ====================================================
        self.classifier = nn.Sequential(
            nn.Linear(backbone_dim, reduced_dim),
            nn.ReLU(),

            nn.Linear(reduced_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout / 2),

            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, input_ids, attention_mask, token_type_ids):
        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )

        # Use the pretrained model's mean_pool output as the global representation.
        pooled = out['mean_pool']

        # Pass the pooled representation to the MLP classifier.
        logits = self.classifier(pooled)

        return logits

def build_optimizer(model, lr_backbone, lr_head):
    backbone_params = [
        p for p in model.backbone.parameters()
        if p.requires_grad
    ]

    head_params = list(model.classifier.parameters())

    if backbone_params:
        optimizer = torch.optim.AdamW(
            [
                {'params': backbone_params, 'lr': lr_backbone},
                {'params': head_params,     'lr': lr_head},
            ],
            weight_decay=1e-4
        )
    else:
        optimizer = torch.optim.AdamW(
            head_params,
            lr=lr_head,
            weight_decay=1e-4
        )

    return optimizer

def run_epoch(model, loader, optimizer, criterion, training: bool, device):
    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    preds_all  = []
    labels_all = []
    probs_all  = []

    ctx = torch.enable_grad() if training else torch.no_grad()

    with ctx:
        for batch in loader:
            input_ids      = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            token_type_ids = batch['token_type_ids'].to(device)
            label          = batch['label'].to(device)

            if training:
                optimizer.zero_grad()

            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )

            loss = criterion(logits, label)

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item()

            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = logits.argmax(dim=1)

            preds_all.extend(preds.detach().cpu().numpy())
            labels_all.extend(label.detach().cpu().numpy())
            probs_all.extend(probs.detach().cpu().numpy())

    avg_loss = total_loss / len(loader)
    metrics = compute_metrics(labels_all, preds_all, probs_all)

    return avg_loss, metrics

def run(args):
    CSV_PATH, MODEL_PATH = args.csv_path, args.model_path
    MAX_LEN, BATCH_SIZE = args.max_len, args.batch_size
    EPOCHS, PATIENCE = args.epochs, args.patience
    DROPOUT, HIDDEN_DIM, REDUCED_DIM = args.dropout, args.hidden_dim, args.reduced_dim
    UNFREEZE_LAYERS = args.unfreeze_layers
    LR_BACKBONE, LR_HEAD = args.lr_backbone, args.lr_head
    DEVICE = resolve_device(args.device)
    df = pd.read_csv(CSV_PATH, encoding=args.encoding)
    required = {'CyclicSMILES', 'Score'}
    if not required.issubset(df.columns):
        raise ValueError(f'CSV must contain columns {sorted(required)}')
    if df['CyclicSMILES'].isna().any() or not df['Score'].isin([0, 1]).all():
        raise ValueError('CyclicSMILES must be present and Score must be binary (0 or 1)')
    smiles_arr = df['CyclicSMILES'].to_numpy()
    labels = df['Score'].to_numpy(dtype=int)
    if len(df) - int(np.ceil(len(df) / args.folds)) < BATCH_SIZE:
        raise ValueError('Each training fold needs at least batch_size samples (drop_last=True)')
    RUN_DIR, RUN_STARTED_AT, logger = create_run(args.output_dir, 'finetune')
    log = logger.info
    EPOCH_LOG_CSV = RUN_DIR / 'training_epoch_log.csv'
    FOLD_SUMMARY_CSV = RUN_DIR / 'fold_summary.csv'
    TRAINING_LOG = RUN_DIR / 'training.log'
    log(f'Device: {DEVICE}; positive={(labels == 1).sum()}, negative={(labels == 0).sum()}')
    _init_csv(EPOCH_LOG_CSV, EPOCH_COLS)
    _init_csv(FOLD_SUMMARY_CSV, FOLD_COLS)
    _write_json(RUN_DIR / 'run_config.json', {
        'started_at': RUN_STARTED_AT.isoformat(),
        'arguments': vars(args),
        'csv_path': CSV_PATH,
        'model_path': MODEL_PATH,
        'device': str(DEVICE),
        'num_samples': len(labels),
        'positive_samples': int((labels == 1).sum()),
        'negative_samples': int((labels == 0).sum()),
        'n_splits': args.folds,
        'split_random_state': args.split_seed,
        'max_len': MAX_LEN,
        'batch_size': BATCH_SIZE,
        'epochs': EPOCHS,
        'patience': PATIENCE,
        'dropout': DROPOUT,
        'hidden_dim': HIDDEN_DIM,
        'reduced_dim': REDUCED_DIM,
        'unfreeze_layers': UNFREEZE_LAYERS,
        'lr_backbone': LR_BACKBONE,
        'lr_head': LR_HEAD,
        'selection_metric': 'val_acc',
    })


    # ============================================================
    # 10. K-fold cross-validation
    # ============================================================
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True
    )

    kfold = KFold(
        n_splits=args.folds,
        shuffle=True,
        random_state=args.split_seed
    )

    fold_results = []

    log("\n" + "=" * 60)
    log(f"Starting {args.folds}-fold cross-validation")
    log("=" * 60)


    for fold, (train_idx, val_idx) in enumerate(kfold.split(smiles_arr, labels)):
        log(f"\n── Fold {fold + 1}/{args.folds} ──")
        log(f"  Training samples: {len(train_idx)}, validation samples: {len(val_idx)}")

        train_ds = PeptideDataset(
            smiles_arr[train_idx].tolist(),
            labels[train_idx],
            tokenizer,
            MAX_LEN
        )

        val_ds = PeptideDataset(
            smiles_arr[val_idx].tolist(),
            labels[val_idx],
            tokenizer,
            MAX_LEN
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=BATCH_SIZE,
            shuffle=True,
            drop_last=True
            # drop_last=False
        )

        val_loader = DataLoader(
            val_ds,
            batch_size=BATCH_SIZE,
            shuffle=False
        )

        model = PeptideClassifier(
            MODEL_PATH,
            reduced_dim=REDUCED_DIM,
            hidden_dim=HIDDEN_DIM,
            dropout=DROPOUT,
            unfreeze_layers=UNFREEZE_LAYERS
        ).to(DEVICE)

        optimizer = build_optimizer(model, LR_BACKBONE, LR_HEAD)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=EPOCHS
        )

        criterion = nn.CrossEntropyLoss()

        best_val_acc  = 0.0
        best_val_m    = None
        best_epoch    = 0
        best_val_loss = None
        best_train_loss = None
        best_train_m = None

        best_backbone   = None
        best_classifier = None

        patience_cnt = 0

        for epoch in range(EPOCHS):
            tr_loss, tr_m = run_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                training=True,
                device=DEVICE
            )

            vl_loss, vl_m = run_epoch(
                model,
                val_loader,
                optimizer,
                criterion,
                training=False,
                device=DEVICE
            )

            scheduler.step()

            is_best = best_val_m is None or vl_m['acc'] > best_val_acc

            # Write the epoch log.
            _append_row(EPOCH_LOG_CSV, EPOCH_COLS, {
                'fold':  fold + 1,
                'epoch': epoch + 1,

                'train_loss': round(tr_loss, 6),
                **{
                    f'train_{k}': round(tr_m[k], 6) if isinstance(tr_m[k], float) else tr_m[k]
                    for k in ('acc', 'pre', 'rec', 'f1', 'auc', 'mcc', 'tn', 'fp', 'fn', 'tp')
                },

                'val_loss': round(vl_loss, 6),
                **{
                    f'val_{k}': round(vl_m[k], 6) if isinstance(vl_m[k], float) else vl_m[k]
                    for k in ('acc', 'pre', 'rec', 'f1', 'auc', 'mcc', 'tn', 'fp', 'fn', 'tp')
                },

                'is_best': int(is_best),
            })

            log(
                f"  Epoch {epoch + 1:03d} | "
                f"tr_loss={tr_loss:.4f} "
                f"tr_acc={tr_m['acc']:.4f} "
                f"tr_f1={tr_m['f1']:.4f} | "
                f"vl_loss={vl_loss:.4f} "
                f"vl_acc={vl_m['acc']:.4f} "
                f"vl_f1={vl_m['f1']:.4f} "
                f"vl_auc={vl_m['auc']:.4f} "
                f"vl_mcc={vl_m['mcc']:.4f}"
                + (" ★" if is_best else "")
            )

            if is_best:
                best_val_acc = vl_m['acc']
                best_val_m   = vl_m
                best_epoch   = epoch + 1
                best_val_loss = vl_loss
                best_train_loss = tr_loss
                best_train_m = tr_m

                best_backbone = {
                    k: v.detach().cpu().clone()
                    for k, v in model.backbone.state_dict().items()
                }

                best_classifier = {
                    k: v.detach().cpu().clone()
                    for k, v in model.classifier.state_dict().items()
                }

                patience_cnt = 0

            else:
                patience_cnt += 1

                if patience_cnt >= PATIENCE:
                    log(f"  Early stopping at epoch {epoch + 1}")
                    break

        # ========================================================
        # Save the best model for the current fold.
        # ========================================================
        if best_backbone is not None:
            model.backbone.load_state_dict(best_backbone)
            model.classifier.load_state_dict(best_classifier)

            save_path = RUN_DIR / f"fold_{fold + 1}_best_model.pt"
            fold_details = {
                'fold': fold + 1,
                'best_epoch': best_epoch,
                'epochs_trained': epoch + 1,
                'checkpoint': save_path.name,
                'train_size': len(train_idx),
                'val_size': len(val_idx),
                # Zero-based indices refer to CSV data rows, excluding the header.
                'train_indices': train_idx.tolist(),
                'val_indices': val_idx.tolist(),
                'train_loss_at_best': best_train_loss,
                'train_metrics_at_best': best_train_m,
                'val_loss_at_best': best_val_loss,
                'val_metrics': best_val_m,
            }

            torch.save(
                {
                    'backbone': best_backbone,
                    'classifier': best_classifier,
                    'config': {
                        'reduced_dim': REDUCED_DIM,
                        'hidden_dim': HIDDEN_DIM,
                        'dropout': DROPOUT,
                        'unfreeze_layers': UNFREEZE_LAYERS,
                    },
                    'val_metrics': best_val_m,
                    'fold_details': fold_details,
                },
                save_path
            )
            _write_json(RUN_DIR / f"fold_{fold + 1}_details.json", fold_details)

            log(f"✅ Fold {fold + 1} model saved: {save_path}")

        # ========================================================
        # Write the fold summary.
        # ========================================================
        _append_row(FOLD_SUMMARY_CSV, FOLD_COLS, {
            'fold':       fold + 1,
            'best_epoch': best_epoch,
            **{
                f'val_{k}': round(best_val_m[k], 6) if isinstance(best_val_m[k], float) else best_val_m[k]
                for k in ('acc', 'pre', 'rec', 'f1', 'auc', 'mcc', 'tn', 'fp', 'fn', 'tp')
            },
        })

        log(
            f"  Fold {fold + 1} best (epoch {best_epoch}) → "
            f"acc={best_val_m['acc']:.4f}  "
            f"pre={best_val_m['pre']:.4f}  "
            f"rec={best_val_m['rec']:.4f}  "
            f"f1={best_val_m['f1']:.4f}  "
            f"auc={best_val_m['auc']:.4f}  "
            f"mcc={best_val_m['mcc']:.4f}"
        )

        fold_results.append(best_val_m)


    # ============================================================
    # 11. Summarize cross-validation results.
    # ============================================================
    metric_keys = ['acc', 'pre', 'rec', 'f1', 'auc', 'mcc']

    summary_row = {
        'fold': 'mean±std',
        'best_epoch': ''
    }

    for k in metric_keys:
        vals = [r[k] for r in fold_results if not np.isnan(r[k])]
        summary_row[f'val_{k}'] = f"{np.mean(vals):.4f}±{np.std(vals):.4f}"

    for k in ('tn', 'fp', 'fn', 'tp'):
        vals = [r[k] for r in fold_results]
        summary_row[f'val_{k}'] = f"{np.mean(vals):.1f}±{np.std(vals):.1f}"

    _append_row(FOLD_SUMMARY_CSV, FOLD_COLS, summary_row)


    log("\n" + "=" * 60)
    log(f"{args.folds}-fold cross-validation summary")
    log("=" * 60)

    metric_names = {
        'acc': 'Accuracy',
        'pre': 'Precision',
        'rec': 'Recall',
        'f1':  'F1-score',
        'auc': 'AUC-ROC',
        'mcc': 'MCC',
    }

    for k in metric_keys:
        vals = [r[k] for r in fold_results if not np.isnan(r[k])]
        log(f"  {metric_names[k]:<12}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")

    log("=" * 60)
    log(f"📄 Detailed epoch log → {EPOCH_LOG_CSV}")
    log(f"📄 Fold summary with means → {FOLD_SUMMARY_CSV}")
    log(f"📄 Training text log → {TRAINING_LOG}")
    log(f"All fold models saved. Results directory: {RUN_DIR}")

    close_logger(logger)
    return RUN_DIR
