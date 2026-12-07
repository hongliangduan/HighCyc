"""CLI parsing is dependency-light; --help never imports models or starts training."""
import argparse
import importlib
from pathlib import Path

TEMPLATES = Path(__file__).resolve().parent / 'model_templates'


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError('must be zero or a positive integer')
    return number


def positive_float(value):
    number = float(value)
    if not 0 < number < float('inf'):
        raise argparse.ArgumentTypeError('must be a finite positive number')
    return number


def mask_ratio(value):
    number = positive_float(value)
    if number > 1:
        raise argparse.ArgumentTypeError('must be at most 1')
    return number


def val_fraction(value):
    number = mask_ratio(value)
    if number == 1:
        raise argparse.ArgumentTypeError('must be smaller than 1')
    return number


def build_parser():
    parser = argparse.ArgumentParser(prog='highcyc', description='HighCyc domain adaptation and cyclic-peptide classification')
    commands = parser.add_subparsers(dest='command', required=True)
    fine = commands.add_parser('finetune', help='Cross-validation classification from testmodel5.py')
    fine.add_argument('--csv-path', required=True, help='CSV containing CyclicSMILES and Score')
    fine.add_argument('--model-path', required=True, help='Local HF model directory or HF model identifier')
    fine.add_argument('--output-dir', default='outputs/finetuning')
    fine.add_argument('--encoding', default='gb18030')
    fine.add_argument('--device', default='auto', help='auto, cpu, cuda:0, ...')
    fine.add_argument('--folds', type=positive_int, default=10)
    fine.add_argument('--split-seed', type=nonnegative_int, default=42)
    fine.add_argument('--max-len', type=positive_int, default=256)
    fine.add_argument('--batch-size', type=positive_int, default=16)
    fine.add_argument('--epochs', type=positive_int, default=200)
    fine.add_argument('--patience', type=positive_int, default=50)
    fine.add_argument('--dropout', type=float, default=0.4)
    fine.add_argument('--hidden-dim', type=positive_int, default=128)
    fine.add_argument('--reduced-dim', type=positive_int, default=128)
    # These defaults snapshot the current source, rather than earlier chat suggestions.
    fine.add_argument('--unfreeze-layers', type=nonnegative_int, default=5)
    fine.add_argument('--lr-backbone', type=positive_float, default=1e-4)
    fine.add_argument('--lr-head', type=positive_float, default=5e-4)

    dapt = commands.add_parser('dapt', help='Domain-adaptive continued MLM pretraining')
    dapt.add_argument('--csv-path', required=True)
    dapt.add_argument('--model-path', required=True)
    dapt.add_argument('--smiles-column', default='SMILES')
    dapt.add_argument('--encoding', default='utf-8')
    dapt.add_argument('--output-dir', default='outputs/dapt')
    dapt.add_argument('--device', default='auto')
    dapt.add_argument('--max-len', type=positive_int, default=512)
    dapt.add_argument('--batch-size', type=positive_int, default=8)
    dapt.add_argument('--epochs', type=positive_int, default=50)
    dapt.add_argument('--lr', type=positive_float, default=1e-5)
    dapt.add_argument('--patience', type=positive_int, default=5)
    dapt.add_argument('--mask-ratio', type=mask_ratio, default=0.15)
    dapt.add_argument('--span-mean', type=positive_float, default=3.5)
    dapt.add_argument('--span-std', type=positive_float, default=1.0)
    dapt.add_argument('--val-fraction', type=val_fraction, default=0.1)
    dapt.add_argument('--split-seed', type=nonnegative_int, default=42)
    dapt.add_argument('--workers', type=nonnegative_int, default=4)

    export = commands.add_parser('export', help='Export a Lightning pretraining backbone to Hugging Face format')
    export.add_argument('--checkpoint', required=True)
    export.add_argument('--output-dir', required=True)
    export.add_argument('--template', default=str(TEMPLATES / 'PeptideMLM-MTR'))
    export.add_argument('--tokenizer-path', default=str(TEMPLATES / 'PeptideMLM-MTR'))
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == 'finetune' and (args.folds < 2 or args.batch_size < 2 or args.hidden_dim < 2 or not 0 <= args.dropout < 1):
        parser.error('finetune requires folds>=2, batch-size>=2, hidden-dim>=2, and 0<=dropout<1')
    module_name = {'finetune': 'finetune', 'dapt': 'dapt', 'export': 'export_pretrained'}[args.command]
    module = importlib.import_module(f'highcyc.{module_name}')
    module.run(args)
