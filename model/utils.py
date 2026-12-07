"""Filesystem and logging helpers shared by the training entry points."""
import csv
from datetime import datetime
import json
import logging
import math
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

def create_run(output_dir, stage):
    started_at = datetime.now(ZoneInfo('Asia/Shanghai'))
    directory = Path(output_dir).expanduser().resolve() / f'{stage}_{started_at:%Y%m%d_%H%M%S_%f}'
    directory.mkdir(parents=True, exist_ok=False)
    logger = logging.getLogger(f'highcyc.{directory.name}')
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(directory / 'training.log', encoding='utf-8')):
        handler.setFormatter(logging.Formatter('%(message)s'))
        logger.addHandler(handler)
    logger.info('Results directory: %s', directory)
    return directory, started_at, logger

def close_logger(logger):
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)

def _json_value(value):
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, 'item'):
        return _json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value

def write_json(path, data):
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(_json_value(data), handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')

def init_csv(path, fieldnames):
    if not Path(path).exists():
        with open(path, 'w', newline='', encoding='utf-8') as handle:
            csv.DictWriter(handle, fieldnames=fieldnames).writeheader()

def append_row(path, fieldnames, row):
    with open(path, 'a', newline='', encoding='utf-8') as handle:
        csv.DictWriter(handle, fieldnames=fieldnames).writerow({key: row.get(key, '') for key in fieldnames})

def resolve_device(name):
    import torch
    if name == 'auto':
        return torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    return torch.device(name)
