"""Export the backbone of a Lightning pretraining checkpoint for AutoModel/DAPT."""
import re
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .utils import write_json


def select_backbone(state):
    """Drop descriptor heads while retaining the HF model's 'model.' prefix."""
    result = {}
    for key, value in state.items():
        if key.startswith(('model.embed.', 'model.transformer.', 'model.sequence_head.')):
            result[key] = value
    if 'model.embed.weight' not in result or 'model.sequence_head.weight' not in result:
        raise ValueError('Checkpoint does not contain a recognized PeptideMTR backbone')
    return result


def run(args):
    directory = Path(args.output_dir).expanduser().resolve()
    if directory.exists() and any(directory.iterdir()):
        raise ValueError('Export directory must be new or empty')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    state = select_backbone(checkpoint['state_dict'])
    config = AutoConfig.from_pretrained(args.template, trust_remote_code=True)
    config.embed_dim = state['model.embed.weight'].shape[1]
    config.vocab_size = state['model.embed.weight'].shape[0]
    config.output_dim = state['model.sequence_head.weight'].shape[0]
    block_ids = {int(re.search(r'\.blocks\.(\d+)\.', key).group(1))
                 for key in state if '.blocks.' in key}
    if not block_ids or block_ids != set(range(max(block_ids) + 1)):
        raise ValueError('Transformer block indices must be contiguous')
    config.num_blocks = len(block_ids)
    config.ffn_hidden_dim = state['model.transformer.blocks.0.ffn.linear2.weight'].shape[1]
    config.num_heads = config.embed_dim // 64
    config.size = {512: 'small', 768: 'medium', 1024: 'large', 1280: 'huge'}.get(config.embed_dim, 'custom')
    if config.embed_dim not in (512, 768, 1024, 1280):
        raise ValueError('Unknown architecture: configure export explicitly before using it')
    model = AutoModel.from_config(config, trust_remote_code=True)
    model.load_state_dict(state, strict=True)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True)
    if len(tokenizer) != config.vocab_size:
        raise ValueError('Tokenizer vocabulary does not match checkpoint')
    directory.mkdir(parents=True, exist_ok=True)
    config.register_for_auto_class('AutoConfig')
    model.register_for_auto_class('AutoModel')
    model.save_pretrained(directory, safe_serialization=True)
    tokenizer.save_pretrained(directory)
    write_json(directory / 'export_metadata.json', {
        'checkpoint': str(Path(args.checkpoint).resolve()),
        'descriptor_heads_exported': False,
        'pooling': 'Existing HF template: zero padding then mean over padded length',
    })
    print(f'Exported backbone and tokenizer to {directory}')
    return directory
