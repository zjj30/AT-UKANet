"""Read supplied public protocols; do not silently regenerate the paper splits."""
from pathlib import Path
import json

PUBLIC_DATASETS = ('busi', 'cvc', 'glas', 'busi_whu', 'bus_bra', 'tn3k')

def read_public_protocol(protocol_dir):
    protocol = json.loads((Path(protocol_dir) / 'protocol.json').read_text(encoding='utf-8'))
    if protocol['dataset'] not in PUBLIC_DATASETS:
        raise ValueError('This snapshot contains public protocols only')
    return protocol
