from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

WIKITEXT_REPO = 'Salesforce/wikitext'
WIKITEXT_REVISION = 'b08601e04326c79dfdd32d625aee71d232d685c3'


def clean_text(x: str) -> str:
    x = re.sub(r'\s+', ' ', x).strip()
    if x.startswith('=') and x.endswith('='):
        return ''
    return x


def from_plain_text(path: str, min_chars: int) -> list[str]:
    raw = Path(path).read_text(encoding='utf-8')
    chunks = [clean_text(x) for x in re.split(r'\n\s*\n', raw)]
    return [x for x in chunks if len(x) >= min_chars]


def hf_raw_text(config: str, split: str) -> str:
    from datasets import load_dataset
    ds = load_dataset(WIKITEXT_REPO, config, split=split, revision=WIKITEXT_REVISION)
    return ''.join(r['text'] if r['text'] else ' \n' for r in ds)


def from_wikitext(min_chars: int, max_texts: int,
                  config: str = 'wikitext-103-raw-v1', split: str = 'validation') -> list[str]:
    try:
        from datasets import load_dataset
    except Exception as e:
        raise RuntimeError(
            "datasets is not installed; use --input-text or install datasets"
        ) from e
    ds = load_dataset(WIKITEXT_REPO, config, split=split, revision=WIKITEXT_REVISION)
    texts: list[str] = []
    buf: list[str] = []
    n_chars = 0
    for row in ds:
        t = clean_text(row.get('text', ''))
        if not t:
            continue
        buf.append(t)
        n_chars += len(t)
        if n_chars >= min_chars:
            texts.append(' '.join(buf))
            buf = []
            n_chars = 0
            if len(texts) >= max_texts:
                break
    return texts


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='data/heldout/wikitext2_valid_p1.jsonl')
    p.add_argument('--input-text', default=None,
                   help='Optional local plain-text corpus; otherwise WikiText is loaded via datasets.')
    p.add_argument('--max-texts', type=int, default=128)
    p.add_argument('--min-chars', type=int, default=900)
    p.add_argument('--hf-config', default='wikitext-103-raw-v1',
                   help='WikiText config for the datasets path (row-accumulation chunking).')
    p.add_argument('--hf-split', default='validation')
    p.add_argument('--hf-raw-config', default=None,
                   help='Rebuild the raw WikiText split from HF rows and chunk it like --input-text.')
    args = p.parse_args()

    if args.input_text:
        texts = from_plain_text(args.input_text, min_chars=args.min_chars)
    elif args.hf_raw_config:
        raw = hf_raw_text(args.hf_raw_config, args.hf_split)
        chunks = [clean_text(x) for x in re.split(r'\n\s*\n', raw)]
        texts = [x for x in chunks if len(x) >= args.min_chars]
    else:
        texts = from_wikitext(min_chars=args.min_chars, max_texts=args.max_texts,
                              config=args.hf_config, split=args.hf_split)
    texts = texts[:args.max_texts]
    if not texts:
        raise SystemExit('No held-out texts produced')

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        for i, text in enumerate(texts):
            f.write(json.dumps({'id': i, 'text': text}, ensure_ascii=False) + '\n')
    print(f'wrote {args.out} ({len(texts)} texts)')


if __name__ == '__main__':
    main()
