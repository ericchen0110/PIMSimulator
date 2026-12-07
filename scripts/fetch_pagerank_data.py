#!/usr/bin/env python3
"""Download the complete SNAP Stanford graph, verify bytes, and decompress it."""
import gzip
import hashlib
from pathlib import Path
import shutil
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://snap.stanford.edu/data/web-Stanford.txt.gz'
SHA256 = '49bfc0e366c3028dbd84e8557b09287cbd61051bde29d160c277688c727cb679'


def fetch():
    directory = ROOT / 'data/pagerank'
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / 'web-Stanford.txt.gz'
    if not archive.exists():
        temporary = archive.with_suffix('.gz.partial')
        urllib.request.urlretrieve(URL, temporary)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != SHA256:
            raise ValueError('Downloaded Stanford graph has an unexpected checksum')
        temporary.replace(archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError('Cached Stanford graph has an unexpected checksum')
    text = directory / 'web-Stanford.txt'
    # Always regenerate from verified compressed bytes, avoiding a stale/edited cache.
    temporary = text.with_suffix('.txt.partial')
    with gzip.open(archive, 'rb') as source, temporary.open('wb') as destination:
        shutil.copyfileobj(source, destination)
    temporary.replace(text)
    print(text)


if __name__ == '__main__':
    fetch()
