"""Download the PIKAN source files at the pinned revision and record their SHA-256 hashes."""
import hashlib
import json
from urllib.request import urlopen
from soh.constants import (
    LIU_COMMIT as COMMIT,
    SOURCES_ROOT as ROOT,
    SOURCES_SOURCE_FILES as SOURCE_FILES,
)


def save_sources(read_source):
    records = []
    for name in SOURCE_FILES:
        url = f'https://raw.githubusercontent.com/USTC-AI4EEE/PIKAN/{COMMIT}/{name}'
        data = read_source(name, url)
        if len(data) > 1_000_000:
            raise ValueError('Unexpected source size')
        dest = ROOT / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.read_bytes() != data:
            raise ValueError(f'Refusing overwrite: {dest}')
        dest.write_bytes(data)
        records.append(dict(path=name, url=url, sha256=hashlib.sha256(data).hexdigest()))
    (ROOT / 'manifest.json').write_text(json.dumps(dict(commit=COMMIT, files=records), indent=2), encoding='utf-8')
    print('Saved pinned PIKAN sources.')


def download_source(_name, url):
    with urlopen(url, timeout=40) as response:
        return response.read(1_000_001)


def main():
    save_sources(download_source)


if __name__ == '__main__':
    main()
