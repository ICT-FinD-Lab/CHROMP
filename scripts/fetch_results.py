"""Install the optional reference measurements from a release or a local ZIP."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = json.loads((ROOT / 'assets/reference.json').read_text(encoding='utf-8'))
INSTALL = 'Run python scripts/fetch_results.py or pass --archive PATH to that command.'


def verify_files(root, records):
    for record in records:
        path = root / record['path']
        if not path.is_file():
            raise FileNotFoundError(f'Missing {record["path"]}')
        if sha256(path.read_bytes()).hexdigest() != record['sha256']:
            raise ValueError(f'Checksum mismatch: {record["path"]}')
    return len(records)


def check_reference(root=ROOT):
    if not (root / 'reference').is_dir():
        raise FileNotFoundError(f'Reference results are optional for training. {INSTALL}')
    return verify_files(root, REFERENCE['files'])


def install(root, archive=None):
    target = root / 'reference'
    if target.exists() or target.is_symlink():
        if target.is_symlink():
            raise ValueError('Refusing to install through a reference directory symlink.')
        return check_reference(root)
    size = REFERENCE['size']
    if archive is None:
        with urlopen(REFERENCE['url'], timeout=90) as stream:
            data = stream.read(size + 1)
    else:
        with archive.open('rb') as stream:
            data = stream.read(size + 1)
    if len(data) != size or sha256(data).hexdigest() != REFERENCE['sha256']:
        raise ValueError('Wrong reference archive size or SHA-256. No files installed.')
    with TemporaryDirectory(dir=root) as tmp, ZipFile(BytesIO(data)) as bundle:
        stage = Path(tmp)
        names = [row['path'] for row in REFERENCE['files']]
        if sorted(bundle.namelist()) != sorted(names):
            raise ValueError('Unexpected reference archive contents')
        for name in names:
            path = stage / name
            if not path.resolve().is_relative_to(stage.resolve() / 'reference'):
                raise ValueError('Invalid reference path')
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as out:
                out.write(bundle.read(name))
        count = check_reference(stage)
        (stage / 'reference').rename(target)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, help='local ZIP instead of downloading from GitHub')
    args = parser.parse_args()
    try:
        count = install(ROOT, args.archive)
    except (OSError, ValueError) as error:
        parser.error(f'{error}\nCheck any existing reference/ directory. No existing files were replaced.'
                     f'\nDownload manually if needed: {REFERENCE["url"]}')
    print(f'Verified {count} files in reference/.')


if __name__ == '__main__':
    main()
