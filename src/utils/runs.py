"""Resumable run folders: a config copy, git commit metadata and a JSONL output file."""

import json
from pathlib import Path
import re
import subprocess

import yaml

RUN_NAME_PATTERN = re.compile(r'[A-Za-z0-9_-][A-Za-z0-9_.-]*')
REPO_ROOT = Path(__file__).resolve().parents[2]


def _create_run_folder(folder, config_path):
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO_ROOT, text=True).strip()
    folder.mkdir(parents=True)
    (folder / 'config.yaml').write_bytes(Path(config_path).read_bytes())
    (folder / 'meta.json').write_text(json.dumps({'commit': commit}) + '\n', encoding='utf-8')


def _recover_completed(output):
    """Return ids already in `output`, repairing a truncated final line.

    An unparseable last line (an interrupted write) is cut off; an unparseable
    earlier line is an error.
    """
    completed = set()
    with output.open('rb+') as stream:
        lines = stream.readlines()
        offset = 0
        for i, line in enumerate(lines):
            try:
                row = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                if i != len(lines) - 1:
                    raise ValueError(f'Invalid JSON in {output} at line {i + 1}') from None
                stream.truncate(offset)
                break
            completed.add(row['id'])
            offset += len(line)
        else:
            if lines and not lines[-1].endswith(b'\n'):
                stream.seek(0, 2)
                stream.write(b'\n')
    return completed


def _without(config, keys):
    return {k: v for k, v in config.items() if k not in keys}


def prepare_run(config_path, config, name, *, root, filename, resume_keys):
    """Create or resume `<root>/<name>`; return the output path and completed ids.

    On resume the config must equal the saved one except for `resume_keys`.
    """
    if not RUN_NAME_PATTERN.fullmatch(name):
        raise ValueError(
            'Invalid run name; use a single folder name with letters, numbers, dots, '
            'underscores or hyphens'
        )
    folder = Path(root) / name
    if folder.exists():
        stored = yaml.safe_load((folder / 'config.yaml').read_text(encoding='utf-8'))
        if _without(config, resume_keys) != _without(stored, resume_keys):
            raise ValueError('Configuration differs from the saved config; start a new run')
    else:
        _create_run_folder(folder, config_path)
    output = folder / filename
    completed = _recover_completed(output) if output.exists() else set()
    return output, completed
