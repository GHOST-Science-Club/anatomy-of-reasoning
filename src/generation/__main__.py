"""Command-line entry point: `python -m generation <config> --run <name>`."""

import argparse
import asyncio

from utils.api import redact_error

from .run import run


def main(argv=None):
    parser = argparse.ArgumentParser(prog='generation')
    parser.add_argument('config')
    parser.add_argument('--run', required=True)
    args = parser.parse_args(argv)
    try:
        return asyncio.run(run(args.config, args.run))
    except (ValueError, OSError) as exc:
        parser.exit(1, f'error: {redact_error(exc)}\n')


if __name__ == '__main__':
    raise SystemExit(main())
