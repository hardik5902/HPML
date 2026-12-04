#!/usr/bin/env python3
"""Check required public tests; pass --bonus to include optional Part D."""
import argparse
import glob
import sys
from otter.execute import grade_notebook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bonus', action='store_true', help='also check optional D1/D2')
    args = parser.parse_args()
    tests = sorted(glob.glob('tests/*.py' if args.bonus else 'tests/[abc]*.py'))
    results = grade_notebook('assignment.ipynb', tests_glob=tests, test_dir='tests', ignore_errors=True)
    print(results)
    print(f'Public tests ({"including bonus" if args.bonus else "required A-C"}): {results.total}/{results.possible}')
    if not results.possible or results.total < results.possible:
        print('FAILED: at least one selected public test did not pass.', file=sys.stderr)
        return 1
    print('All selected public tests passed.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
