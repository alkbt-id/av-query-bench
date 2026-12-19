"""Run the compact benchmark with an explicit catalog-construction hint."""

import argparse

import compact_trial


def main():
    """Require a guided series and delegate snapshots, approvals and dispatch."""
    parser = argparse.ArgumentParser(add_help=False)
    series = ('compact-03', 'compact-04', compact_trial.CORRECTIVE_SERIES)
    parser.add_argument('--series', choices=series)
    parser.add_argument('-h', '--help', action='store_true')
    args, _ = parser.parse_known_args()
    if args.help:
        parser.print_help()
        return
    if args.series is None:
        parser.error('--series must be one of ' + ', '.join(series))
    compact_trial.main(guided=True)


if __name__ == '__main__':
    main()
