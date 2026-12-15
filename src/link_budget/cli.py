"""Command-line interface: reads the arguments and calls the workflow."""

import argparse
import logging

from link_budget.core.study import load_study
from link_budget.workflow.steps import networks_from, run_study, schedule_networks, STEPS


def _run(study, args):
    run_study(study, args.steps, args.satellites, args.sites, args.stations, args.samples, args.refresh)


def _schedule(study, args):
    networks = networks_from(args.stations, args.networks, args.column, args.keep)
    schedule_networks(study, networks, args.name, args.satellites, args.sites)


def _parser():
    parser = argparse.ArgumentParser(description='Expected capacity of satellite-to-ground optical links')
    parser.add_argument('-v', '--verbose', action='store_true', help='Log debugging detail')
    commands = parser.add_subparsers(dest='command', required=True)

    def command(name, description, study, handler, sites='Restrict to these site sets of the study'):
        """A command on one study, whose runs --satellites and --sites restrict."""
        subparser = commands.add_parser(name, help=description)
        subparser.add_argument('study', help=study)
        subparser.add_argument('--satellites', nargs='+', help='Restrict to these satellites of the study')
        subparser.add_argument('--sites', nargs='+', help=sites)
        subparser.set_defaults(handler=handler)
        return subparser

    run = command('run', 'Calculate a study; stored inputs and current results are reused', 'Study file', _run)
    run.add_argument('--steps', nargs='+', choices=STEPS, default=list(STEPS), help='Steps to run')
    run.add_argument('--stations', nargs='+', help='Restrict the weather, passes and link steps to these stations')
    run.add_argument('--samples', action='store_true',
                     help='Also store per-sample results (about 10x the per-pass volumes)')
    run.add_argument('--refresh', action='store_true', help='Recompute the stored outputs of the selected steps')

    schedule = command('schedule', 'Schedule given networks with the passes of the runs that hold their stations',
                       'Study file, with the link step of the stations complete', _schedule,
                       sites='Restrict to these site sets (by default those that hold every station)')
    networks = schedule.add_mutually_exclusive_group(required=True)
    networks.add_argument('--stations', nargs='+', help='One network of these stations')
    networks.add_argument('--networks', metavar='FILE', help='CSV file with one network per row')
    schedule.add_argument('--column', default='stations',
                          help="Column of FILE with the stations of each network, joined by ' + ' (default stations)")
    schedule.add_argument('--keep', nargs='+', default=[], metavar='COLUMN',
                          help='Columns of FILE that identify each network, copied to the result')
    schedule.add_argument('--name', required=True,
                          help='Table of the result in each run, so repeated schedules do not overwrite each other')
    return parser


def main():
    args = _parser().parse_args()
    study = load_study(args.study)
    log_file = study.root / 'logs' / f'{args.command}.log'
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format='%(asctime)s - [%(levelname)s] - %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(log_file, mode='w')])
    args.handler(study, args)


if __name__ == '__main__':
    main()
