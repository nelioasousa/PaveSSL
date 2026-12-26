import pickle
from argparse import Namespace
from pavessl.utils import load_exp_arguments


def check_run(args: Namespace) -> Namespace:
    exp_args = load_exp_arguments(args.results_dir)
    if exp_args is not None:
        return exp_args
    with (args.results_dir / "run.args").open("wb") as args_file:
        pickle.dump(obj=args, file=args_file, protocol=5)
    return args
