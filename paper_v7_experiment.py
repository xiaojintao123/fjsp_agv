"""Fresh v7 runs, using the audited trainer and an isolated output directory."""
from pathlib import Path
import argparse, os
import paper_v5_experiment as ex
from paper_v7_protocol import configure, FAMILIES

ex.configure = configure
ex.CORE = ex.CORE + ['paper_v7_protocol.py', 'paper_v7_experiment.py']
ex.OUT = Path(os.environ['FJSP_V7_OUT'])

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['train','evaluate'])
    p.add_argument('--family', choices=FAMILIES, required=True)
    p.add_argument('--seed', type=int, default=50)
    p.add_argument('--episodes', type=int, default=2000)
    p.add_argument('--validation-every', type=int, default=100)
    a = p.parse_args()
    if a.mode == 'train':
        ex.train(a.family,a.seed,a.episodes,a.validation_every)
    else:
        ex.evaluate(a.family,a.seed)
