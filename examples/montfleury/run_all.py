"""
Reproduce the Montfleury analysis and all its figures from the raw files in ../../data/montfleury.
Requires the package and the extras:  pip install -e "../..[examples]"

    python run_all.py                 # everything (≈ 6–8 min; the model fits take most of it)
    python run_all.py --skip-fits     # reuse work/final_fits.pkl and work/profile2.pkl if present
    python run_all.py --only fig07 fig12

Intermediate files go to work/, figures to figures/ (see config.py).
"""
import argparse, os, subprocess, sys, time
from pathlib import Path
import config as C

ROOT = Path(__file__).resolve().parent
PIPE = ROOT / 'pipeline'
STEPS = ['prepare'] + sorted(p.stem for p in PIPE.glob('fig*.py'))

ap = argparse.ArgumentParser()
ap.add_argument('--only', nargs='*', help='run only steps whose name starts with these prefixes')
ap.add_argument('--skip-fits', action='store_true', help='skip fig11a if its results exist')
a = ap.parse_args()

C.WORK.mkdir(exist_ok=True); C.FIGS.mkdir(exist_ok=True)
env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), str(PIPE)]), MPLBACKEND='Agg')
for step in STEPS:
    if a.only and not any(step.startswith(o) for o in a.only) and step != 'prepare':
        continue
    if a.only and step == 'prepare' and (C.WORK / 'corrected.pkl').exists() and 'prepare' not in a.only:
        continue
    if a.skip_fits and step.startswith('fig11a') and (C.WORK / 'final_fits.pkl').exists():
        print(f'--- {step}: skipped (results exist)'); continue
    t0 = time.time(); print(f'--- {step}', flush=True)
    r = subprocess.run([sys.executable, str(PIPE / f'{step}.py')], cwd=C.WORK, env=env)
    if r.returncode:
        sys.exit(f'step {step} failed')
    print(f'    ({time.time() - t0:.0f} s)')
print(f'figures in {C.FIGS}')
