"""Orchestration locale du projet, depuis n’importe quel répertoire."""
import sys,os,subprocess,argparse
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources',action='store_true',help='Regénérer les résultats depuis les MP4 publics')
    parser.add_argument('--sans-interface',action='store_true')
    args=parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    def call(*args):
        subprocess.run([sys.executable,*args],check=True)
    if args.sources:
        call('donnees.py')
    call('-m','unittest','-v')
    if args.sources:
        call('experience.py')
        call('changements.py','--recalculer')
        call('robustesse.py')
    else:
        from experience import run
        from changements import run as comparaison
        run(destination='reproduction')
        comparaison(destination='reproduction')
    if not args.sans_interface:call('-m','streamlit','run','app.py')

if __name__=='__main__':main()
