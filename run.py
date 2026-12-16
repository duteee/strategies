"""Offline entry point. Never connects to a broker or activates any candidate."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
V2=ROOT/"v2"


def run(*args):
    subprocess.run([sys.executable,"-B",*args],cwd=V2,check=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reproduce",action="store_true",help="Recompute labels through final ledgers in an isolated temporary directory")
    p.add_argument("--review",action="store_true",help="Execute the review notebook and export HTML from verified results")
    p.add_argument("--inputs",action="store_true",help="Audit archived input hashes, cached panels and Qlib alignment")
    args=p.parse_args()
    os.environ.update(PYTHONUTF8="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="3")
    run("-m","unittest","discover","-v")
    if args.inputs:
        run("verify_inputs.py")
    if args.reproduce:
        run("reproduce.py")
    if args.review:
        run("qlib_review.py")
        run("build_report.py")
    run("release_check.py")


if __name__=="__main__":
    main()
