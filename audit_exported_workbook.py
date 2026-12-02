from __future__ import annotations
import argparse, json
from export_acceptance_audit import run
if __name__=='__main__':
    ap=argparse.ArgumentParser(description='Audit actual exported workbook without rerunning PDFs')
    ap.add_argument('--input',required=True)
    args=ap.parse_args()
    print(json.dumps(run(args.input),indent=2))
