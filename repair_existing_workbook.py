"""Rebuild dataset without rerunning expensive stability digitization.

Use the OLDER unprojected workbook to recover quarantined traces and the newer
workbook as optional verified baseline for missing J-V fields. Never invent
measurements; never change nonempty current measurements. Original files intact.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from openpyxl import load_workbook
from perovskite_onefile_final import write_excel
from pv_regression_guard import restore

def load_rows(path):
    wb=load_workbook(path,read_only=True,data_only=True)
    try:
        if 'ML_dataset' not in wb:raise ValueError('ML_dataset not found')
        it=wb['ML_dataset'].values
        keys=next(it)
        rows=[dict(zip(keys,r)) for r in it if any(v is not None for v in r)]
        inventory=[]
        if 'Stability_protocol_inventory' in wb:
            i=wb['Stability_protocol_inventory'].values
            columns=next(i)
            inventory=[dict(zip(columns,r)) for r in i if any(v is not None for v in r)]
        return rows,inventory
    finally:wb.close()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',required=True,help='Original full-row source workbook, ideally before device-row consolidation')
    ap.add_argument('--output',required=True)
    ap.add_argument('--previous-xlsx',help='Optional additional source-verified workbook to recover missing PCE/Voc/Jsc/FF')
    a=ap.parse_args()
    if Path(a.input).resolve()==Path(a.output).resolve():raise ValueError('Use a NEW output path')
    rows,inv=load_rows(a.input)
    if a.previous_xlsx:
        restored,conflicts=restore(rows,a.previous_xlsx)
        print('Guard:',len(restored),'restored PV fields;',len(conflicts),'conflicts')
    n=write_excel(rows,a.output,protocol_inventory=inv)
    w=load_workbook(a.output,read_only=True,data_only=True)
    try:
        print('Exported',n,'devices,',w['Stability_experiments'].max_row-1,'stability experiments,',
              w['Unverified_device_labels'].max_row-1,'quarantined labels')
    finally:w.close()

if __name__=='__main__':main()
