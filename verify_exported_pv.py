"""Assert that source-backed J-V measurements survive the final XLSX export.

No material, publication, DOI, device, or numerical result is predefined.
"""
from math import isclose
from openpyxl import load_workbook

def check(destination, original_rows):
    book=load_workbook(destination,read_only=True,data_only=True)
    try:
        sheet=book['ML_dataset']
        rows=sheet.iter_rows(values_only=True)
        columns={name:index for index,name in enumerate(next(rows))}
        check_keys=('pce0','voc0','jsc0','ff0')
        checked=0
        for number,(saved,original) in enumerate(zip(rows,original_rows),2):
            for field in check_keys:
                src=original.get(field+'_source')
                val=original.get(field)
                if src in (None,'') or val in (None,''):continue
                actual=saved[columns[field]]
                if actual is None or not isclose(float(actual),float(val),rel_tol=1e-10,abs_tol=1e-7):
                    raise RuntimeError(f'PV_EXPORTED_VALUE_LOST: row={number} field={field} source={src}; original={val}, excel={actual}')
                checked+=1
        return checked
    finally:
        book.close()
