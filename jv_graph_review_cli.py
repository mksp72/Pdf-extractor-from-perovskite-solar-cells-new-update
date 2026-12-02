"""Stand-alone adaptive J-V audit, independent of stability extraction.

Usage:
 python jv_graph_review_cli.py --pdf-dir papers --devices Control Treated
 python jv_graph_review_cli.py --pdf-dir papers --devices Control --irradiance 100

Output: jv_graph_candidates.csv + jv_graph_audit/*.jsonl
"""
from pathlib import Path
import argparse,json,csv,os
from raster_jv_measurement_recovery import recover

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--pdf-dir',type=Path,required=True)
 p.add_argument('--output-dir',type=Path,default=Path('jv_graph_review'))
 p.add_argument('--devices',nargs='+',required=True,help='Exact device names appearing in figure legends')
 p.add_argument('--irradiance',type=float,default=None,help='Override incident irradiance in mW/cm²; if omitted assume 100 unless source supplies a J-V measurement value')
 args=p.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
 os.environ['JV_AUDIT_DIR']=str((args.output_dir/'jv_graph_audit').resolve())
 results=[]
 for pdf in sorted(args.pdf_dir.rglob('*.pdf')):
  rows=[{'device_category':d,'incident_irradiance_mw_cm2':args.irradiance} for d in args.devices]
  print('Examining:',pdf.name,flush=True)
  recover(rows,pdf)
  for row in rows:
   for c in json.loads(row.get('adaptive_jv_candidates_json','[]')):
    results.append({'pdf':pdf.name,'device':row['device_category'],**c})
 columns=['pdf','device','source','page','panel','color','status','voc0','jsc0','ff0','pce0','jv_graph_pmax_mw_cm2','jv_graph_n_points','jv_graph_jsc_small_extrapolation','jv_graph_power_sign','jv_graph_jsc_signed_mA_cm2','jv_graph_current_sign','jv_graph_ff_review_range','jv_graph_voc_review_range','jv_graph_jsc_review_range','jv_graph_irradiance_mw_cm2','jv_graph_irradiance_source']
 with (args.output_dir/'jv_graph_candidates.csv').open('w',newline='',encoding='utf-8-sig') as f:
  writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');writer.writeheader();writer.writerows(results)
 print('Candidate curves:',len(results),'Audit directory:',args.output_dir.resolve())
if __name__=='__main__':main()
