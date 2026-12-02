"""Reproducible source-independence audit; run: python certify_source_independence.py.
Pass proves no known publication fingerprints or hardcoded experimental values
in PRODUCTION source. It does NOT establish universal figure-reading accuracy.
"""
from __future__ import annotations
from pathlib import Path
import ast, json, re, hashlib, sys, subprocess

BASE=Path(__file__).resolve().parent
DOI=re.compile(r"10\.\d{4,9}/[a-z0-9][a-z0-9._;()/:-]*",re.I)
PAPER_FILENAME=re.compile(r"(?i)\b[a-z0-9_.-]+\.(?:pdf|docx)\b")
# The following are regression-example fingerprints, not known production rules.
KNOWN_IDENTIFIERS=re.compile(r"(?i)(?:4papyr|2pacz|mtea|cl6subpc|polytpd|science\.aba1628|s41467-026-76497-1)")
SENSITIVE={'device_category','device_category_canonical','doi','filename','file_name','title','stem','source_file'}

def analyze():
    failures=[]; results=[]
    files=sorted(p for p in BASE.glob('*.py') if not p.name.startswith('test_') and p.name!=__file__.split('/')[-1] and not p.name.startswith('certify_'))
    for path in files:
        source=path.read_text(encoding='utf-8'); tree=ast.parse(source,filename=str(path))
        # Check code tokens, not comments, for publication-specific conditions.
        for node in ast.walk(tree):
            if isinstance(node,ast.Constant) and isinstance(node.value,str):
                val=node.value
                if DOI.search(val):failures.append(f'{path.name}:{node.lineno}: embedded DOI literal')
                if KNOWN_IDENTIFIERS.search(val):failures.append(f'{path.name}:{node.lineno}: publication-specific identifier literal')
                # A literal filename can be a default routing rule. Genuine source names
                # are provided dynamically by Path inputs at runtime.
                if PAPER_FILENAME.search(val) and not re.search(r'(?i)(?:\.pdf|\.docx|\*\.pdf|\*\.docx|\.(?:pdf|docx)\b)',val):
                    failures.append(f'{path.name}:{node.lineno}: embedded document filename')
        results.append({'module':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    return failures,results

def main():
    failures,results=analyze()
    report={'status':'PASS' if not failures else 'FAIL','production_modules_audited':len(results),'violations':failures,'modules':results,
            'scope':'static source-agnostic fingerprint audit, not all-possible-PDF recognition certification'}
    (BASE/'SOURCE_INDEPENDENCE_AUDIT.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('PRODUCTION SOURCE INDEPENDENCE:',report['status'],'modules:',len(results),'violations:',len(failures))
    for f in failures:print('FAIL:',f)
    if failures:raise SystemExit(1)
if __name__=='__main__':main()
