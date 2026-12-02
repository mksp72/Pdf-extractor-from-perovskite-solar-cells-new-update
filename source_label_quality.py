"""Source-independent, conservative rejection of non-device plot labels.

This module does NOT choose or rename device identities. Rejected labels retain
all source curves via device_centric_export's quarantine evidence ledger.
No DOI, filename, formulation, target performance or paper-specific value.
"""
from __future__ import annotations
import re
import unicodedata

# Descriptive text, axis or protocol conditions must not become device identities.
_SENTENCE_VERBS = re.compile(r'\b(?:is|are|was|were|has|have|had|can|could|would|should|which|that|there|shows?|showed|indicates?|indicated|increased|decreased|enhanced|differed|observed|obtained|extend|maintained)\b', re.I)
_CONTEXT_WORDS = re.compile(r'\b(?:sample|samples|device|devices|film|films|layer|layers|perovskite|iodide|locations|conditions|measurements|spectrometer|blocking|across|after|during|because|respectively|initial|ambient|stability)\b', re.I)
_CONDITIONS = re.compile(r'\b(?:maximum\s+power\s+point|MPP\s*(?:=|at)\s*\d|(?:dark|storage)\s*[,;].*(?:RH|°\s*C|humidity)|\bRH\s*=?\s*\d+\s*%|\blight\s+(?:soaking|intensity)\s*=)\b', re.I)
_AXIS_EXPRESSION = re.compile(r'^\s*(?:time|power|current|voltage|short[- ]circuit|open[- ]circuit|intensity|retention|normalized|scan|maximum\s+power\s+point)\b.*(?:\d|\b(?:mV|V|h|hours|RH|mA|cm2|cm\^2)\b|\(|=)',re.I)
_PLOT_DESCRIPTOR = re.compile(r'^(?:linear|non[- ]?linear|fitted|fit|trend|guide|intercept|baseline|slope|normalized|mean|median|average|error\s+bars?|before|after)$',re.I)


def reject_reason(label):
    """Return a conservative reason only for *non-device* evidence.

    Chemistry-like labels, even if OCR-imperfect, are not rejected solely for
    missing matches in selectable PDF text. Missing identity remains reviewable.
    """
    s=unicodedata.normalize('NFKC',str(label or '')).strip()
    s=' '.join(s.split())
    if not s:return 'EMPTY_LABEL'
    if _CONDITIONS.search(s):return 'PLOT_CONDITION_NOT_DEVICE'
    if _AXIS_EXPRESSION.search(s):return 'AXIS_OR_SETPOINT_NOT_DEVICE'
    if _PLOT_DESCRIPTOR.fullmatch(s):return 'GRAPH_DESCRIPTOR_NOT_DEVICE'
    # Full sentences can mention Control/Target/materials; that does not make
    # the complete sentence a legitimate sample label.
    tokens=re.findall(r"[A-Za-z][A-Za-z'-]*",s)
    if len(tokens)>=7 and _SENTENCE_VERBS.search(s) and _CONTEXT_WORDS.search(s):
        return 'PROSE_SENTENCE_NOT_DEVICE'
    if len(tokens)>=11 and len(re.findall(r'\b(?:the|and|in|of|to|for|with|on|at|from|which|that|while)\b',s,re.I))>=3:
        return 'PROSE_FRAGMENT_NOT_DEVICE'
    # Short, punctuation-heavy accidental fragments should not become samples.
    if len(tokens)<=1 and len(s)<=5 and re.search(r'[“”‘’\x27=\)\(]',s) and not re.search(r'\d[A-Za-z]',s):
        return 'OCR_FRAGMENT_NOT_DEVICE'
    return None
