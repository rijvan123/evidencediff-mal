# EvidenceDiff-Mal case-study report (inferred evidence is labelled and never replaces acquired evidence)

## E1 host telemetry — replayed log clearing (T1685.005)
Incident apt_simulations/ActiveMQ_exploit_Lockbit_Ransomware/activemq_exploit_lockbit_ransomware.yml: 451 30-s windows; the Security log was cleared, destroying the channel in 382 windows. Observed (acquired) Security events after the clearing: 968. Inferred Security events in the destroyed span: median 2,235 (range over K = 10 samples 2,075–2,272); the forwarded copy, available only because this is a replay, holds 15,978. Cell-level conformal coverage on this incident: 0.71 at nominal 0.90.

| Tactic | Observed only | Inferred (median; 5–95% over K) | Complete (forwarded) | Label |
|---|---|---|---|---|
| TA0001 | 0.012 | 0.011 (0.008–0.013) | 0.018 |  |
| TA0002 | 0.132 | 0.033 (0.031–0.035) | 0.006 |  |
| TA0003 | 0.246 | 0.086 (0.082–0.090) | 0.097 |  |
| TA0004 | 0.081 | 0.123 (0.115–0.126) | 0.125 |  |
| TA0005 | 0.062 | 0.176 (0.169–0.182) | 0.076 |  |
| TA0006 | 0.029 | 0.158 (0.144–0.164) | 0.049 |  |
| TA0007 | 0.032 | 0.006 (0.006–0.007) | 0.005 |  |
| TA0008 | 0.001 | 0.001 (0.001–0.001) | 0.000 |  |
| TA0040 | 0.001 | 0.001 (0.001–0.001) | 0.001 |  |
| TA0112 | 0.291 | 0.102 (0.099–0.108) | 0.043 |  |

Share of finding attribution on inferred cells (TreeSHAP, mean over flagged windows): 0.46.

## E2 volatile memory — one record (report level only)
Record 12 (malicious, family Ako), T1014 Rootkit (plugin groups lost): 18 features lost in groups callbacks, modules, psxview. Detection probability — observed only 1.000; inferred median 1.000 (range 1.000–1.000); complete 1.000. D2 benign-versus-malicious detection is a capture artefact (S4); the record illustrates the report format only.

| Feature (inferred) | Median | 90% interval (clipped to the training range) | Acquired value (known only because the loss is simulated) |
|---|---|---|---|
| psxview.not_in_pslist | 1.34 | 0.05–2.64 | 0.00 |
| psxview.not_in_eprocess_pool | 0.00 | 0.00–0.00 | 0.00 |
| psxview.not_in_ethread_pool | 1.35 | 0.13–2.58 | 0.69 |
| psxview.not_in_pspcid_list | 1.37 | 0.15–2.59 | 0.00 |
| psxview.not_in_csrss_handles | 2.08 | 1.61–2.64 | 1.79 |

## E3 static file — one PE file (report level only)
File 167 (true family 181), T1027.002 Software Packing (feature groups lost): 1639 features lost in groups imports, section, strings. Top-3 families — observed only: 356 0.21; 446 0.20; 261 0.14; inferred (mean over K): 285 0.08; 181 0.06; 74 0.06; complete: 181 0.22; 349 0.12; 416 0.07. Finding stability over K: 0.3 (modal family 285). Record interval width 0.057 against the risk-controlled threshold 0.054: abstain: report the reconstruction as too uncertain to support a family finding.

## Ledger
12 entries (acquire, mask, reconstruct, report, acquire, mask, reconstruct, report, acquire, mask, reconstruct, report); labels gap, inferred, observed; Merkle root of the batch verified: True.
