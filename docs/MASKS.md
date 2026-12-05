# Mask and tamper operators (ATT&CK Enterprise v20.1)

Author: Rijvan Beg · Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India · rijvan.beg@gmail.com

Every operator is applied at matched rates to benign and malicious records, so the mask alone cannot reveal the label.
Tampered cells are flagged and treated as missing. Simulated operators are used where D1 holds no real example.

| Family or technique | Modality | Operator |
|---|---|---|
| MCAR, MAR, MNAR (cell, group; E1 also window) | E1–E3 | cells, feature groups or windows removed at 10–90% |
| T1685.005 Clear Windows Event Logs | E1 | events of the cleared channel before the clearing time removed; clearing event (1102/104) kept |
| T1685.001 Disable or Modify Windows Event Log | E1 | a channel silenced from a switch-off time |
| T1685 Disable or Modify Tools | E1 | Sysmon provider silenced from a switch-off time |
| T1690 Prevent Command History Logging | E1 | PowerShell script-block events suppressed |
| T1070.004 File Deletion (simulated) | E1 | file-creation artefacts of dropped files removed |
| T1070.006 Timestomp (simulated) | E1 | file events shifted into wrong windows; flagged windows treated as missing |
| T1564.004 NTFS File Attributes (simulated) | E1 | alternate-data-stream artefacts removed |
| T1014 Rootkit | E2 | psxview, modules, callbacks replaced by benign donor values or dropped |
| T1055 Process Injection | E2 | malfind replaced or dropped |
| T1055.012 Process Hollowing | E2 | malfind, ldrmodules, dlllist replaced or dropped |
| T1027.002 Software Packing | E3 | imports, strings, section replaced by packer-like donor values or dropped |
| T1027 Obfuscated Files or Information | E3 | strings (and header variant) replaced or dropped |

Implementation: `src/evidencediff_mal/masks.py`. Legacy-to-v20.1 identifiers: `data/attack_v20_1_crosswalk.json`.
