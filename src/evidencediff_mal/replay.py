# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Replay audit of real anti-forensic incidents (ATT&CK v20.1).

An incident is replayable only if its forwarded logs hold event-level proof of a log-destroying action and events of
the affected channel on the destroyed side of the action: before a clearing, after logging was switched off. Actions
that take effect only after a restart (MiniNt key, EventLog start-up type, stopping dependent services) are cut at the
first restart recorded after the action, and are not replayable when the logs record no restart. The replay removes
exactly what a host without log forwarding would have lost; the forwarded copy is the ground truth."""
import re
from collections import defaultdict

from .e1 import CHANNELS, WINDOW_S, channel_of

I = re.IGNORECASE
ALL = list(CHANNELS)
# (ATT&CK v20.1 technique, destroyed side, pattern, affected channels or how to read them, effect, cells)
RULES = [
    ("T1685.005", "before", re.compile(r"wevtutil(?:\.exe)?[\"']?\s+(?:cl|clear-log)\s+[\"']?([^\s\"'|;&<]+)", I), "name", "now", None),
    ("T1685.005", "before", re.compile(r"clear-eventlog\b[^<]{0,120}", I), "clear-eventlog", "now", None),
    ("T1685.005", "before", re.compile(r"\.clearlog\(\s*[\"']?([^\"')]*)", I), "name", "now", None),
    ("T1685.005", "before", re.compile(r"remove-eventlog\b[^<]{0,80}", I), "clear-eventlog", "now", None),
    ("T1685.001", "after", re.compile(r"auditpol(?:\.exe)?[\"']?\s+/(?:clear|remove)|auditpol(?:\.exe)?[\"']?\s+/set\b[^<]{0,160}?(?:success|failure):disable", I), ["security"], "now", None),
    ("T1685.001", "after", re.compile(r"wevtutil(?:\.exe)?[\"']?\s+(?:sl|set-log)\s+[\"']?([^\s\"'|;&<]+)[^<]{0,80}?/(?:e(?:nabled)?:false|lfn:)", I), "name", "now", None),
    ("T1685.001", "after", re.compile(r"(?:sc|net)(?:\.exe)?\s+stop\s+eventlog|stop-service[^<]{0,40}\beventlog\b|taskkill[^<]{0,60}eventlog", I), ALL, "now", None),
    ("T1685.001", "after", re.compile(r"\\control\\minint|sc(?:\.exe)?\s+config\s+eventlog\s+start=\s*disabled|set-service[^<]{0,60}eventlog[^<]{0,60}disabled|\\services\\eventlog\b[^<]{0,40}\bstart\b", I), ALL, "restart", None),
    # stopping netprofm (a service that depends on EventLog) destroys nothing by itself: it only lets EventLog be
    # stopped later, and that later stop is matched by the immediate EventLog rule above
    ("T1685.001", "after", re.compile(r"processcreationincludecmdline_enabled[^<]{0,60}?(?:/d\s+0\b|-value\s+0\b)", I), ["security"], "now", ["cmd_len_mean"]),
    ("T1685.001", "after", re.compile(r"enablescriptblocklogging[^<]{0,60}?(?:\b0\b|false)|scriptblocklogging[^<]{0,80}?(?:-value\s+0|/d\s+0)", I), ["powershell"], "now", None),
    ("T1685", "after", re.compile(r"sysmon(?:64)?(?:\.exe)?[\"']?\s+-u\b|fltmc(?:\.exe)?\s+(?:unload|detach)\s+sysmondrv|sc(?:\.exe)?\s+(?:stop|delete|config)\s+sysmon", I), ["sysmon"], "now", None),
    ("T1685", "after", re.compile(r"logman(?:\.exe)?\s+(?:stop|delete|update)\s+(?:trace\s+)?[\"']?([^\s\"'<]+)", I), "name", "now", None),
    ("T1690", "after", re.compile(r"historysavestyle\s+savenothing|remove-item[^<]{0,80}(?:historysavepath|consolehost_history)", I), [], "now", None),
]
CMD_EVENTS = {("sysmon", 1), ("security", 4688), ("powershell", 4103), ("powershell", 4104), ("powershell", 800),
              ("sysmon", 12), ("sysmon", 13), ("sysmon", 14)}
# clearing and audit-policy events; a marker counts only with the right content (Sysmon 4 must report the service
# stopped; 4719 must remove auditing: %%8448 success removed, %%8450 failure removed). Sysmon 16 is not proof.
MARKER_EVENTS = {("security", 1102): ("T1685.005", "before", ["security"]), ("system", 104): ("T1685.005", "before", ["system"]),
                 ("security", 4719): ("T1685.001", "after", ["security"]), ("sysmon", 4): ("T1685", "after", ["sysmon"])}
MARKER_NEEDS = {("sysmon", 4): re.compile(r"stopped", I), ("security", 4719): re.compile(r"%%8448|%%8450|removed", I)}
BOOT_EVENTS = {("system", 6005), ("system", 6009), ("system", 12), ("security", 4608)}


def affected(kind, m, text):
    """Channels destroyed by a matched command."""
    if isinstance(kind, list):
        return kind
    if kind == "clear-eventlog":
        body = m.group(0).lower()
        if "$_" in body or "-list" in text.lower() or "foreach" in body:
            return ["security", "system", "powershell"]           # Get-EventLog -List: classic logs only, not Sysmon
        return sorted({c for c in (channel_of(x.strip(" '\"")) for x in re.split(r"[,\s]+(?:-logname\s+)?", body)) if c})
    name = (m.group(1) or "").strip(" '\"")
    if name.startswith(("$", "%")) or name == "":
        return ALL                                               # a loop over every log
    if "eventlog-security" in name.lower():
        return ["security"]
    c = channel_of(name)
    return [c] if c else []


def scan(events):
    """One pass over (time, channel, event_id, fields, raw_text): event times per channel, proofs, restarts and
    clearing events (1102, 104)."""
    times, proofs, boots, clears = defaultdict(list), [], [], []
    for t, ch, eid, _, text in events:
        if ch not in CHANNELS:
            continue
        times[ch].append(t)
        if (ch, eid) in BOOT_EVENTS:
            boots.append(t)
        if (ch, eid) in (("security", 1102), ("system", 104)):
            clears.append(t)
        if (ch, eid) in MARKER_EVENTS and ((ch, eid) not in MARKER_NEEDS or MARKER_NEEDS[(ch, eid)].search(text)):
            tech, side, aff = MARKER_EVENTS[(ch, eid)]
            proofs.append((t, tech, side, aff, f"event {ch}:{eid}", "now", None))
        if (ch, eid) in CMD_EVENTS:
            for tech, side, rx, kind, effect, cells in RULES:
                m = rx.search(text)
                if m:
                    proofs.append((t, tech, side, affected(kind, m, text), f"command in {ch}:{eid}: {m.group(0)[:60]}", effect, cells))
    return times, proofs, sorted(boots), sorted(clears)


def plans(times, proofs, boots, clears=()):
    """Replay plans (earliest proof per technique and channel) and a reason line for every proof. Each plan states
    how far the forwarded copy confirms the action: a clearing is 'confirmed' when a clearing event (1102 or 104)
    follows within 10 min; a switch-off is 'anchored' when the channel kept logging within 5 min of the action (the
    action is real and timed, but the loss is counterfactual: had it worked, these events would be missing)."""
    best = {}
    for t, tech, side, aff, how, effect, cells in sorted(proofs, key=lambda p: p[0]):
        if effect == "restart":
            after = [b for b in boots if b > t]
            if not after:
                for ch in aff:
                    best.setdefault((tech, ch), (None, side, how + " (takes effect after a restart; none recorded)", cells))
                continue
            t, how = after[0], how + " (cut at the first recorded restart)"
        for ch in aff:
            if (tech, ch) not in best or best[(tech, ch)][0] is None:
                best[(tech, ch)] = (t, side, how, cells)
    out, reasons = [], []
    for (tech, ch), (t, side, how, cells) in sorted(best.items()):
        ts = times.get(ch, [])
        lost = 0 if t is None else sum(1 for x in ts if (x < t if side == "before" else x > t))
        ok = lost > 0
        reasons.append(f"{tech}/{ch}: {'replayable' if ok else 'not replayable'} ({lost} events on the destroyed side; {how})")
        if ok:
            if side == "before":
                status = "confirmed" if any(t <= c <= t + 600 for c in clears) else "unconfirmed (no clearing event)"
            else:
                nxt = min((x for x in ts if x > t), default=None)
                status = "anchored (logging continued)" if nxt is not None and nxt - t < 300 else "gap after the action"
            out.append({"technique": tech, "channel": ch, "side": side, "t_cut": t, "cut_window": int(t // WINDOW_S),
                        "events_destroyed": lost, "proof": how, "cells": cells, "status": status})
    return out, reasons
