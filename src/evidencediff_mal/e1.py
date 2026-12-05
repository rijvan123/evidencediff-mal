# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""E1 host telemetry: streaming parsers for Windows event logs (XML, classic text and JSON lines), channel taken
from each event, keyed pseudonymisation of user, host and IP fields, and aggregation into 30-s windows of
event counts and per-channel field statistics (S2 decisions)."""
import datetime as dt
import json
import math
import re
from collections import Counter, defaultdict

import numpy as np

WINDOW_S = 30
CHANNELS = ("sysmon", "security", "powershell", "system")
CH_CODE = {c: i for i, c in enumerate(CHANNELS)}
STAT_NAMES = {                       # per-channel field statistics; each belongs to exactly one channel
    "sysmon": ["n_images", "n_parent_child", "n_users", "n_dst_ips", "n_dst_ports", "cmd_len_mean", "cmd_len_max",
               "cmd_entropy_mean", "reg_autorun", "reg_other", "exec_files"],
    "security": ["n_users", "n_hosts", "n_new_processes", "cmd_len_mean", "remote_logons"],
    "powershell": ["script_len_mean", "script_len_max"],
    "system": ["n_services"],
}
STAT_COLS = [(ch, s) for ch in CHANNELS for s in STAT_NAMES[ch]]
MARKERS = {"security": [1102, 4719], "system": [104, 7036, 7040, 7045], "sysmon": [2, 4, 15, 16, 23, 26, 255],
           "powershell": [400, 403, 800, 4103, 4104]}       # always kept in the vocabulary
EXEC_EXT = (".exe", ".dll", ".ps1", ".bat", ".vbs", ".js", ".scr", ".cmd", ".hta")

RE_TIME = re.compile(r"SystemTime=['\"]([0-9T:\-\. ]+)Z?['\"]")
RE_EID = re.compile(r"<EventID[^>]*>(\d+)</EventID>")
RE_CHAN = re.compile(r"<Channel>([^<]*)</Channel>")
RE_COMP = re.compile(r"<Computer>([^<]*)</Computer>")
RE_DATA = re.compile(r"<Data Name=['\"]([^'\"]+)['\"]>([^<]*)</Data>")
RE_CLASSIC_T = re.compile(r"^(\d{2}/\d{2}/\d{4} \d{1,2}:\d{2}:\d{2} [AP]M)\s*$")


def channel_of(text, fallback=None):
    """Map a channel or log name to one of the four E1 channels (None for any other channel)."""
    t = (text or "").lower()
    if "sysmon" in t:
        return "sysmon"
    if "powershell" in t:
        return "powershell"
    if t.strip() == "security" or t.endswith("/security"):
        return "security"
    if t.strip() == "system":
        return "system"
    return fallback if not t else None


def _ts(s):
    s = s.strip().rstrip("Z").replace(" ", "T", 1) if "T" not in s else s.strip().rstrip("Z")
    if "." in s:
        a, b = s.split(".", 1)
        s = f"{a}.{b[:6]}"
    return dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc).timestamp()


SYSMON_KEYS = {"Image", "CommandLine", "ParentImage", "User", "DestinationIp", "DestinationPort", "TargetObject",
               "TargetFilename"}
CLASSIC_MAP = {"new process name": "NewProcessName", "process command line": "CommandLine", "logon type": "LogonType",
               "service name": "ServiceName"}


def _classic_fields(lines):
    """Fields of one classic-text event block, under the same names as the XML <Data> fields."""
    f, acct, script, hdr, in_script = {}, [], [], True, False
    for ln in lines:
        if hdr:
            if ln.startswith("Message="):
                hdr, ln = False, ln[8:]
            else:
                if "=" in ln:
                    k, v = ln.split("=", 1)
                    f["_" + k.strip()] = v.strip()
                continue
        s = ln.strip()
        if in_script:
            if s.startswith("ScriptBlock ID:"):
                in_script = False
            else:
                script.append(ln)
            continue
        if s.startswith("Creating Scriptblock text"):
            in_script = True
            continue
        if ":" in s:
            k, v = (x.strip() for x in s.split(":", 1))
            if k in SYSMON_KEYS:
                f.setdefault(k, v)
            elif k.lower() in CLASSIC_MAP:
                f.setdefault(CLASSIC_MAP[k.lower()], v)
            elif k.lower() == "account name":
                acct.append(v)
    if acct:
        f["SubjectUserName"] = acct[0]
    if len(acct) > 1:
        f["TargetUserName"] = acct[1]
    if script:
        f["ScriptBlockText"] = "".join(script).strip()
    f["Computer"] = f.get("_ComputerName", "")
    return f


def iter_raw(path, file_channel=None):
    """Yield (time, channel, event_id, fields, raw_text) from an XML, classic-text or JSON-lines Windows event log."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        yield from iter_lines(fh, file_channel)


def iter_lines(fh, file_channel=None):
    """Events from an iterable of text lines (a file or an archive member). XML events may span several lines
    (multi-line command lines and script blocks): they are buffered up to </Event>. Classic-text events run from one
    timestamp line to the next. JSON lines carry one event each."""
    if True:
        buf, block, t_cls = "", None, None

        def classic():
            f = _classic_fields(block)
            ch = channel_of(f.get("_LogName", ""), file_channel) or file_channel
            if ch is not None and f.get("_EventCode", "").strip().isdigit():
                return t_cls, ch, int(f["_EventCode"]), f, "".join(block)
            return None

        for line in fh:
            if buf or "<Event" in line:                                         # XML
                buf += line
                if "</Event>" not in buf:
                    if len(buf) > 8_000_000:                                      # broken file: drop the fragment
                        buf = ""
                    continue
                parts = buf.split("</Event>")
                buf = parts.pop()
                buf = buf if buf.strip() else ""
                for chunk in parts:
                    t, e = RE_TIME.search(chunk), RE_EID.search(chunk)
                    if not (t and e):
                        continue
                    c = RE_CHAN.search(chunk)
                    ch = channel_of(c.group(1) if c else "", file_channel)
                    if ch is None:
                        continue
                    f = dict(RE_DATA.findall(chunk))
                    comp = RE_COMP.search(chunk)
                    if comp:
                        f["Computer"] = comp.group(1)
                    try:
                        yield _ts(t.group(1)), ch, int(e.group(1)), f, chunk
                    except ValueError:
                        continue
                continue
            s = line.strip()
            if s.startswith("{") and s.endswith("}"):                              # JSON lines (D3)
                try:
                    j = json.loads(s)
                except ValueError:
                    continue
                ch = channel_of(str(j.get("Channel") or j.get("channel") or j.get("SourceName") or ""), file_channel)
                tm = j.get("@timestamp") or j.get("TimeCreated") or j.get("EventTime") or j.get("UtcTime")
                eid = j.get("EventID") or j.get("event_id")
                if ch is None or tm is None or eid is None:
                    continue
                f = {k: str(v) for k, v in j.items() if isinstance(v, (str, int))}
                f.setdefault("Computer", f.get("Hostname", ""))
                try:
                    yield _ts(str(tm)), ch, int(eid), f, " ".join(f.values())
                except ValueError:
                    continue
                continue
            m = RE_CLASSIC_T.match(s)                                              # classic text blocks
            if m:
                if block is not None and (ev := classic()):
                    yield ev
                t_cls = dt.datetime.strptime(m.group(1), "%m/%d/%Y %I:%M:%S %p").replace(tzinfo=dt.timezone.utc).timestamp()
                block = []
                continue
            if block is not None:
                block.append(line)
        if block is not None and (ev := classic()):
            yield ev


def iter_events(path, file_channel=None):
    """Yield (time, channel, event_id, fields) for every event of a Windows event log (see iter_raw)."""
    for t, ch, eid, f, _ in iter_raw(path, file_channel):
        yield t, ch, eid, f


def _entropy(s):
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


class _Win:
    __slots__ = ("counts", "sets", "nums")

    def __init__(self):
        self.counts, self.sets, self.nums = Counter(), defaultdict(set), defaultdict(list)


def aggregate(events, pseud):
    """Aggregate events into non-empty 30-s windows: sparse (channel, event ID) counts and per-channel statistics.
    User, host and IP values are pseudonymised before they are counted; no raw identifier is stored."""
    wins = defaultdict(_Win)
    n_ev = Counter()
    for t, ch, eid, f in events:
        w = wins[int(t // WINDOW_S)]
        w.counts[(ch, eid)] += 1
        n_ev[ch] += 1
        if ch == "sysmon":
            img = f.get("Image")
            if img:
                w.sets["s_img"].add(img.lower())
                if f.get("ParentImage"):
                    w.sets["s_pc"].add((f["ParentImage"].lower(), img.lower()))
            if f.get("User"):
                w.sets["s_user"].add(pseud(f["User"]))
            if f.get("DestinationIp"):
                w.sets["s_ip"].add(pseud(f["DestinationIp"]))
            if f.get("DestinationPort"):
                w.sets["s_port"].add(f["DestinationPort"])
            cmd = f.get("CommandLine")
            if cmd:
                w.nums["s_cmd"].append(len(cmd))
                w.nums["s_ent"].append(_entropy(cmd))
            tob = (f.get("TargetObject") or "").lower()
            if tob:
                w.nums["s_reg_run" if "\\currentversion\\run" in tob else "s_reg_oth"].append(1)
            if (f.get("TargetFilename") or "").lower().endswith(EXEC_EXT):
                w.nums["s_exec"].append(1)
        elif ch == "security":
            for k in ("SubjectUserName", "TargetUserName"):
                if f.get(k) and f[k] != "-":
                    w.sets["c_user"].add(pseud(f[k]))
            if f.get("Computer"):
                w.sets["c_host"].add(pseud(f["Computer"]))
            if f.get("NewProcessName"):
                w.sets["c_np"].add(f["NewProcessName"].lower())
            if f.get("CommandLine"):
                w.nums["c_cmd"].append(len(f["CommandLine"]))
            if f.get("LogonType") in ("3", "10"):
                w.nums["c_remote"].append(1)
        elif ch == "powershell":
            if f.get("ScriptBlockText"):
                w.nums["p_len"].append(len(f["ScriptBlockText"]))
        elif ch == "system":
            if f.get("ServiceName"):
                w.sets["y_svc"].add(f["ServiceName"].lower())
    keys = sorted(wins)
    stats = np.zeros((len(keys), len(STAT_COLS)), dtype=np.float32)
    sp_w, sp_c, sp_e, sp_n = [], [], [], []
    for i, k in enumerate(keys):
        w = wins[k]
        mean = lambda a: float(np.mean(a)) if a else 0.0
        mx = lambda a: float(np.max(a)) if a else 0.0
        stats[i] = [len(w.sets["s_img"]), len(w.sets["s_pc"]), len(w.sets["s_user"]), len(w.sets["s_ip"]),
                    len(w.sets["s_port"]), mean(w.nums["s_cmd"]), mx(w.nums["s_cmd"]), mean(w.nums["s_ent"]),
                    len(w.nums["s_reg_run"]), len(w.nums["s_reg_oth"]), len(w.nums["s_exec"]),
                    len(w.sets["c_user"]), len(w.sets["c_host"]), len(w.sets["c_np"]), mean(w.nums["c_cmd"]),
                    len(w.nums["c_remote"]), mean(w.nums["p_len"]), mx(w.nums["p_len"]), len(w.sets["y_svc"])]
        for (ch, eid), n in w.counts.items():
            sp_w.append(i)
            sp_c.append(CH_CODE[ch])
            sp_e.append(eid)
            sp_n.append(n)
    return {"win": np.array(keys, dtype=np.int64), "stats": stats,
            "sp_w": np.array(sp_w, dtype=np.int32), "sp_c": np.array(sp_c, dtype=np.int8),
            "sp_e": np.array(sp_e, dtype=np.int32), "sp_n": np.array(sp_n, dtype=np.int32),
            "n_events": np.array([n_ev[c] for c in CHANNELS], dtype=np.int64)}


def build_vocab(sparse_iter, coverage=0.99, max_per_channel=24):
    """Per channel: the event IDs that cover `coverage` of training-period events (at most `max_per_channel`),
    plus the always-kept markers."""
    tot = defaultdict(Counter)
    for c_arr, e_arr, n_arr in sparse_iter:
        for c, e, n in zip(c_arr, e_arr, n_arr):
            tot[CHANNELS[c]][int(e)] += int(n)
    vocab = {}
    for ch in CHANNELS:
        keep, cum, total = [], 0, sum(tot[ch].values())
        for e, n in tot[ch].most_common():
            if (total and cum / total >= coverage) or len(keep) >= max_per_channel:
                break
            keep.append(e)
            cum += n
        vocab[ch] = sorted(set(keep) | set(MARKERS[ch]))
    return vocab


def feature_layout(vocab):
    """Column layout: for each channel, its event-ID counts, an 'other' bucket and its field statistics."""
    cols = []
    for ch in CHANNELS:
        cols += [(ch, "count", e) for e in vocab[ch]] + [(ch, "count", "other")]
        cols += [(ch, "stat", s) for s in STAT_NAMES[ch]]
    return cols


def to_matrix(rec, vocab):
    """Dense window x feature matrix (float32, log1p for counts and lengths) from an aggregated incident."""
    cols = feature_layout(vocab)
    index = {c: i for i, c in enumerate(cols)}
    X = np.zeros((len(rec["win"]), len(cols)), dtype=np.float32)
    for w, c, e, n in zip(rec["sp_w"], rec["sp_c"], rec["sp_e"], rec["sp_n"]):
        ch = CHANNELS[c]
        X[w, index.get((ch, "count", int(e)), index[(ch, "count", "other")])] += n
    for j, (ch, s) in enumerate(STAT_COLS):
        X[:, index[(ch, "stat", s)]] = rec["stats"][:, j]
    is_entropy = np.array([c[2] == "cmd_entropy_mean" for c in cols])
    X[:, ~is_entropy] = np.log1p(X[:, ~is_entropy])
    return X, cols
