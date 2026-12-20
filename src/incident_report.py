"""
incident_report.py -- per-log report in the "Cybersecurity (IT) Incident Report" layout.

build_incident_report_pdf(row, threshold) returns the PDF as bytes for ONE hybrid-ledger entry.
Fields the console can fill from the detection result are filled in; fields only a person can
know (supervisor notified, accounts disabled, data loss, signature...) are left blank for the analyst.
"""
import datetime
import io
import ipaddress
import re
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (Flowable, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

NAVY   = colors.HexColor("#001033")
ORANGE = colors.HexColor("#EB6E19")
FIELD  = colors.HexColor("#F2F2F2")
RULE   = colors.HexColor("#8A8A8A")
GREY   = colors.HexColor("#555555")

PAGE_W, PAGE_H = letter
MARGIN = 20 * mm
W = PAGE_W - 2 * MARGIN - 12                 # usable width (frame has 6 pt padding each side)

# ---------------------------------------------------------------- text helpers
def _clean(v):
    """Built-in PDF fonts cannot draw emoji: keep Latin-1 only."""
    s = "" if v is None else str(v)
    for a, b in (("\u2014", "-"), ("\u2013", "-"), ("\u2018", "'"), ("\u2019", "'"),
                 ("\u201c", '"'), ("\u201d", '"'), ("\u2026", "...")):
        s = s.replace(a, b)
    return "".join(ch for ch in s if ord(ch) < 256).strip()


def _esc(v):
    return escape(_clean(v))


# ---------------------------------------------------------------- styles
S = {
    "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=22, leading=26, textColor=NAVY),
    "conf":  ParagraphStyle("conf", fontName="Helvetica-Bold", fontSize=9.5, leading=12, alignment=TA_CENTER),
    "intro": ParagraphStyle("intro", fontName="Helvetica", fontSize=8.8, leading=12, textColor=colors.HexColor("#222222")),
    "band":  ParagraphStyle("band", fontName="Helvetica-Bold", fontSize=9.5, leading=12, alignment=TA_CENTER, textColor=colors.black),
    "label": ParagraphStyle("label", fontName="Helvetica-Bold", fontSize=8.3, leading=10.5, textColor=colors.HexColor("#111111")),
    "value": ParagraphStyle("value", fontName="Helvetica", fontSize=8.6, leading=11.2, textColor=colors.HexColor("#111111")),
    "mono":  ParagraphStyle("mono", fontName="Courier", fontSize=7.6, leading=10, textColor=colors.HexColor("#111111")),
    "yn":    ParagraphStyle("yn", fontName="Helvetica", fontSize=8.5, leading=10.5),
    "note":  ParagraphStyle("note", fontName="Helvetica-Oblique", fontSize=7.6, leading=9.6, textColor=GREY),
    "foot":  ParagraphStyle("foot", fontName="Helvetica-Oblique", fontSize=8.5, leading=11, alignment=TA_CENTER, textColor=GREY),
}


class Box(Flowable):
    """A small tick box (template uses an empty square; ticked boxes show a cross)."""
    def __init__(self, checked=False, size=8):
        super().__init__()
        self.checked, self.size = checked, size
        self.width = self.height = size

    def draw(self):
        c = self.canv
        c.setLineWidth(0.8)
        c.setStrokeColor(colors.HexColor("#222222"))
        c.rect(0, 0, self.size, self.size, stroke=1, fill=0)
        if self.checked:
            c.setLineWidth(1.4)
            c.line(1.5, 1.5, self.size - 1.5, self.size - 1.5)
            c.line(1.5, self.size - 1.5, self.size - 1.5, 1.5)


# ---------------------------------------------------------------- building blocks
def band(title, optional=False):
    txt = f"{title} <font name='Helvetica-Oblique' size='8'>(Optional)</font>" if optional else title
    t = Table([[Paragraph(txt, S["band"])]], colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), ORANGE),
                           ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    return t



def _padded(items, width, min_h):
    """Return the cell content plus a spacer so the box is at least min_h tall (Table has no min height)."""
    items = [i for i in items if i != ""]
    used = 6
    for p in items:
        used += p.wrap(width - 10, 10000)[1]
    return items + [Spacer(1, max(0, min_h - used))] if items or min_h else items

def field(label, value="", min_h=6 * mm, width=W, mono=False):
    """Bold label above a grey, underlined value box."""
    body = _padded([Paragraph(_esc(value), S["mono"] if mono else S["value"])] if value else [], width, min_h)
    box = Table([[body]], colWidths=[width])
    box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), FIELD),
                             ("LINEBELOW", (0, 0), (-1, -1), 0.6, RULE),
                             ("VALIGN", (0, 0), (-1, -1), "TOP"),
                             ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return [Paragraph(label, S["label"]), Spacer(1, 1.5), box, Spacer(1, 4)]


def para_field(label, paragraphs, min_h=14 * mm, width=W):
    """Like field(), but the value box holds several paragraphs (already escaped)."""
    body = _padded([Paragraph(p, S["value"]) for p in paragraphs], width, min_h)
    box = Table([[body]], colWidths=[width])
    box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), FIELD),
                             ("BOX", (0, 0), (-1, -1), 0.6, RULE),
                             ("VALIGN", (0, 0), (-1, -1), "TOP"),
                             ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return [Paragraph(label, S["label"]), Spacer(1, 1.5), box, Spacer(1, 4)]


def yes_no(label, answer=None, options=("Yes", "No"), note=None):
    """Question with tick boxes. answer = one of options, or None (left blank for the analyst)."""
    cells, widths = [], []
    for opt in options:
        cells += [Box(answer == opt), Paragraph(opt, S["yn"])]
        widths += [5 * mm, 22 * mm]
    row = Table([cells], colWidths=widths)
    row.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                             ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1)]))
    row.hAlign = "LEFT"
    out = [Paragraph(label, S["label"]), Spacer(1, 2), row]
    if note:
        out.append(Paragraph(note, S["note"]))
    out.append(Spacer(1, 4))
    return out


def two_cols(left, right, gap=6 * mm):
    """Two stacked field() groups side by side."""
    cw = (W - gap) / 2
    t = Table([[left, "", right]], colWidths=[cw, gap, cw])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                           ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    return t


def _fw():
    return (W - 6 * mm) / 2


# ---------------------------------------------------------------- analysis of the ledger row
def _classify(decision):
    d = decision.upper()
    if "ZERO-DAY" in d:
        return "zero"
    if "XGB" in d:
        return "xgb"
    if "ATTACK" in d:
        return "attack"
    return "benign"


def _origin(src_ip):
    """Suggest Internal / External / Unknown from the source address."""
    try:
        ip = ipaddress.ip_address(_clean(src_ip))
    except ValueError:
        return "Unknown"
    return "Internal" if (ip.is_private or ip.is_loopback or ip.is_link_local) else "External"



# ---------------------------------------------------------------- what each attack does / what a SOC analyst does about it
# Typical behaviour of each attack type (general knowledge, not measured from the flow itself).
# value = (name, how it compromises the system, effect on the service, SOC analyst actions, host that is impacted)
_WEBACT = ["Rate-limit or block the source {src} at the firewall or web application firewall.",
           "Enable HTTP request rate limiting and connection timeouts on the web server {dst}.",
           "Check the load, response time and logs of {dst} for degradation.",
           "Correlate with other flows from {src} in the ledger."]
ATTACKS = {
    "drdosldap": ("DrDoS_LDAP",
        "A reflection and amplification DDoS: the attacker sends small LDAP queries with the victim's address forged as the "
        "sender to open LDAP servers. The servers send much larger replies to the victim, flooding its bandwidth and "
        "bottlenecking the system.",
        "flooded with unrequested reflected replies; bandwidth is exhausted and the service becomes slow or unavailable",
        ["Block or rate-limit UDP 389 (LDAP) traffic from the internet at the perimeter firewall.",
         "Ask the ISP or upstream provider to filter the reflected traffic going to {dst}.",
         "Check that no internal LDAP server is exposed to the internet where it could be used as a reflector.",
         "Monitor bandwidth and service health of {dst} until traffic returns to normal."], "dst"),
    "drdos": ("DrDoS",
        "A reflection and amplification DDoS: the attacker sends small requests with the victim's address forged to public "
        "servers, which send much larger replies to the victim and flood its bandwidth.",
        "flooded with unrequested reflected replies; bandwidth is exhausted and the service becomes slow or unavailable",
        ["Block or rate-limit the reflected UDP traffic going to {dst} at the perimeter firewall.",
         "Ask the ISP or upstream provider to filter the reflected traffic.",
         "Check that no internal server is exposed to the internet where it could be used as a reflector.",
         "Monitor bandwidth and service health of {dst} until traffic returns to normal."], "dst"),
    "ddos": ("DDoS",
        "Many hosts flood the target with traffic at the same time and use up its bandwidth and processing capacity. The "
        "system becomes a bottleneck and legitimate users are denied service.",
        "bandwidth and capacity exhausted; the service becomes slow or unavailable to legitimate users",
        ["Enable rate limiting and DDoS protection (ISP or traffic-scrubbing service) for {dst}.",
         "Block the top source addresses, including {src}, and filter malformed traffic at the firewall.",
         "Scale up or fail over the targeted service if possible.",
         "Monitor bandwidth and availability of {dst} and keep the logs as evidence."], "dst"),
    "doshulk": ("DoS Hulk",
        "Floods the web server with a high volume of unique HTTP requests that cannot be served from cache, so its CPU and "
        "connections are exhausted and it responds slowly or stops responding.",
        "CPU and connections exhausted; the service responds slowly or stops responding", _WEBACT, "dst"),
    "goldeneye": ("DoS GoldenEye",
        "Sends HTTP requests with keep-alive and cache-bypass options to hold many connections open, using up the web "
        "server's connection capacity until it cannot accept real users.",
        "connection capacity used up; the service cannot accept new users", _WEBACT, "dst"),
    "slowloris": ("DoS slowloris",
        "Opens many connections and sends partial HTTP requests very slowly, keeping them open until the web server's "
        "connection pool is full and new users are refused.",
        "connection pool full; new users are refused",
        ["Set shorter header and request timeouts and limit connections per IP on the web server {dst}.",
         "Block the source {src} at the firewall.",
         "Place a reverse proxy or web application firewall in front of {dst}.",
         "Monitor the connection count and availability of {dst}."], "dst"),
    "slowhttptest": ("DoS Slowhttptest",
        "Runs slow-rate HTTP attacks (slow headers, slow request body or slow reading of replies) that keep connections busy "
        "until the web server stops accepting new ones.",
        "connections kept busy; the service stops accepting new ones",
        ["Set shorter header and request timeouts and limit connections per IP on the web server {dst}.",
         "Block the source {src} at the firewall.",
         "Place a reverse proxy or web application firewall in front of {dst}.",
         "Monitor the connection count and availability of {dst}."], "dst"),
    "portscan": ("PortScan",
        "Probes many ports on the target to discover open services and weaknesses. It does not damage the system itself, but "
        "it is reconnaissance that usually comes before an attack.",
        "open services are discovered and mapped; no direct damage",
        ["Block or rate-limit the source {src} at the firewall.",
         "Review which ports on {dst} are exposed and close those that are not needed.",
         "Watch {src} for follow-up exploit or login attempts.",
         "Check whether {src} is an internal host (possible compromise) or an external one."], "dst"),
    "ftppatator": ("FTP-Patator",
        "Repeatedly guesses FTP usernames and passwords (brute force). If a guess succeeds the attacker gets access to the "
        "FTP account and the files on the server.",
        "login service under password guessing; accounts and stored files at risk",
        ["Block the source {src} and enable account lockout or fail2ban on the FTP service of {dst}.",
         "Review the FTP logs for successful logins from {src} and reset the passwords of affected accounts.",
         "Disable anonymous and unused FTP accounts; consider SFTP with key authentication."], "dst"),
    "sshpatator": ("SSH-Patator",
        "Repeatedly guesses SSH usernames and passwords (brute force). If a guess succeeds the attacker gets remote login "
        "access to the host.",
        "login service under password guessing; accounts and the host at risk",
        ["Block the source {src} and enable account lockout or fail2ban on the SSH service of {dst}.",
         "Review the authentication logs on {dst} for successful logins from {src}; reset affected passwords and keys.",
         "Disable password login, use key-based authentication and restrict SSH to a VPN or known addresses."], "dst"),
    "webbruteforce": ("Web Attack - Brute Force",
        "Makes repeated login attempts against a web application to guess valid credentials. Success gives the attacker "
        "access to user or admin accounts.",
        "login page under password guessing; user and admin accounts at risk",
        ["Block the source {src} and add rate limiting, lockout or CAPTCHA to the login page on {dst}.",
         "Review the login logs for successful logins from {src}; force password resets for affected accounts.",
         "Enable multi-factor authentication for the application."], "dst"),
    "xss": ("Web Attack - XSS",
        "Injects a malicious script into a web page so that it runs in other users' browsers, allowing theft of session "
        "cookies or actions in the user's name.",
        "users of the application exposed to script injection and session theft",
        ["Block the source {src} and review the web application logs on {dst} for injected scripts.",
         "Remove any injected content; encode and validate user input and add a Content-Security-Policy.",
         "Invalidate the sessions of affected users."], "dst"),
    "sqlinjection": ("Web Attack - SQL Injection",
        "Inserts SQL commands into web form or URL inputs so that the database runs them, allowing data to be read, "
        "changed or deleted.",
        "database content at risk of being read, changed or deleted",
        ["Block the source {src} and turn on web application firewall rules for SQL injection.",
         "Review the web and database logs on {dst} for suspicious queries and data access.",
         "Use parameterised queries, check whether data was modified or exposed, and restore from backup if needed."], "dst"),
    "heartbleed": ("Heartbleed",
        "Exploits the OpenSSL Heartbleed flaw to read the memory of the server, which can leak private keys, passwords and "
        "session data.",
        "server memory (keys, passwords, session data) may be leaked",
        ["Patch OpenSSL on {dst} to a fixed version and restart the affected services.",
         "Revoke and reissue the TLS certificates and private keys; reset passwords and sessions.",
         "Block the source {src}."], "dst"),
    "infiltration": ("Infiltration",
        "The attacker gets a foothold inside the network (for example through a malicious file), then scans internal "
        "systems, moves between hosts and can steal data.",
        "host used as a foothold; internal systems and data are at risk",
        ["Isolate the affected internal host from the network.",
         "Scan the host for malware and check for movement from {src} to other internal systems.",
         "Reset the credentials used on the host and review data leaving the network."], "dst"),
    "bot": ("Bot",
        "The host is infected with bot malware and takes orders from an attacker's command-and-control server. It can be "
        "used to send spam, steal data or take part in attacks on others.",
        "host controlled by an attacker's server",
        ["Isolate the infected host {src} from the network.",
         "Block its command-and-control traffic at the firewall or DNS.",
         "Scan the host for malware, reimage it if needed and reset its credentials."], "src"),
}
# order matters: more specific names are tested first
_MATCH = [("drdosldap", "drdosldap"), ("drdos", "drdos"), ("bruteforce", "webbruteforce"), ("xss", "xss"),
          ("sqlinj", "sqlinjection"), ("hulk", "doshulk"), ("goldeneye", "goldeneye"), ("slowloris", "slowloris"),
          ("slowhttp", "slowhttptest"), ("ftppatator", "ftppatator"), ("sshpatator", "sshpatator"),
          ("portscan", "portscan"), ("heartbleed", "heartbleed"), ("infiltration", "infiltration"),
          ("ddos", "ddos"), ("bot", "bot")]

# service name from the destination port of the flow
PORT_SERVICES = {20: "FTP data", 21: "FTP", 22: "SSH", 23: "Telnet", 25: "SMTP mail", 53: "DNS", 80: "HTTP web service",
                 110: "POP3 mail", 123: "NTP", 135: "Windows RPC", 137: "NetBIOS", 139: "NetBIOS", 143: "IMAP mail",
                 161: "SNMP", 389: "LDAP", 443: "HTTPS web service", 445: "SMB file sharing", 465: "SMTPS mail",
                 514: "Syslog", 587: "SMTP mail", 636: "LDAPS", 993: "IMAPS mail", 995: "POP3S mail",
                 1433: "Microsoft SQL Server", 1521: "Oracle database", 3306: "MySQL database", 3389: "Remote Desktop (RDP)",
                 5432: "PostgreSQL database", 8080: "HTTP web service (alternate port)", 8443: "HTTPS web service (alternate port)"}


def _service(port):
    try:
        return PORT_SERVICES.get(int(port))
    except (TypeError, ValueError):
        return None


def _profile(label):
    """Return the ATTACKS entry for an attack label, or None."""
    k = re.sub(r"[^a-z0-9]", "", str(label).lower())
    for needle, key in _MATCH:
        if needle in k:
            return ATTACKS[key]
    return None


def _attack_name(xgb_pred, true_lbl, flagged):
    """Name of the attack for a flagged flow: XGBoost's class if it named one, else the dataset label."""
    if not flagged:
        return None, ""
    if xgb_pred.upper() not in ("BENIGN", "0", ""):
        return xgb_pred, ""
    if true_lbl.upper() not in ("BENIGN", "0", ""):
        return true_lbl, " (dataset label; XGBoost predicted BENIGN)"
    return None, ""


# ---------------------------------------------------------------- main entry
def build_incident_report_pdf(row, threshold):
    g = lambda k, d="": _clean(row.get(k, d))
    log_idx, src, dst, port = g("Log Index"), g("Source IP"), g("Destination IP"), g("Dst Port")
    port = re.sub(r"\.0+$", "", port)                      # 64743.0 -> 64743
    true_lbl, xgb_pred, dae_alert = g("True Label"), g("XGBoost Prediction"), g("DAE Alert")
    decision, nlp_text, sha = g("Hybrid Decision"), g("NLP Summary"), g("Hash")
    nlp_text = re.sub(r"(:\d+)\.0+\b", r"\1", nlp_text)    # same fix inside the stored sentence
    try:
        err = float(row.get("Reconstruction Error"))
    except Exception:
        err = None
    thr_txt = f"{float(threshold):.6f}"
    err_txt = f"{err:.6f}" if err is not None else "n/a"
    try:
        fd = float(row.get("Flow Duration"))
        fd_txt = f"{fd:,.0f} us ({fd / 1e6:,.3f} s)" if fd >= 0 else "not available (negative value in the source capture)"
    except Exception:
        fd_txt = "not recorded"

    kind = _classify(decision)
    flagged = kind != "benign"
    now = datetime.datetime.now()
    truth_is_attack = true_lbl.upper() not in ("BENIGN", "0", "")

    # ---- how it was discovered: the way the incident came to light, and why the alert was raised
    ae_txt = f"reconstruction error {err_txt}, threshold {thr_txt}"
    if kind == "zero":
        detected_by = (f"Monitoring system alert: the Hybrid NIDS raised a {decision} alert. The autoencoder flagged an anomaly "
                       f"({ae_txt}) while XGBoost predicted {xgb_pred}.")
    elif kind == "attack":
        detected_by = (f"Monitoring system alert: the Hybrid NIDS raised an {decision} alert. XGBoost predicted {xgb_pred} and the "
                       f"autoencoder also flagged an anomaly ({ae_txt}).")
    elif kind == "xgb":
        detected_by = (f"Monitoring system alert: the Hybrid NIDS raised a {decision} alert. XGBoost predicted {xgb_pred}; the "
                       f"autoencoder reported normal behaviour ({ae_txt}).")
    else:
        detected_by = (f"Routine monitoring, no alert raised: XGBoost predicted {xgb_pred} and the autoencoder reported "
                       f"normal behaviour ({ae_txt}).")
    detected_by += f" Actual (dataset) label: {true_lbl}."

    # ---- detailed description (narrative + reasoning + ground-truth note)
    if kind == "zero":
        reasoning = (f"XGBoost classified this flow as {_esc(xgb_pred)}, so no known attack signature matched, but the "
                     f"autoencoder (trained only on benign traffic) reconstructed it poorly. The flow behaves unlike normal "
                     f"traffic without resembling any known attack class, which is the pattern expected of a zero-day or "
                     f"previously unseen attack.")
    elif kind == "attack":
        reasoning = (f"XGBoost classified this flow as {_esc(xgb_pred)} and the autoencoder independently flagged it as "
                     f"anomalous. Agreement between the supervised and unsupervised detectors gives this entry the highest "
                     f"confidence of the four hybrid outcomes.")
    elif kind == "xgb":
        reasoning = (f"XGBoost classified this flow as {_esc(xgb_pred)}, but its reconstruction error stayed below the "
                     f"threshold. It matches a known attack signature while looking statistically normal, so it is reported "
                     f"on the strength of the supervised model alone.")
    else:
        reasoning = (f"XGBoost classified this flow as {_esc(xgb_pred)} and the autoencoder reconstructed it within normal "
                     f"limits. Neither detector raised an alert.")
    if truth_is_attack and flagged:
        truth = f"The dataset labels this flow {_esc(true_lbl)}, so the alert is a correct detection."
    elif (not truth_is_attack) and flagged:
        truth = "The dataset labels this flow BENIGN, so this alert is a false-positive candidate."
    elif truth_is_attack and not flagged:
        truth = f"The dataset labels this flow {_esc(true_lbl)}, but the hybrid system did not flag it (missed detection)."
    else:
        truth = "The dataset labels this flow BENIGN, so passing it as benign is correct."
    flow_line = (f"<b>Flow:</b> {_esc(src)} to {_esc(dst)}:{_esc(port)} &nbsp;|&nbsp; <b>Flow duration:</b> {_esc(fd_txt)} "
                 f"&nbsp;|&nbsp; <b>Log entry:</b> #{_esc(log_idx)}")
    description = [_esc(nlp_text) if nlp_text else "No NLP summary was generated for this entry.",
                   flow_line, reasoning, truth]

    # ---- attack-specific fields, built from the flow and the attack type
    atk, atk_src = _attack_name(xgb_pred, true_lbl, flagged)
    prof = _profile(atk) if atk else None
    ctx = dict(src=_esc(src), dst=_esc(dst), port=_esc(port))
    svc = _service(port)

    def impacted(host_side, effect):
        if host_side == "src":
            first = f"<b>Impacted system:</b> host {ctx['src']} (source of the flow)"
        else:
            name = f"{svc} (port {ctx['port']})" if svc else f"service on port {ctx['port']}"
            first = f"<b>Impacted service:</b> {name} on host {ctx['dst']}"
        return [first, f"<b>Affected by {_esc(atk) if atk else 'this activity'}:</b> {effect}"]

    if prof:
        cause_txt = f"Network intrusion: {atk}"
        compromise = [f"<b>{_esc(atk)}:</b> {_esc(prof[1])}"]
        affected = impacted(prof[4], prof[2])
        sock = [f"<b>SOC analyst actions for {_esc(atk)}:</b>"] + [f"&bull; {a_.format(**ctx)}" for a_ in prof[3]]
    elif atk:                                   # an attack name we have no description for
        cause_txt = f"Network intrusion: {atk}"
        compromise = [f"<b>{_esc(atk)}:</b> no description is stored for this attack type."]
        affected = impacted("dst", "not known for this attack type")
        sock = [f"<b>SOC analyst actions for {_esc(atk)}:</b>",
                f"&bull; Block or rate-limit the source {ctx['src']} at the firewall and monitor {ctx['dst']}.",
                "&bull; Review the logs of the destination service and correlate with other flows from the same source."]
    elif flagged:                               # flagged, but no attack name from either source
        cause_txt = "Network intrusion: unclassified anomaly (possible zero-day); the dataset labels this flow BENIGN, so it may be a false alarm."
        compromise = ["The flow behaves unlike normal traffic, but its effect on the system is not known until it is investigated."]
        affected = impacted("dst", "not known until the flow is investigated")
        sock = ["<b>SOC analyst actions for an unclassified anomaly:</b>",
                f"&bull; Monitor the source {ctx['src']} and inspect captures of the flow to {ctx['dst']}.",
                "&bull; Check related flows from the same source for the same behaviour."]
    else:
        cause_txt, compromise, affected = "", [], []
        sock = ["No action required. The entry is retained in the ledger for audit purposes."]
    if kind == "zero":
        # A zero-day is by definition not known: nothing about the attack itself may be named or described,
        # even if the dataset happens to carry a label for the flow.
        cause_txt = "Network intrusion: unclassified (zero-day)"
        compromise = ["Description unavailable for zero-day attacks."]
        affected = affected[:1] + ["<b>Affected by:</b> Description unavailable for zero-day attacks."]
        sock = ["<b>SOC analyst actions for a zero-day (unclassified) attack:</b>",
                f"&bull; Isolate or closely monitor the source host {ctx['src']} while the flow is reviewed.",
                "&bull; Inspect captures and related flows from the same source for the same behaviour.",
                "&bull; Open the Explainable AI tab and generate the zero-day proof for this log index.",
                "&bull; If confirmed malicious, add an indicator to the blocklist and retain this record as evidence."]
    contain = sock

    # ================================================================ page content
    cw = _fw()
    s = []
    s += [Paragraph("Cybersecurity (IT) Incident Report", S["title"]), Spacer(1, 5),
          Paragraph("&#8212;&#8212;&#8212;&#8212;&#8212;&#8212;&#8212;&#8212;&#8212;&#8212; Confidential &#8212; "
                    "<i>For Internal Use Only</i> &#8212;&#8212;&#8212;&#8212;&#8212;&#8212;&#8212;&#8212;&#8212;&#8212;", S["conf"]),
          Spacer(1, 5),
          Paragraph("This report was generated automatically by the Cyber Intrusion Detection Console from one entry of the "
                    "Hybrid NIDS detection ledger. Only the detection details are filled in; every other field, including the "
                    "contact person and all Yes/No options, is left blank for the person completing the report. "
                    "Verify against the source logs before acting.", S["intro"]),
          Spacer(1, 5)]

    dr = Table([[Paragraph("<b>Date of Report:</b>", S["value"]),
                 Paragraph(now.strftime("%Y-%m-%d"), S["value"])]], colWidths=[28 * mm, 40 * mm], hAlign="CENTER")
    dr.setStyle(TableStyle([("LINEBELOW", (1, 0), (1, 0), 0.8, colors.black), ("LEFTPADDING", (0, 0), (-1, -1), 2)]))
    s += [dr, Spacer(1, 6)]

    # ---- Contact Person
    s += [band("Contact Person"), Spacer(1, 4)]
    left = field("Full name", "", width=cw) \
         + field("Department / team", "", width=cw) \
         + field("Phone number", "", width=cw)
    right = field("Job title / role", "", width=cw) \
          + field("Email address", "", width=cw)
    s += [two_cols(left, right), Spacer(1, 4)]

    # ---- The Incident
    s += [band("The Incident"), Spacer(1, 4)]
    s += field("Date and time discovered:", now.strftime("%Y-%m-%d %H:%M:%S"))
    s += para_field("How was the incident detected? (E.g., user report, monitoring system alert)", [_esc(detected_by)], 12 * mm)
    s += para_field("Detailed description of the incident (include what occurred, where, and how):", description, 20 * mm)
    s += yes_no("Was the incident ongoing at the time of report?")
    # Yes is ticked whenever the box below describes something (every flagged row); blank for benign rows
    s += yes_no("Have any files, accounts, or systems been compromised?", "Yes" if compromise else None)
    s += para_field("If yes, please describe:", compromise, 12 * mm)

    # ---- Containment Measures
    s += [KeepTogether([band("Containment Measures"), Spacer(1, 4)]
                       + para_field("What immediate actions were taken to contain the threat? (E.g., system shutdown, network isolation)",
                                    contain, 26 * mm)
                       + yes_no("Were any user accounts disabled, firewalls updated, or services suspended?")
                       + para_field("If yes, provide details:", [], 14 * mm))]

    # ---- Impacted Services
    s += [Spacer(1, 4), band("Impacted Services Measures"), Spacer(1, 4)]
    s += para_field("List any systems, devices, or applications affected by the incident:", affected, 18 * mm)
    s += field("Estimated number of affected users, if applicable:", "")
    s += yes_no("Was there any known data loss or exposure?")
    s += para_field("If yes, describe the type of data (e.g., personal info, credentials, financial):", [], 12 * mm)

    # ---- Preliminary Analysis
    s += [Spacer(1, 4), band("Preliminary Analysis", optional=True), Spacer(1, 4)]
    s += field("Suspected cause or entry point (e.g., phishing email, unpatched software):", cause_txt, min_h=10 * mm)
    s += yes_no("Was the threat internal, external, or unknown?", None, ("Internal", "External", "Unknown"))
    s += field("Record integrity (SHA-256 signature of this log entry):",
               sha if sha else "No hash is recorded for this entry in the ledger (benign entries are not hashed).",
               mono=bool(sha), min_h=7 * mm)

    # ---- Submitted by
    s += [Spacer(1, 6), Paragraph("Submitted by:", S["label"]), Spacer(1, 16)]
    sig = Table([["", "", "", "", ""], [Paragraph("Name", S["label"]), "", Paragraph("Signature", S["label"]), "",
                                       Paragraph("Date submitted", S["label"])]],
                colWidths=[W * 0.34, W * 0.04, W * 0.34, W * 0.04, W * 0.24])
    sig.setStyle(TableStyle([("LINEBELOW", (0, 0), (0, 0), 0.8, colors.black),
                             ("LINEBELOW", (2, 0), (2, 0), 0.8, colors.black),
                             ("LINEBELOW", (4, 0), (4, 0), 0.8, colors.black),
                             ("LEFTPADDING", (0, 0), (-1, -1), 2), ("TOPPADDING", (0, 1), (-1, 1), 3)]))
    s += [sig, Spacer(1, 22),
          Paragraph("Generated by the Cyber Intrusion Detection Console from the Hybrid NIDS detection ledger.", S["foot"])]

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, leftMargin=MARGIN, rightMargin=MARGIN,
                            topMargin=12 * mm, bottomMargin=12 * mm,
                            title=f"Cybersecurity Incident Report - Log {log_idx}",
                            author="Cyber Intrusion Detection Console")
    doc.build(s)
    return buf.getvalue()