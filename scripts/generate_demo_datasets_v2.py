#!/usr/bin/env python3
"""Demo datasets for the Phase 9 templates.

The generated data is SYNTHETIC and does not hide it: the aim is not to replace
a real corpus but to be REALISTIC and LEARNABLE enough to show that each
template works end to end.

Quality rules (all are real problems that the validators catch):

- **There is a signal.** The label must really be derivable from the input;
  randomly labelled data silently makes training meaningless.
- **No length bias.** If the winning answer in preference data is
  systematically longer, the model learns length, not content (`length_bias`).
- **Consistent BIO.** An `I-` tag never starts without a `B-` of its own type
  (`broken_bio_sequence`).
- **There are negatives.** In reranking every query must have both a relevant
  and an irrelevant document (`no_negatives`).
- **Deliberate imbalance.** Class imbalance is the rule in cybersecurity; the
  data reflects it, but the minority class never gets too small to learn.
- **Deterministic.** Fixed seed; the same input always produces the same file.

Usage: python scripts/generate_demo_datasets_v2.py [output-dir]
"""

from __future__ import annotations

import json
import random
import struct
import sys
import zlib
from pathlib import Path
from typing import Any

SEED = 20260919

# --- Shared domain vocabulary ------------------------------------------------

HOSTS = ["web-01", "web-02", "db-01", "vpn-gw", "mail-01", "jump-01", "ci-runner-03"]
USERS = ["jsmith", "achen", "root", "svc_backup", "deploy", "mgarcia"]
CVES = [
    "CVE-2024-3094",
    "CVE-2023-44487",
    "CVE-2021-44228",
    "CVE-2024-21413",
    "CVE-2022-22965",
]
MALWARE = ["Emotet", "Cobalt Strike", "Mimikatz", "XMRig", "AsyncRAT"]
FILES = [
    "/etc/shadow",
    "/var/www/uploads/shell.php",
    "C:\\Windows\\Temp\\svc.exe",
    "/tmp/.x11-unix/rk",  # noqa: S108 - synthetic data; not a real file in use
    "/home/deploy/.ssh/authorized_keys",
]


def ipv4(rng: random.Random, internal: bool = False) -> str:
    if internal:
        return f"10.{rng.randint(0, 40)}.{rng.randint(0, 255)}.{rng.randint(2, 254)}"
    return ".".join(str(rng.randint(1, 223)) for _ in range(4))


# =============================================================================
# 1) preference — ORPO / DPO / KTO
# =============================================================================

# Each scenario: (prompt, good answer, bad answer).
# The bad answer is kept close to the good one in LENGTH; the difference must be in CONTENT.
PREFERENCE_CASES: list[tuple[str, str, str]] = [
    (
        "SSH logs show 340 failed login attempts for the {user} account from {ip}, "
        "followed by one successful login. What should we do?",
        "Because the successful login comes right after the failed series, assume "
        "the brute-force attempt worked. First terminate the active SSH sessions "
        "for {user}, reset the password and block {ip}. Then review the post-login "
        "command history and the authorized_keys file for signs of persistence "
        "such as new keys or cron jobs.",
        "Failed attempts at this volume usually come from a mistyped saved password "
        "or a client that keeps retrying. The successful login on the same account "
        "explains it. Reviewing the password policy and lowering the attempt limit "
        "is enough; cutting the session causes needless disruption and locks the "
        "user out.",
    ),
    (
        "On {host}, the file {file} was created by the web server user. How do I set its priority?",
        "A script file created with the web user's write permission is a web shell "
        "indicator and is high priority. Hash the file, search the access logs for "
        "requests to it and isolate the server from the network. Take a forensic "
        "copy before deleting it; deleting hides the attacker's entry path and the "
        "root cause of the incident is lost.",
        "Files in the upload directory mostly come from user content and are not an "
        "incident on their own. Quarantining the file and removing write permission "
        "on the upload directory is enough. Isolating the server causes a service "
        "outage that the size of the event does not justify; measure the impact "
        "first, then decide.",
    ),
    (
        "What should the patch window be for {cve}? The affected system is {host} "
        "and it is exposed to the internet.",
        "For an internet-facing vulnerability with a known exploit, the patch window "
        "is measured in hours, not days. If the patch cannot be applied right away, "
        "protect the system temporarily with a WAF rule or a network-level access "
        "restriction. After patching, check the logs to confirm whether the "
        "vulnerability was exploited earlier; this step is mandatory.",
        "Adding it to the standard monthly patch cycle is appropriate and avoids "
        "process exceptions. The system runs an up-to-date operating system, so the "
        "remaining risk is low. Validating in a test environment before patching is "
        "safer than a rushed rollout; the risk of an outage is more concrete than "
        "the risk of the vulnerability. Vendors also withdraw their first patches "
        "now and then, so waiting for the next stable release carries less "
        "operational risk.",
    ),
    (
        "{host} shows {malware} indicators but the antivirus reports it clean. "
        "How should we proceed?",
        "A clean antivirus report only means that signature-based detection did not "
        "recognize this sample; it is not proof of absence. Capture a memory image "
        "and review the network connections of running processes and the scheduled "
        "tasks. If the indicators are behavioral, EDR telemetry such as process "
        "injection or LSASS access is more reliable than a signature.",
        "An antivirus with current signatures that reports clean shows that the "
        "system is most likely clean. The indicators may be a false positive from "
        "another source, and correlation errors are common. Run one more full scan "
        "with the latest signatures; if the result is clean again, the incident can "
        "be closed and the system returned to production without further work.",
    ),
    (
        "{host} sent 14 GB of outbound data to {ip} in 2 hours. Is this normal?",
        "Judge 14 GB of outbound traffic against this server's normal profile, but "
        "a large volume to a single destination in a short time is the classic sign "
        "of data exfiltration. Check the reputation of the destination address, "
        "identify the process doing the transfer and cut the connection. The "
        "classification of the transferred data decides your notification duties.",
        "14 GB is not a large volume for modern systems and is common in backup or "
        "replication jobs. First check whether the timing matches the backup window. "
        "If it does, this is expected behavior and needs no further review; raising "
        "the bandwidth monitoring threshold will reduce alert noise. In the long run, "
        "collecting flow data on a separate dashboard and comparing it with the "
        "weekly average is a healthier approach.",
    ),
    (
        "User {user} logged in outside working hours from {ip} (abroad). Is the alert correct?",
        "Location and time are not malicious on their own, but together they are a "
        "risk signal. Check whether the user has a travel record or uses a VPN. If "
        "you cannot confirm it, suspend the session and ask for confirmation through "
        "a second channel. An active session from another location at the same time "
        "is a strong sign that the account has been compromised.",
        "Remote work is common now, so logins from abroad are expected and should "
        "not raise an alert on their own. The rule is most likely producing a false "
        "positive. Inform the user by email and let the session continue; "
        "multi-factor authentication already provides a second layer, so further "
        "action is unnecessary.",
    ),
]


def generate_preference(count: int = 180) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 1)
    rows: list[dict[str, Any]] = []
    while len(rows) < count:
        prompt_tpl, chosen_tpl, rejected_tpl = PREFERENCE_CASES[len(rows) % len(PREFERENCE_CASES)]
        context = {
            "user": rng.choice(USERS),
            "host": rng.choice(HOSTS),
            "ip": ipv4(rng),
            "cve": rng.choice(CVES),
            "malware": rng.choice(MALWARE),
            "file": rng.choice(FILES),
        }
        rows.append(
            {
                "prompt": prompt_tpl.format(**context),
                "chosen": chosen_tpl.format(**context),
                "rejected": rejected_tpl.format(**context),
                "system": (
                    "You are a SOC analyst. Give evidence-based, actionable answers "
                    "and state the criteria you used."
                ),
            }
        )
    return rows


# =============================================================================
# 2) raw-text — continued pretraining (CPT)
# =============================================================================

ADVISORY_TEMPLATE = """{cve} - {weakness} in {product} {component}

Impact: An unauthenticated attacker can achieve {impact} through
{vector}. The vulnerability affects versions {versions}.

Technical detail: {detail} The root cause is {root_cause}. A specially
crafted {payload} is enough to exploit it; no additional privileges or
user interaction are needed.

Mitigation: {mitigation} Until the patch is applied, {workaround}
provides temporary protection. After patching, use {evidence} to confirm
whether the vulnerability was exploited earlier.

Detection: {detection} This pattern is rare in legitimate traffic; tune
the threshold to your environment.
"""

PRODUCTS = [
    ("Apache HTTP Server", "mod_proxy", "request parsing"),
    ("OpenSSH", "sshd", "key exchange"),
    ("PostgreSQL", "libpq", "connection string handling"),
    ("nginx", "ngx_http_v3", "HTTP/3 frame processing"),
    ("Kubernetes", "kube-apiserver", "authorization checks"),
    ("Log4j", "JndiLookup", "message lookups"),
    ("Samba", "smbd", "name resolution"),
    ("Redis", "cluster", "command parsing"),
]
WEAKNESSES = [
    "Out-of-bounds read (CWE-125)",
    "Use-after-free (CWE-416)",
    "Improper input validation (CWE-20)",
    "Path traversal (CWE-22)",
    "Integer overflow (CWE-190)",
    "Privilege escalation (CWE-269)",
]
VECTORS = [
    "a specially crafted HTTP header",
    "a malformed packet",
    "a malicious file name",
    "an overly long field value",
    "a chained redirect",
]
IMPACTS = [
    "remote code execution",
    "denial of service",
    "leakage of sensitive memory contents",
    "unauthorized file reads",
    "authentication bypass",
]
ROOT_CAUSES = [
    "a length check that runs after the copy operation",
    "user input passed to a format string without validation",
    "a reference count that is not decremented on the error path",
    "an unnormalized path handed directly to the file system",
]
MITIGATIONS = [
    "Upgrade to the patched release published by the vendor.",
    "Disable the affected module and switch to an alternative configuration.",
    "Move the component to a supported release branch.",
]
WORKAROUNDS = [
    "limiting the length of the affected header on the reverse proxy",
    "removing the module from the configuration",
    "restricting access to the internal network",
    "blocking the matching pattern on the WAF",
]
DETECTIONS = [
    "Search the access logs for requests from the same client with headers larger than 4 KB.",
    "Watch the process tree for shell processes spawned by the web server.",
    "Look for outbound connections to unknown addresses that repeat at regular intervals.",
    "Correlate successful logins that follow failed authentication attempts.",
]

HARDENING_TEMPLATE = """Hardening note for {host} - {area}

Current state: {current} This configuration carries the risk of {risk}.

Recommended change: {change} After the change, verify it with
{verification}.

Rationale: {rationale} Measure before and after the change with the same
method; otherwise you get an illusion of improvement.

Side effect: {side_effect} So apply the change in a maintenance window
first and keep a rollback step ready.
"""

AREAS = [
    "SSH access",
    "TLS configuration",
    "file system permissions",
    "kernel parameters",
    "container runtime",
    "log retention",
]
CURRENTS = [
    "Password authentication is enabled and root can log in directly.",
    "TLS 1.0 and 1.1 are still enabled and weak cipher suites have not been disabled.",
    "The application directory was created with 0777 permissions.",
    "Containers run as root with a writable root file system.",
]
RISKS = [
    "brute force and credential stuffing",
    "downgrade attacks",
    "local privilege escalation",
    "container escape",
]
CHANGES = [
    "Switch to public-key authentication only and disable root login.",
    "Keep TLS 1.2 and above, and prefer cipher suites with forward secrecy.",
    "Tighten the permissions to 0750 and give ownership to the service user.",
    "Run containers as a non-root user with a read-only root file system.",
]
VERIFICATIONS = [
    "the `sshd -T` output",
    "an external TLS scanner",
    "a permission audit with `find`",
    "the user ID of the running container",
]
RATIONALES = [
    "Shrinking the attack surface is cheaper than trying to detect attacks.",
    "The weak options kept for backward compatibility are the ones an attacker picks.",
    "The principle of least privilege limits the impact of a compromised component.",
]
SIDE_EFFECTS = [
    "Old clients without a key can no longer connect.",
    "Very old clients cannot complete the TLS handshake.",
    "If the application needs to write to a temporary directory, mount a separate volume.",
]


def generate_raw_text(count: int = 620) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 2)
    rows: list[dict[str, Any]] = []
    for index in range(count):
        if index % 2 == 0:
            product, component, weakness_area = rng.choice(PRODUCTS)
            text = ADVISORY_TEMPLATE.format(
                cve=rng.choice(CVES),
                product=product,
                component=component,
                weakness=rng.choice(WEAKNESSES),
                vector=rng.choice(VECTORS),
                impact=rng.choice(IMPACTS),
                versions=f"{rng.randint(1, 4)}.{rng.randint(0, 9)}.x - "
                f"{rng.randint(5, 9)}.{rng.randint(0, 9)}.{rng.randint(0, 9)}",
                detail=f"The issue occurs during {weakness_area}.",
                root_cause=rng.choice(ROOT_CAUSES),
                payload=rng.choice(["request", "packet", "file", "query"]),
                mitigation=rng.choice(MITIGATIONS),
                workaround=rng.choice(WORKAROUNDS),
                evidence=rng.choice(["access logs", "process telemetry", "network flow records"]),
                detection=rng.choice(DETECTIONS),
            )
        else:
            text = HARDENING_TEMPLATE.format(
                host=rng.choice(HOSTS),
                area=rng.choice(AREAS),
                current=rng.choice(CURRENTS),
                risk=rng.choice(RISKS),
                change=rng.choice(CHANGES),
                verification=rng.choice(VERIFICATIONS),
                rationale=rng.choice(RATIONALES),
                side_effect=rng.choice(SIDE_EFFECTS),
            )
        rows.append({"text": text.strip()})
    return rows


# =============================================================================
# 3) token-classification — named entity recognition (NER)
# =============================================================================

# Each template produces a word list and a tag list. Tags are defined in the
# template; BIO consistency is guaranteed by construction.
NER_TEMPLATES: list[tuple[str, list[tuple[str, str]]]] = [
    (
        "user {user} connected from {ip} to server {host}",
        [("user", "USER"), ("ip", "IP"), ("host", "HOST")],
    ),
    (
        "file {file} on {host} was created by {malware}",
        [("host", "HOST"), ("file", "FILE"), ("malware", "MALWARE")],
    ),
    (
        "vulnerability {cve} was confirmed on server {host} and a patch was applied",
        [("cve", "CVE"), ("host", "HOST")],
    ),
    (
        "a scan of port {port} from {ip} was detected",
        [("ip", "IP"), ("port", "PORT")],
    ),
    (
        "account {user} tried to read file {file} on {host}",
        [("user", "USER"), ("host", "HOST"), ("file", "FILE")],
    ),
    (
        "{malware} was observed exploiting vulnerability {cve}",
        [("malware", "MALWARE"), ("cve", "CVE")],
    ),
    (
        "the firewall blocked {ip} but {host} was affected",
        [("ip", "IP"), ("host", "HOST")],
    ),
    (
        "the backup service listens on port {port} as {user}",
        [("user", "USER"), ("port", "PORT")],
    ),
]


def generate_token_classification(count: int = 260) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 3)
    rows: list[dict[str, Any]] = []
    while len(rows) < count:
        template, slots = NER_TEMPLATES[len(rows) % len(NER_TEMPLATES)]
        values = {
            "user": rng.choice(USERS),
            "host": rng.choice(HOSTS),
            "ip": ipv4(rng),
            "cve": rng.choice(CVES),
            # Multi-token entities are deliberate: they test the B-/I- chain.
            "malware": rng.choice(MALWARE),
            "file": rng.choice(FILES),
            "port": str(rng.choice([22, 80, 443, 3389, 5432, 8080])),
        }
        entity_of = dict(slots)

        tokens: list[str] = []
        tags: list[str] = []
        for word in template.split():
            if word.startswith("{") and word.endswith("}"):
                key = word[1:-1]
                entity = entity_of[key]
                # A value can span more than one word ("Cobalt Strike").
                parts = values[key].split()
                for position, part in enumerate(parts):
                    tokens.append(part)
                    tags.append(f"{'B' if position == 0 else 'I'}-{entity}")
            else:
                tokens.append(word)
                tags.append("O")
        rows.append({"tokens": tokens, "tags": tags})
    return rows


# =============================================================================
# 4) rerank-pair — cross-encoder reranking
# =============================================================================

KB_TOPICS: list[tuple[str, list[str], list[str]]] = [
    (
        "how to block ssh brute force attacks",
        [
            "Turning off password authentication for SSH and allowing only public "
            "keys makes brute-force attempts ineffective.",
            "fail2ban slows attempts down by temporarily blocking the source address "
            "after a set number of failed attempts.",
        ],
        [
            "Steps for renewing a TLS certificate and configuring automatic renewal.",
            "A guide to sizing the PostgreSQL connection pool.",
            "Multi-stage builds for shrinking container images.",
        ],
    ),
    (
        "how to detect a web shell",
        [
            "Script files created with the web server user's write permission should "
            "be scanned regularly in upload directories.",
            "Shell processes spawned by the web server process are a strong sign that "
            "a web shell was executed.",
        ],
        [
            "An overview of DNS record types and choosing a TTL.",
            "A cost analysis of backup retention periods.",
            "Choosing a metric for Kubernetes horizontal scaling.",
        ],
    ),
    (
        "suspicious large outbound traffic data exfiltration",
        [
            "A large volume of outbound traffic to a single external destination in a "
            "short time is the classic sign of data exfiltration; identify the "
            "process doing the transfer.",
            "In network flow records, the reputation of the destination and the "
            "length of the connection help tell backup traffic from exfiltration.",
        ],
        [
            "Monitoring thresholds for the SMTP queue size.",
            "Tools for measuring disk I/O latency.",
            "How to read Certificate Transparency (CT) logs.",
        ],
    ),
    (
        "log4j vulnerability mitigation steps",
        [
            "Disabling JNDI lookups in Log4j 2.x prevents exploitation until a patch is applied.",
            "Upgrading the affected version to 2.17.1 or later is the permanent fix; "
            "temporary mitigations do not close every attack path.",
        ],
        [
            "The differences between Redis persistence options.",
            "Ways to pin the versions of Git submodules.",
            "A guide to writing Prometheus recording rules.",
        ],
    ),
    (
        "first response after a ransomware attack",
        [
            "When ransomware is detected, the first step is to stop it spreading: "
            "isolate the affected systems from the network but do not shut them "
            "down; keys in memory can be valuable for recovery.",
            "Do not start a restore before confirming that the backups are intact; "
            "most ransomware goes after the backups first.",
        ],
        [
            "Caching strategies for shorter CI build times.",
            "A performance comparison of REST and GraphQL.",
            "The steps of the mobile app store release process.",
        ],
    ),
    (
        "how to analyze a phishing email",
        [
            "The Received chain in the email headers shows where the message really "
            "came from; the displayed sender address is easy to spoof.",
            "Resolve URLs in an isolated environment before clicking any link; "
            "shortened addresses hide the destination.",
        ],
        [
            "Choosing database indexes and reading query plans.",
            "Color contrast accessibility thresholds in a design system.",
            "Multipart upload limits in object storage.",
        ],
    ),
    (
        "container escape vulnerabilities and protection",
        [
            "Running containers as a non-root user with a read-only root file system "
            "markedly reduces the impact of escape vulnerabilities.",
            "Mounting the Docker socket into a container gives an attacker who takes "
            "over the container full control of the host.",
        ],
        [
            "Writing Kubernetes ingress routing rules.",
            "Profiling tools for Node.js memory leaks.",
            "Terraform state file locking options.",
        ],
    ),
    (
        "dns tunneling detection",
        [
            "With DNS tunneling, query names are unusually long and high-frequency "
            "TXT queries go to the same domain.",
            "A sudden rise in the number of unique subdomains queried by a single "
            "client is a strong sign of tunneling for data exfiltration.",
        ],
        [
            "How often to rotate SMTP DKIM keys.",
            "Grafana dashboard variables and templating.",
            "Version pinning strategies for Python packages.",
        ],
    ),
    (
        "signs of privilege escalation on linux",
        [
            "Unexpected binaries with the SUID bit and writable system directories "
            "are the most common paths to local privilege escalation.",
            "NOPASSWD entries and executable wildcard rules in the sudoers file "
            "should be audited regularly.",
        ],
        [
            "Choosing the Nginx gzip compression level.",
            "Redis key expiration policies.",
            "The differences between Git rebase and merge.",
        ],
    ),
    (
        "security event log retention period",
        [
            "Logs used for incident response must be kept longer than the typical "
            "detection delay; otherwise the evidence is gone by the time the "
            "incident is noticed.",
            "The retention period balances legal obligations against storage cost; "
            "keep critical sources longer.",
        ],
        [
            "A comparison of frontend state management libraries.",
            "The effect of PostgreSQL vacuum settings.",
            "How the number of Docker image layers affects download time.",
        ],
    ),
    (
        "how to handle a zero-day vulnerability",
        [
            "Without a patch, defense shifts to shrinking the attack surface and "
            "strengthening detection: disable the affected component or restrict "
            "access to it.",
            "For a zero-day notice, first pull the affected systems from the asset "
            "inventory; you cannot prioritize without knowing which systems are "
            "affected.",
        ],
        [
            "Sizing a WebSocket connection pool.",
            "Criteria for choosing between CSS grid and flexbox.",
            "S3 cross-region replication latency.",
        ],
    ),
    (
        "which logs are needed to detect lateral movement",
        [
            "Lateral movement becomes visible when authentication logs are "
            "correlated with network flow records; neither is enough on its own.",
            "In Windows environments, events 4624 and 4648 reveal service accounts "
            "logging on to unexpected machines.",
        ],
        [
            "A guide to choosing the number of Elasticsearch shards.",
            "Go module versions and minimal version selection.",
            "Tailwind customization and theme variables.",
        ],
    ),
    (
        "reducing supply chain attack risk",
        [
            "Pinning dependency versions by hash and verifying signatures keeps a "
            "tampered package from slipping in silently.",
            "Producing a software bill of materials (SBOM) lets you answer within "
            "minutes whether you are affected when a vulnerability is announced.",
        ],
        [
            "Star schema design in a data warehouse.",
            "Measuring the delivery rate of mobile push notifications.",
            "Benchmarking tools for GPU memory bandwidth.",
        ],
    ),
    (
        "implementing privileged access management (PAM)",
        [
            "Granting time-limited access when it is needed (just-in-time) instead "
            "of standing privileges narrows the attack window.",
            "Session recording and command auditing make privileged access "
            "traceable and make insider threat investigations possible.",
        ],
        [
            "Measuring the cold start time of serverless functions.",
            "CDN cache invalidation strategies.",
            "Comparing Protobuf and JSON serialization sizes.",
        ],
    ),
    (
        "privileged account monitoring policy",
        [
            "The use of privileged accounts should be monitored by a separate rule "
            "based on working hours and source address.",
            "Service accounts are not expected to log on interactively; that alone "
            "calls for an investigation.",
        ],
        [
            "Techniques for reducing the front-end bundle size.",
            "The cost impact of S3 lifecycle rules.",
            "Comparing time series database options.",
        ],
    ),
]


def generate_rerank(_count: int = 0) -> list[dict[str, Any]]:
    """2 relevant + 3 irrelevant documents per query.

    `label` is graded: a document that answers directly is 1.0, one on the
    topic but indirect is 0.6, an irrelevant one 0.0. A binary (0/1) label is
    also valid, but a graded label makes nDCG meaningful.
    """
    rng = random.Random(SEED + 4)
    rows: list[dict[str, Any]] = []
    for query, positives, negatives in KB_TOPICS:
        for index, document in enumerate(positives):
            rows.append({"query": query, "document": document, "label": 1.0 if index == 0 else 0.6})
        for document in negatives:
            rows.append({"query": query, "document": document, "label": 0.0})

    # Cross negatives from the same document pool: another query's positive
    # is a negative for this query. In a real reranking problem the hardest
    # negatives arise this way.
    for query, _positives, _negatives in KB_TOPICS:
        others = [t for t in KB_TOPICS if t[0] != query]
        donor = rng.choice(others)
        rows.append({"query": query, "document": donor[1][0], "label": 0.0})
    return rows


# =============================================================================
# 5) image-classification — synthetic but learnable
# =============================================================================

IMAGE_CLASSES = ["terminal", "login_form", "error_dialog", "file_listing"]
IMAGE_SIZE = 64


def _png(pixels: list[list[tuple[int, int, int]]]) -> bytes:
    """Minimal PNG encoder (stdlib only).

    Written by hand so that Pillow is not added as a dependency: the demo data
    generator must not need an extra install to run.
    """
    height = len(pixels)
    width = len(pixels[0])
    raw = b"".join(b"\x00" + b"".join(struct.pack("3B", *pixel) for pixel in row) for row in pixels)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">2I5B", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def _render(label: str, rng: random.Random) -> list[list[tuple[int, int, int]]]:
    """Generates a class-specific STRUCTURAL pattern.

    The patterns are deliberately separable: images labelled with random
    noise would make a dataset the model cannot learn and would not show that
    training works.
    """
    size = IMAGE_SIZE
    noise = lambda: rng.randint(-8, 8)  # noqa: E731 - short helper

    if label == "terminal":
        # Dark background, title bar at the top edge, short left-aligned lines.
        base = (18, 20, 24)
        grid = [
            [(base[0] + noise(), base[1] + noise(), base[2] + noise()) for _ in range(size)]
            for _ in range(size)
        ]
        for x in range(size):
            for y in range(4):
                grid[y][x] = (58, 60, 66)
        for line in range(6, size - 4, 6):
            width = rng.randint(10, 44)
            for x in range(4, 4 + width):
                grid[line][x] = (120, 220, 140)
    elif label == "login_form":
        # Light background, two horizontal input boxes and a button in the middle.
        base = (238, 240, 244)
        grid = [
            [(base[0] + noise(), base[1] + noise(), base[2] + noise()) for _ in range(size)]
            for _ in range(size)
        ]
        for index, top in enumerate((22, 34)):
            for y in range(top, top + 8):
                for x in range(12, 52):
                    edge = y in (top, top + 7) or x in (12, 51)
                    grid[y][x] = (150, 155, 165) if edge else (252, 252, 255)
            del index
        for y in range(46, 54):
            for x in range(12, 52):
                grid[y][x] = (60, 110, 220)
    elif label == "error_dialog":
        # Light background, a small window with a red title in the middle.
        base = (224, 226, 232)
        grid = [
            [(base[0] + noise(), base[1] + noise(), base[2] + noise()) for _ in range(size)]
            for _ in range(size)
        ]
        for y in range(16, 48):
            for x in range(10, 54):
                grid[y][x] = (250, 250, 252)
        for y in range(16, 24):
            for x in range(10, 54):
                grid[y][x] = (200, 60, 55)
        for y in range(30, 32):
            for x in range(16, 16 + rng.randint(16, 30)):
                grid[y][x] = (120, 120, 128)
    else:  # file_listing
        # Light background, evenly spaced horizontal rows and an icon column on the left.
        base = (246, 246, 248)
        grid = [
            [(base[0] + noise(), base[1] + noise(), base[2] + noise()) for _ in range(size)]
            for _ in range(size)
        ]
        for row_index, y in enumerate(range(6, size - 4, 7)):
            for x in range(6, 10):
                for dy in range(4):
                    grid[y + dy][x] = (90, 140, 210) if row_index % 2 == 0 else (210, 170, 80)
            for x in range(14, 14 + rng.randint(20, 42)):
                grid[y + 1][x] = (110, 112, 120)
    return [[(max(0, min(255, c)) for c in pixel) for pixel in row] for row in grid]  # type: ignore[misc]


def generate_images(output_dir: Path, per_class: int = 60) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 5)
    image_dir = output_dir / "screenshots"
    image_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for label in IMAGE_CLASSES:
        for index in range(per_class):
            # Flat file name: the platform copies dataset files FLAT under
            # /workspace/data; a nested folder path does not resolve.
            name = f"{label}_{index:03d}.png"
            pixels = _render(label, rng)
            (image_dir / name).write_bytes(_png([[tuple(p) for p in row] for row in pixels]))
            rows.append(
                {
                    "image_path": name,
                    "label": label,
                    "width": IMAGE_SIZE,
                    "height": IMAGE_SIZE,
                }
            )
    rng.shuffle(rows)
    return rows


# =============================================================================
# 6) tabular — attack detection on network flows
# =============================================================================

TABULAR_PROFILES: dict[str, dict[str, Any]] = {
    # (mean, deviation) pairs; the signal comes from here.
    "benign": {
        "weight": 0.72,
        "duration_ms": (2400, 1500),
        "src_bytes": (1800, 1200),
        "dst_bytes": (14000, 9000),
        "packets": (28, 14),
        "failed_logins": (0, 0.4),
        "distinct_ports": (1, 0.6),
        "protocol": ["tcp", "tcp", "tcp", "udp"],
        "service": ["https", "https", "http", "dns", "ssh"],
        "flag": ["SF", "SF", "SF", "S1"],
    },
    "port_scan": {
        "weight": 0.13,
        "duration_ms": (90, 60),
        "src_bytes": (60, 30),
        "dst_bytes": (0, 25),
        "packets": (2, 1),
        "failed_logins": (0, 0.2),
        "distinct_ports": (180, 70),
        "protocol": ["tcp", "tcp", "udp"],
        "service": ["other", "http", "ssh", "smtp"],
        "flag": ["REJ", "REJ", "S0", "RSTO"],
    },
    "brute_force": {
        "weight": 0.10,
        "duration_ms": (700, 400),
        "src_bytes": (320, 140),
        "dst_bytes": (280, 120),
        "packets": (14, 6),
        "failed_logins": (26, 12),
        "distinct_ports": (1, 0.3),
        "protocol": ["tcp"],
        "service": ["ssh", "ssh", "ftp", "rdp"],
        "flag": ["SF", "S1", "RSTO"],
    },
    "exfiltration": {
        "weight": 0.05,
        "duration_ms": (52000, 24000),
        "src_bytes": (2600000, 1400000),
        "dst_bytes": (900, 500),
        "packets": (2400, 1100),
        "failed_logins": (0, 0.2),
        "distinct_ports": (1, 0.4),
        "protocol": ["tcp", "tcp", "udp"],
        "service": ["https", "dns", "other"],
        "flag": ["SF", "SF", "S3"],
    },
}


def generate_tabular(count: int = 900) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 6)
    labels = list(TABULAR_PROFILES)
    weights = [TABULAR_PROFILES[label]["weight"] for label in labels]
    rows: list[dict[str, Any]] = []

    for _ in range(count):
        label = rng.choices(labels, weights=weights, k=1)[0]
        profile = TABULAR_PROFILES[label]

        def gauss(key: str, minimum: float = 0.0, profile: dict[str, Any] = profile) -> float:
            # `profile` is bound explicitly: closures defined in a loop capture
            # the last value by default, and that is a silent bug.
            mean, deviation = profile[key]
            return max(minimum, rng.gauss(mean, deviation))

        src = gauss("src_bytes")
        dst = gauss("dst_bytes")
        duration = gauss("duration_ms", 1.0)
        row: dict[str, Any] = {
            "duration_ms": round(duration, 1),
            "src_bytes": int(src),
            "dst_bytes": int(dst),
            "packets": max(1, int(gauss("packets", 1))),
            "failed_logins": max(0, int(gauss("failed_logins"))),
            "distinct_ports": max(1, int(gauss("distinct_ports", 1))),
            "protocol": rng.choice(profile["protocol"]),
            "service": rng.choice(profile["service"]),
            "flag": rng.choice(profile["flag"]),
            # Derived feature: the ratio is more discriminative than volume alone.
            "bytes_ratio": round(src / max(dst, 1.0), 3),
            "bytes_per_second": round((src + dst) / max(duration / 1000.0, 0.001), 1),
            "label": label,
        }
        # Real data is never complete: in 3% of rows one field is unknown.
        if rng.random() < 0.03:
            row[rng.choice(["service", "flag", "distinct_ports"])] = None
        rows.append(row)
    return rows


# =============================================================================


# =============================================================================
# 7) messages — multi-turn SOC triage dialogue
#
# The `instruction` format is one question, one answer. The `messages` format
# exists for MULTIPLE TURNS: the model carrying context across turns. So the
# data is multi-turn too; single-turn rows would not test the format.
#
# Validator rules (Section 6.3): `system` can only be the first message, the
# body starts with `user`, ends with `assistant`, and the same role cannot
# appear twice in a row.
# =============================================================================

TRIAGE_SYSTEM = (
    "You are a senior SOC analyst. Give short, evidence-based and actionable "
    "answers. Where you are unsure, say which data you need."
)

# Each scenario: (first report, analyst's question, user's answer, verdict)
TRIAGE_CASES: list[tuple[str, str, str, str]] = [
    (
        "Account {user} logged in to {host} at 03:12 at night. Is this normal?",
        "What are the source address and the authentication method of the session? "
        "I also need the account's login times for the last 30 days.",
        "The source is {ip} and the method is an SSH key. The account normally logs in "
        "between 09:00 and 18:00.",
        "Outside working hours and from an unusual source: suspicious. End the session, "
        "revoke the key and pull the process tree for {user} on {host}. Restrict the "
        "account until you find out where the key came from.",
    ),
    (
        "The firewall shows heavy traffic to {ip}. What should I do?",
        "What are the protocol and the volume of the traffic? Which internal machine is it "
        "coming from?",
        "From {host}, port 443, 4.2 GB in the last two hours.",
        "That volume is high for a normal HTTPS session: it may be data exfiltration. "
        "Block {ip} temporarily and list the open connections and processes on {host}. "
        "Stop the traffic first; the forensic analysis comes after.",
    ),
    (
        "Does {cve} affect us?",
        "Do you have the list of servers that run the affected component, with their versions?",
        "It runs on three servers, {host} among them. The versions are below the patched level.",
        "Yes, you are affected. {host} is exposed to the outside, so it comes first. "
        "Until the patch is applied, disable the affected module and restrict access "
        "to the internal network.",
    ),
    (
        "Endpoint protection detected {malware} on {host}.",
        "Was the detection quarantined, or was only an alert raised? "
        "What is the file's path on disk?",
        "Only an alert was raised. Path: {file}",
        "Since it was not quarantined, the process may still be running. Isolate {host} "
        "from the network, hash {file} and search the whole fleet for the same hash. "
        "{malware} usually moves on laterally.",
    ),
    (
        "There are repeated failed login attempts for the {user} account.",
        "How many attempts, over what time window, and do they come from one source "
        "address or from many?",
        "42 attempts in 6 minutes, all from {ip}.",
        "Many attempts from a single source: brute force. Block {ip} and lock the "
        "{user} account temporarily. Also check whether any login succeeded; a "
        "password change may be needed.",
    ),
]


def generate_messages(count: int = 150) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 7)
    rows: list[dict[str, Any]] = []
    while len(rows) < count:
        report, question, answer, decision = TRIAGE_CASES[len(rows) % len(TRIAGE_CASES)]
        context = {
            "user": rng.choice(USERS),
            "host": rng.choice(HOSTS),
            "ip": ipv4(rng),
            "cve": rng.choice(CVES),
            "malware": rng.choice(MALWARE),
            "file": rng.choice(FILES),
        }
        messages: list[dict[str, str]] = []
        # Two thirds of the rows have a system message: the validator must see both
        # the "system only at the start" rule and rows without a system message.
        if len(rows) % 3 != 2:
            messages.append({"role": "system", "content": TRIAGE_SYSTEM})
        messages += [
            {"role": "user", "content": report.format(**context)},
            {"role": "assistant", "content": question.format(**context)},
            {"role": "user", "content": answer.format(**context)},
            {"role": "assistant", "content": decision.format(**context)},
        ]
        # One more round on every fourth row: the turn-count distribution must not be flat.
        if len(rows) % 4 == 3:
            messages += [
                {"role": "user", "content": "How should I summarize this for management?"},
                {
                    "role": "assistant",
                    "content": (
                        f"In one sentence: suspicious activity on {context['host']} "
                        "was confirmed, access was restricted and the investigation "
                        "continues. Send an update once the impact and the time to "
                        "close are clear."
                    ),
                },
            ]
        rows.append({"messages": messages})
    return rows


# =============================================================================
# 8) sharegpt — same contract, DIFFERENT shape
#
# ShareGPT holds a `conversations` list and writes roles in the `from` field
# as `human`/`gpt`. The content is deliberately DIFFERENT from the `messages`
# dataset (response steps, not triage): each dataset should make sense on its
# own, and the format conversion should not pass through memorization.
# =============================================================================

RESPONSE_CASES: list[tuple[str, str, str, str]] = [
    (
        "I isolated {host} from the network. What is next?",
        "Collect evidence in order of volatility first: memory image, open "
        "connections, running processes, then disk. Do NOT shut the machine down; "
        "the evidence in memory would be lost.",
        "I took the memory image. Do I need a disk image too?",
        "If the scope is unclear, yes. Record the hashes first, then take the image. "
        "{host} must stay isolated while the image is taken; confirm that it is "
        "clean before you reconnect it.",
    ),
    (
        "We think the {user} account has been compromised.",
        "End the account's active sessions and reset the password. Then list the "
        "resources the account accessed in the last 7 days and check for privilege "
        "escalation.",
        "The sessions are closed. The account accessed {file}.",
        "If that file holds credentials, treat its whole content as burned: rotate "
        "every related key. Line up the access time with the other activity of "
        "{user} and build a timeline.",
    ),
    (
        "{malware} infection confirmed. What do you recommend for the cleanup?",
        "Do not clean it, REBUILD it. {malware} leaves persistence mechanisms behind "
        "and removing them one by one is not reliable. Document the persistence "
        "points first so that you can search the fleet for the same traces.",
        "The rebuild is planned. How do I search for the same traces?",
        "Turn the hashes, file paths and network indicators you collected into "
        "search rules in endpoint protection. {malware} often reuses the same "
        "infrastructure; add {ip} to the list as well.",
    ),
    (
        "When should we open the patch window for {cve}?",
        "Do not wait on internet-facing systems. A maintenance window is enough for "
        "internal systems, but if exploit code has been published, those become "
        "urgent too.",
        "Exploit code has been published. {host} is exposed to the internet.",
        "Then patch {host} urgently: today. Until the patch is applied, stop the "
        "affected service or restrict access to the internal network. After "
        "patching, confirm that the vulnerability is really closed.",
    ),
]


def generate_sharegpt(count: int = 120) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 8)
    rows: list[dict[str, Any]] = []
    while len(rows) < count:
        opening, guidance, follow_up, closing = RESPONSE_CASES[len(rows) % len(RESPONSE_CASES)]
        context = {
            "user": rng.choice(USERS),
            "host": rng.choice(HOSTS),
            "ip": ipv4(rng),
            "cve": rng.choice(CVES),
            "malware": rng.choice(MALWARE),
            "file": rng.choice(FILES),
        }
        conversations: list[dict[str, str]] = []
        # Half have a system message, so the `from: system` path is tested too.
        if len(rows) % 2 == 0:
            conversations.append({"from": "system", "value": TRIAGE_SYSTEM})
        conversations += [
            {"from": "human", "value": opening.format(**context)},
            {"from": "gpt", "value": guidance.format(**context)},
            {"from": "human", "value": follow_up.format(**context)},
            {"from": "gpt", "value": closing.format(**context)},
        ]
        rows.append({"conversations": conversations})
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    size_kb = path.stat().st_size / 1024
    print(f"  {path.name}: {len(rows)} rows, {size_kb:.0f} KB")


def main() -> int:
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("scripts/demo_data")
    print("Generating the Phase 9 demo datasets...")
    write_jsonl(output / "soc_preference.jsonl", generate_preference())
    write_jsonl(output / "security_corpus_raw_text.jsonl", generate_raw_text())
    write_jsonl(output / "security_ner.jsonl", generate_token_classification())
    write_jsonl(output / "security_kb_rerank.jsonl", generate_rerank())

    image_rows = generate_images(output)
    write_jsonl(output / "ui_screenshots.jsonl", image_rows)
    print(f"  screenshots/: {len(image_rows)} PNG")

    write_jsonl(output / "network_flows_tabular.jsonl", generate_tabular())
    write_jsonl(output / "soc_triage_messages.jsonl", generate_messages())
    write_jsonl(output / "incident_response_sharegpt.jsonl", generate_sharegpt())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
