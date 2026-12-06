"""Turns one raw newsgroup file into a subject, a readable text and a search text."""
import re

EMAIL = re.compile(r"[\w.+%$-]+@[\w-]+(?:\.[\w-]+)+")
# ">", "|>", ":>" and "}>" all mark text copied from an earlier post
QUOTED = re.compile(r"^\s*[|:}]?\s*>")
# Ends like "writes:", "writes...", "writes," or just "writes"
ATTRIBUTION_END = re.compile(r"(?:writes|wrote|says|reports)\s*(?::|\.{2,}|,)?\s*$", re.IGNORECASE)
ARTICLE_START = re.compile(r"^\s*In (?:article\b|<)", re.IGNORECASE)
SIGNATURE_MARK = re.compile(r"^-- ?$")
MAX_SIGNATURE_LINES = 12
PGP_BLOCK = re.compile(r"-----BEGIN PGP (SIGNATURE|PUBLIC KEY BLOCK)-----.*?-----END PGP \1-----", re.DOTALL)
REMOVED_FILE = "[encoded file removed]"


def split_message(raw):
    """Return (headers, body). Headers end at the first blank line."""
    raw = raw.replace("\r\n", "\n")
    head, separator, body = raw.partition("\n\n")
    if not separator:
        head, body = "", raw
    headers, name = {}, None
    for line in head.split("\n"):
        if line[:1] in " \t" and name:
            headers[name] += " " + line.strip()
        elif ":" in line:
            name, _, value = line.partition(":")
            name = name.lower()
            headers[name] = value.strip()
    return headers, body


def is_encoded(line):
    line = line.rstrip()
    # uuencode: 'M' followed by 60 characters, never lowercase
    if line.startswith("M") and 59 <= len(line) <= 63 and not any(c.islower() for c in line):
        return True
    # base64 and similar: very long with no spaces
    return len(line) > 80 and " " not in line.strip() and "\t" not in line and "://" not in line \
        and len(set(line.strip())) > 8


def remove_encoded(lines):
    kept = []
    for line in lines:
        if is_encoded(line) or re.match(r"^begin [0-7]{3} \S", line):
            if not kept or kept[-1] != REMOVED_FILE:
                kept.append(REMOVED_FILE)
        elif not (kept and kept[-1] == REMOVED_FILE and line.strip() in ("end", "`")):
            kept.append(line)
    return kept


def display_text(body):
    """The readable article: original capitals, numbers, punctuation and quotes."""
    text = "\n".join(remove_encoded(body.split("\n")))
    text = PGP_BLOCK.sub("", text)
    text = EMAIL.sub("[email]", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip("\n")


def drop_attributions(lines):
    """Remove 'In article <x>, someone writes:' lines, which can span two lines."""
    drop = set()
    for i, line in enumerate(lines):
        if not ATTRIBUTION_END.search(line):
            continue
        following = next((l for l in lines[i + 1:] if l.strip()), "")
        if ARTICLE_START.match(line) or QUOTED.match(following) or ("@" in line and line.rstrip().endswith(":")):
            drop.add(i)
            for j in (i - 1, i - 2):
                if j >= 0 and ARTICLE_START.match(lines[j]):
                    drop.update(range(j, i))
                    break
    return [line for i, line in enumerate(lines) if i not in drop]


def drop_signature(lines):
    """Cut at the last '-- ' line, but only if what follows is short enough to be a signature."""
    for i in range(len(lines) - 1, -1, -1):
        if SIGNATURE_MARK.match(lines[i]):
            if sum(1 for l in lines[i + 1:] if l.strip()) <= MAX_SIGNATURE_LINES:
                return lines[:i]
            break
    return lines


def search_body(body):
    """The author's own words, for embeddings and snippets."""
    text = PGP_BLOCK.sub("", body)
    lines = [l for l in remove_encoded(text.split("\n")) if l != REMOVED_FILE]
    lines = drop_signature(drop_attributions(lines))
    lines = [l for l in lines if not QUOTED.match(l)]
    text = EMAIL.sub(" ", "\n".join(lines))
    # Collapse ruler lines such as ------ or ======
    text = re.sub(r"([-=_*~#+.^])\1{3,}", " ", text)
    return re.sub(r"\s+", " ", text).strip()
