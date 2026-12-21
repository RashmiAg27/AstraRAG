
import io
import ipaddress
import socket
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import filetype
from pypdf import PdfReader
from pypdf.generic import ArrayObject, DictionaryObject


MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB

EXPECTED_MIME_BY_EXT = {
    ".pdf": {"application/pdf"},
    ".docx": {"application/zip"},
}


def _pdf_has_active_content(contents: bytes) -> bool:
    """
    Inspect parsed PDF objects for JavaScript and launch actions.
    Reject encrypted or unparseable PDFs conservatively.
    """
    try:
        reader = PdfReader(io.BytesIO(contents), strict=False)

        if reader.is_encrypted:
            return True

        root = reader.trailer.get("/Root")
        if root is None:
            return True

        dangerous_actions = {
            "/JavaScript",
            "/Launch",
        }

        visited = set()

        def inspect(obj, depth=0):
            # Avoid excessive recursion on malformed PDFs.
            if depth > 100:
                return True

            if hasattr(obj, "get_object"):
                obj = obj.get_object()

            if isinstance(obj, (DictionaryObject, ArrayObject)):
                obj_id = id(obj)

                if obj_id in visited:
                    return False

                visited.add(obj_id)

            if isinstance(obj, DictionaryObject):
                action_type = obj.get("/S")

                # Detect actual JavaScript and launch action dictionaries.
                if str(action_type) in dangerous_actions:
                    return True

                # JavaScript embedded in an action dictionary.
                if "/JS" in obj:
                    return True

                # Inspect nested dictionaries, arrays, action dictionaries,
                # catalog entries, name trees and annotation actions.
                for value in obj.values():
                    if inspect(value, depth + 1):
                        return True

                return False

            if isinstance(obj, ArrayObject):
                for item in obj:
                    if inspect(item, depth + 1):
                        return True

            return False

        # Traverse the document catalog and its reachable objects.
        if inspect(root):
            return True

        # Explicitly inspect page annotations and their actions.
        for page in reader.pages:
            annotations = page.get("/Annots", [])
            if inspect(annotations):
                return True

        return False

    except Exception:
        # Fail closed when the PDF cannot be parsed safely.
        return True


def _docx_has_macro(contents: bytes) -> bool:
    try:
        with zipfile.ZipFile(io.BytesIO(contents)) as zf:
            names = {name.lower() for name in zf.namelist()}
            return "word/vbaproject.bin" in names
    except (zipfile.BadZipFile, OSError):
        return True


def scan_upload(filename: str, contents: bytes) -> str | None:
    """
    Returns None if the file passes all checks,
    or a rejection reason if validation fails.
    """
    if len(contents) > MAX_FILE_SIZE_BYTES:
        return (
            f"File too large "
            f"(max {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB)."
        )

    ext = Path(filename).suffix.lower()
    detected_mime = filetype.guess_mime(contents)

    if ext in (".html", ".htm"):
        # HTML has no binary magic-byte signature.
        if detected_mime is not None:
            return (
                f"File extension is {ext} but content looks like "
                f"{detected_mime}, not HTML."
            )

        try:
            contents.decode("utf-8")
        except UnicodeDecodeError:
            return "File is not valid UTF-8 text."

        return None

    # Reject unsupported extensions instead of allowing arbitrary files.
    expected = EXPECTED_MIME_BY_EXT.get(ext)

    if expected is None:
        return f"Unsupported file type: {ext or 'no extension'}."

    if detected_mime not in expected:
        return (
            f"File extension is {ext} but content looks like "
            f"{detected_mime or 'an unrecognized type'}, not {ext}."
        )

    if ext == ".docx" and _docx_has_macro(contents):
        return "Document contains an embedded macro - rejected."

    if ext == ".pdf":
        has_active_content = _pdf_has_active_content(contents)

        print(
            f"PDF security scan: file={Path(filename).name}, "
            f"size={len(contents)}, "
            f"active_content_detected={has_active_content}"
        )

        if has_active_content:
            return (
                "Upload rejected: PDF contains active content "
                "(JavaScript/auto-launch) - rejected."
            )

    return None


PRIVATE_IP_NETWORKS = [
    ipaddress.ip_network(network)
    for network in (
        "127.0.0.0/8",
        "10.0.0.0/8",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "169.254.0.0/16",
        "::1/128",
        "fc00::/7",
        "fe80::/10",
    )
]


def is_url_safe_to_fetch(url: str) -> tuple[bool, str]:
    """
    Blocks URLs that resolve to private, internal or link-local addresses.
    """
    parsed = urlparse(url)

    if parsed.scheme not in ("http", "https"):
        return False, "URL must use http:// or https://"

    hostname = parsed.hostname

    if not hostname:
        return False, "URL has no hostname."

    try:
        addr_infos = socket.getaddrinfo(hostname, None)
    except socket.gaierror as exc:
        return False, f"Could not resolve hostname: {exc}"

    for info in addr_infos:
        try:
            ip = ipaddress.ip_address(info[4][0])
        except ValueError:
            return False, "Hostname resolved to an invalid IP address."

        # Also detect IPv4-mapped IPv6 addresses.
        checked_ip = ip.ipv4_mapped if getattr(ip, "ipv4_mapped", None) else ip

        if (
            not checked_ip.is_global
            or any(checked_ip in network for network in PRIVATE_IP_NETWORKS)
        ):
            return (
                False,
                f"URL resolves to a private/internal address ({ip}) - rejected.",
            )

    return True, ""
