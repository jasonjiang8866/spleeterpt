"""Local sender for one private upload. Use the Pod ID from this run's Actions log."""

import argparse
import hashlib
import http.client
import json
import os
import re
import secrets
import stat
import urllib.parse
import urllib.request
from pathlib import Path

import precision_transfer
import transfer


def _outside(path):
    if path.is_symlink() or path.resolve().is_relative_to(precision_transfer.ROOT):
        raise ValueError("Use a private path outside the checkout")


def prepare(bundle, ticket):
    """Verify before dispatch. Only the returned commitment may go to Actions."""
    _outside(ticket)
    precision_transfer.verify(bundle)
    token = secrets.token_hex(32).encode("ascii")
    fd = os.open(ticket, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(token)
    return hashlib.sha256(token).hexdigest()


def _read_ticket(path):
    _outside(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_nlink != 1
            or stat.S_IMODE(info.st_mode) != 0o600
        ):
            raise ValueError("Ticket must be a private owner-only file")
        token = stream.read(65)
    if not re.fullmatch(rb"[a-f0-9]{64}", token):
        raise ValueError("Invalid upload ticket")
    return token


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate readiness field")
    return obj


def _connect(host, *, timeout):
    """Use the operator's configured HTTPS route for both the probe and upload."""
    proxy = urllib.request.getproxies().get("https")
    if not proxy or urllib.request.proxy_bypass(host):
        return http.client.HTTPSConnection(host, timeout=timeout)
    parts = urllib.parse.urlsplit(proxy)
    if (
        parts.scheme != "http"
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.path not in ("", "/")
        or parts.query
        or parts.fragment
    ):
        raise ValueError("Unsupported HTTPS proxy configuration")
    connection = http.client.HTTPSConnection(parts.hostname, parts.port or 80, timeout=timeout)
    connection.set_tunnel(host, port=443)
    return connection


def _ready(host, expected):
    # Send no credentials in this request. http.client never follows redirects.
    connection = _connect(host, timeout=20)
    try:
        connection.request("GET", "/ready-upload")
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError("Upload endpoint unavailable")
        raw = response.read(1025)
        if len(raw) > 1024 or json.loads(raw, object_pairs_hook=_unique) != expected:
            raise ValueError("Upload endpoint does not match the selected run")
    finally:
        connection.close()


def send(bundle, ticket, pod_id, *, experiment, commit):
    if (
        not re.fullmatch(r"[a-zA-Z0-9]{1,58}", pod_id)
        or not re.fullmatch(r"[0-9]+-1", experiment)
        or not re.fullmatch(r"[a-f0-9]{40}", commit)
    ):
        raise ValueError("Expected a Pod ID, first attempt and full commit SHA")
    token = _read_ticket(ticket)
    precision_transfer.verify(bundle)
    host = f"{pod_id.lower()}-8888.proxy.runpod.net"
    _ready(
        host,
        {
            "commitment": hashlib.sha256(token).hexdigest(),
            "experiment": experiment,
            "commit": commit,
        },
    )
    transfer._upload(
        f"https://{host}/restore",
        token.decode("ascii"),
        bundle,
        precision_transfer.descriptor(),
        connect=_connect,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    create = sub.add_parser("prepare", help="Print only the public commitment")
    transmit = sub.add_parser("send", help="Upload once to the verified first Pod")
    for command in (create, transmit):
        command.add_argument("bundle", type=Path)
        command.add_argument("ticket", type=Path)
    transmit.add_argument("pod_id")
    transmit.add_argument("--experiment", required=True, help="Actions run ID followed by -1")
    transmit.add_argument("--commit", required=True, help="Full main SHA for that run")
    args = parser.parse_args(argv)
    try:
        if args.action == "prepare":
            print(prepare(args.bundle, args.ticket))
        else:
            send(
                args.bundle,
                args.ticket,
                args.pod_id,
                experiment=args.experiment,
                commit=args.commit,
            )
    except transfer.UploadRejected as error:
        raise SystemExit(str(error)) from None
    except Exception as error:  # noqa: BLE001 -- never echo paths, endpoints or credentials
        raise SystemExit(f"Private {args.action} failed ({type(error).__name__})") from None


if __name__ == "__main__":
    os.umask(0o077)
    main()
