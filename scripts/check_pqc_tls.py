#!/usr/bin/env python3
"""Check Sofuu's strict TLS policy against local, certificate-verified peers."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time


def probe(binary, url, env, directory):
    script = f"""
      (async function () {{
        try {{
          const response = await fetch({json.dumps(url)}, {{ timeoutMs: 2500 }});
          await response.text();
          console.log(JSON.stringify({{status: response.status}}));
        }} catch (error) {{
          console.log(JSON.stringify({{error: String(error)}}));
        }}
      }})();
    """
    run = subprocess.run([binary, "eval", script], env=env, cwd=directory,
                         capture_output=True, text=True, timeout=15)
    if run.stdout.strip():
        return json.loads(run.stdout.splitlines()[-1])
    return {"error": run.stderr.strip()}


def peer_case(args, directory, cert, key, group):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    cmd = [args.openssl, "s_server", "-accept", f"127.0.0.1:{port}", "-www",
           "-cert", str(cert), "-key", str(key), "-tls1_3", "-no_ticket",
           "-groups", group]
    with subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) as peer:
        try:
            for _ in range(60):
                if peer.poll() is not None:
                    raise RuntimeError(peer.stderr.read().decode(errors="replace"))
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                        break
                except OSError:
                    time.sleep(0.05)
            else:
                raise RuntimeError(f"{group} test peer did not start")
            env = dict(os.environ, SOFUU_REQUIRE_PQC_TLS="1", SOFUU_ALLOW_LOOPBACK="1",
                       SOFUU_CA_BUNDLE=str(cert), NO_PROXY="localhost,127.0.0.1")
            url = f"https://localhost:{port}/"
            result = probe(args.pqc_binary, url, env, directory)
            if group == "X25519MLKEM768":
                if result.get("status") != 200:
                    raise RuntimeError(f"strict hybrid request failed: {result}")
                cleartext = probe(args.pqc_binary, f"http://localhost:{port}/", env, directory)
                if "strict fetch requires HTTPS" not in cleartext.get("error", ""):
                    raise RuntimeError(f"strict fetch did not refuse HTTP: {cleartext}")
                if args.lean_binary:
                    doctor = subprocess.run([args.lean_binary, "doctor", "--json"],
                                            cwd=directory, env=env, capture_output=True,
                                            text=True, timeout=15)
                    lean_tls = json.loads(doctor.stdout)["tls"]
                    lean = probe(args.lean_binary, url, env, directory)
                    if lean_tls["x25519mlkem768"]:
                        if lean.get("status") != 200:
                            raise RuntimeError(f"system libcurl advertised hybrid TLS: {lean}")
                    elif "E_PQC_TLS_UNAVAILABLE" not in lean.get("error", ""):
                        raise RuntimeError(f"classical build did not fail closed: {lean}")
            else:
                failure = result.get("error", "").lower()
                if not any(word in failure for word in ("ssl", "handshake", "tls")):
                    raise RuntimeError(f"strict TLS did not reject the classical peer: {result}")
            print(f"{group}: PASS")
        finally:
            if peer.poll() is None:
                peer.kill()
            peer.wait(timeout=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openssl", default="openssl")
    parser.add_argument("--pqc-binary", required=True, type=lambda value: str(Path(value).resolve()))
    parser.add_argument("--lean-binary", type=lambda value: str(Path(value).resolve()))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="sofuu-pqc-tls-") as tmp:
        directory = Path(tmp)
        cert, key = directory / "cert.pem", directory / "key.pem"
        subprocess.run([args.openssl, "req", "-new", "-x509", "-nodes", "-newkey", "ec",
                        "-pkeyopt", "ec_paramgen_curve:prime256v1", "-keyout", str(key),
                        "-out", str(cert), "-subj", "/CN=localhost", "-addext",
                        "subjectAltName=DNS:localhost", "-days", "1"],
                       check=True, capture_output=True, timeout=15)
        for group in ("X25519MLKEM768", "X25519"):
            peer_case(args, directory, cert, key, group)


if __name__ == "__main__":
    main()
