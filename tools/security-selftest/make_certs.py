"""Creates a throwaway certificate authority and certificates for good.test and evil.test.

Usage: make_certs.py <folder> <certifi bundle>. Writes ca.pem, good.pem/key, evil.pem/key and
bundle.pem (the public CA list plus this CA, for SSL_CERT_FILE) into the folder. Valid for 2 days.
"""
import subprocess, sys
from pathlib import Path

out, certifi_bundle = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)


def ssl(*args):
    subprocess.run(["openssl", *args], check=True, capture_output=True)


(out / "ca.cnf").write_text("[req]\ndistinguished_name=dn\nx509_extensions=v3\nprompt=no\n[dn]\nCN=kx-selftest-ca\n"
                            "[v3]\nbasicConstraints=critical,CA:TRUE\nkeyUsage=critical,keyCertSign,cRLSign\n"
                            "subjectKeyIdentifier=hash\n")
ssl("req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(out / "ca.key"), "-out", str(out / "ca.pem"),
    "-days", "2", "-config", str(out / "ca.cnf"))
for h in ("good", "evil"):
    (out / f"{h}.ext").write_text(f"subjectAltName=DNS:{h}.test\nbasicConstraints=CA:FALSE\n"
                                  "keyUsage=critical,digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth\n"
                                  "authorityKeyIdentifier=keyid\n")
    ssl("req", "-newkey", "rsa:2048", "-nodes", "-keyout", str(out / f"{h}.key"), "-out", str(out / f"{h}.csr"),
        "-subj", f"/CN={h}.test")
    ssl("x509", "-req", "-in", str(out / f"{h}.csr"), "-CA", str(out / "ca.pem"), "-CAkey", str(out / "ca.key"),
        "-CAcreateserial", "-out", str(out / f"{h}.pem"), "-days", "2", "-extfile", str(out / f"{h}.ext"))
(out / "bundle.pem").write_text(certifi_bundle.read_text() + (out / "ca.pem").read_text())
