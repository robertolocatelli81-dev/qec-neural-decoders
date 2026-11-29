"""No secret enters this bench, so none can come out: the census, fixed as a test (28 November 2026).

The bench takes no key, token, password or URL. Its inputs, counted with grep on every tracked file at 9ad9a23:
numbers and choices on the command line (experiments/*.py: sys.argv and argparse), the paths of output files, the
folder of a public Google experiment read from disk (experiments/real_google.py, no download), a .npy of predictions
(experiments/lookup_independent.py), the pre-registrations and results of this repository, and one environment
variable, PY, the interpreter of experiments/cos2phi_grid.sh. No Python file reads the environment, the network, a
child process, a password prompt or a credential store. Any new input breaks these tests and is counted again.

A value typed where a number goes is repeated by argparse's or int()'s refusal on the terminal of the one who typed
it: that is the command line's own echo, not a secret handed on.

Run: python tests/test_secrets.py   (each test prints "ok <name>")
"""
import hashlib
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ALNUM = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
TOKEN = "ghp_" + "".join(_ALNUM[(7 * i + 3) % 62] for i in range(36))   # GitHub's format (4 + 36), not a real token

READS_OUTSIDE = re.compile(r"\benviron\b|\bgetenv\b|\bputenv\b|\binput\(|"
                           r"^\s*(?:import|from)\s+(?:socket|ssl|urllib|http|requests|httpx|aiohttp|subprocess|"
                           r"getpass|netrc|keyring|boto3|botocore|huggingface_hub|wandb)\b", re.M)

ARGV_FILES = {"experiments/correlated.py", "experiments/correlated_review.py", "experiments/lookup_independent.py",
              "experiments/lookup_optimum.py", "experiments/overfit_check.py", "experiments/pilot.py",
              "experiments/real_google.py", "experiments/scaling.py"}
OPTIONS = {"experiments/cos2phi_pilot.py": {"--d", "--eta", "--p", "--code", "--basis", "--out", "--lookup"},
           "experiments/drift_gap.py": {"--controls", "--grid", "--out", "--only"}}


# sha256 of every .py and .sh file but this one (path and text), as the census above counted them. A changed, new or
# removed file fails until the census is redone and this value updated: the patterns below are that census, they do
# not see every way an input could enter (os.system, sys.stdin, "import os, subprocess", a module not listed).
CENSUS_AT = "d307ee422a41dfbbbc9d7e549c20e5e19435ce96e3d2382b0e53e83b87ba25c3"


def census_digest():
    files = dict(sources(".py"), **sources(".sh"))
    return hashlib.sha256(b"".join(p.encode() + b"\0" + files[p].encode("utf-8") + b"\0"
                                   for p in sorted(files) if p != "tests/test_secrets.py")).hexdigest()


def sources(ext):
    out = {}
    for base, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in ("results", "__pycache__")]
        for n in files:
            if n.endswith(ext):
                p = os.path.join(base, n)
                with open(p, encoding="utf-8") as fh:
                    out[os.path.relpath(p, ROOT).replace(os.sep, "/")] = fh.read()
    return out


def options(text):
    return set(re.findall(r"""add_argument\(\s*["'](--[\w-]+)""", text))


def shell_variables_read(text):
    """Variables a script reads but does not set itself (its own loop variables and assignments are not inputs)."""
    used = set(re.findall(r"\$\{?([A-Za-z_]\w*)", text))
    set_here = set(re.findall(r"^\s*([A-Za-z_]\w*)=", text, re.M)) | set(re.findall(r"\bfor\s+(\w+)\s+in\b", text))
    set_here |= set(re.findall(r";\s*([A-Za-z_]\w*)=", text)) | set(re.findall(r"&&\s*([A-Za-z_]\w*)=", text))
    defaults = set(re.findall(r"\$\{([A-Za-z_]\w*):-", text))
    return (used - set_here) | defaults


def test_the_search_finds():
    """Positive control: each probe finds what it is there to find."""
    for line in ("import os; k = os.environ['GITHUB_TOKEN']", "os.getenv('PW')", "x = input('password: ')",
                 "import urllib.request", "from http import client", "import requests", "import subprocess",
                 "import getpass", "from keyring import get_password", "import netrc", "import boto3"):
        assert READS_OUTSIDE.search(line), line
    assert not READS_OUTSIDE.search("import numpy as np\nfrom qecnd.data import sample")
    assert options('ap.add_argument("--token", required=True)') == {"--token"}
    assert shell_variables_read('PY=${PY:-python}\nfor x in 1; do echo "$x $TOKEN"; done') == {"PY", "TOKEN"}
    leaky = subprocess.run([sys.executable, "-I", "-c", "import os; print(os.environ.get('GITHUB_TOKEN'))"],
                           capture_output=True, timeout=60, env=dict(os.environ, GITHUB_TOKEN=TOKEN))
    assert TOKEN.encode() in leaky.stdout
    assert len(TOKEN) == 40


def test_the_census_is_of_these_files():
    assert census_digest() == CENSUS_AT, "a .py or .sh file changed: redo the census, then set CENSUS_AT = " + census_digest()


def test_no_python_file_reads_the_environment_network_or_a_credential():
    src = sources(".py")
    assert "qecnd/data.py" in src and "experiments/real_google.py" in src and len(src) >= 20, sorted(src)
    found = {p: m.group() for p, t in src.items() if p != "tests/test_secrets.py" for m in [READS_OUTSIDE.search(t)] if m}
    assert found == {}, found


def test_the_command_line_inputs_are_the_counted_ones():
    src = {p: t for p, t in sources(".py").items() if p != "tests/test_secrets.py"}
    assert {p for p, t in src.items() if "sys.argv" in t} == ARGV_FILES, sorted(p for p, t in src.items() if "sys.argv" in t)
    assert {p: options(t) for p, t in src.items() if options(t)} == OPTIONS
    assert {p for p, t in src.items() if "argparse" in t} == set(OPTIONS)


def test_the_shell_script_reads_only_PY():
    sh = sources(".sh")
    assert set(sh) == {"experiments/cos2phi_grid.sh"}, sorted(sh)
    assert shell_variables_read(sh["experiments/cos2phi_grid.sh"]) == {"PY"}


def test_a_token_in_the_environment_does_not_come_out():
    """End to end on the one program that runs without the pinned dependencies: a token in its environment is in
    none of its output (the control above shows the same search finds it when a program prints it)."""
    env = dict(os.environ, GITHUB_TOKEN=TOKEN, HF_TOKEN=TOKEN, PY=TOKEN, HTTPS_PROXY="https://u:%s@proxy.invalid" % TOKEN)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "experiments", "cos2phi_summary.py")], capture_output=True,
                       timeout=300, env=env, cwd=ROOT, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stderr
    with open(os.path.join(ROOT, "results", "cos2phi", "SUMMARY.md"), "rb") as fh:
        assert r.stdout == fh.read().replace(b"\r\n", b"\n")      # the published summary, byte for byte
    # where the standard output is not UTF-8 (Windows: the code page) the summary is the same bytes
    r2 = subprocess.run([sys.executable, os.path.join(ROOT, "experiments", "cos2phi_summary.py")], capture_output=True,
                        timeout=300, env=dict(env, PYTHONIOENCODING="cp1252"), cwd=ROOT, stdin=subprocess.DEVNULL)
    assert (r2.returncode, r2.stdout) == (0, r.stdout), r2.stderr
    for piece in [TOKEN[i:i + 12] for i in range(len(TOKEN) - 11)]:
        assert piece.encode() not in r.stdout + r.stderr, piece


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
