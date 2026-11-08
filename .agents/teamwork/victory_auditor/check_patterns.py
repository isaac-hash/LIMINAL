import os
import re

patterns = [
    re.compile(r"0\.8900"),
    re.compile(r"0\.3139"),
    re.compile(r"0\.2500"),
    re.compile(r"0\.244"),
    re.compile(r"split\s*==\s*['\"]test['\"]"),
    re.compile(r"is_test"),
    re.compile(r"mock", re.IGNORECASE),
    re.compile(r"dummy", re.IGNORECASE),
    re.compile(r"lookup_table", re.IGNORECASE),
    re.compile(r"hardcoded", re.IGNORECASE),
]

dirs_to_check = ['src', 'scripts']
findings = []

for d in dirs_to_check:
    for root, _, files in os.walk(d):
        for f in files:
            if f.endswith('.py'):
                path = os.path.join(root, f)
                with open(path, 'r', encoding='utf-8') as fp:
                    lines = fp.readlines()
                for idx, line in enumerate(lines, 1):
                    for pat in patterns:
                        if pat.search(line):
                            findings.append((path, idx, line.strip()))

print(f"Total findings: {len(findings)}")
for p, idx, l in findings:
    print(f"{p}:{idx} -> {l}")
