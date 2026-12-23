"""Admin CLI for API keys and credits (run on the server).

    python -m liminal_api.admin create-key --name acme --credit 5     # prints the key ONCE; store it safely
    python -m liminal_api.admin top-up --name acme --amount 20
    python -m liminal_api.admin disable --name acme | enable --name acme
    python -m liminal_api.admin list
    python -m liminal_api.admin usage --name acme
"""
import argparse, json

from liminal_api import billing as B


def main():
    p = argparse.ArgumentParser(); sp = p.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("create-key"); c.add_argument("--name", required=True); c.add_argument("--credit", type=float, default=0)
    t = sp.add_parser("top-up"); t.add_argument("--name", required=True); t.add_argument("--amount", type=float, required=True)
    for n in ("disable", "enable", "usage"):
        sp.add_parser(n).add_argument("--name", required=True)
    sp.add_parser("list")
    a = p.parse_args()
    if a.cmd == "create-key":
        print(f"key for {a.name} (shown once): {B.create_key(a.name, a.credit)}")
    elif a.cmd == "top-up":
        print(f"{a.name}: balance ${B.top_up(a.name, a.amount):.4f}")
    elif a.cmd in ("disable", "enable"):
        B.set_active(a.name, a.cmd == "enable"); print(f"{a.name}: {a.cmd}d")
    elif a.cmd == "usage":
        print(json.dumps(B.admin_usage(a.name), indent=1))
    else:
        print(json.dumps(B.list_keys(), indent=1))


if __name__ == "__main__":
    main()
