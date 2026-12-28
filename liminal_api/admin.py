"""Admin CLI for API keys and credits (run on the server). The web app's admin page does the same work (/admin).

    python -m liminal_api.admin create-key --name acme --credit 5     # prints the key ONCE; store it safely
    python -m liminal_api.admin top-up --name acme --amount 20
    python -m liminal_api.admin disable --name acme | enable --name acme
    python -m liminal_api.admin list
    python -m liminal_api.admin usage --name acme

Memory limits and prices, changed while the server runs (for every key, or for one with --name):
    python -m liminal_api.admin settings [--name acme]                 # current values and where each comes from
    python -m liminal_api.admin set memory-cap 50000 [--name acme]     # records a key may hold; `off` = no cap
    python -m liminal_api.admin set memory-billing off [--name acme]   # or `on`
    python -m liminal_api.admin set memory-record-price 0.01           # USD per 1,000 records stored
    python -m liminal_api.admin set memory-current-price 0.05          # USD per 1,000 facts asked for
    python -m liminal_api.admin reset memory-cap [--name acme]         # back to the server's or the default value

Moving from SQLite to Postgres (set DATABASE_URL first, and copy before the new server takes traffic):
    python -m liminal_api.admin copy-memory --source liminal_api/memory.db [--dry-run]    # safe to repeat; the file stays

Web-app accounts (one balance shared by all of the account's keys; passwords are asked for, never put on the command line):
    python -m liminal_api.admin create-account --email a@example.com --credit 5
    python -m liminal_api.admin top-up-account --email a@example.com --amount 20
    python -m liminal_api.admin set-password --email a@example.com     # forgotten password; signs out every browser
    python -m liminal_api.admin accounts
"""
import argparse, getpass, json

from liminal_api import accounts as A
from liminal_api import billing as B


def _new_password() -> str:
    pw = getpass.getpass("new password: ")
    if pw != getpass.getpass("again: "):
        raise SystemExit("the passwords do not match")
    return pw


def main():
    p = argparse.ArgumentParser(); sp = p.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("create-key"); c.add_argument("--name", required=True); c.add_argument("--credit", type=float, default=0)
    t = sp.add_parser("top-up"); t.add_argument("--name", required=True); t.add_argument("--amount", type=float, required=True)
    for n in ("disable", "enable", "usage"):
        sp.add_parser(n).add_argument("--name", required=True)
    sp.add_parser("list"); sp.add_parser("accounts")
    ca = sp.add_parser("create-account"); ca.add_argument("--email", required=True); ca.add_argument("--credit", type=float, default=0)
    ta = sp.add_parser("top-up-account"); ta.add_argument("--email", required=True); ta.add_argument("--amount", type=float, required=True)
    sp.add_parser("set-password").add_argument("--email", required=True)
    sp.add_parser("settings").add_argument("--name")
    st = sp.add_parser("set"); st.add_argument("setting", choices=B.SETTINGS); st.add_argument("value"); st.add_argument("--name")
    rs = sp.add_parser("reset"); rs.add_argument("setting", choices=B.SETTINGS); rs.add_argument("--name")
    cm = sp.add_parser("copy-memory"); cm.add_argument("--source", required=True); cm.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.cmd == "create-key":
        try:
            print(f"key for {a.name} (shown once): {B.create_key(a.name, a.credit)}")
        except ValueError as e:
            raise SystemExit(str(e))
    elif a.cmd == "top-up":
        try:
            print(f"{a.name}: balance ${B.top_up(a.name, a.amount):.4f}")
        except ValueError as e:
            raise SystemExit(str(e))
    elif a.cmd in ("disable", "enable"):
        B.set_active(a.name, a.cmd == "enable"); print(f"{a.name}: {a.cmd}d")
    elif a.cmd == "usage":
        print(json.dumps(B.admin_usage(a.name), indent=1))
    elif a.cmd in ("settings", "set", "reset"):
        try:
            if a.cmd == "set":
                B.set_setting(a.setting, a.value, a.name)
            elif a.cmd == "reset":
                B.reset_setting(a.setting, a.name)
            print(json.dumps(B.show_settings(a.name), indent=1))
        except KeyError:
            raise SystemExit(f"no key named {a.name}")
        except ValueError as e:
            raise SystemExit(str(e))
    elif a.cmd == "copy-memory":
        from liminal_api.copy_memory import CopyError, copy
        try:
            print(json.dumps(copy(a.source, a.dry_run), indent=1))
        except CopyError as e:
            raise SystemExit(str(e))
    elif a.cmd == "accounts":
        print(json.dumps(A.list_accounts(), indent=1))
    elif a.cmd in ("create-account", "top-up-account", "set-password"):
        try:
            if a.cmd == "create-account":
                A.create_account(a.email, _new_password(), a.credit, by=B.CLI); print(f"{a.email}: account created")
            elif a.cmd == "top-up-account":
                print(f"{a.email}: balance ${A.top_up(a.email, a.amount):.4f}")
            else:
                A.set_password(a.email, _new_password()); print(f"{a.email}: password changed, all sessions signed out")
        except A.AccountError as e:
            raise SystemExit(str(e))
    else:
        print(json.dumps(B.list_keys(), indent=1))


if __name__ == "__main__":
    main()
