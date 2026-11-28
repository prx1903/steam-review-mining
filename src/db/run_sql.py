"""Runs a .sql file (or one query) with the connection settings from .env.

Use this instead of typing the password into psql; the password comes from .env.

Usage (from the repo root):
    python src/db/run_sql.py src/db/schema.sql
    python src/db/run_sql.py src/db/views.sql
    python src/db/run_sql.py -c "SELECT * FROM v_scores WHERE split_name='test'"
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from db.config import connect  # noqa: E402


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "-c":
        sql, path = sys.argv[2], "query"
    elif len(sys.argv) == 2:
        path = Path(sys.argv[1])
        if not path.exists():
            raise SystemExit(f"{path} not found. Are you in the repo folder? (cd /d C:\\Users\\prxjk\\steam-review-mining)")
        sql = path.read_text(encoding="utf-8")
    else:
        raise SystemExit('Usage: python src/db/run_sql.py <file.sql>   or   -c "SELECT ..."')

    with connect() as conn:
        with conn.cursor() as cur:
            # Without parameters, Postgres runs several statements in one call.
            cur.execute(sql)
            if cur.description:  # if the last statement returns rows (SELECT), print them as a table
                import pandas as pd
                kolonlar = [d[0] for d in cur.description]
                print(pd.DataFrame(cur.fetchall(), columns=kolonlar).to_string(index=False))
        conn.commit()
        for n in conn.notices:
            print("  notice:", n.strip())
    print(f"Done: {path}")


if __name__ == "__main__":
    main()
