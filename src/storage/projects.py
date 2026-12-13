"""会话的轻量分组。成员关系不产生原文读取授权。"""

# 每个普通会话都在 sessions 表登记。NULL 表示未分组，旧库自动归入此范围。
PEERS = """SELECT s.name FROM sessions s LEFT JOIN project_sessions p ON p.session=s.name
    WHERE p.project IS (SELECT project FROM project_sessions WHERE session=?)"""


def migrate(db):
    db.execute("""CREATE TABLE IF NOT EXISTS projects (
        id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE)""")
    db.execute("""CREATE TABLE IF NOT EXISTS project_sessions (
        session TEXT PRIMARY KEY REFERENCES sessions(name), project INTEGER NOT NULL REFERENCES projects(id))""")
    db.execute("CREATE INDEX IF NOT EXISTS project_members ON project_sessions(project)")


def listing(store):
    return [
        dict(r)
        for r in store.db.execute("""SELECT p.id,p.name,COUNT(s.session) AS members
        FROM projects p LEFT JOIN project_sessions s ON s.project=p.id GROUP BY p.id ORDER BY p.name""")
    ]


def move(store, session, target):
    if target is not None and (
        type(target) is not int
        or not store.db.execute("SELECT 1 FROM projects WHERE id=?", (target,)).fetchone()
    ):
        raise ValueError("目标项目不存在，请刷新")
    if not store.db.execute("SELECT 1 FROM sessions WHERE name=?", (session,)).fetchone():
        raise ValueError("请先创建或保存此会话")
    old = store.db.execute("SELECT project FROM project_sessions WHERE session=?", (session,)).fetchone()
    if (old[0] if old else None) == target:
        return
    if store.db.execute("SELECT 1 FROM history_grants WHERE session=?", (session,)).fetchone():
        store.access_event("revoke", session)
    if target is None:
        store.db.execute("DELETE FROM project_sessions WHERE session=?", (session,))
    else:
        store.db.execute(
            """INSERT INTO project_sessions VALUES (?,?) ON CONFLICT(session)
            DO UPDATE SET project=excluded.project""",
            (session, target),
        )
    store.access_event("project", session)


def manage(store, session, body):
    action = body.get("action")
    with store.write_transaction():
        pid = body.get("id")
        if action == "move":
            move(store, session, pid)
        elif action in ("create", "rename"):
            name = body.get("name")
            if not isinstance(name, str) or not name.strip() or len(name) > 100:
                raise ValueError("项目名称应为 1 至 100 个字符")
            name = name.strip()
            if store.db.execute(
                "SELECT 1 FROM projects WHERE name=? AND id IS NOT ?",
                (name, pid if action == "rename" else None),
            ).fetchone():
                raise ValueError("已有同名项目")
            if action == "create":
                pid = store.db.execute("INSERT INTO projects(name) VALUES (?)", (name,)).lastrowid
            elif not store.db.execute("UPDATE projects SET name=? WHERE id=?", (name, pid)).rowcount:
                raise ValueError("项目已移除")
        elif action == "dissolve":
            for member in store.db.execute(
                "SELECT session FROM project_sessions WHERE project=?", (pid,)
            ).fetchall():
                move(store, member[0], None)
            store.db.execute("DELETE FROM projects WHERE id=?", (pid,))
        else:
            raise ValueError("未知项目操作")
    return {"id": pid}
