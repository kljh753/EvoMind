"""网页会话搜索、显示名、项目归属和可恢复移除。"""

from uuid import uuid4

from evomind.storage.projects import move
from evomind.storage.values import text_field


def session_list(store, search=""):
    return [
        dict(r)
        for r in store.db.execute(
            """SELECT s.name AS id,COALESCE(d.title,s.name) AS title, p.project,
        MAX(COALESCE(d.touched,''),COALESCE((SELECT MAX(t.started_at) FROM turns t WHERE t.session=s.name),'')) AS recent
        FROM sessions s LEFT JOIN session_display d ON s.name=d.session LEFT JOIN project_sessions p ON p.session=s.name WHERE COALESCE(d.hidden,0)=0
        AND (instr(lower(COALESCE(d.title,s.name)),lower(?)) OR EXISTS (
        SELECT 1 FROM turns t LEFT JOIN events e ON e.id=t.run_id WHERE t.session=s.name AND
        (instr(lower(t.user_text),lower(?)) OR instr(lower(e.value),lower(?)))))
        ORDER BY recent DESC,s.name""",
            (search, search, search),
        )
    ]


def session_change(store, session, body):
    action = body.get("action")
    if action == "create":
        session = "chat-" + uuid4().hex[:12]
    if action not in ("create", "rename", "remove", "restore"):
        raise ValueError("未知会话操作")
    with store.write_transaction():
        if action == "create":
            store.db.execute("INSERT INTO sessions(name) VALUES (?)", (session,))
        elif not store.db.execute("SELECT 1 FROM sessions WHERE name=?", (session,)).fetchone():
            raise ValueError("找不到该会话")
        old = store.db.execute("SELECT title FROM session_display WHERE session=?", (session,)).fetchone()
        title = text_field(body, "title", 150) if action in ("create", "rename") else old[0] if old else session
        store.db.execute(
            """INSERT INTO session_display VALUES (?,?,?,?) ON CONFLICT(session) DO UPDATE
            SET title=excluded.title,hidden=excluded.hidden,touched=excluded.touched""",
            (session, title, int(action == "remove"), store.clock().isoformat()),
        )
        if action == "create" and body.get("project") is not None:
            move(store, session, body["project"])
    return {"session": session}
