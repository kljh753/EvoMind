"""An editable head and a separately selected runtime version, scoped at creation."""

import json

from evomind.memory.notes import scope_for
from .packages import intact


def initialize(db):
    db.execute("""CREATE TABLE IF NOT EXISTS method_controls (
        method INTEGER PRIMARY KEY REFERENCES methods(id) ON DELETE CASCADE,
        scope TEXT NOT NULL, active_version INTEGER, locked INTEGER NOT NULL DEFAULT 0,
        FOREIGN KEY (method,active_version) REFERENCES method_versions(method,version))""")
    # v22 has no scope on a method. Freeze the source scope once, not on every read.
    db.execute("""INSERT INTO method_controls(method,scope,active_version)
        SELECT m.id,COALESCE('project:'||p.project,'workspace'),
               CASE WHEN m.state='enabled' THEN m.version END
        FROM methods m LEFT JOIN events e ON m.source=e.id
        LEFT JOIN project_sessions p ON p.session=e.session
        WHERE NOT EXISTS (SELECT 1 FROM method_controls c WHERE c.method=m.id)""")


def bind(store, session, mid):
    store.db.execute("INSERT INTO method_controls(method,scope) VALUES (?,?)", (mid, scope_for(store, session)))


def method_rows(store, session=None, *, active=False):
    version = "c.active_version" if active else "m.version"
    return store.db.execute(f"""SELECT m.id,m.source,v.version,m.version AS head_version,m.state,v.name,v.terms,v.steps,v.tools,
        c.scope,c.active_version,c.locked,v.metadata,e.session,COALESCE(e.time,i.imported_at) AS created,
        CASE WHEN i.method IS NULL THEN 'run'
             WHEN json_extract(v.metadata,'$.origin')='builtin' THEN 'builtin' ELSE 'imported' END AS origin
        FROM methods m JOIN method_controls c ON c.method=m.id
        JOIN method_versions v ON v.method=m.id AND v.version={version}
        LEFT JOIN events e ON e.id=m.source LEFT JOIN method_imports i ON i.method=m.id
        WHERE m.state!='deleted' AND (e.id IS NOT NULL OR i.method IS NOT NULL)
          AND c.scope=? ORDER BY m.id DESC""", (scope_for(store, session),))


def source_available(store, row):
    metadata = json.loads(row["metadata"])
    if row["origin"] in ("imported","builtin"):
        return intact(store,metadata)
    if metadata.get("learning_sources"):
        from .optimizer import evidence_available
        if not evidence_available(store,row["scope"],metadata):
            return False
        if row["source"] in metadata["learning_sources"]:
            return True
    if row["scope"] != scope_for(store, row["session"]):
        return False
    if not store.completed_turns(row["session"], 1, source=row["source"]):
        return False
    return not store.db.execute("""SELECT 1 FROM memory_access_log l JOIN events e ON e.id=?
        WHERE l.action='revoke' AND l.session=e.session AND l.time>=e.time
          AND NOT EXISTS (SELECT 1 FROM history_grants WHERE session=e.session AND through_id>=e.id)""",
                                (row["source"],)).fetchone()


def set_state(store, row, action):
    mid = row["id"]
    if action in ("lock", "unlock"):
        store.db.execute("UPDATE method_controls SET locked=? WHERE method=?", (int(action == "lock"), mid))
        return
    if action == "reject" and row["state"] != "candidate":
        raise ValueError("只能拒绝待审核版本。")
    if action == "enable":
        if row["state"] == "rejected":
            raise ValueError("不能启用已拒绝的版本，请修订为新候选。")
        if not source_available(store, row):
            raise ValueError("技能来源已不可用。")
        store.db.execute("UPDATE method_controls SET active_version=? WHERE method=?", (row["version"], mid))
        state = "enabled"
    elif action == "reject":
        # The head may move on to a new candidate. Keep the decision on this version.
        store.db.execute("""UPDATE method_versions SET metadata=json_set(metadata,'$.review','rejected')
            WHERE method=? AND version=?""", (mid, row["version"]))
        state = "rejected"
    else:
        store.db.execute("UPDATE method_controls SET active_version=NULL WHERE method=?", (mid,))
        state = "deleted" if action == "delete" else (
            row["state"] if row["state"] in ("candidate", "rejected") else "disabled")
    store.db.execute("UPDATE methods SET state=? WHERE id=?", (state, mid))
