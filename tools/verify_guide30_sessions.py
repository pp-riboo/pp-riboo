"""Read-only aggregate of project test sessions; no session/capture identifiers exported."""
from pathlib import Path
import sqlite3,json
root=Path(__file__).resolve().parents[1]
db=root/'server/var-guide30/guide.sqlite3'
c=sqlite3.connect(db.as_uri()+'?mode=ro',uri=True)
c.row_factory=sqlite3.Row
rows=c.execute("SELECT * FROM guide_sessions WHERE guide_id=? ORDER BY created_at",('lego-21340-comet',)).fetchall()
report={'synthetic_fixture_test_only':True,'sessions':[]}
for state in rows:
    inspections=c.execute('SELECT * FROM inspections WHERE session_id=? ORDER BY created_at',(state['id'],)).fetchall()
    events=[]
    for r in inspections:
        parent=next((p for p in inspections if p['id']==r['parent_inspection_id']),None)
        events.append(dict(step=r['step_id'],status=r['status'],source=r['source'],real_approval=bool(r['can_advance']),
                           reinspection=parent is not None,new_capture_after_parent=parent is not None and r['capture_id']!=parent['capture_id']))
    assert not state['completed'] and json.loads(state['verified_step_ids'])==[]
    assert not any(e['real_approval'] for e in events)
    report['sessions'].append(dict(mode=state['mode'],analysis_mode=state['analysis_mode'],fixture_completed=bool(state['fixture_completed']),
         fixture_verified_steps=json.loads(state['fixture_verified_step_ids']),real_verified_steps=[],real_completed=False,events=events))
c.close()
(root/'docs/guide30-session-verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print('Verified project sessions:',len(rows),'Real approvals: 0; exported no session or capture IDs.')
