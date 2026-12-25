from app.services import workspace as workspace_service
from app.services.parser.whatsapp import parse_whatsapp_export
import json

EXPORT = "".join(f"9/{d}/26, 10:00 - {'Asha' if d % 2 else 'Ben'}: msg {d}\n" for d in range(1, 29))


def test_reindex_keeps_person_ids_and_trained_persona(tmp_path, monkeypatch):
    monkeypatch.setattr("app.services.workspace.workspace_path", lambda _id: tmp_path)
    messages = parse_whatsapp_export(EXPORT).messages
    first = workspace_service.build_people_from_messages("ws", messages)
    asha_id = next(pid for pid, r in first.items() if r["displayName"] == "Asha")
    path = tmp_path / "people" / f"{asha_id}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record.update(personaStatus="ready_model", ollamaModelName="gemini", personalityNotes="dry wit")
    path.write_text(json.dumps(record), encoding="utf-8")

    second = workspace_service.build_people_from_messages("ws", messages)

    assert set(second) == set(first)
    assert second[asha_id]["personaStatus"] == "ready_model"
    assert second[asha_id]["ollamaModelName"] == "gemini"
    assert second[asha_id]["personalityNotes"] == "dry wit"
    assert len(list((tmp_path / "people").glob("*.json"))) == 2
