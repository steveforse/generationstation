import importlib.util
import sys
from pathlib import Path

import pytest

from generationstation.plugins.decide import DecidePlugin
from generationstation.runtimes import SettingsError, describe_runtime, parse_catalog, validate_inputs

WORKERS = Path(__file__).resolve().parents[2] / "workers"
plugin = DecidePlugin()


def worker(name):
    sys.path.insert(0, str(WORKERS))
    spec = importlib.util.spec_from_file_location(name, WORKERS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def problems(**values):
    return plugin.check_inputs(None, values, {})


def test_choice_needs_two_different_options():
    assert problems(question_type="choose", options="billing") != []
    assert problems(question_type="choose", options="billing\nBilling: again") != []
    assert problems(question_type="choose", options="billing: charges\nshipping") == []
    assert problems(question_type="choose", options="\n".join(f"o{i}" for i in range(256))) != []
    assert problems(question_type="choose", options="\n".join(f"o{i}" for i in range(255))) == []


def test_scale_and_yes_no_rules():
    assert problems(question_type="score", levels="calm") != []
    assert problems(question_type="score", levels="calm\nangry") == []
    assert problems(question_type="yesno", instructions="Wants a refund?") == []


def test_question_and_answer_shapes():
    decide = worker("decide_worker")
    question, names = decide.question_for({"question_type": "choose", "instructions": "Which team?", "options": "billing: charges\nshipping"})
    assert question["criteria"] == {"billing": "charges", "shipping": "shipping"} and names == ["billing", "shipping"]
    answer = decide.normal({"type": "noul"}, {"noul": 0.9})
    assert answer["confidence"] == 0.8  # chance-corrected, as System One reports it
    scored = decide.normal({"type": "score"}, {"score": 1.6, "probabilities": {"0": 0.1, "1": 0.3, "2": 0.6}})
    assert scored["score"] == 2 and scored["expected_level"] == 1.6


def test_result_page_marks_close_calls():
    render = worker("decide_render")
    question = {"type": "choice", "instructions": "Which team?"}
    close = render.render(question, {"type": "choice", "choice": "a", "confidence": 0.1, "probabilities": {"a": 0.52, "b": 0.48}})
    assert "Close call" in close and "52.0%" in close
    sure = render.render(question, {"type": "choice", "choice": "a", "confidence": 0.9, "probabilities": {"a": 0.95, "b": 0.05}})
    assert "Close call" not in sure


def test_system_one_route_answers_and_refuses_in_the_hosted_apis_shapes():
    decide = worker("decide_worker")
    seen = {}

    def fake(state, questions, images):
        seen.update(state=state, questions=questions, images=images)
        return {"q": {"type": "noul", "noul": 0.9}}, 12, 3.0
    model = {"name": "Test model", "decide": fake}
    post = lambda body, m=model: decide.systemone(m, "POST", "/v1/systemone", json_bytes(body))
    json_bytes = lambda value: __import__("json").dumps(value).encode()
    status, payload = post({"state": "hello", "questions": {"q": {"type": "noul", "instructions": "Hi?"}}})
    assert status == 200 and payload["answers"]["q"]["noul"] == 0.9 and payload["usage"] == {"input_tokens": 12, "output_tokens": 0}
    assert payload["model"] == "Test model" and seen["images"] == []
    assert decide.systemone(model, "GET", "/healthz", None) == (200, {"ok": True, "model": "Test model"})
    assert decide.systemone(model, "GET", "/other", None) is None  # not this API's path: the worker's own protocol answers
    assert post({"questions": {}})[0] == 400  # no state
    assert post({"state": "x", "questions": {"q": {"type": "bogus"}}})[0] == 400  # Karpo-style silent fall-through is refused here
    options = {f"o{i}": "" for i in range(256)}
    assert post({"state": "x", "questions": {"q": {"type": "choice", "criteria": options}}})[0] == 400
    assert decide.systemone(None, "POST", "/v1/systemone", b"{}")[0] == 503  # still loading


def test_only_models_that_read_pictures_have_a_picture_field():
    def entry(engine):
        return {"kind": "decide", "name": engine, "workload": "decision", "port": 8400, "python": "p", "output_dir": "o", "default_preset": "x",
                "presets": {"x": {"name": "x", "gpus": [0], "options": {"engine": engine, "model_dir": "m"}, "settings": {},
                                  "estimate": {"ram_gib": 1, "gpu_min_free_gib": {}}}}}
    catalog = parse_catalog({"runtimes": {"sees": entry("mlx_decision"), "text": entry("torchcast")}})
    fields = lambda key: [item["key"] for item in next(mode for mode in describe_runtime(key, catalog.runtimes[key], [])["generation"]["modes"]
                                                      if mode["key"] == "one")["inputs"]]
    assert "pictures" in fields("sees") and "pictures" not in fields("text")
    inputs = {"state": "hello", "question_type": "yesno", "instructions": "Is it?", "pictures": []}
    validate_inputs(plugin, inputs, None, catalog.runtimes["sees"])
    with pytest.raises(SettingsError, match="pictures is not an input"):
        validate_inputs(plugin, inputs, None, catalog.runtimes["text"])


def test_the_question_options_and_levels_are_required_where_they_apply():
    from generationstation.runtimes import validate_inputs as check

    def refused(**values):
        with pytest.raises(SettingsError) as caught:
            check(plugin, {"state": "hello", **values})
        return " ".join(caught.value.errors)
    assert "Ask is required" in refused(question_type="yesno")
    assert "Options is required" in refused(question_type="choose", instructions="Which?")
    assert "Scale levels is required" in refused(question_type="score", instructions="How angry?")
    ok = check(plugin, {"state": "hello", "question_type": "yesno", "instructions": "Is it?"})
    assert "options" not in ok and "levels" not in ok  # fields that do not apply to the question are not asked for


# ----- a spreadsheet of situations (the batch tab) -----

def uploads(records):
    return lambda upload_id: records.get(upload_id)


SHEET = {"id1": {"kind": "document", "name": "tickets.csv"}, "tsv": {"kind": "document", "name": "tickets.tsv"},
         "pdf": {"kind": "document", "name": "tickets.pdf"}, "png": {"kind": "image", "name": "tickets.png"}}
BATCH = {"mode": "batch", "column": "ticket", "question_type": "yesno", "instructions": "Wants a refund?"}


def test_the_spreadsheet_field_takes_csv_and_tsv_files_only():
    from generationstation.runtimes import validate_inputs as check
    for good in ("id1", "tsv"):
        assert check(plugin, {**BATCH, "table": [good]}, uploads(SHEET))["column"] == "ticket"
    for bad in ("pdf", "png"):
        with pytest.raises(SettingsError, match="takes only spreadsheet"):
            check(plugin, {**BATCH, "table": [bad]}, uploads(SHEET))
    with pytest.raises(SettingsError, match="Spreadsheet is required"):
        check(plugin, BATCH, uploads(SHEET))
    with pytest.raises(SettingsError, match="Situation column is required"):
        check(plugin, {"mode": "batch", "table": ["id1"], "question_type": "yesno", "instructions": "Refund?"}, uploads(SHEET))


def test_the_batch_tab_is_not_a_chat_tool():
    assert plugin.modes["batch"].chat is False and plugin.modes["one"].chat is True


class FakeJob:
    def __init__(self, tmp_path, cancel_at=None):
        self.dir, self.cancel_at, self.outputs, self.details, self.progress, self.reports = tmp_path, cancel_at, {}, {}, None, []
        self.dir.mkdir(exist_ok=True)

    def report(self, text):
        self.reports.append(text)
        if self.cancel_at and len(self.reports) >= self.cancel_at:
            import gs_worker
            raise gs_worker.JobCancelled()
        self.progress = text

    def detail(self, **values):
        self.details.update(values)

    def output(self, name, mime):
        self.outputs[name] = mime
        return self.dir / name


def run_batch(tmp_path, text, answer, name="tickets.csv", inputs=None, cancel_at=None):
    decide = worker("decide_worker")
    tmp_path.mkdir(parents=True, exist_ok=True)
    sheet = tmp_path / name
    sheet.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
    seen = []

    def fake(state, questions, images):
        seen.append(state)
        return {"q": answer(state)}, 5, 1.0
    job = FakeJob(tmp_path / "out", cancel_at)
    values = {**BATCH, "table": [{"path": str(sheet), "original": name}], **(inputs or {})}
    decide.run_batch({"engine": "test", "name": "Test model", "decide": fake}, values, job)
    return job, seen


def rows_of(job):
    import csv
    with (job.dir / "results.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.reader(handle))


def refund(state):
    return {"type": "noul", "noul": 0.9 if "refund" in state else 0.05}


def test_a_spreadsheet_gets_one_answer_per_row_with_the_original_columns_kept(tmp_path):
    job, seen = run_batch(tmp_path, "id,ticket\n1,Please refund me\n2,\"Where is my order, please?\"\n3,\n", refund)
    table = rows_of(job)
    assert table[0] == ["id", "ticket", "row_status", "decision", "probability", "close_call", "p_yes"]
    assert table[1] == ["1", "Please refund me", "ok", "yes", "0.9000", "no", "0.9000"]
    assert table[2][:2] == ["2", "Where is my order, please?"] and table[2][2:4] == ["ok", "no"] and table[2][4] == "0.9500"
    assert table[3] == ["3", "", "empty", "", "", "", ""]
    assert seen == ["Please refund me", "Where is my order, please?"]  # the empty row was never sent to the model
    assert list(job.outputs) == ["result.md", "results.csv", "decision.json"]
    assert job.reports == ["Row 1 of 3", "Row 2 of 3", "Row 3 of 3"] and job.progress == "Done"
    assert job.details["answered"] == 2 and job.details["skipped"] == 1
    page = (job.dir / "result.md").read_text(encoding="utf-8")
    assert "2 of 3 rows answered" in page and "| yes | 1 |" in page and "1 row with no text in ticket" in page
    summary = __import__("json").loads((job.dir / "decision.json").read_text(encoding="utf-8"))
    assert summary["counts"] == {"yes": 1, "no": 1} and summary["stopped_at"] is None


def test_a_choice_adds_a_column_for_each_option_and_flags_close_calls(tmp_path):
    def answer(state):
        close = "unsure" in state
        probabilities = {"billing": 0.5, "shipping": 0.45} if close else {"billing": 0.9, "shipping": 0.1}
        return {"type": "choice", "choice": "billing", "probabilities": probabilities}
    job, _ = run_batch(tmp_path, "ticket\nsure\nunsure\n", answer,
                       inputs={"question_type": "choose", "options": "billing: charges\nshipping"})
    table = rows_of(job)
    assert table[0][1:] == ["row_status", "decision", "probability", "close_call", "p_billing", "p_shipping"]
    assert table[1][1:] == ["ok", "billing", "0.9000", "no", "0.9000", "0.1000"]
    assert table[2][4] == "yes" and job.details["close_calls"] == 1


def test_a_scale_gets_the_level_name_and_the_expected_level(tmp_path):
    job, _ = run_batch(tmp_path, "ticket\nugh\n", lambda state: {"type": "score", "score": 1.6, "probabilities": {"0": 0.1, "1": 0.2, "2": 0.7}},
                       inputs={"question_type": "score", "levels": "calm\nannoyed\nangry"})
    header, row = rows_of(job)[0], rows_of(job)[1]
    assert header[1:] == ["row_status", "decision", "probability", "close_call", "p_calm", "p_annoyed", "p_angry", "expected_level"]
    assert row[1:] == ["ok", "angry", "0.7000", "no", "0.1000", "0.2000", "0.7000", "1.6000"]


def test_a_column_that_is_already_named_decision_is_not_overwritten(tmp_path):
    job, _ = run_batch(tmp_path, "ticket,decision\nrefund,old\n", refund)
    header = rows_of(job)[0]
    assert header[:2] == ["ticket", "decision"] and "decision_2" in header and rows_of(job)[1][1] == "old"


def test_bom_semicolons_and_tabs_are_read(tmp_path):
    for name, text in (("a.csv", b"\xef\xbb\xbfticket;id\nrefund;1\n"), ("b.tsv", b"ticket\tid\nrefund\t1\n"), ("c.csv", b"ticket\tid\nrefund\t1\n")):
        job, seen = run_batch(tmp_path / name.replace(".", "-"), text, refund, name=name)
        assert seen == ["refund"] and rows_of(job)[1][3] == "yes"


def test_an_unusable_spreadsheet_is_refused_in_plain_words(tmp_path):
    with pytest.raises(ValueError, match="no column 'ticket'.*Its columns are: id, message"):
        run_batch(tmp_path / "a", "id,message\n1,hi\n", refund)
    with pytest.raises(ValueError, match="header but no rows"):
        run_batch(tmp_path / "b", "ticket\n", refund)
    with pytest.raises(ValueError, match="is empty"):
        run_batch(tmp_path / "c", "", refund)
    with pytest.raises(ValueError, match="2,001 rows; the most one run takes is 2,000"):
        run_batch(tmp_path / "d", "ticket\n" + "x\n" * 2001, refund)
    assert len(rows_of(run_batch(tmp_path / "e", "ticket\n" + "x\n" * 2000, refund)[0])) == 2001


def test_a_row_that_fails_is_recorded_and_three_in_a_row_stop_the_batch(tmp_path):
    def flaky(state):
        if state == "bad":
            raise RuntimeError("out of memory")
        return refund(state)
    job, _ = run_batch(tmp_path / "a", "ticket\nrefund\nbad\nrefund\n", flaky)
    assert [row[1] for row in rows_of(job)[1:]] == ["ok", "error: RuntimeError: out of memory", "ok"]
    with pytest.raises(RuntimeError, match="3 rows in a row failed.*out of memory"):
        run_batch(tmp_path / "b", "ticket\nbad\nbad\nbad\nrefund\n", flaky)


def test_a_cancelled_batch_keeps_the_rows_it_finished(tmp_path):
    job, seen = run_batch(tmp_path, "ticket\nrefund\nrefund\nrefund\nrefund\n", refund, cancel_at=3)
    assert len(rows_of(job)) == 3 and seen == ["refund", "refund"]  # the header and two rows
    assert job.details["stopped_at"] == 2 and "Stopped at row 2 of 4" in (job.dir / "result.md").read_text(encoding="utf-8")
    assert job.progress == "Stopped at row 2 of 4" and list(job.outputs) == ["result.md", "results.csv", "decision.json"]


def test_the_single_tab_still_writes_one_answer(tmp_path):
    decide = worker("decide_worker")
    job = FakeJob(tmp_path)
    model = {"engine": "test", "name": "Test model", "decide": lambda state, questions, images: ({"q": {"type": "noul", "noul": 0.8}}, 3, 1.0)}
    decide.generate(model, {"mode": "one", "state": "hello", "question_type": "yesno", "instructions": "Is it?"}, job)
    assert list(job.outputs) == ["decision.json", "result.md"]
