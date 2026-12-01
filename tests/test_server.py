"""The local workbench server: safety rules first, then the API."""

from __future__ import annotations

import http.client
import json

import pytest
from conftest import save_image
from test_workbench import signature_image

from forensic_hand.case import Case
from forensic_hand.server import address, create_server, start_server


@pytest.fixture
def srv(tmp_path):
    png = save_image(tmp_path / "q.png", signature_image(1), dpi=(300, 300))
    png2 = save_image(tmp_path / "k.png", signature_image(2), dpi=(300, 300))
    case = Case.create(tmp_path / "case", title="Server test")
    case.add_evidence(png, role="questioned")
    case.add_evidence(png2, role="known")
    server, _thread = start_server(case.path, port=0)
    yield server
    server.shutdown()
    server.server_close()


def call(srv, method, path, body=None, *, token=True, host=None, headers=None, raw=None):
    conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=30)
    head = {"Host": host or f"127.0.0.1:{srv.server_port}"}
    if token:
        head["X-FHand-Token"] = srv.app.token
    data = raw
    if body is not None:
        data = json.dumps(body).encode()
        head["Content-Type"] = "application/json"
    head.update(headers or {})
    conn.request(method, path, body=data, headers=head)
    resp = conn.getresponse()
    payload = resp.read()
    conn.close()
    return resp, payload


def jcall(srv, method, path, body=None, **kw):
    resp, payload = call(srv, method, path, body, **kw)
    return resp.status, json.loads(payload) if payload else None


# ---------------------------------------------------------------- safety rules

def test_the_server_listens_only_on_this_computer(srv):
    assert srv.server_address[0] == "127.0.0.1"


def test_only_loopback_or_container_wildcard_bind_hosts_are_allowed(tmp_path):
    case = Case.create(tmp_path / "host-case", title="Host test")
    with pytest.raises(ValueError):
        create_server(case.path, port=0, host="192.168.1.5")
    server, _thread = start_server(case.path, port=0, host="0.0.0.0")
    try:
        assert server.server_address[0] == "0.0.0.0"
        assert address(server).startswith(f"http://127.0.0.1:{server.server_port}/#t=")
        assert call(server, "GET", "/api/state")[0].status == 200
        assert call(server, "GET", "/api/state", host="evil.example:80")[0].status == 403
        assert call(server, "GET", "/api/state", token=False)[0].status == 403
    finally:
        server.shutdown()
        server.server_close()


def test_api_calls_without_the_token_are_refused(srv):
    assert call(srv, "GET", "/api/state", token=False)[0].status == 403
    assert call(srv, "GET", "/api/state", headers={"X-FHand-Token": "wrong"}, token=False)[0].status == 403


def test_the_token_also_works_in_the_address_for_pictures(srv):
    resp, body = call(srv, "GET", f"/api/page/Q1/1?w=200&t={srv.app.token}", token=False)
    assert resp.status == 200 and resp.getheader("Content-Type") == "image/png" and body[:4] == b"\x89PNG"


def test_a_foreign_host_name_is_refused(srv):
    """Stops DNS rebinding: a web page cannot reach the server through its own host name."""
    assert call(srv, "GET", "/api/state", host="evil.example:80")[0].status == 403
    assert call(srv, "GET", "/", host="evil.example")[0].status == 403


def test_the_page_shell_has_strict_security_headers(srv):
    resp, body = call(srv, "GET", "/", token=False)
    assert resp.status == 200 and b"<html" in body.lower()
    csp = resp.getheader("Content-Security-Policy")
    assert "default-src 'self'" in csp and "frame-ancestors 'none'" in csp and "unsafe-inline" not in csp
    assert resp.getheader("X-Content-Type-Options") == "nosniff"
    assert resp.getheader("Referrer-Policy") == "no-referrer"


@pytest.mark.parametrize("path", ["/static/../ledger.log", "/static/..%2fledger.log", "/static/nope.js",
                                  "/ledger.log", "/evidence/", "/api/crop/../../ledger.log"])
def test_paths_outside_the_app_are_not_served(srv, path):
    assert call(srv, "GET", path)[0].status in (400, 403, 404)


def test_a_post_must_be_json(srv):
    resp, _ = call(srv, "POST", "/api/note", raw=b"target=Q1&text=x",
                   headers={"Content-Type": "application/x-www-form-urlencoded"})
    assert resp.status == 415


def test_a_large_body_is_refused(srv):
    resp, _ = call(srv, "POST", "/api/note", raw=b"{" + b" " * 300_000 + b"}",
                   headers={"Content-Type": "application/json"})
    assert resp.status == 413


def test_a_post_without_the_token_changes_nothing(srv):
    case = Case.open(srv.app.case_path)
    before = len(case.ledger.entries())
    status, _ = jcall(srv, "POST", "/api/note", {"target": "Q1", "text": "x"}, token=False)
    assert status == 403 and len(case.ledger.entries()) == before


# ---------------------------------------------------------------- API

def test_state_lists_items_pages_and_findings(srv):
    status, state = jcall(srv, "GET", "/api/state")
    assert status == 200
    assert state["case"]["title"] == "Server test"
    assert [e["id"] for e in state["evidence"]] == ["Q1", "K1"]
    assert state["pages"]["Q1"][0]["width"] == 900
    assert state["crops"] == [] and state["notes"] == []


def test_crop_note_measure_copy_check_exhibit_report_and_seal(srv):
    status, crop = jcall(srv, "POST", "/api/crop", {"evidence_id": "Q1", "page": 1, "box": [0, 0, 600, 300],
                                                    "label": "Q sig"})
    assert status == 200 and crop["crop_id"] == "C1"
    assert jcall(srv, "POST", "/api/crop", {"evidence_id": "K1", "page": 1, "box": [0, 0, 600, 300]})[0] == 200
    resp, png = call(srv, "GET", "/api/crop/C1.png")
    assert resp.status == 200 and png[:4] == b"\x89PNG"
    assert jcall(srv, "POST", "/api/note", {"target": "C1", "text": "Tremor in the first loop"})[0] == 200
    status, m = jcall(srv, "POST", "/api/measure", {"crop_id": "C1", "kind": "line", "points": [[0, 0], [300, 0]]})
    assert status == 200 and m["length_mm"] == pytest.approx(25.4)
    status, clones = jcall(srv, "POST", "/api/clones", {})
    assert status == 200 and len(clones["pairs"]) == 1
    status, ex = jcall(srv, "POST", "/api/exhibit", {"title": "Chart", "panels": [{"crop_id": "C1"}, {"crop_id": "C2"}]})
    assert status == 200 and ex["exhibit_id"] == "E1"
    assert call(srv, "GET", "/api/exhibit/E1.png")[0].status == 200
    assert jcall(srv, "POST", "/api/report", {})[0] == 200
    resp, html = call(srv, "GET", "/report")
    assert resp.status == 200 and b"Chart" in html
    status, seal = jcall(srv, "POST", "/api/seal", {})
    assert status == 200 and seal["seal_no"] == 1
    status, state = jcall(srv, "GET", "/api/state")
    assert len(state["crops"]) == 2 and len(state["notes"]) == 1 and state["seals"][0]["seal_no"] == 1


def test_a_bad_request_gives_a_plain_error(srv):
    status, body = jcall(srv, "POST", "/api/crop", {"evidence_id": "Q1", "page": 9, "box": [0, 0, 10, 10]})
    assert status == 400 and "page" in body["error"]
    status, body = jcall(srv, "POST", "/api/crop", {"evidence_id": "Q1"})
    assert status == 400


def test_unknown_crop_and_exhibit_pictures_are_404(srv):
    assert call(srv, "GET", "/api/crop/C9.png")[0].status == 404
    assert call(srv, "GET", "/api/exhibit/E9.png")[0].status == 404
    assert call(srv, "GET", "/api/page/Q1/9?w=100")[0].status in (400, 404)


# ---------------------------------------------------------------- DINOv2 research screen API


def test_state_exposes_dino_profiles_and_shell_includes_ai_screen(srv):
    status, state = jcall(srv, "GET", "/api/state")
    assert status == 200
    dino = state["dino"]
    assert dino["default_profile"] == "light"
    assert dino["min_known"] == 2
    assert dino["recommended_known"] == 5
    assert [p["name"] for p in dino["profiles"]] == ["light", "flagship"]
    assert dino["loaded_profiles"] == []

    resp, html = call(srv, "GET", "/", token=False)
    assert resp.status == 200
    assert b'id="btnDino"' in html and b'id="dlgDino"' in html


def test_api_dino_runs_read_only_with_light_and_flagship_profiles(tmp_path, monkeypatch):
    from test_dino_maxsim import _StubScorer
    from forensic_hand import dino_maxsim

    case = Case.create(tmp_path / "dino-case", title="DINO UI test")
    q_png = save_image(tmp_path / "q.png", signature_image(1), dpi=(300, 300))
    case.add_evidence(q_png, role="questioned")
    for idx in range(3):
        k_png = save_image(tmp_path / f"k{idx}.png", signature_image(10 + idx), dpi=(300, 300))
        case.add_evidence(k_png, role="known")

    server, _thread = start_server(case.path, port=0)
    try:
        # Make 1 questioned crop (C1) and 3 known crops (C2, C3, C4)
        assert jcall(server, "POST", "/api/crop", {"evidence_id": "Q1", "page": 1, "box": [0, 0, 600, 300]})[0] == 200
        for kid in ("K1", "K2", "K3"):
            assert jcall(server, "POST", "/api/crop", {"evidence_id": kid, "page": 1, "box": [0, 0, 600, 300]})[0] == 200

        # Token required on /api/dino
        assert jcall(server, "POST", "/api/dino", {"questioned": "C1", "known": ["C2", "C3"]}, token=False)[0] == 403

        # Inject fast stub scorer (no PyTorch required in core test suite)
        created = []

        def _fake_scorer(profile="light", local_only=False, **kw):
            s = _StubScorer(profile=profile)
            created.append((profile, local_only))
            return s

        monkeypatch.setattr(dino_maxsim, "DinoScorer", _fake_scorer)
        ledger_before = len(Case.open(case.path).ledger.entries())

        # Light hybrid run (default)
        status, res = jcall(server, "POST", "/api/dino", {
            "questioned": "C1", "known": ["C2", "C3", "C4"],
        })
        assert status == 200
        assert res["profile"] == "light"
        assert res["backbone"] == "dinov2_vitl14_reg"
        assert res["mode"] == "hybrid"
        assert res["aggregation"] == "mix3"
        assert res["line_quality"] is not None
        assert res["weights"] == {"neural": 0.7, "handcrafted": 0.1, "line_quality": 0.2}
        assert res["recorded_in_ledger"] is False
        assert "Not a likelihood ratio" in res["status"]
        assert any("5 or more known" in w for w in res["warnings"])
        # Read-only: case ledger must NOT change!
        assert len(Case.open(case.path).ledger.entries()) == ledger_before

        # Repeated light call reuses cached scorer (only 1 created for light, strictly offline)
        status2, _ = jcall(server, "POST", "/api/dino", {
            "questioned": "C1", "known": ["C2", "C3", "C4"], "profile": "light",
        })
        assert status2 == 200
        assert created == [("light", True)]

        # Flagship neural run + leave-one-out warning when target is a known crop
        status3, res_flag = jcall(server, "POST", "/api/dino", {
            "questioned": "C2", "known": ["C3", "C4"], "profile": "flagship", "mode": "neural",
        })
        assert status3 == 200
        assert res_flag["profile"] == "flagship"
        assert res_flag["backbone"] == "dinov2_vitg14_reg"
        assert res_flag["mode"] == "neural"
        assert res_flag["handcrafted"] is None
        assert res_flag["line_quality"] is None
        assert any("leave-one-out" in w for w in res_flag["warnings"])
        assert len(Case.open(case.path).ledger.entries()) == ledger_before

        # Validation errors return HTTP 400 with plain error
        assert jcall(server, "POST", "/api/dino", {"questioned": "C1", "known": ["C2"]})[0] == 400
        assert jcall(server, "POST", "/api/dino", {"questioned": "C1", "known": ["C1", "C2"]})[0] == 400
        assert jcall(server, "POST", "/api/dino", {"questioned": "C1", "known": ["C2", "C2"]})[0] == 400
        assert jcall(server, "POST", "/api/dino", {"questioned": "C1", "known": ["C2", "C3"], "profile": "bad"})[0] == 400
        assert jcall(server, "POST", "/api/dino", {"questioned": "C1", "known": ["C2", "C3"], "mode": "bad"})[0] == 400
        assert jcall(server, "POST", "/api/dino", {"questioned": "C1", "known": ["C2", "C3"], "local_only": "yes"})[0] == 400
        st_net, err_net = jcall(server, "POST", "/api/dino", {"questioned": "C1", "known": ["C2", "C3"], "local_only": False})
        assert st_net == 400 and "offline" in err_net["error"].lower()
        st_51, err_51 = jcall(server, "POST", "/api/dino", {"questioned": "C1", "known": [f"K{i}" for i in range(51)]})
        assert st_51 == 400 and "at most 50" in err_51["error"].lower()

        # Failed profile switch leaves the currently cached scorer resident (no premature eviction)
        server.app._dino_scorers.clear()
        assert jcall(server, "POST", "/api/dino", {"questioned": "C1", "known": ["C2", "C3"], "profile": "light"})[0] == 200
        cached_light = server.app._dino_scorers["light"]

        class _FailingFlagshipScorer(_StubScorer):
            def verify_local_artifacts(self):
                raise dino_maxsim.DinoError("canonical checkpoint 'dinov2_vitg14_reg4_pretrain.pth' not found")

        monkeypatch.setattr(
            dino_maxsim,
            "DinoScorer",
            lambda profile="light", local_only=True, **kw: _FailingFlagshipScorer(profile=profile),
        )
        st_sw, err_sw = jcall(server, "POST", "/api/dino", {"questioned": "C1", "known": ["C2", "C3"], "profile": "flagship"})
        assert st_sw == 400 and "not found" in err_sw["error"].lower()
        assert server.app._dino_scorers.get("light") is cached_light
        assert "flagship" not in server.app._dino_scorers
        monkeypatch.setattr(dino_maxsim, "DinoScorer", _fake_scorer)

        # Decoded-image byte budget is enforced BEFORE decoding any stored crop
        from forensic_hand import work as work_mod
        monkeypatch.setattr(work_mod, "DINO_MAX_DECODED_BYTES", 1024)
        monkeypatch.setattr(work_mod, "crop_image", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not decode")))
        st_mem, err_mem = jcall(server, "POST", "/api/dino", {"questioned": "C1", "known": ["C2", "C3"]})
        assert st_mem == 400 and "budget" in err_mem["error"].lower()
        monkeypatch.undo()
        monkeypatch.setattr(dino_maxsim, "DinoScorer", _fake_scorer)

        # Tampered crop bytes on disk (both questioned C1 and known reference C2) must be refused before scoring
        import os, stat
        crops_state = Case.open(case.path).state()["crops"]
        for crop_idx in (0, 1):
            crop_file = case.path / crops_state[crop_idx]["file"]
            orig_bytes = crop_file.read_bytes()
            os.chmod(crop_file, stat.S_IREAD | stat.S_IWRITE)
            crop_file.write_bytes(b"tampered")
            try:
                st_bad, err_bad = jcall(server, "POST", "/api/dino", {"questioned": "C1", "known": ["C2", "C3"]})
                assert st_bad == 400
                assert "changed" in err_bad["error"].lower() or "hash" in err_bad["error"].lower() or "match" in err_bad["error"].lower()
            finally:
                crop_file.write_bytes(orig_bytes)
                os.chmod(crop_file, stat.S_IREAD)
    finally:
        server.shutdown()
        server.server_close()
