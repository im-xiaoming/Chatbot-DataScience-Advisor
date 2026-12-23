"""Admin pages (api/admin.py): only users listed in ADMIN_USERS get in."""
import os

os.environ.update(AUTH_REQUIRED="0", APP_DB=":memory:")


def test_only_listed_admins_can_open_admin(app_client, monkeypatch):
    from api.auth import get_store
    get_store().create_user("bossadmin", "Boss", "matkhau123")
    get_store().create_user("student1", "SV", "matkhau123")
    monkeypatch.setenv("ADMIN_USERS", "BossAdmin")

    assert app_client.get("/admin/user-row/list", follow_redirects=False).status_code in (302, 303)
    app_client.post("/admin/login", data={"username": "student1", "password": "matkhau123"})
    assert app_client.get("/admin/user-row/list", follow_redirects=False).status_code in (302, 303)
    app_client.post("/admin/login", data={"username": "bossadmin", "password": "matkhau123"})
    page = app_client.get("/admin/user-row/list")
    assert page.status_code == 200 and "student1" in page.text and "scrypt" not in page.text
    for view in ("conversation-row", "message-row", "profile-row"):
        assert app_client.get(f"/admin/{view}/list").status_code == 200
    app_client.get("/admin/logout")
