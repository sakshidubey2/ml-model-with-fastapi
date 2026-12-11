from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def test_get_root():
    """GET on the root returns a 200 status and the welcome message."""
    r = client.get("/")
    assert r.status_code == 200
    assert r.json() == {
        "message": "Welcome to the Census Income Prediction API!"
    }


def test_post_predict_below_50k():
    """POST a record that the model classifies as <=50K."""
    data = {
        "age": 23,
        "workclass": "Private",
        "fnlgt": 122272,
        "education": "HS-grad",
        "education-num": 9,
        "marital-status": "Never-married",
        "occupation": "Adm-clerical",
        "relationship": "Own-child",
        "race": "White",
        "sex": "Female",
        "capital-gain": 0,
        "capital-loss": 0,
        "hours-per-week": 30,
        "native-country": "United-States",
    }
    r = client.post("/data/", json=data)
    assert r.status_code == 200
    assert r.json() == {"result": "<=50K"}


def test_post_predict_above_50k():
    """POST a record that the model classifies as >50K."""
    data = {
        "age": 52,
        "workclass": "Self-emp-inc",
        "fnlgt": 287927,
        "education": "Masters",
        "education-num": 14,
        "marital-status": "Married-civ-spouse",
        "occupation": "Exec-managerial",
        "relationship": "Husband",
        "race": "White",
        "sex": "Male",
        "capital-gain": 15024,
        "capital-loss": 0,
        "hours-per-week": 50,
        "native-country": "United-States",
    }
    r = client.post("/data/", json=data)
    assert r.status_code == 200
    assert r.json() == {"result": ">50K"}


def test_post_missing_field_returns_422():
    """POST with a missing required field is rejected by validation."""
    r = client.post("/data/", json={"age": 30})
    assert r.status_code == 422
