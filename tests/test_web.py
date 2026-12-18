from io import BytesIO

import pytest

import app as web
from dataai.pipeline import initialize_dataset, analyze_question


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(web, "state", web.ApplicationState())
    with web.app.test_client() as client:
        client.environ_base["HTTP_X_DATAAI_REQUEST"] = "1"
        yield client


def upload(client):
    content = b"customer_id,region,revenue,profit\n001,Germany,20,3\n1,France,100,10\n2,Germany,30,5\n"
    response = client.post("/api/upload", data={"file": (BytesIO(content), "orders.csv")})
    assert response.status_code == 200
    return response.json["data"]["dataset"]


def test_identifiers(client):
    preview = upload(client)["profile"]["preview"]
    assert [row["customer_id"] for row in preview] == ["001", "1", "2"]


@pytest.mark.parametrize("question, value", [
    ("What is the total revenue in Germany?", 50),
    ("What is the average profit in Germany?", 4),
    ("Show total revenue by region for Germany only", 50),
])
def test_filtered_workflow(client, question, value):
    dataset = upload(client)
    payload = {"question": question, "dataset_id": dataset["dataset_id"]}
    answer = client.post("/api/analyze", json=payload).json["data"]
    assert answer["status"] == "success"
    assert answer["analysis"]["result"]["value"] == value
    assert answer["analysis"]["metadata"]["matched_rows"] == 2
    key = answer["analysis_id"]
    assert client.get("/api/history").json["data"]["count"] == 1
    assert client.get(f"/api/history/{key}").json["data"]["question"] == question
    report = client.get(f"/api/report/{key}")
    assert report.status_code == 200 and question.encode() in report.data
    upload(client)
    assert client.post("/api/analyze", json=payload).status_code == 409
    assert client.get(f"/api/report/{key}").status_code == 404
    assert client.delete("/api/dataset").status_code == 200
    assert client.get("/api/dataset").json["data"]["dataset"] is None


def test_full_subset_not_preview():
    content = b"country,amount\n" + b"Canada,2\n" * 150 + b"Chile,9\n"
    df, profile = initialize_dataset("test.csv", content)
    result = analyze_question("Total amount for Canada", df, profile)
    assert result["analysis"]["result"]["value"] == 300


def test_bad_request(client):
    assert client.post("/api/upload").status_code == 400
    assert client.post("/api/analyze", json={"question": "test"}).status_code == 409
    assert client.delete("/api/dataset", headers={"Origin": "https://example.org"}).status_code == 403


def test_local_dashboard_assets(client):
    assert client.get("/").status_code == 200
    for resource in ("css/style.css", "js/app.js", "vendor/plotly.min.js"):
        with client.get("/static/" + resource) as response:
            assert response.status_code == 200 and response.data


def test_quarter_comparison(client):
    data = (b"date,region,revenue\n2025-01-10,West,100\n2025-03-01,East,20\n"
            b"2025-04-01,West,150\n2025-05-01,North,15\n")
    client.post("/api/upload", data={"file": (BytesIO(data), "trend.csv")})
    response = client.post("/api/analyze", json={
        "question": "Why did revenue decrease last quarter?",
    }).json["data"]
    assert response["status"] == "success"
    a = response["analysis"]
    assert a["result"][-1]["absolute_change"] == 45
    assert a["contributions"] == [
        {"group": "West", "change": 50},
        {"group": "East", "change": -20},
        {"group": "North", "change": 15},
    ]
    assert "+45.00" in response["insights"]["findings"][0]["text"]
    report = client.get("/api/report/" + response["analysis_id"]).data
    assert b"+45.00" in report and b"Quarterly change by region" in report


def test_quarter_gap():
    content = b"date,revenue\n2024-01-01,20\n2024-08-01,10\n"
    df, profile = initialize_dataset("test.csv", content)
    result = analyze_question("Compare revenue over the last two quarters", df, profile)
    assert "consecutive" in result["analysis"]["comparison"][0]
    assert "contributions" not in result["analysis"]


@pytest.mark.parametrize("direction, expected", [("highest", "Laptop"), ("lowest", "Mouse")])
def test_explicit_rank(direction, expected):
    df, profile = initialize_dataset("shop.csv", b"product,profit\nLaptop,12\nMouse,5\n")
    answer = analyze_question(f"Which product has the {direction} total profit?", df, profile)
    assert answer["analysis"]["result"][0]["group_value"] == expected
    assert answer["metrics"]["inference_attempts"] == 0
