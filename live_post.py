"""Send one POST request to the live API and print the result and status.

Usage:
    python live_post.py [BASE_URL]

The base URL can also be set with the LIVE_API_URL environment variable.
"""
import os
import sys

import requests

# URL of the deployed Render service. Override it by passing a URL as an
# argument / LIVE_API_URL environment variable.
DEFAULT_URL = "https://ml-model-with-fastapi-duaw.onrender.com"

SAMPLE = {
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


def main() -> None:
    base_url = (
        sys.argv[1] if len(sys.argv) > 1
        else os.environ.get("LIVE_API_URL", DEFAULT_URL)
    )
    url = base_url.rstrip("/") + "/data/"
    response = requests.post(url, json=SAMPLE, timeout=120)
    print(f"URL: {url}")
    print(f"Status Code: {response.status_code}")
    print(f"Result: {response.json()}")


if __name__ == "__main__":
    main()
