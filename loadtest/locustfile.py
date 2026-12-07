"""Load test with a realistic, skewed question mix.

- 80% of requests draw from a small set of popular questions (Zipf-weighted), as real
  traffic does around results announcements.
- 20% are unique long-tail questions that always miss the cache and hit retrieval + LLM.

    locust -f loadtest/locustfile.py --headless -u 500 -r 50 -t 60s --host http://localhost:8000
"""
import json
import random
import uuid
from pathlib import Path

from locust import FastHttpUser, between, task

GOLDEN = Path(__file__).resolve().parents[1] / "data/sample/golden.jsonl"
POPULAR = [json.loads(line)["question"] for line in GOLDEN.read_text().splitlines() if line.strip()]
WEIGHTS = [1 / (i + 1) ** 1.1 for i in range(len(POPULAR))]  # Zipf
TAIL_SHARE = float(__import__("os").getenv("TAIL_SHARE", "0.2"))


class AppUser(FastHttpUser):
    wait_time = between(0.5, 2.0)

    def on_start(self):
        self.key = f"user-{uuid.uuid4().hex[:12]}"

    @task
    def ask(self):
        if random.random() < TAIL_SHARE:
            q = random.choice(POPULAR) + f" (ref {uuid.uuid4().hex[:8]})"
            name = "/v1/ask [long tail]"
        else:
            q = random.choices(POPULAR, WEIGHTS)[0]
            name = "/v1/ask [popular]"
        with self.client.post("/v1/ask", json={"question": q}, headers={"x-api-key": self.key},
                              name=name, catch_response=True) as r:
            if r.status_code in (429, 503):
                r.success() if r.status_code == 429 else r.failure("shed")
