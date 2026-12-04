"""End-to-end smoke test against a running RAG platform stack.

Verifies:
1. GET /health returns 200 with status="ok"
2. POST /v1/documents uploads a small text file (202)
3. GET /v1/jobs/{job_id} reaches "succeeded"
4. POST /v1/query returns a well-formed QueryResponse (200, including refusal)
   or a well-formed 503 service_unavailable envelope when no LLM is reachable
5. DELETE /v1/documents/{document_id} removes the document (204)

Exits non-zero on any failure.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from typing import Any


def _request(
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict[str, Any] | None, str]:
    """Perform an HTTP request and return (status_code, parsed_json_or_none, raw_text)."""
    req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw) if raw else None
            return resp.status, parsed, raw
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            parsed = None
        return exc.code, parsed, raw


def _encode_multipart(field: str, filename: str, content: bytes) -> tuple[bytes, str]:
    """Encode a single-file multipart/form-data request body."""
    boundary = f"----RagSmokeBoundary{uuid.uuid4().hex}"
    parts = [
        f"--{boundary}\r\n".encode("ascii"),
        f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'.encode(),
        b"Content-Type: text/plain\r\n\r\n",
        content,
        f"\r\n--{boundary}--\r\n".encode("ascii"),
    ]
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def run_smoke(base_url: str, api_key: str, poll_timeout_s: float = 60.0) -> None:
    """Execute the full smoke flow against *base_url*."""
    base = base_url.rstrip("/")
    auth_headers = {"X-API-Key": api_key}

    # 1. Health check
    status, data, raw = _request("GET", f"{base}/health")
    if status != 200 or not isinstance(data, dict) or data.get("status") != "ok":
        raise RuntimeError(f"Health check failed: status={status} body={raw}")
    print(f"[smoke] /health OK (version={data.get('version')})")

    # 2. Upload a small unique text file so re-runs never hit deduplication conflicts
    unique_token = uuid.uuid4().hex[:12]
    sample_text = (
        f"Smoke Test Document {unique_token}\n"
        "Apple Silicon uses unified memory architecture for CPU and GPU compute.\n"
    ).encode()
    multipart_body, content_type = _encode_multipart(
        "file", f"smoke_{unique_token}.txt", sample_text
    )
    upload_headers = {**auth_headers, "Content-Type": content_type}
    status, data, raw = _request(
        "POST", f"{base}/v1/documents", headers=upload_headers, body=multipart_body
    )
    if status != 202 or not isinstance(data, dict):
        raise RuntimeError(f"Upload failed: status={status} body={raw}")

    document_id = data.get("document_id")
    job_id = data.get("job_id")
    if not document_id or not job_id:
        raise RuntimeError(f"Upload response missing document_id/job_id: {data}")
    print(f"[smoke] Uploaded document_id={document_id} job_id={job_id}")

    try:
        # 3. Poll job until succeeded (tolerate brief 404 while DB session commits)
        deadline = time.monotonic() + poll_timeout_s
        job_status = ""
        while time.monotonic() < deadline:
            status, job_data, raw = _request(
                "GET", f"{base}/v1/jobs/{job_id}", headers=auth_headers
            )
            if status == 404:
                time.sleep(0.25)
                continue
            if status != 200 or not isinstance(job_data, dict):
                raise RuntimeError(f"Job poll failed: status={status} body={raw}")
            job_status = str(job_data.get("status", ""))
            if job_status == "succeeded":
                break
            if job_status == "failed":
                raise RuntimeError(f"Ingestion job failed: {job_data.get('error')}")
            time.sleep(0.5)
        else:
            raise TimeoutError(
                f"Job {job_id} did not succeed within {poll_timeout_s}s (last status={job_status})"
            )
        print(f"[smoke] Job {job_id} succeeded")

        # 4. Run query and check well-formed response
        query_payload = json.dumps(
            {
                "question": (
                    f"What does Smoke Test Document {unique_token} say about Apple Silicon?"
                ),
                "k": 3,
                "document_ids": [document_id],
                "stream": False,
            }
        ).encode()
        query_headers = {**auth_headers, "Content-Type": "application/json"}
        status, qdata, raw = _request(
            "POST", f"{base}/v1/query", headers=query_headers, body=query_payload, timeout=90.0
        )

        if status == 200:
            required_keys = {"query_log_id", "answer", "refused", "citations", "trace"}
            if not isinstance(qdata, dict) or not required_keys.issubset(qdata.keys()):
                raise RuntimeError(f"Malformed 200 query response: {raw}")
            print(
                "[smoke] Query 200 OK "
                f"(refused={qdata['refused']}, citations={len(qdata['citations'])})"
            )
        elif status == 503:
            err = qdata.get("error") if isinstance(qdata, dict) else None
            if not isinstance(err, dict) or err.get("code") != "service_unavailable":
                raise RuntimeError(f"Malformed 503 query response: {raw}")
            print("[smoke] Query returned 503 service_unavailable (no LLM reachable; acceptable)")
        else:
            raise RuntimeError(f"Query failed unexpectedly: status={status} body={raw}")
    except Exception:
        # Best-effort cleanup without masking the primary failure
        _request("DELETE", f"{base}/v1/documents/{document_id}", headers=auth_headers)
        raise

    # 5. Delete document
    del_status, _, del_raw = _request(
        "DELETE", f"{base}/v1/documents/{document_id}", headers=auth_headers
    )
    if del_status != 204:
        raise RuntimeError(f"Delete failed: status={del_status} body={del_raw}")
    print(f"[smoke] Deleted document_id={document_id}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke test a running RAG platform stack.")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("SMOKE_BASE_URL", "http://localhost:8000"),
        help="Base URL of the running API (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("API_KEY", "dev-secret-key"),
        help="API key for X-API-Key header (default: dev-secret-key)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Job polling timeout in seconds (default: 60)",
    )
    args = parser.parse_args()

    try:
        run_smoke(args.base_url, args.api_key, poll_timeout_s=args.timeout)
    except Exception as exc:
        print(f"[smoke] FAILED: {exc}", file=sys.stderr)
        return 1

    print("[smoke] PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
