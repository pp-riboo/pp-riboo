"""The size boundary must apply before multipart file spooling, including chunked bodies."""
import asyncio
from io import BytesIO
from unittest.mock import patch

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.formparsers import MultiPartException

from app.upload_limits import UploadBodyLimit


def run_request(chunks, headers=(), path="/v1/research/video-errors"):
    sent = []
    made_files = []
    parsed = []

    def new_temp(*args, **kwargs):
        file = BytesIO()
        made_files.append(file)
        return file

    async def endpoint(scope, receive, send):
        request = Request(scope, receive)
        try:
            async with request.form() as form:
                parsed.append(True)
                await JSONResponse({"count": len(form)})(scope, receive, send)
        except MultiPartException:
            await JSONResponse({"detail": "parser failure"}, status_code=400)(scope, receive, send)

    middleware = UploadBodyLimit(endpoint, image_bytes=128, video_bytes=128, multipart_overhead=128)
    scope = {"type": "http", "method": "POST", "path": path,
             "headers": [(b"content-type", b"multipart/form-data; boundary=x"), *headers]}

    async def receive():
        data = chunks.pop(0)
        return {"type": "http.request", "body": data, "more_body": bool(chunks)}

    async def send(message):
        sent.append(message)

    with patch("starlette.formparsers.SpooledTemporaryFile", new_temp):
        asyncio.run(middleware(scope, receive, send))
    return sent, made_files, parsed


def test_content_length_rejected_before_parser_or_file_creation():
    response, files, parsed = run_request([b""], [(b"content-length", b"1000000000")])
    assert response[0]["status"] == 413 and not files and not parsed

def test_photo_alignment_is_bounded_before_multipart_parsing():
    response, files, parsed = run_request([b""], [(b"content-length", b"1000000000")], path="/v1/photo-alignment")
    assert response[0]["status"] == 413 and not files and not parsed


def test_part_manual_photo_is_bounded_before_parsing():
    response, files, parsed = run_request([b""], [(b"content-length", b"1000000000")], path="/v1/guide-parts/photo")
    assert response[0]["status"] == 413 and not files and not parsed


def test_chunked_body_limit_closes_spooled_files():
    first = b'--x\r\nContent-Disposition: form-data; name="video"; filename="clip.mp4"\r\n\r\n' + b"a" * 40
    response, files, parsed = run_request([first, b"b" * 150, b"\r\n--x--\r\n"])
    assert response[0]["status"] == 413 and not parsed
    assert files and all(f.closed for f in files)
    assert len(response) == 2


def test_valid_small_multipart_still_reaches_endpoint():
    response, files, parsed = run_request([b'--x\r\nContent-Disposition: form-data; name="id"\r\n\r\nabc\r\n--x--\r\n'])
    assert response[0]["status"] == 200 and parsed == [True]
