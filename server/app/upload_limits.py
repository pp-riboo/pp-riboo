"""Bound multipart bodies before Starlette can spool an unbounded file to disk."""
from starlette.formparsers import MultiPartException


class UploadBodyLimit:
    def __init__(self, app, image_bytes, video_bytes, multipart_overhead=64 * 1024):
        self.app = app
        self.limits = {
            "/v1/inspections": image_bytes + multipart_overhead,
            "/v1/photo-alignment": image_bytes + multipart_overhead,
            "/v1/guide-search/photo": image_bytes + multipart_overhead,
            "/v1/guide-parts/photo": image_bytes + multipart_overhead,
            "/v1/guide-assist": image_bytes + multipart_overhead,
            "/v1/research/assembly-errors": image_bytes + multipart_overhead,
            "/v1/research/progress": image_bytes + multipart_overhead,
            "/v1/research/video-errors": video_bytes + multipart_overhead,
        }

    @staticmethod
    async def reject(send):
        payload = b'{"detail":"Multipart request exceeds total upload limit"}'
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(payload)).encode())]})
        await send({"type": "http.response.body", "body": payload})

    async def __call__(self, scope, receive, send):
        limit = self.limits.get(scope.get("path"))
        if scope["type"] != "http" or scope.get("method") != "POST" or limit is None:
            return await self.app(scope, receive, send)
        for name, value in scope.get("headers", []):
            if name.lower() == b"content-length":
                try:
                    if int(value) > limit:
                        return await self.reject(send)
                except ValueError:
                    pass  # Actual received bytes remain bounded, including chunked requests.
        total = 0
        overflow = False
        replaced = False

        async def limited_receive():
            nonlocal total, overflow
            message = await receive()
            if message["type"] == "http.request":
                total += len(message.get("body", b""))
                if total > limit:
                    overflow = True
                    # MultipartParser catches this type and closes its temporary files.
                    raise MultiPartException("Total multipart upload limit exceeded")
            return message

        async def limited_send(message):
            nonlocal replaced
            if overflow:
                if not replaced:
                    replaced = True
                    await self.reject(send)
                return  # Replace Starlette's parser-error 400 with the precise 413.
            await send(message)

        try:
            await self.app(scope, limited_receive, limited_send)
        except MultiPartException:
            if not overflow:
                raise
            if not replaced:
                await self.reject(send)
