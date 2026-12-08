"""Bounded PNG/JPEG uploads for dashboard chat."""

import asyncio
from base64 import b64encode
from io import BytesIO

from fastapi import HTTPException, Request
from PIL import Image, ImageOps
from python_multipart.exceptions import MultipartParseError
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from core.chat_attachments import ChatImage

MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_REQUEST_BYTES = MAX_IMAGE_BYTES + 64 * 1024
MAX_IMAGE_EDGE = 4096
MAX_IMAGE_PIXELS = 12_000_000


class _ImageFormParser(MultiPartParser):
    # The whole request is already bounded; keep incomplete parts off disk too.
    spool_max_size = MAX_REQUEST_BYTES


async def read_image_form(request: Request) -> tuple[dict, str, bytes]:
    """Read the capped body before multipart parsing so partial uploads never spool to disk."""
    if request.headers.get("sec-fetch-site") in {"cross-site", "same-site"}:
        raise HTTPException(status_code=403, detail="Image uploads must come from the dashboard origin.")
    body = bytearray()
    try:
        async with asyncio.timeout(30):
            async for chunk in request.stream():
                if len(body) + len(chunk) > MAX_REQUEST_BYTES:
                    raise HTTPException(status_code=413, detail="The image upload is larger than 8 MiB.")
                body.extend(chunk)
    except TimeoutError as exc:
        raise HTTPException(status_code=408, detail="The image upload timed out.") from exc

    async def stream():
        yield bytes(body)
        yield b""

    try:
        form = await _ImageFormParser(request.headers, stream(), max_files=1, max_fields=3).parse()
    except (MultiPartException, MultipartParseError) as exc:
        raise HTTPException(status_code=400, detail="Invalid upload. Attach one PNG or JPEG image.") from exc
    try:
        image = form.get("image")
        if not isinstance(image, UploadFile) or not image.filename:
            raise HTTPException(status_code=422, detail="Attach one PNG or JPEG image.")
        if image.size is not None and image.size > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="The image is larger than 8 MiB.")
        fields = {key: value for key, value in form.items() if isinstance(value, str)}
        return fields, image.filename, await image.read(MAX_IMAGE_BYTES + 1)
    finally:
        await form.close()


def prepare_chat_image(filename: str, data: bytes) -> ChatImage:
    """Decode within fixed limits and strip metadata before sending pixels to the model."""
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="The image is larger than 8 MiB.")
    try:
        with Image.open(BytesIO(data), formats=("PNG", "JPEG")) as source:
            image_format = source.format
            width, height = source.size
            if max(width, height) > MAX_IMAGE_EDGE or width * height > MAX_IMAGE_PIXELS:
                raise HTTPException(status_code=413, detail="Image limit: 4096 pixels per side and 12 megapixels.")
            if getattr(source, "is_animated", False):
                raise HTTPException(status_code=415, detail="Attach a still PNG or JPEG image.")
            source.verify()
        with Image.open(BytesIO(data), formats=("PNG", "JPEG")) as source:
            image = ImageOps.exif_transpose(source)
            has_alpha = "A" in image.getbands() or "transparency" in image.info
            image = image.convert("RGBA" if image_format == "PNG" and has_alpha else "RGB")
            image.info.clear()
            encoded = BytesIO()
            image.save(encoded, format=image_format, **({"quality": 92} if image_format == "JPEG" else {}))
    except Image.DecompressionBombError as exc:
        raise HTTPException(status_code=413, detail="The image dimensions exceed the upload limit.") from exc
    except (OSError, ValueError, SyntaxError) as exc:
        raise HTTPException(status_code=415, detail="The file is not a readable PNG or JPEG image.") from exc
    if encoded.tell() > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="The decoded image is too large to send. Resize it and try again.")
    name = filename.replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join(c for c in name if c.isprintable()).strip()[:255] or "Image"
    media_type = "image/png" if image_format == "PNG" else "image/jpeg"
    data_url = f"data:{media_type};base64,{b64encode(encoded.getbuffer()).decode('ascii')}"
    return ChatImage(name, media_type, data_url)
