"""Start PixVault without opening a browser: python server.py

Also exposes `app` for any ASGI server: uvicorn server:app
"""

from pixvault.__main__ import serve
from pixvault.api import create_app

app = create_app()

if __name__ == "__main__":
    serve()
