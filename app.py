"""Start PixVault and open it in a browser: python app.py"""

from pixvault.__main__ import serve

if __name__ == "__main__":
    serve(open_browser=True)
