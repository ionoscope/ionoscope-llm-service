"""Local service entry point. Loads the private .env next to this file."""
from pathlib import Path
import os

from dotenv import load_dotenv
import uvicorn


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    load_dotenv(root / '.env', override=False)
    os.chdir(root)
    uvicorn.run('app.main:app', host='127.0.0.1', port=8003)
