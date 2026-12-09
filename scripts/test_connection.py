import requests

from src.config import DOWNLOAD_URL

with requests.get(
    DOWNLOAD_URL,
    stream=True,
    timeout=30
) as response:

    print("Status code:", response.status_code)
    print("Content type:", response.headers.get("Content-Type"))
    print("File size:", response.headers.get("Content-Length"))

    if response.status_code == 200:
        print("Connection successful!")
    else:
        print("Connection failed.")
