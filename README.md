# Realtime-cua

## Setup

```
pip install -e .[dev]
python -c "import io,urllib.request,zipfile; zipfile.ZipFile(io.BytesIO(urllib.request.urlopen('https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip').read())).extractall('.models')"
```

The second line downloads the Vosk speech model (~40 MB) into `.models/` (gitignored).
