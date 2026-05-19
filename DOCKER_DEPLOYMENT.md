# Docker Deployment

## Build And Start

```powershell
cd "C:\Users\DC\Desktop\ml project\handwritten-alphabet-recognition"
docker compose up --build -d
```

## Open The App

```text
http://127.0.0.1:8000
```

## Health Check

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health
```

Expected result includes:

```json
{
  "status": "ok",
  "ready": true
}
```

## Logs

```powershell
docker compose logs -f alphabet-recognition
```

## Stop

```powershell
docker compose down
```

## Notes

- `ENABLE_AUDIO=0` disables backend `pyttsx3` inside the container.
- Browser voice feedback still works through `window.speechSynthesis`.
- The trained `.keras` models are copied into the image because the app needs
  them at startup.
- The container uses `requirements-docker.txt`, a minimal runtime dependency
  set for serving the API/UI. Evaluation-only packages remain in
  `requirements.txt`.
