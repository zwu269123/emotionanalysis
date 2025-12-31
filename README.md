# Real-time Speech Emotion + Semantic Analyzer (TypeScript)

This is the **TypeScript / Node.js** version of the app:

- Captures audio from the microphone (16 kHz mono)
- Streams to **Google Cloud Speech-to-Text v2** for live transcription
- Sends a sliding audio window to Hugging Face model
  `firdhokk/speech-emotion-recognition-with-openai-whisper-large-v3` for **emotion**
- Uses Hugging Face **sentence-transformers** embeddings to infer a simple **intent**
  from the transcript (greeting, question, etc.)

Output looks like:

```text
[  3.0s] Emotion=Happy | Intent=greeting
  STT: hey nice to meet you
------------------------------------------------------------
```

---

## 1. Prerequisites

- Node.js 18+
- A working microphone
- Google Cloud project with **Speech-to-Text v2** enabled
- Hugging Face account + API token

Install PortAudio if your OS requires it for mic access.

**macOS:**

```bash
brew install portaudio
```

**Ubuntu/Debian:**

```bash
sudo apt-get install portaudio19-dev
```

---

## 2. Environment variables

Set these before running:

```bash
export GOOGLE_APPLICATION_CREDENTIALS="/absolute/path/to/your-service-account.json"
export GOOGLE_CLOUD_PROJECT="your-gcp-project-id"
export HF_API_TOKEN="your-huggingface-api-token"
```

The code uses the default v2 recognizer path:

```text
projects/$GOOGLE_CLOUD_PROJECT/locations/global/recognizers/_
```

(If Google changes v2 streaming semantics, adjust the `request` shape in
`src/index.ts` accordingly.)

---

## 3. Install and run

In the project folder:

```bash
npm install
```

For development with TypeScript:

```bash
npx ts-node src/index.ts
```

Or compile and run:

```bash
npm run build
npm run start:prod
```

Speak into your mic and watch the console for live **emotion + intent + STT**.

---

## 4. Notes

- Emotion model + embeddings are called through the Hugging Face Inference API.
- The app is intentionally simple and terminal-based; you can later hook it into
  a web server or GUI.
- Text generation is **not** wired in here to keep dependencies light, but you
  can easily add an OpenAI or Hugging Face generation call in the `handleFinalResult`
  function where the transcript string is available.
