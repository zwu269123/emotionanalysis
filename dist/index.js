"use strict";
var __importDefault = (this && this.__importDefault) || function (mod) {
    return (mod && mod.__esModule) ? mod : { "default": mod };
};
Object.defineProperty(exports, "__esModule", { value: true });
const dotenv_1 = __importDefault(require("dotenv"));
dotenv_1.default.config();
const speech_1 = require("@google-cloud/speech");
const mic_1 = __importDefault(require("mic"));
const axios_1 = __importDefault(require("axios"));
// -----------------------------
// Configuration
// -----------------------------
const RATE = 16000;
const CHANNELS = 1;
const EMOTION_WINDOW_SECONDS = 2.0;
const EMOTION_WINDOW_BYTES = RATE * EMOTION_WINDOW_SECONDS * 2; // 16-bit (2 bytes)
const EMOTION_MODEL_ID = 'firdhokk/speech-emotion-recognition-with-openai-whisper-large-v3';
const EMBEDDING_MODEL_ID = 'sentence-transformers/all-MiniLM-L6-v2';
const PROJECT_ID = process.env.GOOGLE_CLOUD_PROJECT;
const HF_API_TOKEN = process.env.HF_API_TOKEN;
if (!PROJECT_ID) {
    throw new Error('GOOGLE_CLOUD_PROJECT env var must be set');
}
if (!HF_API_TOKEN) {
    console.warn('[WARN] HF_API_TOKEN not set; emotion + intent calls will fail.');
}
const RECOGNIZER_PATH = `projects/${PROJECT_ID}/locations/global/recognizers/_`;
function cosineSimilarity(a, b) {
    if (a.length !== b.length)
        return -1;
    let dot = 0;
    let na = 0;
    let nb = 0;
    for (let i = 0; i < a.length; i++) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if (na === 0 || nb === 0)
        return -1;
    return dot / (Math.sqrt(na) * Math.sqrt(nb));
}
async function hfPostBinary(modelId, data) {
    const url = `https://api-inference.huggingface.co/models/${modelId}`;
    const resp = await axios_1.default.post(url, data, {
        headers: {
            Authorization: `Bearer ${HF_API_TOKEN}`,
            'Content-Type': 'application/octet-stream',
        },
        timeout: 30000,
    });
    return resp.data;
}
async function hfPostJSON(modelId, jsonBody) {
    const url = `https://api-inference.huggingface.co/pipeline/feature-extraction/${modelId}`;
    const resp = await axios_1.default.post(url, jsonBody, {
        headers: {
            Authorization: `Bearer ${HF_API_TOKEN}`,
            'Content-Type': 'application/json',
        },
        timeout: 30000,
    });
    return resp.data;
}
// -----------------------------
// Emotion analyzer (audio)
// -----------------------------
class EmotionAnalyzer {
    constructor() {
        this.lastEmotion = 'Unknown';
        this.lastUpdate = 0;
        this.buffer = Buffer.alloc(EMOTION_WINDOW_BYTES);
    }
    addChunk(chunk) {
        // Sliding window over last EMOTION_WINDOW_BYTES
        if (chunk.length >= EMOTION_WINDOW_BYTES) {
            this.buffer = chunk.slice(chunk.length - EMOTION_WINDOW_BYTES);
        }
        else {
            const cut = this.buffer.slice(chunk.length);
            this.buffer = Buffer.concat([cut, chunk]);
        }
    }
    async maybePredict(minIntervalMs = 800) {
        const now = Date.now();
        if (now - this.lastUpdate < minIntervalMs) {
            return this.lastEmotion;
        }
        this.lastUpdate = now;
        if (!HF_API_TOKEN)
            return this.lastEmotion;
        try {
            const data = await hfPostBinary(EMOTION_MODEL_ID, this.buffer);
            let candidates = [];
            if (Array.isArray(data)) {
                if (Array.isArray(data[0])) {
                    candidates = data[0];
                }
                else {
                    candidates = data;
                }
            }
            if (!candidates.length)
                return this.lastEmotion;
            const best = candidates.reduce((a, b) => (a.score >= b.score ? a : b));
            this.lastEmotion = best.label ?? 'Unknown';
        }
        catch (err) {
            console.error('[EMOTION] Error calling Hugging Face:', err.message);
        }
        return this.lastEmotion;
    }
    getLastEmotion() {
        return this.lastEmotion;
    }
}
const INTENT_TEMPLATES = {
    greeting: 'hello hi nice to meet you good morning good evening hey there',
    question: 'who what when where why how can could should do you',
    agreement: 'yes okay sure sounds good I agree absolutely',
    disagreement: 'no I do not agree I disagree that is wrong not true',
    emotion_report: 'I feel happy I feel sad I am angry I am upset I am excited',
    other: 'general statement with no specific intent',
};
class TextSemanticAnalyzer {
    constructor(templates) {
        this.intentEmbeddings = new Map();
        this.templates = templates;
    }
    static async create() {
        const analyzer = new TextSemanticAnalyzer(INTENT_TEMPLATES);
        await analyzer.initializeEmbeddings();
        return analyzer;
    }
    async initializeEmbeddings() {
        if (!HF_API_TOKEN) {
            console.warn('[INTENT] HF_API_TOKEN not set; intent will always be "other".');
            return;
        }
        for (const [name, text] of Object.entries(this.templates)) {
            const emb = await this.embed(text);
            if (emb) {
                this.intentEmbeddings.set(name, emb);
            }
        }
        console.log('[INIT] Intent template embeddings ready');
    }
    async embed(text) {
        if (!HF_API_TOKEN)
            return null;
        try {
            const data = await hfPostJSON(EMBEDDING_MODEL_ID, {
                inputs: text,
            });
            if (Array.isArray(data)) {
                if (Array.isArray(data[0])) {
                    // [ [dim] ]
                    return data[0];
                }
                return data;
            }
        }
        catch (err) {
            console.error('[INTENT] Error getting embedding:', err.message);
        }
        return null;
    }
    async inferIntent(text) {
        if (!text.trim())
            return 'other';
        if (!HF_API_TOKEN)
            return 'other';
        const emb = await this.embed(text);
        if (!emb)
            return 'other';
        let bestIntent = 'other';
        let bestScore = -1;
        for (const [name, tmplEmb] of this.intentEmbeddings.entries()) {
            const score = cosineSimilarity(emb, tmplEmb);
            if (score > bestScore) {
                bestScore = score;
                bestIntent = name;
            }
        }
        return bestIntent;
    }
}
// -----------------------------
// STT + mic streaming
// -----------------------------
async function main() {
    console.log('[INIT] Real-time Speech + Emotion Analyzer (TypeScript)');
    console.log(`[INIT] Recognizer: ${RECOGNIZER_PATH}`);
    const emotionAnalyzer = new EmotionAnalyzer();
    const textAnalyzer = await TextSemanticAnalyzer.create();
    const client = new speech_1.SpeechClient();
    const request = {
        recognizer: RECOGNIZER_PATH,
        streamingConfig: {
            config: {
                autoDecodingConfig: {},
                languageCodes: ['en-US'],
                model: 'long',
            },
        },
    };
    console.log('[INFO] Starting Google STT v2 streaming...');
    const recognizeStream = client
        .streamingRecognize(request)
        .on('error', (err) => {
        console.error('[STT] Error:', err.message);
    })
        .on('data', async (response) => {
        const now = Date.now();
        const relSeconds = (now - startTime) / 1000;
        if (!response.results)
            return;
        for (const result of response.results) {
            const alternatives = result.alternatives || [];
            if (!alternatives.length)
                continue;
            const transcript = (alternatives[0].transcript || '').trim();
            const isFinal = !!result.isFinal;
            if (isFinal && transcript) {
                const emotion = emotionAnalyzer.getLastEmotion();
                const intent = await textAnalyzer.inferIntent(transcript);
                console.log(`[${relSeconds.toFixed(1).padStart(5, ' ')}s] Emotion=${emotion} | Intent=${intent}`);
                console.log(`  STT: ${transcript}`);
                console.log('------------------------------------------------------------');
            }
        }
    });
    // Microphone setup
    const micInstance = (0, mic_1.default)({
        rate: String(RATE),
        channels: String(CHANNELS),
        encoding: 'signed-integer',
        endian: 'little',
        bitwidth: 16,
    });
    const micInputStream = micInstance.getAudioStream();
    micInputStream.on('error', (err) => {
        console.error('[AUDIO] Microphone error:', err.message);
    });
    micInputStream.on('data', (data) => {
        // Feed STT
        recognizeStream.write({ audioContent: data });
        // Feed emotion
        emotionAnalyzer.addChunk(data);
    });
    // Periodically refresh emotion prediction
    setInterval(() => {
        emotionAnalyzer.maybePredict().catch((err) => {
            console.error('[EMOTION] Periodic error:', err.message);
        });
    }, 800);
    micInstance.start();
    console.log('[AUDIO] Microphone listening... Press Ctrl+C to stop.');
}
const startTime = Date.now();
main().catch((err) => {
    console.error('[FATAL] ', err);
    process.exit(1);
});
