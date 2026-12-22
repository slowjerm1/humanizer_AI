import express from 'express';
import fs from 'fs';
import path from 'path';

const app = express();
const PORT = 3001;
const DATASET_PATH = path.join(process.cwd(), 'server', 'dataset.json');
const OLLAMA_URL = process.env.OLLAMA_URL || 'http://127.0.0.1:11434/api/generate';
const OLLAMA_MODEL = process.env.OLLAMA_MODEL || 'llama3.2';

app.use(express.json({ limit: '1mb' }));

app.post('/api/translate', async (req, res) => {
  const { text = '', targetLanguage = 'French', sourceLanguage = 'auto', model = OLLAMA_MODEL } = req.body || {};
  if (!String(text).trim()) return res.status(400).json({ error: 'Enter text to translate.' });
  if (String(text).length > 30000) return res.status(413).json({ error: 'Translation is limited to 30,000 characters per request.' });
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 120000);
  try {
    const response = await fetch(OLLAMA_URL, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, signal: controller.signal,
      body: JSON.stringify({ model,
        prompt: 'Translate the following text from ' + (sourceLanguage === 'auto' ? 'the detected source language' : sourceLanguage) + ' into ' + targetLanguage + '. Return only the translation. Preserve meaning, names, numbers, formatting, paragraph breaks and citations. Do not summarise or add commentary.\n\n' + text,
        stream: false }),
    });
    if (!response.ok) throw new Error('Local model request failed');
    const data = await response.json();
    const translatedText = String(data.response || '').trim();
    if (!translatedText) throw new Error('The language model returned an empty translation.');
    return res.json({ translatedText, sourceLanguage, targetLanguage, model });
  } catch (error) {
    const message = error?.name === 'AbortError' ? 'Translation timed out. Try a shorter passage.' : 'Translator requires Ollama to be running with the configured local model. Start Ollama and pull the configured model.';
    return res.status(503).json({ error: message });
  } finally { clearTimeout(timeout); }
});

app.get('/api/dataset', (_req, res) => {
  try {
    if (fs.existsSync(DATASET_PATH)) {
      const data = JSON.parse(fs.readFileSync(DATASET_PATH, 'utf-8'));
      return res.json({ entries: data });
    }
  } catch {}
  res.json({ entries: [] });
});

app.post('/api/dataset', (req, res) => {
  const { original, humanized, label = 'human' } = req.body || {};
  if (!original || !humanized) {
    return res.status(400).json({ error: 'original and humanized fields are required' });
  }
  let entries = [];
  try {
    if (fs.existsSync(DATASET_PATH)) {
      entries = JSON.parse(fs.readFileSync(DATASET_PATH, 'utf-8'));
    }
  } catch {}
  entries.unshift({
    id: Date.now().toString(),
    original,
    humanized,
    label,
    createdAt: new Date().toISOString(),
  });
  fs.writeFileSync(DATASET_PATH, JSON.stringify(entries.slice(0, 200), null, 2));
  res.json({ saved: true, count: entries.length });
});

app.get('/api/ollama/status', async (_req, res) => {
  try {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 1500);
    const resp = await fetch('http://127.0.0.1:11434/api/tags', { signal: controller.signal });
    clearTimeout(timeout);
    if (!resp.ok) throw new Error('Ollama not ready');
    const data = await resp.json();
    const models = (data.models || []).map((m) => m.name);
    // Prefer the configured model when it is actually installed, so the whole app
    // uses the same local model instead of whichever one Ollama lists first.
    const activeModel = models.includes(OLLAMA_MODEL) ? OLLAMA_MODEL : models[0] || OLLAMA_MODEL;
    return res.json({ connected: true, models, activeModel });
  } catch {
    return res.json({ connected: false, models: [], activeModel: 'local-engine' });
  }
});

app.listen(PORT, '127.0.0.1', () => {
  console.log(`Humanizer AI API server running on http://127.0.0.1:${PORT}`);
});
