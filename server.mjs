/* ============================================================
   server.mjs — سيرفر واحد بدون أي مكتبات خارجية
   ------------------------------------------------------------
   بيقدّم omega.html على أي مسار غير /api، وبيعمل وسيط على
   POST /api/ai لموديل DeepSeek. المفتاح بيتقرأ من متغير بيئة
   على السيرفر (DEEPSEEK_API_KEY) وعمره ما بيرجع للمتصفح.

   متغيرات البيئة:
     DEEPSEEK_API_KEY   مفتاح DeepSeek (إلزامي للردود الحقيقية)
     ACCESS_PHRASE      كلمة مرور واحدة للسايت (اختياري — فاضية = مفتوح)
     PORT               البورت (Render بيحدده لوحده)
     AI_MODEL           الموديل الافتراضي (deepseek-flash)
     RATE_LIMIT         أقصى طلبات في الدقيقة لكل IP (30)
   ============================================================ */
import http from 'node:http';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PAGE = path.join(__dirname, 'omega.html');

const PORT = Number(process.env.PORT || 8080);
const API_KEY = String(process.env.DEEPSEEK_API_KEY || process.env.AI_API_KEY || '').trim();
const ACCESS_PHRASE = String(process.env.ACCESS_PHRASE || '').trim();
const BASE_URL = String(process.env.AI_BASE_URL || 'https://api.deepseek.com').replace(/\/$/, '');
const DEFAULT_MODEL = String(process.env.AI_MODEL || 'deepseek-flash').trim();
/* قائمة الموديلات المسموحة — أي موديل تاني بيترفض */
const ALLOWED_MODELS = ['deepseek-flash', 'deepseek-v4-pro'];
const VISION_MODELS = ['deepseek-flash'];
const RATE_LIMIT = Number(process.env.RATE_LIMIT || 30);
const MAX_BODY = 14 * 1024 * 1024;   /* 14 ميجا (صور base64) */

/* ---------- ردود JSON من غير كاش ---------- */
function json(res, status, body) {
  const data = JSON.stringify(body);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': Buffer.byteLength(data),
    'Cache-Control': 'no-store',
    'X-Content-Type-Options': 'nosniff'
  });
  res.end(data);
}

/* ---------- حد بسيط للطلبات لكل IP ---------- */
const hits = new Map();
function rateLimited(ip) {
  const now = Date.now();
  const rec = hits.get(ip);
  if (!rec || now > rec.reset) { hits.set(ip, { count: 1, reset: now + 60000 }); return false; }
  rec.count += 1;
  return rec.count > RATE_LIMIT;
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    let size = 0;
    const chunks = [];
    req.on('data', (c) => {
      size += c.length;
      if (size > MAX_BODY) { reject(Object.assign(new Error('too_large'), { status: 413 })); req.destroy(); return; }
      chunks.push(c);
    });
    req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
    req.on('error', reject);
  });
}

function cleanMessages(list) {
  if (!Array.isArray(list)) return [];
  return list
    .filter((m) => m && (m.role === 'user' || m.role === 'assistant') && typeof m.content === 'string')
    .slice(-20)
    .map((m) => ({ role: m.role, content: m.content.slice(0, 20000) }));
}

function cleanImages(list) {
  if (!Array.isArray(list)) return [];
  return list
    .filter((u) => typeof u === 'string' && /^data:image\/(png|jpe?g|webp);base64,/.test(u) && u.length < 8 * 1024 * 1024)
    .slice(0, 3);
}

/* ---------- استدعاء DeepSeek (متوافق مع OpenAI) ---------- */
async function callDeepSeek({ key, model, system, messages, images, temperature, maxTokens }) {
  const msgs = [];
  if (system) msgs.push({ role: 'system', content: String(system).slice(0, 8000) });
  messages.forEach((m) => msgs.push({ role: m.role, content: m.content }));

  if (images.length) {
    const last = msgs[msgs.length - 1];
    const parts = [{ type: 'text', text: (last && last.content) || 'حلّل الصورة دي.' }];
    images.forEach((u) => parts.push({ type: 'image_url', image_url: { url: u } }));
    if (last) last.content = parts;
    else msgs.push({ role: 'user', content: parts });
  }

  const res = await fetch(BASE_URL + '/chat/completions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + key },
    body: JSON.stringify({
      model,
      messages: msgs,
      temperature: typeof temperature === 'number' ? temperature : 0.7,
      max_tokens: Math.min(Number(maxTokens) || 1200, 4000)
    }),
    signal: AbortSignal.timeout(90000)
  });
  const text = await res.text();
  if (!res.ok) throw Object.assign(new Error('provider_error'), { status: res.status, detail: text.slice(0, 500) });
  let data;
  try { data = JSON.parse(text); } catch { throw Object.assign(new Error('bad_provider_json'), { status: 502 }); }
  const out = data.choices && data.choices[0] && data.choices[0].message && data.choices[0].message.content;
  if (!out) throw Object.assign(new Error('empty_response'), { status: 502 });
  return String(out).trim();
}

/* ---------- السيرفر ---------- */
const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, 'http://localhost');
  const pathname = decodeURIComponent(url.pathname);
  const ip = (req.headers['x-forwarded-for'] || '').split(',')[0].trim() || req.socket.remoteAddress || 'unknown';

  try {
    /* ---- حالة السيرفر ---- */
    if (pathname === '/api/ai/health') {
      if (req.method !== 'GET' && req.method !== 'HEAD') return json(res, 405, { error: 'method_not_allowed' });
      return json(res, 200, {
        ok: true,
        provider: 'deepseek',
        model: DEFAULT_MODEL,
        models: ALLOWED_MODELS,
        vision: VISION_MODELS.indexOf(DEFAULT_MODEL) === 0,
        keyOnServer: Boolean(API_KEY),
        allowsClientKey: false,
        gate: Boolean(ACCESS_PHRASE)
      });
    }

    /* ---- الوسيط ---- */
    if (pathname === '/api/ai') {
      if (req.method !== 'POST') return json(res, 405, { error: 'method_not_allowed' });
      if (rateLimited(ip)) return json(res, 429, { error: 'rate_limited', message: 'محاولات كتير، استنى دقيقة.' });

      /* كلمة المرور المشتركة: لو متسجلة، مفيش أي استدعاء من غيرها */
      if (ACCESS_PHRASE) {
        const given = String(req.headers['x-access-phrase'] || '').trim();
        if (given !== ACCESS_PHRASE) {
          return json(res, 401, {
            error: 'locked',
            message: 'السايت محمي بكلمة مرور. اكتبها مرة واحدة وهتتسجل على الجهاز ده.'
          });
        }
      }

      const raw = await readBody(req);
      let body;
      try { body = JSON.parse(raw || '{}'); } catch { return json(res, 400, { error: 'bad_json' }); }

      const messages = cleanMessages(body.messages);
      if (!messages.length) return json(res, 400, { error: 'no_messages' });
      const images = cleanImages(body.images);

      if (!API_KEY) {
        return json(res, 400, {
          error: 'no_key',
          message: 'مفيش مفتاح على السيرفر. حط DEEPSEEK_API_KEY في متغيرات البيئة.'
        });
      }

      const requested = String(body.model || '').trim();
      const model = ALLOWED_MODELS.indexOf(requested) >= 0 ? requested : DEFAULT_MODEL;

      try {
        const text = await callDeepSeek({
          key: API_KEY,
          model,
          system: body.system,
          messages,
          images,
          temperature: body.temperature,
          maxTokens: body.maxTokens
        });
        return json(res, 200, { text, model, provider: 'deepseek' });
      } catch (err) {
        const status = err.status && err.status >= 400 && err.status < 600 ? err.status : 502;
        return json(res, status, { error: err.message || 'provider_error', status, detail: err.detail || '' });
      }
    }

    if (pathname.startsWith('/api/')) return json(res, 404, { error: 'not_found' });

    /* ---- أي مسار تاني: الصفحة الوحيدة ---- */
    if (req.method !== 'GET' && req.method !== 'HEAD') return json(res, 405, { error: 'method_not_allowed' });
    const page = await readFile(PAGE).catch(() => null);
    if (!page) return json(res, 500, { error: 'page_missing', message: 'omega.html مش موجود جنب server.mjs.' });
    res.writeHead(200, {
      'Content-Type': 'text/html; charset=utf-8',
      'Content-Length': page.length,
      'Cache-Control': 'no-store',
      'X-Content-Type-Options': 'nosniff'
    });
    return res.end(req.method === 'HEAD' ? undefined : page);
  } catch (err) {
    if (err.status === 413) return json(res, 413, { error: 'too_large' });
    console.error('[omega] خطأ:', err.message);
    if (!res.headersSent) return json(res, 500, { error: 'server_error' });
    res.end();
  }
});

server.listen(PORT, () => {
  console.log('أوميجا شغال على http://localhost:' + PORT);
  console.log('الموديل: ' + DEFAULT_MODEL + ' | المسموح: ' + ALLOWED_MODELS.join(', '));
  console.log(API_KEY ? 'المفتاح: متسجل على السيرفر ✓' : 'المفتاح: مش موجود — حط DEEPSEEK_API_KEY');
  console.log('كلمة مرور السايت: ' + (ACCESS_PHRASE ? 'مفعّلة' : 'مقفولة (أي حد عنده اللينك يقدر يستخدمه)'));
});
