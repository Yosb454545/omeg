/* ============================================================
   server.mjs — سيرفر واحد بدون أي مكتبات خارجية
   ------------------------------------------------------------
   بيقدّم omega.html على أي مسار غير /api، وبيعمل وسيط على
   POST /api/ai. المفاتيح بتتقرأ من متغيرات بيئة على السيرفر
   وعمرها ما بترجع للمتصفح.

   المزوّدون:
     Google Gemini  (مجاني)  GEMINI_API_KEY     موديل gemini-3.5-flash-lite
     DeepSeek       (مدفوع)  DEEPSEEK_API_KEY   موديل deepseek-flash

   متغيرات البيئة:
     GEMINI_API_KEY     مفتاح Gemini المجاني
     DEEPSEEK_API_KEY   مفتاح DeepSeek (اختياري)
     AI_PROVIDER        يحدد المزوّد الافتراضي: gemini أو deepseek
     AI_MODEL           يحدد الموديل الافتراضي للمزوّد النشط
     ACCESS_PHRASE      كلمة مرور واحدة للسايت (اختياري — فاضية = مفتوح)
     PORT               البورت (Render بيحدده لوحده)
     RATE_LIMIT         أقصى طلبات في الدقيقة لكل IP (30)
   ============================================================ */
import http from 'node:http';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PAGE = path.join(__dirname, 'omega.html');

const PORT = Number(process.env.PORT || 8080);
const ACCESS_PHRASE = String(process.env.ACCESS_PHRASE || '').trim();
const PROVIDER_ENV = String(process.env.AI_PROVIDER || '').trim().toLowerCase();
const MODEL_ENV = String(process.env.AI_MODEL || '').trim();
const RATE_LIMIT = Number(process.env.RATE_LIMIT || 30);
const MAX_BODY = 14 * 1024 * 1024;   /* 14 ميجا (صور base64) */

const PROVIDERS = {
  gemini: {
    label: 'Google Gemini',
    key: String(process.env.GEMINI_API_KEY || process.env.GOOGLE_API_KEY || '').trim(),
    base: 'https://generativelanguage.googleapis.com/v1beta',
    defaultModel: 'gemini-3.5-flash-lite',
    models: ['gemini-3.5-flash-lite', 'gemini-3.1-flash-lite'],
    vision: true
  },
  deepseek: {
    label: 'DeepSeek',
    key: String(process.env.DEEPSEEK_API_KEY || process.env.AI_API_KEY || '').trim(),
    base: String(process.env.AI_BASE_URL || 'https://api.deepseek.com').replace(/\/$/, ''),
    defaultModel: 'deepseek-flash',
    models: ['deepseek-flash', 'deepseek-v4-pro'],
    vision: true
  }
};

/* المزوّد الافتراضي: AI_PROVIDER لو متسجل، وإلا Gemini لو مفتاحه موجود (المجاني)، وإلا DeepSeek */
function defaultProvider() {
  if (PROVIDER_ENV && PROVIDERS[PROVIDER_ENV]) return PROVIDER_ENV;
  if (PROVIDERS.gemini.key) return 'gemini';
  if (PROVIDERS.deepseek.key) return 'deepseek';
  return 'gemini';
}

/* الاختيار النهائي لكل طلب: اختيار الإعدادات لو مفتاحه موجود، وإلا الافتراضي */
function resolveProvider(requested) {
  const wanted = String(requested || '').trim().toLowerCase();
  if (wanted && PROVIDERS[wanted] && PROVIDERS[wanted].key) return wanted;
  return defaultProvider();
}

function modelFor(provider, requested) {
  const p = PROVIDERS[provider];
  const wanted = String(requested || '').trim();
  if (wanted && p.models.indexOf(wanted) >= 0) return wanted;
  if (MODEL_ENV && p.models.indexOf(MODEL_ENV) >= 0) return MODEL_ENV;
  return p.defaultModel;
}

function anyKey() {
  return Object.keys(PROVIDERS).some((k) => Boolean(PROVIDERS[k].key));
}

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

  const res = await fetch(PROVIDERS.deepseek.base + '/chat/completions', {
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

/* ---------- استدعاء Gemini (Google AI) ---------- */
async function callGemini({ key, model, system, messages, images, temperature, maxTokens }) {
  const contents = messages.map((m) => ({
    role: m.role === 'assistant' ? 'model' : 'user',
    parts: [{ text: m.content }]
  }));
  if (images.length) {
    const last = contents[contents.length - 1];
    const target = (last && last.role === 'user') ? last : (contents.push({ role: 'user', parts: [] }), contents[contents.length - 1]);
    images.forEach((u) => {
      const m = /^data:([^;]+);base64,(.*)$/.exec(u);
      if (m) target.parts.push({ inline_data: { mime_type: m[1], data: m[2] } });
    });
  }

  const payload = {
    contents,
    generationConfig: {
      temperature: typeof temperature === 'number' ? temperature : 0.7,
      maxOutputTokens: Math.min(Number(maxTokens) || 1200, 4000)
    }
  };
  if (system) payload.systemInstruction = { parts: [{ text: String(system).slice(0, 8000) }] };

  const res = await fetch(PROVIDERS.gemini.base + '/models/' + encodeURIComponent(model) + ':generateContent', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'x-goog-api-key': key },
    body: JSON.stringify(payload),
    signal: AbortSignal.timeout(90000)
  });
  const text = await res.text();
  if (!res.ok) {
    let detail = text.slice(0, 600);
    let status = res.status;
    let message = 'gemini_error';
    try {
      const j = JSON.parse(text);
      const err = j.error || {};
      message = err.status || err.message || message;
      detail = JSON.stringify(err).slice(0, 600);
    } catch { /* نص مش JSON */ }
    throw Object.assign(new Error(message), { status, detail });
  }
  let data;
  try { data = JSON.parse(text); } catch { throw Object.assign(new Error('bad_provider_json'), { status: 502 }); }
  const cand = data.candidates && data.candidates[0];
  const parts = (cand && cand.content && cand.content.parts) || [];
  const out = parts.map((x) => x.text || '').join('\n').trim();
  if (!out) {
    const blocked = data.promptFeedback && data.promptFeedback.blockReason;
    throw Object.assign(new Error(blocked ? 'blocked_' + blocked : 'empty_response'), { status: 502 });
  }
  return out;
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
      const provider = defaultProvider();
      const p = PROVIDERS[provider];
      return json(res, 200, {
        ok: true,
        provider,
        model: modelFor(provider),
        models: p.models,
        vision: Boolean(p.vision),
        keyOnServer: anyKey(),
        providers: Object.keys(PROVIDERS).map((k) => ({ id: k, label: PROVIDERS[k].label, key: Boolean(PROVIDERS[k].key) })),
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

      const provider = resolveProvider(body.provider);
      const p = PROVIDERS[provider];

      if (!p.key) {
        return json(res, 400, {
          error: 'no_key',
          message: provider === 'gemini'
            ? 'مفيش مفتاح Gemini على السيرفر. حط GEMINI_API_KEY في متغيرات البيئة — المفتاح مجاني من Google AI Studio.'
            : 'مفيش مفتاح DeepSeek على السيرفر. حط DEEPSEEK_API_KEY في متغيرات البيئة.'
        });
      }

      const model = modelFor(provider, body.model);
      const args = {
        key: p.key,
        model,
        system: body.system,
        messages,
        images,
        temperature: body.temperature,
        maxTokens: body.maxTokens
      };

      try {
        const text = provider === 'gemini' ? await callGemini(args) : await callDeepSeek(args);
        return json(res, 200, { text, model, provider });
      } catch (err) {
        const status = err.status && err.status >= 400 && err.status < 600 ? err.status : 502;
        const raw = String(err.message || 'provider_error');
        const detail = String(err.detail || '');
        let message = raw;
        if (status === 429) {
          message = 'الحصة المجانية خلصت دلوقتي. استنى دقيقة وجرّب تاني — أو جرّب تاني بعد ما الحصة ترجع.';
        } else if (provider === 'gemini' && (/API key not valid|API_KEY_INVALID/i.test(detail) || raw === 'UNAUTHENTICATED' || raw === 'PERMISSION_DENIED')) {
          message = 'مفتاح Gemini مرفوض. راجع GEMINI_API_KEY في متغيرات البيئة.';
        } else if (provider === 'gemini' && raw === 'NOT_FOUND') {
          message = 'الموديل ' + model + ' مش متاح على المفتاح ده.';
        }
        return json(res, status, { error: raw, status, message, provider, detail });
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
  const provider = defaultProvider();
  console.log('المزوّد: ' + provider + ' | الموديل: ' + modelFor(provider) + ' | المسموح: ' + PROVIDERS[provider].models.join(', '));
  Object.keys(PROVIDERS).forEach((k) => {
    console.log('  ' + k + ': ' + (PROVIDERS[k].key ? 'المفتاح متسجل ✓' : 'مفيش مفتاح'));
  });
  if (!anyKey()) console.log('مفيش أي مفتاح. حط GEMINI_API_KEY (مجاني) أو DEEPSEEK_API_KEY.');
  console.log('كلمة مرور السايت: ' + (ACCESS_PHRASE ? 'مفعّلة' : 'مقفولة (أي حد عنده اللينك يقدر يستخدمه)'));
});
