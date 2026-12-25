/**
 * API Service & Integration Layer
 * ------------------------------------------------------------
 * - Direct REST API integration with FastAPI backend.
 * - Resilient transport: request timeouts, exponential-backoff retries on
 *   transient failures (429/502/503/504/network), and live health monitoring.
 */
(function (window) {
  'use strict';

  function normalizeBaseUrl(raw) {
    if (!raw) return '';
    return String(raw)
      .trim()
      .replace(/^["']+|["']+$/g, '')
      .replace(/\/+$/, '')
      .replace(/\/(docs|redoc|api)$/i, '');
  }

  const PRODUCTION_BACKEND_URL = 'https://ai-customer-backend-t3e5.onrender.com';
  const LEGACY_BACKEND_URLS = ['https://ai-customer-backend-sqq8.onrender.com'];
  const GITHUB_PAGES_HOSTS = new Set(['ganesan2006.github.io', 'aliya1000.github.io']);
  const RETRYABLE_STATUSES = new Set([429, 502, 503, 504]);

  function isLocalHostname(hostname) {
    return hostname === 'localhost' || hostname === '127.0.0.1' || hostname === '0.0.0.0' || hostname === '[::1]';
  }

  const AppConfig = {
    get BASE_URL() {
      const hostname = window.location.hostname || '';
      const isHttpsPage = window.location.protocol === 'https:';
      const saved = normalizeBaseUrl(localStorage.getItem('api_base_url'));
      const isFastApiServed = (
        window.location.origin &&
        (window.location.protocol === 'http:' || isHttpsPage) &&
        !['5500', '5501', '3000', '5173', '8080'].includes(window.location.port)
      );

      if (saved) {
        const isLegacy = LEGACY_BACKEND_URLS.includes(saved);
        const isInsecureOnHttps = isHttpsPage && saved.startsWith('http://');
        let isDifferentLocalAlias = false;
        if (isFastApiServed && isLocalHostname(hostname)) {
          try {
            const savedUrl = new URL(saved);
            isDifferentLocalAlias =
              isLocalHostname(savedUrl.hostname) &&
              (savedUrl.port || '80') === (window.location.port || '80') &&
              saved !== window.location.origin;
          } catch (_) {}
        }
        if (isLegacy || isInsecureOnHttps || isDifferentLocalAlias) {
          localStorage.removeItem('api_base_url');
        } else {
          return saved;
        }
      }

      // Production GitHub Pages (https://ganesan2006.github.io/) -> Render backend
      if (GITHUB_PAGES_HOSTS.has(hostname) || hostname.endsWith('.github.io')) {
        return PRODUCTION_BACKEND_URL;
      }

      // Production Render deployment (https://ai-customer-backend-t3e5.onrender.com/)
      if (hostname === 'ai-customer-backend-t3e5.onrender.com' || hostname.endsWith('.onrender.com')) {
        return window.location.origin;
      }

      // Localhost FastAPI backend serving frontend directly (e.g. http://localhost:8000 or http://127.0.0.1:8000)
      if (
        window.location.origin &&
        (window.location.protocol === 'http:' || isHttpsPage) &&
        !['5500', '5501', '3000', '5173', '8080'].includes(window.location.port)
      ) {
        return window.location.origin;
      }

      // Local static dev server (5500/3000/5173/8080) or file:// -> target local FastAPI backend
      if (isLocalHostname(hostname)) {
        return `http://${hostname}:8000`;
      }
      return 'http://localhost:8000';
    },
    set BASE_URL(val) {
      const clean = normalizeBaseUrl(val);
      if (clean) {
        localStorage.setItem('api_base_url', clean);
      }
    },
    resetBaseUrl() {
      localStorage.removeItem('api_base_url');
    },
  };

  let lastKnownState = 'unknown';

  function emitConnectionState(state, detail = null) {
    if (state !== lastKnownState) {
      const previous = lastKnownState;
      lastKnownState = state;
      window.dispatchEvent(
        new CustomEvent('api:status-change', {
          detail: { state, previous, detail },
        })
      );
    }
  }

  function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  async function extractErrorMessage(res) {
    const rawText = await res.text().catch(() => '');
    if (!rawText) return res.statusText || `HTTP ${res.status}`;
    try {
      const parsed = JSON.parse(rawText);
      const detail = parsed.detail !== undefined ? parsed.detail : parsed;
      if (typeof detail === 'string') return detail;
      if (detail && typeof detail === 'object') {
        return detail.message || detail.error || JSON.stringify(detail);
      }
    } catch (_) {
      // Plain text error body
    }
    return rawText.slice(0, 300);
  }

  function parseRetryAfterMs(res) {
    const header = res.headers && res.headers.get('retry-after');
    if (!header) return null;
    const seconds = Number(header);
    if (!Number.isFinite(seconds) || seconds <= 0) return null;
    return Math.min(15000, Math.max(250, Math.round(seconds * 1000)));
  }

  async function httpRequest(endpoint, options = {}) {
    const {
      timeoutMs = 30000,
      maxRetries = 2,
      ...fetchOptions
    } = options;
    const url = `${AppConfig.BASE_URL.replace(/\/$/, '')}${endpoint}`;
    const config = { ...fetchOptions };

    if (!(fetchOptions.body instanceof FormData)) {
      config.headers = {
        'Content-Type': 'application/json',
        ...(fetchOptions.headers || {}),
      };
    }

    let lastErr = null;
    const attempts = Math.max(1, maxRetries + 1);

    for (let attempt = 1; attempt <= attempts; attempt += 1) {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), timeoutMs);
      try {
        const res = await fetch(url, { ...config, signal: controller.signal });
        clearTimeout(timer);

        if (!res.ok) {
          const msg = await extractErrorMessage(res);
          const err = new Error(`API ${res.status}: ${msg}`);
          err.status = res.status;

          if (RETRYABLE_STATUSES.has(res.status) && attempt < attempts) {
            const retryMs =
              parseRetryAfterMs(res) ||
              Math.min(6000, 600 * Math.pow(2, attempt - 1) + Math.floor(Math.random() * 250));
            await sleep(retryMs);
            continue;
          }
          if (res.status >= 500) {
            emitConnectionState('degraded', err.message);
          }
          throw err;
        }

        const data = await res.json();
        emitConnectionState('live');
        return data;
      } catch (err) {
        clearTimeout(timer);
        lastErr = err;
        const isAbort = err && err.name === 'AbortError';
        const isNetwork = err instanceof TypeError || isAbort;
        if (isNetwork && attempt < attempts) {
          const backoffMs = Math.min(5000, 500 * Math.pow(2, attempt - 1) + Math.floor(Math.random() * 200));
          await sleep(backoffMs);
          continue;
        }
        if (isNetwork) {
          const friendly = isAbort
            ? new Error(`Request timed out after ${Math.round(timeoutMs / 1000)}s (${endpoint})`)
            : new Error(`Backend unreachable at ${AppConfig.BASE_URL}`);
          emitConnectionState('offline', friendly.message);
          throw friendly;
        }
        throw err;
      }
    }
    throw lastErr || new Error('Request failed');
  }

  const ApiService = {
    config: AppConfig,

    async checkHealth() {
      const url = `${AppConfig.BASE_URL.replace(/\/$/, '')}/health`;
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 6000);
      try {
        const res = await fetch(url, { signal: controller.signal });
        clearTimeout(timer);
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          emitConnectionState('degraded', data.database_error || `HTTP ${res.status}`);
          return { ok: false, state: 'degraded', data };
        }
        const state = data.status === 'healthy' ? 'live' : 'degraded';
        emitConnectionState(state, data);
        return { ok: true, state, data };
      } catch (err) {
        clearTimeout(timer);
        emitConnectionState('offline', err.message);
        return { ok: false, state: 'offline', error: err.message };
      }
    },

    // 1. POST /api/sessions
    async createSession(payload) {
      const timeoutMs = payload && payload.interaction_mode === 'replay' ? 120000 : 45000;
      return httpRequest('/api/sessions', {
        method: 'POST',
        body: JSON.stringify(payload),
        timeoutMs,
        maxRetries: 2,
      });
    },

    // 2. GET /api/sessions
    async getSessions() {
      return httpRequest('/api/sessions', { timeoutMs: 15000, maxRetries: 2 });
    },

    // 3. GET /api/sessions/{id}
    async getSessionById(id) {
      return httpRequest(`/api/sessions/${encodeURIComponent(id)}`, { timeoutMs: 15000, maxRetries: 2 });
    },

    async endSession(id) {
      return httpRequest(`/api/sessions/${encodeURIComponent(id)}/end`, {
        method: 'POST',
        timeoutMs: 15000,
        maxRetries: 1,
      });
    },

    async deleteSession(id) {
      return httpRequest(`/api/sessions/${encodeURIComponent(id)}`, {
        method: 'DELETE',
        timeoutMs: 15000,
        maxRetries: 1,
      });
    },

    // 4. POST /api/sessions/{id}/messages
    async sendMessage(id, payload) {
      return httpRequest(`/api/sessions/${encodeURIComponent(id)}/messages`, {
        method: 'POST',
        body: JSON.stringify(payload),
        timeoutMs: 50000,
        maxRetries: 2,
      });
    },

    // 4b. POST /api/sessions/{id}/messages/stream (Progressive SSE per-agent streaming)
    async sendMessageStream(id, payload, onEvent) {
      const url = `${AppConfig.BASE_URL.replace(/\/$/, '')}/api/sessions/${encodeURIComponent(id)}/messages/stream`;
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 90000);
      try {
        const res = await fetch(url, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
          body: JSON.stringify(payload),
          signal: controller.signal,
        });
        clearTimeout(timer);

        if (!res.ok) {
          const msg = await extractErrorMessage(res);
          const err = new Error(`API ${res.status}: ${msg}`);
          err.status = res.status;
          throw err;
        }

        const ctype = res.headers.get('content-type') || '';
        if (!res.body || !ctype.includes('text/event-stream')) {
          const fallbackData = await res.json();
          emitConnectionState('live');
          return fallbackData;
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder('utf-8');
        let buffer = '';
        let finalResult = null;

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const frames = buffer.split(/\r?\n\r?\n/);
          buffer = frames.pop() || '';
          for (const frame of frames) {
            if (!frame.trim()) continue;
            let eventName = 'message';
            const dataLines = [];
            for (const line of frame.split(/\r?\n/)) {
              if (line.startsWith('event:')) {
                eventName = line.slice(6).trim();
              } else if (line.startsWith('data:')) {
                dataLines.push(line.slice(5).trim());
              }
            }
            if (!dataLines.length) continue;
            const parsed = JSON.parse(dataLines.join('\n'));
            if (eventName === 'error') {
              const detailMsg = typeof parsed.detail === 'string'
                ? parsed.detail
                : (parsed.detail && (parsed.detail.message || JSON.stringify(parsed.detail))) || 'Streaming agent error';
              const err = new Error(`API ${parsed.status_code || 500}: ${detailMsg}`);
              err.status = parsed.status_code || 500;
              throw err;
            }
            if (eventName === 'complete') {
              finalResult = parsed;
            }
            if (typeof onEvent === 'function') {
              onEvent(eventName, parsed);
            }
          }
        }
        emitConnectionState('live');
        return finalResult;
      } catch (err) {
        clearTimeout(timer);
        if (err && err.name === 'AbortError') {
          throw new Error(`Request timed out after 90s (/api/sessions/${id}/messages/stream)`);
        }
        throw err;
      }
    },

    // 4c. Coaching Suggestion & Reply Evaluation endpoints
    async suggestCoaching(id, payload = {}) {
      return httpRequest(`/api/sessions/${encodeURIComponent(id)}/coaching/suggest`, {
        method: 'POST',
        body: JSON.stringify(payload),
        timeoutMs: 45000,
        maxRetries: 1,
      });
    },

    async evaluateReply(id, payload) {
      return httpRequest(`/api/sessions/${encodeURIComponent(id)}/coaching/evaluate`, {
        method: 'POST',
        body: JSON.stringify(payload),
        timeoutMs: 45000,
        maxRetries: 1,
      });
    },

    async assessEscalationRisk(id) {
      return httpRequest(`/api/sessions/${encodeURIComponent(id)}/escalation-risk`, {
        method: 'POST',
        timeoutMs: 45000,
        maxRetries: 1,
      });
    },

    // 5. GET /api/sessions/{id}/messages
    async getMessages(id) {
      return httpRequest(`/api/sessions/${encodeURIComponent(id)}/messages`, {
        timeoutMs: 15000,
        maxRetries: 2,
      });
    },

    async getMessageById(sessionId, messageId) {
      return httpRequest(`/api/sessions/${encodeURIComponent(sessionId)}/messages/${encodeURIComponent(messageId)}`, {
        timeoutMs: 15000,
        maxRetries: 2,
      });
    },

    async deleteMessage(sessionId, messageId) {
      return httpRequest(`/api/sessions/${encodeURIComponent(sessionId)}/messages/${encodeURIComponent(messageId)}`, {
        method: 'DELETE',
        timeoutMs: 15000,
        maxRetries: 1,
      });
    },

    async deleteSessionMessages(sessionId) {
      return httpRequest(`/api/sessions/${encodeURIComponent(sessionId)}/messages`, {
        method: 'DELETE',
        timeoutMs: 15000,
        maxRetries: 1,
      });
    },

    async getTurnOutputs(id) {
      return httpRequest(`/api/sessions/${encodeURIComponent(id)}/turn-outputs`, {
        timeoutMs: 15000,
        maxRetries: 2,
      });
    },

    // 6. POST /api/knowledge/upload
    async uploadKnowledgeDocument(formData) {
      return httpRequest('/api/knowledge/upload', {
        method: 'POST',
        body: formData,
        timeoutMs: 90000,
        maxRetries: 1,
      });
    },

    // 7. GET /api/knowledge/documents
    async getKnowledgeDocuments() {
      return httpRequest('/api/knowledge/documents', { timeoutMs: 15000, maxRetries: 2 });
    },

    // 8. DELETE /api/knowledge/documents/{id}
    async deleteKnowledgeDocument(id) {
      return httpRequest(`/api/knowledge/documents/${encodeURIComponent(id)}`, {
        method: 'DELETE',
        timeoutMs: 15000,
        maxRetries: 1,
      });
    },

    // 9. GET /api/sessions/{id}/coaching-report
    async getCoachingReport(id) {
      return httpRequest(`/api/sessions/${encodeURIComponent(id)}/coaching-report`, {
        timeoutMs: 45000,
        maxRetries: 2,
      });
    },

    // 10. GET /api/products & POST /api/products
    async getProducts() {
      return httpRequest('/api/products', { timeoutMs: 15000, maxRetries: 2 });
    },

    async createProduct(payload) {
      return httpRequest('/api/products', {
        method: 'POST',
        body: JSON.stringify(payload),
        timeoutMs: 15000,
        maxRetries: 1,
      });
    },

    // 11. GET /api/analytics/trends
    async getAnalyticsTrends() {
      return httpRequest('/api/analytics/trends', { timeoutMs: 15000, maxRetries: 2 });
    },

    // 12. POST /api/sessions/{id}/diagnose-image (Multi-Modal Image Defect Analysis)
    async diagnoseImage(id, formData) {
      return httpRequest(`/api/sessions/${encodeURIComponent(id)}/diagnose-image`, {
        method: 'POST',
        body: formData,
        timeoutMs: 45000,
        maxRetries: 1,
      });
    },

    // 13. SSE & WebSocket Streaming URL Helpers
    getStreamUrl(id) {
      return `${AppConfig.BASE_URL.replace(/\/$/, '')}/api/sessions/${encodeURIComponent(id)}/stream`;
    },

    getWebSocketUrl(id) {
      const wsProto = AppConfig.BASE_URL.startsWith('https') ? 'wss' : 'ws';
      const hostPart = AppConfig.BASE_URL.replace(/^https?:\/\//, '').replace(/\/$/, '');
      return `${wsProto}://${hostPart}/api/ws/sessions/${encodeURIComponent(id)}`;
    },
  };

  window.ApiService = ApiService;
})(window);
