document.addEventListener('DOMContentLoaded', async () => {
  const { escapeHTML, formatDate, showToast } = window.UIUtils;

  const sessionSelector = document.getElementById('sessionSelector');
  const chatMessages = document.getElementById('chatMessages');
  const chatForm = document.getElementById('chatForm');
  const msgInput = document.getElementById('employeeMessageInput');
  const loadingBanner = document.getElementById('agentLoadingIndicator');
  const sendBtn = document.getElementById('sendMsgBtn');
  const endSessionBtn = document.getElementById('endSessionBtn');
  const sessionStatusBadge = document.getElementById('sessionStatusBadge');
  const sessionEndedNotice = document.getElementById('sessionEndedNotice');

  let activeSessionId = new URLSearchParams(window.location.search).get('session_id');
  let activeSessionStatus = 'none';
  let isSending = false;
  let needsInitialLoad = false;

  function setSessionStatus(status) {
    activeSessionStatus = status || 'active';
    const ended = activeSessionStatus !== 'active' && activeSessionStatus !== 'none';
    sessionStatusBadge.className = `badge ${activeSessionStatus === 'active' ? 'badge-warning' : ended ? 'badge-success' : 'badge-neutral'}`;
    sessionStatusBadge.textContent = activeSessionStatus === 'completed'
      ? 'Session Ended'
      : activeSessionStatus === 'none'
        ? 'No session'
        : `Session ${activeSessionStatus}`;
    endSessionBtn.disabled = !activeSessionId || activeSessionStatus !== 'active';
    endSessionBtn.textContent = ended ? 'Session Ended' : 'End Session';
    msgInput.disabled = ended;
    document.getElementById('senderRoleSelect').disabled = ended;
    sendBtn.disabled = ended;
    sessionEndedNotice.classList.toggle('hidden', !ended);
  }

  function renderMessages(messages) {
    document.getElementById('msgCountBadge').textContent = `${messages.length} msgs`;
    if (!messages.length) {
      chatMessages.innerHTML = '<p class="helper-text">No messages yet in this session.</p>';
      return;
    }
    chatMessages.innerHTML = messages.map((m) => {
      const isEmp = m.sender === 'employee';
      return `
        <div class="msg-bubble ${isEmp ? 'msg-employee' : 'msg-customer'}">
          <div>${escapeHTML(m.message_text)}</div>
          <div class="msg-meta">
            <span>${escapeHTML(m.sender.toUpperCase())}</span>
            <span>${escapeHTML(formatDate(m.timestamp))}</span>
          </div>
        </div>
      `;
    }).join('');
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }

  function renderTurnOutput(output) {
    if (!output) {
      ['analysisTurn', 'qaIntent', 'qaSentiment', 'frustrationLevel', 'satisfactionTrend', 'analysisConfidence', 'qaSummary', 'queryUsed', 'krSummary']
        .forEach((id) => { document.getElementById(id).textContent = '—'; });
      document.getElementById('noRelevantResult').textContent = '';
      document.getElementById('turnStateBadge').textContent = 'Waiting for customer turn';
      document.getElementById('rightArticlesList').innerHTML = '<p class="helper-text">No recommendations for this turn.</p>';
      return;
    }
    const analysis = output.turn_analysis || {};
    const knowledge = output.knowledge_recommendation || {};
    const simulation = output.customer_simulation || {};

    document.getElementById('analysisTurn').textContent = output.turn_number || '—';
    document.getElementById('qaIntent').textContent = analysis.intent || '—';
    document.getElementById('qaSentiment').textContent = analysis.emotion || '—';
    document.getElementById('frustrationLevel').textContent = Number.isInteger(analysis.frustration_level)
      ? `${analysis.frustration_level}/10` : '—';
    document.getElementById('satisfactionTrend').textContent = analysis.satisfaction_trend || '—';
    document.getElementById('analysisConfidence').textContent = Number.isFinite(analysis.confidence)
      ? `${Math.round(analysis.confidence * 100)}%` : '—';
    document.getElementById('qaSummary').textContent = analysis.reasoning || '—';
    document.getElementById('queryUsed').textContent = knowledge.query_used || '—';
    document.getElementById('krSummary').textContent = knowledge.summary || '—';
    document.getElementById('noRelevantResult').textContent = knowledge.no_relevant_result
      ? 'No relevant knowledge document was found for this turn.' : '';
    document.getElementById('turnStateBadge').textContent = simulation.conversation_state
      ? `Customer: ${simulation.current_emotion} · ${simulation.conversation_state}`
      : 'Customer turn analyzed';

    const recommendations = knowledge.recommendations || [];
    document.getElementById('rightArticlesList').innerHTML = recommendations.map((a) => `
      <div class="kb-item">
        <div class="kb-item-header">
          <span class="kb-item-title">${escapeHTML(a.title || '')}</span>
          <span class="badge badge-info">${Math.round((a.relevance_score || 0) * 100)}%</span>
        </div>
        <p class="kb-snippet">${escapeHTML(a.snippet || '')}</p>
        <small class="helper-text">${escapeHTML(a.type || 'reference')} · ${escapeHTML(a.section || 'General')} · ${escapeHTML(a.source || '')}</small>
        <small class="helper-text">${escapeHTML(a.reason || '')}</small>
        <small class="helper-text">Citation: [${escapeHTML(a.source || '')}#${escapeHTML(a.chunk_id || '')}]</small>
      </div>
    `).join('') || '<p class="helper-text">No recommendations for this turn.</p>';
  }

  async function loadSession(sessionId) {
    if (!sessionId) return;
    activeSessionId = sessionId;
    try {
      const [session, messages, turnResponse] = await Promise.all([
        window.ApiService.getSessionById(sessionId),
        window.ApiService.getMessages(sessionId),
        window.ApiService.getTurnOutputs(sessionId)
      ]);
      document.getElementById('bannerSessionId').textContent = session.session_id;
      document.getElementById('bannerMode').textContent = session.interaction_mode;
      document.getElementById('bannerProduct').textContent = session.product_name;
      document.getElementById('bannerPersona').textContent = session.persona;
      setSessionStatus(session.status);
      document.getElementById('viewReportLink').href = `coaching-report?session_id=${encodeURIComponent(session.session_id)}`;

      renderMessages(messages);
      const outputs = turnResponse.outputs || [];
      renderTurnOutput(outputs[outputs.length - 1] || session.initial_turn);
    } catch (err) {
      showToast(`Failed to load session: ${err.message}`, 'error');
    }
  }

  async function handleSendMessage() {
    if (isSending) return;
    const text = msgInput.value.trim();
    if (!text) {
      showToast('Please type a message before sending.', 'warning');
      msgInput.focus();
      return;
    }

    isSending = true;
    try {
      sendBtn.disabled = true;
      loadingBanner.classList.remove('hidden');

      // Auto-create an active session if none is currently selected
      if (!activeSessionId) {
        showToast('Initializing new support session...', 'info');
        const newSession = await window.ApiService.createSession({
          interaction_mode: 'simulator',
          product_name: 'AeroSound Pro ANC Headphones',
          customer_scenario: text,
          persona: 'Angry'
        });
        activeSessionId = newSession.session_id;
        setSessionStatus(newSession.status || 'active');
        if (newSession.initial_turn) {
          renderTurnOutput(newSession.initial_turn);
        }
        const opt = document.createElement('option');
        opt.value = newSession.session_id;
        opt.textContent = `${newSession.session_id} — ${newSession.product_name} (active)`;
        if (sessionSelector.options.length === 1 && !sessionSelector.options[0].value) {
          sessionSelector.innerHTML = '';
        }
        sessionSelector.prepend(opt);
        sessionSelector.value = activeSessionId;
        document.getElementById('bannerSessionId').textContent = newSession.session_id;
        document.getElementById('bannerMode').textContent = newSession.interaction_mode;
        document.getElementById('bannerProduct').textContent = newSession.product_name;
        document.getElementById('bannerPersona').textContent = newSession.persona;
        document.getElementById('viewReportLink').href = `coaching-report?session_id=${encodeURIComponent(newSession.session_id)}`;
      }

      const sender = document.getElementById('senderRoleSelect').value || 'employee';

      const result = await window.ApiService.sendMessage(activeSessionId, {
        sender,
        message_text: text
      });

      msgInput.value = '';
      const updatedMessages = await window.ApiService.getMessages(activeSessionId);
      renderMessages(updatedMessages);
      if (result.turn_output) {
        renderTurnOutput(result.turn_output);
      }
    } catch (err) {
      showToast(`Message failed: ${err.message}`, 'error');
      console.error('Send message error:', err);
    } finally {
      isSending = false;
      sendBtn.disabled = activeSessionStatus !== 'active' && activeSessionStatus !== 'none';
      loadingBanner.classList.add('hidden');
    }
  }

  chatForm.addEventListener('submit', (e) => {
    e.preventDefault();
    handleSendMessage();
  });

  // Direct send button click listener
  sendBtn.addEventListener('click', (e) => {
    e.preventDefault();
    handleSendMessage();
  });

  // Send on Enter (allow Shift+Enter for new line)
  msgInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSendMessage();
    }
  });

  sessionSelector.addEventListener('change', () => {
    if (sessionSelector.value) {
      loadSession(sessionSelector.value);
    }
  });

  endSessionBtn.addEventListener('click', async () => {
    if (!activeSessionId || activeSessionStatus !== 'active') return;
    if (!window.confirm('End this support session? New messages and agent runs will be disabled.')) return;

    endSessionBtn.disabled = true;
    try {
      const session = await window.ApiService.endSession(activeSessionId);
      setSessionStatus(session.status);
      const selectedOption = sessionSelector.selectedOptions[0];
      if (selectedOption) selectedOption.textContent = `${session.session_id} — ${session.product_name} (completed)`;
      showToast('Session ended. The conversation is now read-only.', 'success');
    } catch (err) {
      endSessionBtn.disabled = false;
      showToast(`Could not end session: ${err.message}`, 'error');
    }
  });

  async function initConsole() {
    try {
      const sessions = await window.ApiService.getSessions();
      needsInitialLoad = false;
      if (!sessions || !sessions.length) {
        chatMessages.innerHTML = `
          <div style="text-align:center; padding: 28px 16px; color: var(--text-muted);">
            <p style="font-weight:600; margin-bottom:6px;">No Active Support Session</p>
            <p style="font-size:0.85rem; margin-bottom:14px;">Type your support message below to instantly launch a new session, or create one in Session Configuration.</p>
            <a href="session-config" class="btn btn-secondary btn-sm">Configure New Session</a>
          </div>
        `;
        sessionSelector.innerHTML = '<option value="">No sessions available</option>';
        return;
      }

      sessionSelector.innerHTML = '<option value="">Choose a session or start a new one</option>' + sessions.map((s) =>
        `<option value="${escapeHTML(s.session_id)}">${escapeHTML(s.session_id)} — ${escapeHTML(s.product_name)} (${escapeHTML(s.status)})</option>`
      ).join('');

      if (!sessions.some((s) => s.session_id === activeSessionId)) activeSessionId = null;
      const activeSession = sessions.find((s) => s.session_id === activeSessionId);
      if (!activeSession) {
        setSessionStatus('none');
        sessionSelector.value = '';
        renderMessages([]);
        renderTurnOutput(null);
        return;
      }
      setSessionStatus(activeSession?.status || 'active');
      sessionSelector.value = activeSessionId;
      await loadSession(activeSessionId);
    } catch (err) {
      needsInitialLoad = true;
      showToast(`Could not connect to backend: ${err.message}`, 'error');
      console.error('Init console error:', err);
      chatMessages.innerHTML = `
        <div style="text-align:center; padding: 28px 16px; color: var(--danger);">
          <p style="font-weight:600; margin-bottom:6px;">Backend Connection Error</p>
          <p style="font-size:0.85rem;">Waiting for FastAPI server at ${escapeHTML(window.ApiService.config.BASE_URL)} to recover...</p>
        </div>
      `;
    }
  }

  window.addEventListener('api:status-change', (ev) => {
    const state = ev.detail && ev.detail.state;
    if (needsInitialLoad && (state === 'live' || state === 'degraded')) {
      initConsole();
    }
  });

  await initConsole();
});
