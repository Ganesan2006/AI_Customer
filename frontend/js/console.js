document.addEventListener('DOMContentLoaded', async () => {
  const { escapeHTML, formatDate, showToast } = window.UIUtils;

  const sessionSelector = document.getElementById('sessionSelector');
  const chatMessages = document.getElementById('chatMessages');
  const chatForm = document.getElementById('chatForm');
  const msgInput = document.getElementById('employeeMessageInput');
  const loadingBanner = document.getElementById('agentLoadingIndicator');
  const sendBtn = document.getElementById('sendMsgBtn');
  const endSessionBtn = document.getElementById('endSessionBtn');
  const deleteSessionBtn = document.getElementById('deleteSessionBtn');
  const clearMessagesBtn = document.getElementById('clearMessagesBtn');
  const sessionStatusBadge = document.getElementById('sessionStatusBadge');
  const sessionEndedNotice = document.getElementById('sessionEndedNotice');
  const riskAlertOverlay = document.getElementById('riskAlertOverlay');
  const consoleErrorBanner = document.getElementById('consoleErrorBanner');
  const consoleErrorText = document.getElementById('consoleErrorText');
  const retryLoadBtn = document.getElementById('retryLoadBtn');
  const turnSelector = document.getElementById('turnSelector');
  const agentFallbackNotice = document.getElementById('agentFallbackNotice');
  const copySuggestedReplyBtn = document.getElementById('copySuggestedReplyBtn');
  const useSuggestedReplyBtn = document.getElementById('useSuggestedReplyBtn');
  const copyAlternativeReplyBtn = document.getElementById('copyAlternativeReplyBtn');
  const useAlternativeReplyBtn = document.getElementById('useAlternativeReplyBtn');
  const copyEvalReplyBtn = document.getElementById('copyEvalReplyBtn');
  const useEvalReplyBtn = document.getElementById('useEvalReplyBtn');
  const applyDeescalationBtn = document.getElementById('applyDeescalationBtn');
  const copyRiskReplyBtn = document.getElementById('copyRiskReplyBtn');
  const dismissRiskAlertBtn = document.getElementById('dismissRiskAlertBtn');

  let activeSessionId = new URLSearchParams(window.location.search).get('session_id');
  let activeSessionStatus = 'none';
  let isSending = false;
  let needsInitialLoad = false;
  let latestSuggestedReply = '';
  let latestAlternativeReply = '';
  let latestEvalImprovedReply = '';
  let sessionTurnOutputs = [];
  let streamAgentStatuses = {};

  function showConsoleError(msg) {
    if (!consoleErrorBanner) return;
    consoleErrorText.textContent = msg;
    consoleErrorBanner.classList.remove('hidden');
  }

  function hideConsoleError() {
    if (consoleErrorBanner) consoleErrorBanner.classList.add('hidden');
  }

  async function copyTextToClipboard(text, btnEl) {
    if (!text) return;
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
      } else {
        const tmp = document.createElement('textarea');
        tmp.value = text;
        tmp.style.position = 'fixed';
        tmp.style.opacity = '0';
        document.body.appendChild(tmp);
        tmp.select();
        document.execCommand('copy');
        document.body.removeChild(tmp);
      }
      if (btnEl) {
        const original = btnEl.textContent;
        btnEl.textContent = 'Copied!';
        setTimeout(() => { btnEl.textContent = original; }, 1400);
      }
      showToast('Reply copied to clipboard.', 'success');
    } catch (err) {
      showToast(`Copy failed: ${err.message}`, 'error');
    }
  }

  function applySuggestedText(text) {
    if (!text || msgInput.disabled) return;
    msgInput.value = text;
    msgInput.focus();
  }

  copySuggestedReplyBtn.addEventListener('click', () => copyTextToClipboard(latestSuggestedReply, copySuggestedReplyBtn));
  useSuggestedReplyBtn.addEventListener('click', () => applySuggestedText(latestSuggestedReply));
  copyAlternativeReplyBtn.addEventListener('click', () => copyTextToClipboard(latestAlternativeReply, copyAlternativeReplyBtn));
  useAlternativeReplyBtn.addEventListener('click', () => applySuggestedText(latestAlternativeReply));
  copyEvalReplyBtn.addEventListener('click', () => copyTextToClipboard(latestEvalImprovedReply, copyEvalReplyBtn));
  useEvalReplyBtn.addEventListener('click', () => applySuggestedText(latestEvalImprovedReply));
  applyDeescalationBtn.addEventListener('click', () => applySuggestedText(latestSuggestedReply));
  copyRiskReplyBtn.addEventListener('click', () => copyTextToClipboard(latestSuggestedReply, copyRiskReplyBtn));
  dismissRiskAlertBtn.addEventListener('click', () => riskAlertOverlay.classList.add('hidden'));
  retryLoadBtn.addEventListener('click', () => {
    hideConsoleError();
    if (activeSessionId) loadSession(activeSessionId);
    else initConsole();
  });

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
    if (deleteSessionBtn) deleteSessionBtn.disabled = !activeSessionId;
    if (clearMessagesBtn) clearMessagesBtn.disabled = !activeSessionId;
    msgInput.disabled = ended;
    document.getElementById('senderRoleSelect').disabled = ended;
    sendBtn.disabled = ended;
    copySuggestedReplyBtn.disabled = !latestSuggestedReply;
    copyAlternativeReplyBtn.disabled = !latestAlternativeReply;
    useSuggestedReplyBtn.disabled = ended || !latestSuggestedReply;
    useAlternativeReplyBtn.disabled = ended || !latestAlternativeReply;
    sessionEndedNotice.classList.toggle('hidden', !ended);
  }

  function cleanDisplayText(text) {
    if (!text) return '';
    let cleaned = String(text);
    cleaned = cleaned.replace(/Error code:\s*429\s*-\s*\{[\s\S]*?\}\}?/gi, 'AI rate limit reached');
    cleaned = cleaned.replace(/\(Automated LLM reply evaluation unavailable \([^)]*\)/gi, '(Automated LLM evaluation unavailable (AI rate limit reached)');
    cleaned = cleaned.replace(/\s*\(Rule-based fallback:\s*[^)]*\{[\s\S]*?\}\)\s*/gi, ' (Rule-based fallback active).');
    cleaned = cleaned.replace(/https?:\/\/console\.groq\.com\/\S+/gi, '');
    return cleaned.trim();
  }

  function renderAgentStatuses(statuses) {
    if (!agentFallbackNotice) return;
    const entries = Object.entries(statuses || {}).filter(([, info]) => info && info.status && info.status !== 'completed');
    if (!entries.length) {
      agentFallbackNotice.textContent = '';
      agentFallbackNotice.classList.add('hidden');
      return;
    }
    const labels = {
      intent_sentiment: 'Intent & Sentiment',
      knowledge_recommendation: 'Knowledge Recommendation',
      coaching_suggestion: 'Coaching Suggestion',
      escalation_risk: 'Escalation Risk Monitor',
      reply_evaluation: 'Reply Evaluation',
    };
    const summary = entries.map(([k, info]) => {
      const errMsg = cleanDisplayText(info.error);
      return `${labels[k] || k}: ${info.status}${errMsg ? ` (${errMsg})` : ''}`;
    }).join(' · ');
    agentFallbackNotice.textContent = `Partial fallback active — ${summary}`;
    agentFallbackNotice.classList.remove('hidden');
  }

  function renderMessages(messages) {
    document.getElementById('msgCountBadge').textContent = `${messages.length} msgs`;
    if (clearMessagesBtn) clearMessagesBtn.disabled = !activeSessionId || !messages.length;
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
            <span style="display:inline-flex; align-items:center; gap:6px;">
              <span>${escapeHTML(formatDate(m.timestamp))}</span>
              <button type="button" class="msg-delete-btn" data-delete-message-id="${escapeHTML(m.message_id)}" title="Delete message" aria-label="Delete message">Delete</button>
            </span>
          </div>
        </div>
      `;
    }).join('');
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }

  function renderTurnAnalysis(analysis, turnNumber, simulation) {
    if (!analysis) {
      ['analysisTurn', 'qaIntent', 'qaSentiment', 'frustrationLevel', 'satisfactionTrend', 'analysisConfidence', 'qaSummary']
        .forEach((id) => { document.getElementById(id).textContent = '—'; });
      document.getElementById('turnStateBadge').textContent = 'Waiting for customer turn';
      return;
    }
    document.getElementById('analysisTurn').textContent = turnNumber || '—';
    document.getElementById('qaIntent').textContent = analysis.intent || '—';
    document.getElementById('qaSentiment').textContent = analysis.emotion || '—';
    document.getElementById('frustrationLevel').textContent = Number.isInteger(analysis.frustration_level)
      ? `${analysis.frustration_level}/10` : '—';
    document.getElementById('satisfactionTrend').textContent = analysis.satisfaction_trend || '—';
    document.getElementById('analysisConfidence').textContent = Number.isFinite(analysis.confidence)
      ? `${Math.round(analysis.confidence * 100)}%` : '—';
    document.getElementById('qaSummary').textContent = analysis.reasoning || '—';
    const cap = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : '');
    document.getElementById('turnStateBadge').textContent = simulation && simulation.conversation_state
      ? `${cap(simulation.current_emotion)} · ${cap(simulation.conversation_state)}`
      : 'Turn Analyzed';
  }

  function renderKnowledgeRecommendation(knowledge) {
    if (!knowledge) {
      ['queryUsed', 'krSummary'].forEach((id) => { document.getElementById(id).textContent = '—'; });
      document.getElementById('noRelevantResult').textContent = '';
      document.getElementById('rightArticlesList').innerHTML = '<p class="helper-text">No recommendations for this turn.</p>';
      return;
    }
    document.getElementById('queryUsed').textContent = knowledge.query_used || '—';
    document.getElementById('krSummary').textContent = knowledge.summary || '—';
    document.getElementById('noRelevantResult').textContent = knowledge.no_relevant_result
      ? 'No relevant knowledge document was found for this turn.' : '';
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

  function renderCoachingSuggestion(suggestion) {
    if (!suggestion) {
      latestSuggestedReply = '';
      latestAlternativeReply = '';
      document.getElementById('coachingTipText').textContent = '—';
      document.getElementById('suggestedReplyText').textContent = '—';
      document.getElementById('alternativeReplyText').textContent = '—';
      document.getElementById('coachingCitations').innerHTML = '';
      document.getElementById('coachingKnowledgeGaps').textContent = '';
      useSuggestedReplyBtn.disabled = true;
      useAlternativeReplyBtn.disabled = true;
      copySuggestedReplyBtn.disabled = true;
      copyAlternativeReplyBtn.disabled = true;
      return;
    }
    latestSuggestedReply = suggestion.suggested_reply || '';
    latestAlternativeReply = suggestion.alternative_reply || '';
    document.getElementById('coachingTipText').textContent = suggestion.coaching_tip || '—';
    document.getElementById('suggestedReplyText').textContent = latestSuggestedReply || '—';
    document.getElementById('alternativeReplyText').textContent = latestAlternativeReply || '—';
    copySuggestedReplyBtn.disabled = !latestSuggestedReply;
    copyAlternativeReplyBtn.disabled = !latestAlternativeReply;
    useSuggestedReplyBtn.disabled = !latestSuggestedReply || activeSessionStatus !== 'active';
    useAlternativeReplyBtn.disabled = !latestAlternativeReply || activeSessionStatus !== 'active';

    const groundingBadge = document.getElementById('coachingGroundingBadge');
    groundingBadge.textContent = suggestion.is_grounded ? 'Grounded in KB' : 'Check Grounding';
    groundingBadge.className = `badge ${suggestion.is_grounded ? 'badge-success' : 'badge-warning'}`;

    const citations = suggestion.grounding_citations || [];
    document.getElementById('coachingCitations').innerHTML = citations.map((c) =>
      `<span class="citation-tag">${escapeHTML(c)}</span>`
    ).join('');

    const gaps = suggestion.knowledge_gaps || [];
    document.getElementById('coachingKnowledgeGaps').textContent = gaps.length
      ? `Knowledge note: ${cleanDisplayText(gaps.join(' '))}`
      : '';
  }

  function renderEscalationRisk(risk) {
    const riskLevelBadge = document.getElementById('riskLevelBadge');
    const riskScoreEl = document.getElementById('escalationRiskScore');
    const alertStateEl = document.getElementById('escalationAlertState');
    const riskReasoningEl = document.getElementById('riskReasoningText');
    const riskSignalsEl = document.getElementById('riskSignalsList');
    const riskStrategiesEl = document.getElementById('riskStrategiesList');
    if (!risk) {
      riskLevelBadge.textContent = 'Risk: —';
      riskLevelBadge.className = 'badge badge-neutral';
      riskScoreEl.textContent = '—';
      if (alertStateEl) alertStateEl.textContent = '—';
      riskReasoningEl.textContent = '';
      if (riskSignalsEl) riskSignalsEl.innerHTML = '';
      if (riskStrategiesEl) riskStrategiesEl.innerHTML = '';
      riskAlertOverlay.classList.add('hidden');
      return;
    }
    const level = (risk.risk_level || 'low').toUpperCase();
    const badgeClass = risk.risk_level === 'critical' || risk.risk_level === 'high'
      ? 'badge-danger'
      : risk.risk_level === 'medium'
        ? 'badge-warning'
        : 'badge-success';
    riskLevelBadge.textContent = `Risk: ${level}`;
    riskLevelBadge.className = `badge ${badgeClass}`;
    const scoreBreakdown = Number.isInteger(risk.rule_score) && Number.isInteger(risk.llm_score)
      ? ` (Rule: ${risk.rule_score}, LLM: ${risk.llm_score})`
      : '';
    riskScoreEl.textContent = `${risk.risk_score}/100${scoreBreakdown}`;
    if (alertStateEl) {
      alertStateEl.textContent = risk.alert
        ? 'ALERT TRIGGERED'
        : risk.alert_suppressed
          ? 'Suppressed (alert already active)'
          : risk.alert_state === 'cleared'
            ? 'Cleared (below threshold)'
            : 'Normal';
    }
    const cleanReasoning = cleanDisplayText(risk.reasoning || '');
    riskReasoningEl.textContent = cleanReasoning;

    const signals = risk.contributing_signals || risk.triggers || [];
    if (riskSignalsEl) {
      riskSignalsEl.innerHTML = signals.map((s) =>
        `<span class="citation-tag">${escapeHTML(s)}</span>`
      ).join('');
    }
    const strategies = risk.recommended_strategies || [];
    if (riskStrategiesEl) {
      riskStrategiesEl.innerHTML = strategies.map((st) =>
        `<div class="improvement-item">${escapeHTML(st)}</div>`
      ).join('');
    }

    if (risk.alert) {
      document.getElementById('riskAlertBadge').textContent = `${level} ESCALATION RISK`;
      document.getElementById('riskAlertScore').textContent = `Risk Score: ${risk.risk_score}/100`;
      document.getElementById('riskAlertReasoning').textContent = cleanReasoning;
      const topSignals = signals.slice(0, 5);
      const overflowCount = Math.max(0, signals.length - topSignals.length);
      document.getElementById('riskAlertTriggers').innerHTML = topSignals.map((t) =>
        `<span class="risk-trigger-tag">${escapeHTML(t)}</span>`
      ).join('') + (overflowCount ? `<span class="risk-trigger-tag">+${overflowCount} more</span>` : '');
      const overlayStrategies = document.getElementById('riskAlertStrategies');
      if (overlayStrategies) {
        overlayStrategies.innerHTML = strategies.length
          ? `<strong>Recommended:</strong> ${escapeHTML(strategies[0])}`
          : '';
      }
      riskAlertOverlay.classList.remove('hidden');
    } else {
      riskAlertOverlay.classList.add('hidden');
    }
  }

  function renderReplyEvaluation(evaluation) {
    const overallBadge = document.getElementById('evalOverallBadge');
    const improvedBox = document.getElementById('evalImprovedReplyBox');
    const improvedTextEl = document.getElementById('evalImprovedReplyText');
    if (!evaluation) {
      latestEvalImprovedReply = '';
      overallBadge.textContent = 'Pending';
      overallBadge.className = 'badge badge-neutral';
      ['evalToneScore', 'evalEmpathyScore', 'evalClarityScore', 'evalAccuracyScore']
        .forEach((id) => { document.getElementById(id).textContent = '—'; });
      document.getElementById('evalCoachingTip').textContent = 'Send an employee reply to evaluate Tone, Empathy, Clarity, and Accuracy.';
      document.getElementById('evalIssuesList').innerHTML = '';
      document.getElementById('evalImprovementsList').innerHTML = '';
      if (improvedBox) improvedBox.classList.add('hidden');
      return;
    }
    const scores = evaluation.evaluation_scores || {};
    document.getElementById('evalToneScore').textContent = scores.tone ? `${scores.tone}/5` : '—';
    document.getElementById('evalEmpathyScore').textContent = scores.empathy ? `${scores.empathy}/5` : '—';
    document.getElementById('evalClarityScore').textContent = scores.clarity ? `${scores.clarity}/5` : '—';
    document.getElementById('evalAccuracyScore').textContent = scores.accuracy ? `${scores.accuracy}/5` : '—';

    const overall = Number.isFinite(scores.overall) ? scores.overall.toFixed(1) : '—';
    overallBadge.textContent = `${overall}/5.0`;
    overallBadge.className = `badge ${scores.overall >= 4 ? 'badge-success' : scores.overall >= 3 ? 'badge-warning' : 'badge-danger'}`;
    const tipText = (evaluation.coaching_tip || '').trim();
    document.getElementById('evalCoachingTip').textContent = tipText || '—';

    const issues = evaluation.issues || [];
    document.getElementById('evalIssuesList').innerHTML = issues.map((issue) => `
      <div class="issue-item">
        <strong>${escapeHTML((issue.dimension || '').toUpperCase())} (${escapeHTML(issue.severity || 'medium')}):</strong>
        ${escapeHTML(cleanDisplayText(issue.description || ''))}
        ${issue.evidence ? `<div><em>"${escapeHTML(issue.evidence)}"</em></div>` : ''}
      </div>
    `).join('');

    const improvements = (evaluation.improvement_recommendations || []).filter(
      (tip) => (tip || '').trim() && (tip || '').trim() !== tipText
    );
    document.getElementById('evalImprovementsList').innerHTML = improvements.map((tip) => `
      <div class="improvement-item">${escapeHTML(tip)}</div>
    `).join('');

    const improvedList = evaluation.suggested_replies || [];
    latestEvalImprovedReply = improvedList[0] || '';
    if (improvedBox && improvedTextEl) {
      if (latestEvalImprovedReply) {
        improvedTextEl.textContent = latestEvalImprovedReply;
        improvedBox.classList.remove('hidden');
        useEvalReplyBtn.disabled = activeSessionStatus !== 'active';
      } else {
        improvedBox.classList.add('hidden');
      }
    }
  }

  function renderTurnOutput(output) {
    if (!output) {
      renderTurnAnalysis(null);
      renderKnowledgeRecommendation(null);
      renderCoachingSuggestion(null);
      renderEscalationRisk(null);
      renderAgentStatuses({});
      return;
    }
    renderTurnAnalysis(output.turn_analysis, output.turn_number, output.customer_simulation);
    renderKnowledgeRecommendation(output.knowledge_recommendation);
    renderCoachingSuggestion(output.coaching_suggestion);
    renderEscalationRisk(output.escalation_risk);
    const mergedStatuses = { ...(output.agent_statuses || {}) };
    if (output.reply_evaluation && output.reply_evaluation.evaluation_status) {
      mergedStatuses.reply_evaluation = output.reply_evaluation.evaluation_status;
    }
    renderAgentStatuses(mergedStatuses);
    if (output.reply_evaluation) {
      renderReplyEvaluation(output.reply_evaluation);
    }
    document.querySelectorAll('.console-panel .panel-body').forEach((el) => { el.scrollTop = 0; });
  }

  function updateTurnSelector(outputs) {
    sessionTurnOutputs = outputs || [];
    if (!turnSelector) return;
    if (sessionTurnOutputs.length <= 1) {
      turnSelector.classList.add('hidden');
      turnSelector.innerHTML = '';
      return;
    }
    turnSelector.innerHTML = sessionTurnOutputs.map((out, idx) =>
      `<option value="${idx}">Turn ${escapeHTML(String(out.turn_number || idx + 1))}</option>`
    ).join('');
    turnSelector.value = String(sessionTurnOutputs.length - 1);
    turnSelector.classList.remove('hidden');
  }

  turnSelector.addEventListener('change', () => {
    const idx = Number(turnSelector.value);
    const selected = sessionTurnOutputs[idx];
    if (selected) {
      renderTurnOutput(selected);
      if (!selected.reply_evaluation) {
        renderReplyEvaluation(null);
      }
    }
  });

  async function loadSession(sessionId) {
    if (!sessionId) return;
    activeSessionId = sessionId;
    hideConsoleError();
    loadingBanner.classList.remove('hidden');
    const loadingTextEl = document.getElementById('agentLoadingText');
    if (loadingTextEl) loadingTextEl.textContent = 'Loading session history and agent outputs...';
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
      if (session.interaction_mode === 'manual') {
        msgInput.placeholder = 'Send as Employee (evaluates reply) or switch dropdown to As Customer (Manual)...';
      } else if (session.interaction_mode === 'replay') {
        msgInput.placeholder = 'Replayed transcript loaded. Use Turn selector above or send a follow-up reply...';
      } else {
        msgInput.placeholder = 'Type your support reply to the customer...';
      }

      renderMessages(messages);
      const outputs = turnResponse.outputs || [];
      const allOutputs = outputs.length ? outputs : (session.initial_turn ? [session.initial_turn] : []);
      updateTurnSelector(allOutputs);
      renderTurnOutput(allOutputs[allOutputs.length - 1] || null);
      const latestEvaluated = [...allOutputs].reverse().find((o) => o && o.reply_evaluation);
      renderReplyEvaluation(latestEvaluated ? latestEvaluated.reply_evaluation : null);
    } catch (err) {
      showConsoleError(`Failed to load session: ${err.message}`);
      showToast(`Failed to load session: ${err.message}`, 'error');
    } finally {
      loadingBanner.classList.add('hidden');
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
      const loadingTextEl = document.getElementById('agentLoadingText');
      if (loadingTextEl) loadingTextEl.textContent = 'Running Stage 1 & Stage 2 AI agents...';

      // Auto-create an active session if none is currently selected
      if (!activeSessionId) {
        showToast('Initializing new support session...', 'info');
        let defaultProduct = 'AeroSound Pro ANC Headphones';
        try {
          const products = await window.ApiService.getProducts();
          if (Array.isArray(products) && products.length && products[0].product_name) {
            defaultProduct = products[0].product_name;
          }
        } catch (_) {}
        const newSession = await window.ApiService.createSession({
          interaction_mode: 'simulator',
          product_name: defaultProduct,
          customer_scenario: text,
          persona: 'Standard'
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
      hideConsoleError();
      streamAgentStatuses = {};
      renderAgentStatuses({});

      let result = null;
      try {
        result = await window.ApiService.sendMessageStream(
          activeSessionId,
          { sender, message_text: text },
          (eventName, payload) => {
            if (eventName === 'reply_evaluation' && payload.data) {
              renderReplyEvaluation(payload.data);
              if (payload.status) {
                streamAgentStatuses.reply_evaluation = { status: payload.status, error: payload.error };
                renderAgentStatuses(streamAgentStatuses);
              }
              if (loadingTextEl) loadingTextEl.textContent = 'Reply evaluated — running Stage 1 analysis...';
            } else if (eventName === 'turn_analysis' && payload.data) {
              renderTurnAnalysis(payload.data, payload.turn_number, null);
              if (payload.status) {
                streamAgentStatuses.intent_sentiment = { status: payload.status, error: payload.error };
                renderAgentStatuses(streamAgentStatuses);
              }
              if (loadingTextEl) loadingTextEl.textContent = 'Stage 1 complete — running Stage 2 Coaching & Risk...';
            } else if (eventName === 'knowledge_recommendation' && payload.data) {
              renderKnowledgeRecommendation(payload.data);
              if (payload.status) {
                streamAgentStatuses.knowledge_recommendation = { status: payload.status, error: payload.error };
                renderAgentStatuses(streamAgentStatuses);
              }
            } else if (eventName === 'coaching_suggestion' && payload.data) {
              renderCoachingSuggestion(payload.data);
              if (payload.status) {
                streamAgentStatuses.coaching_suggestion = { status: payload.status, error: payload.error };
                renderAgentStatuses(streamAgentStatuses);
              }
            } else if (eventName === 'escalation_risk' && payload.data) {
              renderEscalationRisk(payload.data);
              if (payload.status) {
                streamAgentStatuses.escalation_risk = { status: payload.status, error: payload.error };
                renderAgentStatuses(streamAgentStatuses);
              }
            }
          }
        );
      } catch (streamErr) {
        if (streamErr && streamErr.status && streamErr.status < 500) {
          throw streamErr;
        }
        result = await window.ApiService.sendMessage(activeSessionId, {
          sender,
          message_text: text
        });
      }

      msgInput.value = '';
      const updatedMessages = await window.ApiService.getMessages(activeSessionId);
      renderMessages(updatedMessages);
      if (result && result.reply_evaluation) {
        renderReplyEvaluation(result.reply_evaluation);
      }
      if (result && result.turn_output) {
        renderTurnOutput(result.turn_output);
        const turnResp = await window.ApiService.getTurnOutputs(activeSessionId).catch(() => null);
        if (turnResp && Array.isArray(turnResp.outputs) && turnResp.outputs.length) {
          updateTurnSelector(turnResp.outputs);
        }
      }
    } catch (err) {
      showConsoleError(`Message failed: ${err.message}`);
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

  if (deleteSessionBtn) {
    deleteSessionBtn.addEventListener('click', async () => {
      if (!activeSessionId) return;
      const targetId = activeSessionId;
      if (!window.confirm(`Delete session ${targetId} and all of its messages? This cannot be undone.`)) return;

      deleteSessionBtn.disabled = true;
      try {
        await window.ApiService.deleteSession(targetId);
        activeSessionId = null;
        window.history.replaceState({}, '', 'live-console');
        showToast(`Session ${targetId} deleted.`, 'success');
        await initConsole();
      } catch (err) {
        deleteSessionBtn.disabled = false;
        showToast(`Could not delete session: ${err.message}`, 'error');
      }
    });
  }

  if (clearMessagesBtn) {
    clearMessagesBtn.addEventListener('click', async () => {
      if (!activeSessionId) return;
      if (!window.confirm(`Clear all messages in session ${activeSessionId}?`)) return;

      clearMessagesBtn.disabled = true;
      try {
        await window.ApiService.deleteSessionMessages(activeSessionId);
        await loadSession(activeSessionId);
        showToast('Session messages cleared.', 'success');
      } catch (err) {
        clearMessagesBtn.disabled = false;
        showToast(`Could not clear messages: ${err.message}`, 'error');
      }
    });
  }

  chatMessages.addEventListener('click', async (ev) => {
    const delBtn = ev.target.closest('button[data-delete-message-id]');
    if (!delBtn || !activeSessionId) return;
    const messageId = delBtn.getAttribute('data-delete-message-id');
    if (!messageId) return;
    if (!window.confirm('Delete this message?')) return;

    delBtn.disabled = true;
    try {
      await window.ApiService.deleteMessage(activeSessionId, messageId);
      await loadSession(activeSessionId);
      showToast('Message deleted.', 'success');
    } catch (err) {
      delBtn.disabled = false;
      showToast(`Could not delete message: ${err.message}`, 'error');
    }
  });

  async function initConsole() {
    hideConsoleError();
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
        updateTurnSelector([]);
        renderTurnOutput(null);
        renderReplyEvaluation(null);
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
        updateTurnSelector([]);
        renderMessages([]);
        renderTurnOutput(null);
        renderReplyEvaluation(null);
        return;
      }
      setSessionStatus(activeSession?.status || 'active');
      sessionSelector.value = activeSessionId;
      await loadSession(activeSessionId);
    } catch (err) {
      needsInitialLoad = true;
      showConsoleError(`Could not connect to backend: ${err.message}`);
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
