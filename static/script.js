'use strict';

document.addEventListener('DOMContentLoaded', () => {
    const $ = (id) => document.getElementById(id);
    const chatForm = $('chat-form');
    const chatInput = $('chat-input');
    const chatHistory = $('chat-history');
    const sendBtn = $('send-btn');
    const fileInput = $('file-input');
    const dropzone = $('dropzone');
    const uploadMessages = $('upload-messages');
    const docsList = $('docs-list');
    const docFilter = $('doc-filter');
    const webToggle = $('web-toggle');

    const ALLOWED_EXTENSIONS = ['pdf', 'txt', 'md', 'docx'];
    const MAX_HISTORY = 12; // messages sent back for follow-up context

    let documents = [];
    const selected = new Set(); // doc ids the user restricted the search to
    let history = [];
    let busy = false;
    let docsPollTimer = null;

    // --- helpers -----------------------------------------------------------

    function escapeHtml(text) {
        return String(text)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }

    function el(tag, className, text) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined) node.textContent = text;
        return node;
    }

    async function api(path, options = {}) {
        const response = await fetch(path, options);
        let body = null;
        if (response.status !== 204) {
            body = await response.json().catch(() => null);
        }
        if (!response.ok) {
            const detail = body && body.detail;
            const message = Array.isArray(detail) ? detail.map(d => d.msg).join('; ') : detail;
            throw new Error(message || `Request failed (${response.status})`);
        }
        return body;
    }

    function fileUrl(docId, page) {
        return `/api/documents/${docId}/file` + (page ? `#page=${page}` : '');
    }

    function describeAdded(iso) {
        const added = new Date(iso);
        const startOfDay = (d) => new Date(d.getFullYear(), d.getMonth(), d.getDate());
        const days = Math.round((startOfDay(new Date()) - startOfDay(added)) / 86400000);
        const time = added.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
        if (days === 0) return `added today ${time}`;
        if (days === 1) return `added yesterday ${time}`;
        if (days < 7) return `added ${days} days ago`;
        return `added ${added.toLocaleDateString([], { day: 'numeric', month: 'short', year: 'numeric' })}`;
    }

    function formatSize(bytes) {
        if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
        return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
    }

    // --- health ------------------------------------------------------------

    async function refreshHealth() {
        const dot = $('health-dot');
        const text = $('health-text');
        try {
            const h = await api('/api/health');
            if (!h.llm.reachable) {
                dot.className = 'dot err';
                text.textContent = 'Ollama is not running';
                $('health').title = 'Start it with: systemctl start ollama';
            } else if (!h.llm.model_available) {
                dot.className = 'dot warn';
                text.textContent = `Model ${h.llm.model} missing`;
                $('health').title = `Install it with: ollama pull ${h.llm.model}`;
            } else {
                dot.className = 'dot ok pulse';
                text.textContent = `${h.llm.model} · ${h.library.documents} docs`;
                $('health').title = `${h.library.chunks} indexed passages`;
            }
        } catch {
            dot.className = 'dot err';
            text.textContent = 'Server unreachable';
        }
    }

    // --- documents ---------------------------------------------------------

    async function loadDocuments() {
        try {
            documents = await api('/api/documents');
        } catch (err) {
            console.error(err);
            return;
        }
        for (const id of [...selected]) {
            if (!documents.some(d => d.id === id && d.status === 'ready')) selected.delete(id);
        }
        renderDocuments();
        updateScope();
        const pending = documents.some(d => d.status === 'queued' || d.status === 'processing'
            || (d.status === 'ready' && (d.summary_status === 'pending' || d.summary_status === 'running')));
        clearTimeout(docsPollTimer);
        if (pending) docsPollTimer = setTimeout(loadDocuments, 3000);
    }

    function renderDocuments() {
        const filter = docFilter.value.trim().toLowerCase();
        const shown = documents.filter(d =>
            !filter || d.title.toLowerCase().includes(filter) || d.filename.toLowerCase().includes(filter));
        $('doc-count').textContent = documents.length ? `(${documents.length})` : '';
        $('docs-empty').classList.toggle('hidden', documents.length > 0);
        docsList.replaceChildren(...shown.map(renderDocument));
    }

    function renderDocument(doc) {
        const li = el('li', `doc-item status-${doc.status}`);

        const check = el('input');
        check.type = 'checkbox';
        check.title = 'Only search this document';
        check.checked = selected.has(doc.id);
        check.disabled = doc.status !== 'ready';
        check.addEventListener('change', () => {
            check.checked ? selected.add(doc.id) : selected.delete(doc.id);
            updateScope();
        });

        const body = el('div', 'doc-body');
        const title = el('a', 'doc-title', doc.title);
        title.href = fileUrl(doc.id);
        title.target = '_blank';
        title.rel = 'noopener';
        title.title = `${doc.filename} (${formatSize(doc.file_size)})`;
        body.append(title);

        const meta = el('div', 'doc-meta');
        if (doc.status === 'ready') {
            meta.textContent = [doc.num_pages && `${doc.num_pages} pages`, describeAdded(doc.created_at)].filter(Boolean).join(' · ');
            meta.title = `${doc.num_chunks} indexed passages`;
            if (doc.summary_status === 'pending' || doc.summary_status === 'running') {
                const note = el('div', 'summary-note', doc.summary_status === 'running' ? 'Writing summary…' : 'Summary queued');
                if (doc.summary_error) note.title = doc.summary_error;
                meta.append(note);
            } else if (doc.summary_status === 'failed') {
                meta.append(el('div', 'summary-note failed', 'Summary failed'));
            }
        } else if (doc.status === 'failed') {
            meta.append(el('span', 'badge failed', 'Failed'), ' ', el('span', 'doc-error', doc.error || ''));
            const retry = el('button', 'link-btn', 'Retry');
            retry.type = 'button';
            retry.addEventListener('click', () => retryDocument(doc));
            meta.append(' ', retry);
        } else {
            meta.append(el('span', 'badge processing', doc.status === 'queued' ? 'Queued' : 'Indexing…'));
        }
        body.append(meta);

        const del = el('button', 'icon-btn');
        del.type = 'button';
        del.title = 'Remove from library';
        del.innerHTML = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"></polyline><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"></path><path d="M10 11v6M14 11v6M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"></path></svg>';
        del.disabled = doc.status === 'processing';
        del.addEventListener('click', () => deleteDocument(doc));

        const actions = el('div', 'doc-actions');
        if (doc.status === 'ready') {
            const sum = el('button', 'icon-btn summary-btn');
            sum.type = 'button';
            sum.title = doc.summary_status === 'ready' ? 'Show summary' : 'Summary (being written)';
            sum.innerHTML = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path><polyline points="14 2 14 8 20 8"></polyline><line x1="8" y1="13" x2="16" y2="13"></line><line x1="8" y1="17" x2="13" y2="17"></line></svg>';
            sum.addEventListener('click', () => showSummary(doc));
            actions.append(sum);
        }
        actions.append(del);

        li.append(check, body, actions);
        return li;
    }

    async function deleteDocument(doc) {
        if (!confirm(`Remove "${doc.title}" from the library? This deletes the stored file and its index.`)) return;
        try {
            await api(`/api/documents/${doc.id}`, { method: 'DELETE' });
        } catch (err) {
            showUploadMessage(err.message, 'error');
        }
        selected.delete(doc.id);
        loadDocuments();
        refreshHealth();
    }

    async function retryDocument(doc) {
        try {
            await api(`/api/documents/${doc.id}/retry`, { method: 'POST' });
        } catch (err) {
            showUploadMessage(err.message, 'error');
        }
        loadDocuments();
    }

    function updateScope() {
        const n = selected.size;
        $('clear-scope').classList.toggle('hidden', n === 0);
        $('scope-text').textContent = n === 0
            ? 'Answers come only from your library, with citations.'
            : `Searching only ${n} selected document${n > 1 ? 's' : ''}.`;
    }

    $('clear-scope').addEventListener('click', () => {
        selected.clear();
        renderDocuments();
        updateScope();
    });
    docFilter.addEventListener('input', renderDocuments);

    // --- uploads -----------------------------------------------------------

    function showUploadMessage(text, kind = 'info') {
        const li = el('li', `upload-message ${kind}`, text);
        uploadMessages.prepend(li);
        setTimeout(() => li.remove(), kind === 'error' ? 12000 : 6000);
    }

    async function uploadFiles(files) {
        for (const file of files) {
            const ext = file.name.split('.').pop().toLowerCase();
            if (!ALLOWED_EXTENSIONS.includes(ext)) {
                showUploadMessage(`${file.name}: unsupported file type.`, 'error');
                continue;
            }
            const form = new FormData();
            form.append('file', file);
            showUploadMessage(`Uploading ${file.name}…`);
            try {
                const res = await api('/api/documents', { method: 'POST', body: form });
                showUploadMessage(res.duplicate
                    ? `${file.name} is already in the library.`
                    : `${file.name} uploaded and is being indexed.`, 'ok');
            } catch (err) {
                showUploadMessage(`${file.name}: ${err.message}`, 'error');
            }
            loadDocuments();
        }
        refreshHealth();
    }

    fileInput.addEventListener('change', () => {
        uploadFiles([...fileInput.files]);
        fileInput.value = '';
    });
    ['dragenter', 'dragover'].forEach(evt => dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.add('dragover');
    }));
    ['dragleave', 'drop'].forEach(evt => dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.remove('dragover');
    }));
    dropzone.addEventListener('drop', (e) => uploadFiles([...e.dataTransfer.files]));

    // --- markdown (minimal, safe: everything is escaped first) ------------

    const FLAG_START = '\u0001';
    const FLAG_END = '\u0002';

    function renderInline(text) {
        return text
            .replace(/`([^`]+)`/g, '<code>$1</code>')
            .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
            .replace(/(^|[^*])\*([^*\s][^*]*?)\*/g, '$1<em>$2</em>')
            .replace(/\[(\d+)\]/g, '<button type="button" class="cite" data-n="$1">$1</button>')
            .replace(new RegExp(FLAG_START, 'g'), '<mark class="flag" title="Not clearly stated in the cited source. Check it.">')
            .replace(new RegExp(FLAG_END, 'g'), '</mark>');
    }

    function renderMarkdown(text, flagged = []) {
        for (const sentence of flagged) {
            text = text.replace(sentence, FLAG_START + sentence + FLAG_END);
        }
        const codeBlocks = [];
        let src = escapeHtml(text).replace(/```[a-zA-Z]*\n?([\s\S]*?)```/g, (_, code) => {
            codeBlocks.push(`<pre><code>${code}</code></pre>`);
            return `\u0000${codeBlocks.length - 1}\u0000`;
        });

        const html = [];
        let list = null;
        const closeList = () => {
            if (list) html.push(`</${list}>`);
            list = null;
        };
        for (const line of src.split('\n')) {
            const bullet = line.match(/^\s*[-*•]\s+(.*)/);
            const numbered = line.match(/^\s*\d+[.)]\s+(.*)/);
            const heading = line.match(/^(#{1,4})\s+(.*)/);
            if (bullet || numbered) {
                const type = bullet ? 'ul' : 'ol';
                if (list !== type) {
                    closeList();
                    html.push(`<${type}>`);
                    list = type;
                }
                html.push(`<li>${renderInline((bullet || numbered)[1])}</li>`);
            } else {
                closeList();
                if (heading) html.push(`<h4>${renderInline(heading[2])}</h4>`);
                else if (line.trim()) html.push(`<p>${renderInline(line)}</p>`);
            }
        }
        closeList();
        return html.join('').replace(/\u0000(\d+)\u0000/g, (_, i) => codeBlocks[i]);
    }

    // --- chat rendering ----------------------------------------------------

    function scrollToBottom() {
        chatHistory.scrollTop = chatHistory.scrollHeight;
    }

    function appendMessage(role) {
        const msg = el('div', `message ${role}`);
        const avatar = el('div', 'avatar', role === 'user' ? 'You' : undefined);
        if (role !== 'user') {
            const eye = el('img');
            eye.src = 'favicon.svg';
            eye.alt = 'Hades';
            avatar.append(eye);
        }
        msg.append(avatar);
        const content = el('div', 'content');
        msg.append(content);
        chatHistory.append(msg);
        scrollToBottom();
        return content;
    }

    function setThinking(content, label) {
        content.innerHTML = `<div class="thinking">${escapeHtml(label)}<span class="typing-dots"><span></span><span></span><span></span></span></div>`;
    }

    // --- summaries ---------------------------------------------------------

    async function showSummary(doc) {
        appendMessage('user').textContent = `Summarize "${doc.title}"`;
        const content = appendMessage('assistant');
        const started = Date.now();
        for (;;) {
            let summary;
            try {
                summary = await api(`/api/documents/${doc.id}/summary`);
            } catch (err) {
                renderError(content, err.message);
                return;
            }
            if (summary.status === 'ready') {
                renderSummary(content, doc, summary);
                return;
            }
            if (summary.status === 'failed') {
                renderError(content, `The summary could not be written: ${summary.error}`);
                content.append(regenerateButton(doc, content));
                return;
            }
            if (Date.now() - started > 10 * 60 * 1000) {
                renderError(content, 'The summary is taking unusually long. Check that Ollama is running.');
                return;
            }
            setThinking(content, summary.error ? summary.error : (summary.status === 'running'
                ? 'Writing the summary' : 'Summary queued, waiting for the model'));
            await new Promise(resolve => setTimeout(resolve, 3000));
        }
    }

    function renderSummary(content, doc, summary) {
        const cited = [...new Set([...summary.summary.matchAll(/\[(\d+)\]/g)].map(m => Number(m[1])))];
        const warnings = summary.flagged_sentences.length
            ? [`${summary.flagged_sentences.length} sentence(s) not clearly stated in the cited excerpt (highlighted). Check them.`]
            : [];
        content.replaceChildren();
        const head = el('div', 'summary-head');
        head.append(el('span', 'summary-label', 'Summary'), el('span', 'summary-title', doc.title));
        content.append(head);
        const body = el('div');
        content.append(body);
        renderFinal(body, {
            answer: summary.summary,
            grounding: cited.length ? 'summary' : 'uncited',
            evidence: 'none',
            cited_sources: cited,
            flagged_sentences: summary.flagged_sentences,
            warnings,
            scope: null,
        }, summary.sources);
        const foot = el('div', 'summary-foot');
        if (summary.updated_at) foot.append(el('span', '', `Written ${new Date(summary.updated_at).toLocaleString()} from ${summary.sources.length} excerpts`));
        foot.append(regenerateButton(doc, content));
        content.append(foot);
        scrollToBottom();
    }

    function regenerateButton(doc, content) {
        const btn = el('button', 'link-btn', 'Regenerate');
        btn.type = 'button';
        btn.addEventListener('click', async () => {
            try {
                await api(`/api/documents/${doc.id}/summary`, { method: 'POST' });
            } catch (err) {
                renderError(content, err.message);
                return;
            }
            loadDocuments();
            content.closest('.message').remove();
            showSummary(doc);
        });
        return btn;
    }

    const GROUNDING = {
        summary: ['ok', 'Summary of this document'],
        cited: ['ok', 'Grounded in your documents'],
        uncited: ['warn', 'No citations: unverified'],
        not_found: ['info', 'Not found in your documents'],
        no_evidence: ['info', 'Not found in your documents'],
    };

    function renderSources(sources, cited) {
        const wrap = el('div', 'sources');
        const citedSet = new Set(cited);
        const ordered = [...sources.filter(s => citedSet.has(s.n)), ...sources.filter(s => !citedSet.has(s.n))];
        let shownOther = false;
        for (const s of ordered) {
            if (!citedSet.has(s.n) && !shownOther) {
                if (citedSet.size) wrap.append(el('div', 'sources-label', 'Also retrieved (not cited)'));
                shownOther = true;
            }
            const det = el('details', `source ${citedSet.has(s.n) ? 'cited' : ''} ${s.kind}`);
            det.dataset.n = s.n;
            const summary = el('summary');
            summary.append(el('span', 'source-n', s.n));
            summary.append(el('span', 'source-title', s.title));
            const meta = [];
            if (s.kind === 'web') meta.push('web');
            if (s.kind === 'library') meta.push('titles, upload dates & summaries');
            if (s.page) meta.push(`p. ${s.page}`);
            if (s.relevance != null) meta.push(`${Math.round(s.relevance * 100)}% match`);
            summary.append(el('span', 'source-meta', meta.join(' · ')));
            det.append(summary);
            det.append(el('blockquote', 'source-text', s.text));
            wrap.append(det);
            if (s.kind === 'library') continue;
            const link = el('a', 'source-link', s.kind === 'web'
                ? 'Open web page ↗'
                : (s.page ? `Open ${s.filename} at page ${s.page} ↗` : `Open ${s.filename} ↗`));
            link.href = s.kind === 'web' ? s.url : fileUrl(s.doc_id, s.page);
            link.target = '_blank';
            link.rel = 'noopener noreferrer';
            det.append(link);
        }
        return wrap;
    }

    function renderFinal(content, done, sources) {
        content.innerHTML = renderMarkdown(done.answer, done.flagged_sentences);
        let [kind, label] = GROUNDING[done.grounding] || ['info', done.grounding];
        if (done.grounding === 'cited') {
            const kinds = new Set(sources.filter(s => done.cited_sources.includes(s.n)).map(s => s.kind));
            if (kinds.has('library') && kinds.size === 1) label = 'From your library catalog';
            else if (!kinds.has('document') && !kinds.has('library')) [kind, label] = ['warn', 'Cited from the web only'];
            else if (kinds.has('web')) label = 'Grounded in your documents + web';
        }
        const status = el('div', 'answer-status');
        status.append(el('span', `pill ${kind}`, label));
        if (done.scope) status.append(el('span', 'pill scope', done.scope));
        if (done.evidence !== 'none') status.append(el('span', `pill evidence-${done.evidence}`,
            `${done.evidence[0].toUpperCase()}${done.evidence.slice(1)} evidence`));
        content.append(status);
        for (const w of done.warnings) content.append(el('div', 'answer-warning', w));
        if (sources.length) content.append(renderSources(sources, done.cited_sources));

        content.querySelectorAll('.cite').forEach(btn => {
            const src = sources.find(s => s.n === Number(btn.dataset.n));
            if (src) btn.title = src.page ? `${src.title}, p. ${src.page}` : src.title;
            btn.addEventListener('click', () => {
                const det = content.querySelector(`.source[data-n="${btn.dataset.n}"]`);
                if (!det) return;
                det.open = true;
                det.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
                det.classList.remove('flash');
                void det.offsetWidth;
                det.classList.add('flash');
            });
        });
    }

    function renderError(content, message) {
        content.replaceChildren(el('div', 'answer-error', message));
    }

    // --- chat --------------------------------------------------------------

    async function ask(question) {
        busy = true;
        sendBtn.disabled = true;
        appendMessage('user').textContent = question;
        const content = appendMessage('assistant');
        setThinking(content, webToggle.checked ? 'Searching your library and the web' : 'Searching your library');

        let sources = [];
        let streamed = '';
        let finished = false;
        try {
            const response = await fetch('/api/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    message: question,
                    history: history.slice(-MAX_HISTORY),
                    doc_ids: selected.size ? [...selected] : null,
                    web_search: webToggle.checked,
                }),
            });
            if (!response.ok) {
                const body = await response.json().catch(() => null);
                const detail = body && body.detail;
                throw new Error(Array.isArray(detail) ? detail.map(d => d.msg).join('; ') : (detail || `Server error (${response.status})`));
            }

            const reader = response.body.getReader();
            const decoder = new TextDecoder();
            let buffer = '';
            const handle = (event) => {
                if (event.type === 'sources') {
                    sources = event.sources;
                    if (sources.length) setThinking(content, `Reading ${sources.length} passage${sources.length > 1 ? 's' : ''}`);
                } else if (event.type === 'token') {
                    if (!streamed) content.innerHTML = '<p class="streaming"></p>';
                    streamed += event.text;
                    content.firstChild.textContent = streamed;
                    scrollToBottom();
                } else if (event.type === 'done') {
                    finished = true;
                    renderFinal(content, event, sources);
                    history.push({ role: 'user', content: question }, { role: 'assistant', content: event.answer });
                } else if (event.type === 'error') {
                    finished = true;
                    renderError(content, event.message);
                }
            };
            for (;;) {
                const { value, done } = await reader.read();
                if (done) break;
                buffer += decoder.decode(value, { stream: true });
                const lines = buffer.split('\n');
                buffer = lines.pop();
                lines.filter(Boolean).forEach(line => handle(JSON.parse(line)));
            }
            if (buffer.trim()) handle(JSON.parse(buffer));
            if (!finished) renderError(content, 'The answer was cut off. Check the server log and try again.');
        } catch (err) {
            console.error(err);
            renderError(content, err.message === 'Failed to fetch' ? 'Cannot reach the server. Is it running?' : err.message);
        } finally {
            busy = false;
            sendBtn.disabled = false;
            chatInput.focus();
            scrollToBottom();
        }
    }

    chatForm.addEventListener('submit', (e) => {
        e.preventDefault();
        const question = chatInput.value.trim();
        if (!question || busy) return;
        chatInput.value = '';
        autosize();
        ask(question);
    });

    chatInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
            e.preventDefault();
            chatForm.requestSubmit();
        }
    });

    function autosize() {
        chatInput.style.height = 'auto';
        chatInput.style.height = `${Math.min(chatInput.scrollHeight, 200)}px`;
    }
    chatInput.addEventListener('input', autosize);

    $('new-chat').addEventListener('click', () => {
        if (busy) return;
        history = [];
        [...chatHistory.children].slice(1).forEach(n => n.remove());
        chatInput.focus();
    });

    // --- start -------------------------------------------------------------

    loadDocuments();
    refreshHealth();
    setInterval(refreshHealth, 15000);
    chatInput.focus();
});
