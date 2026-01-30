// ==UserScript==
// @name         Discord Search
// @namespace    http://tampermonkey.net/
// @version      0.5.4
// @description  Semantic search for Discord - sync channels or entire servers
// @author       Discord Search
// @match        https://discord.com/*
// @match        https://canary.discord.com/*
// @match        https://ptb.discord.com/*
// @grant        GM_xmlhttpRequest
// @grant        GM_addStyle
// @grant        GM_getValue
// @grant        GM_setValue
// @connect      localhost
// @run-at       document-idle
// ==/UserScript==

(function() {
    'use strict';

    // ===== Configuration =====
    const DEFAULT_CONFIG = {
        backendUrl: 'http://localhost:8080',
        batchSize: 100,
        rateLimitDelay: 1000,
        includeContext: true,
        contextBefore: 3,
        contextAfter: 3,
        searchLevel: 'message',    // 'message' or 'thread'
        searchScope: 'server',     // 'server' or 'all'
        searchMode: 'hybrid',      // 'hybrid', 'semantic', 'keyword'
        viewMode: 'floating',      // 'floating', 'sidebar', 'modal'
        collapsed: false           // Start collapsed or expanded
    };

    let config = {...DEFAULT_CONFIG};
    let discordToken = null;
    let isIndexing = false;
    let cancelRequested = false;
    let indexProgress = { current: 0, total: 0 };
    let searchResults = [];
    let searchHistory = [];
    let selectedResultIndex = -1;
    let isExpanded = true;
    let activeChannelFilter = null; // { id: string, name: string } or null for no filter
    
    // Load search history
    function loadSearchHistory() {
        try {
            const saved = GM_getValue('discord_search_history');
            if (saved) {
                searchHistory = JSON.parse(saved);
            }
        } catch (e) {
            searchHistory = [];
        }
    }
    
    function saveSearchHistory() {
        GM_setValue('discord_search_history', JSON.stringify(searchHistory.slice(0, 20)));
    }
    
    function addToHistory(query) {
        if (!query.trim()) return;
        searchHistory = searchHistory.filter(q => q !== query);
        searchHistory.unshift(query);
        searchHistory = searchHistory.slice(0, 20);
        saveSearchHistory();
    }

    // Load saved config
    function loadConfig() {
        try {
            const saved = GM_getValue('discord_search_config');
            if (saved) {
                config = {...DEFAULT_CONFIG, ...JSON.parse(saved)};
            }
        } catch (e) {
            console.error('Failed to load config:', e);
        }
    }

    function saveConfig() {
        GM_setValue('discord_search_config', JSON.stringify(config));
    }

    // ===== Token Extraction =====
    function getDiscordToken() {
        if (discordToken) return discordToken;

        try {
            const iframe = document.createElement('iframe');
            iframe.style.display = 'none';
            document.body.appendChild(iframe);

            const result = iframe.contentWindow.eval(`
                (function() {
                    let token = null;
                    const wp = window.webpackChunkdiscord_app;
                    if (wp) {
                        wp.push([
                            [Math.random()],
                            {},
                            (req) => {
                                for (const m of Object.keys(req.c).map(x => req.c[x].exports).filter(x => x)) {
                                    if (m.default && m.default.getToken) {
                                        token = m.default.getToken();
                                        break;
                                    }
                                    if (m.getToken) {
                                        token = m.getToken();
                                        break;
                                    }
                                }
                            }
                        ]);
                    }
                    return token;
                })()
            `);

            document.body.removeChild(iframe);

            if (result) {
                discordToken = result;
                return result;
            }
        } catch (e) {
            console.error('Token extraction failed:', e);
        }

        try {
            const token = localStorage.getItem('token');
            if (token) {
                discordToken = JSON.parse(token);
                return discordToken;
            }
        } catch (e) {}

        return null;
    }

    // ===== Discord API =====
    async function fetchMessages(channelId, before = null, limit = 100) {
        const token = getDiscordToken();
        if (!token) throw new Error('Could not get Discord token');

        let url = `https://discord.com/api/v9/channels/${channelId}/messages?limit=${limit}`;
        if (before) url += `&before=${before}`;

        const response = await fetch(url, {
            headers: { 'Authorization': token, 'Content-Type': 'application/json' }
        });

        if (response.status === 429) {
            const retryAfter = response.headers.get('Retry-After') || 5;
            await sleep(retryAfter * 1000);
            return fetchMessages(channelId, before, limit);
        }

        if (!response.ok) throw new Error(`Discord API error: ${response.status}`);
        return response.json();
    }

    function getCurrentChannelId() {
        const match = window.location.pathname.match(/\/channels\/(\d+)\/(\d+)/);
        return match ? match[2] : null;
    }

    function getCurrentServerId() {
        const match = window.location.pathname.match(/\/channels\/(\d+)\/(\d+)/);
        return match ? match[1] : null;
    }
    
    // Fetch all channels in a server
    async function fetchServerChannels(serverId) {
        const token = getDiscordToken();
        if (!token) throw new Error('Could not get Discord token');

        const response = await fetch(`https://discord.com/api/v9/guilds/${serverId}/channels`, {
            headers: { 'Authorization': token, 'Content-Type': 'application/json' }
        });

        if (response.status === 429) {
            const retryAfter = response.headers.get('Retry-After') || 5;
            await sleep(retryAfter * 1000);
            return fetchServerChannels(serverId);
        }

        if (!response.ok) throw new Error(`Discord API error: ${response.status}`);
        
        const channels = await response.json();
        
        // Filter to text channels only (type 0 = text, type 5 = announcement)
        return channels
            .filter(ch => ch.type === 0 || ch.type === 5)
            .sort((a, b) => a.position - b.position);
    }
    
    // Get channel name from current page (for display)
    function getCurrentChannelName() {
        // Try various selectors to find channel name
        const selectors = [
            '[class*="title-"] [class*="titleText-"]',
            '[class*="title-"] [class*="name-"]',
            '[class*="channelName-"]',
            'h1[class*="title-"]'
        ];
        
        for (const selector of selectors) {
            const el = document.querySelector(selector);
            if (el && el.textContent) {
                return el.textContent.trim();
            }
        }
        
        return 'this-channel';
    }

    // ===== Backend API =====
    function backendRequest(method, endpoint, data = null) {
        return new Promise((resolve, reject) => {
            GM_xmlhttpRequest({
                method: method,
                url: `${config.backendUrl}${endpoint}`,
                headers: { 'Content-Type': 'application/json' },
                data: data ? JSON.stringify(data) : null,
                onload: (response) => {
                    try {
                        const json = JSON.parse(response.responseText);
                        if (response.status >= 200 && response.status < 300) {
                            resolve(json);
                        } else {
                            reject(new Error(json.error || 'Backend error'));
                        }
                    } catch (e) {
                        reject(new Error('Invalid response'));
                    }
                },
                onerror: () => reject(new Error('Could not connect to backend'))
            });
        });
    }

    // ===== Indexing =====
    
    // Get sync info for a channel from backend
    async function getChannelSyncInfo(channelId) {
        try {
            return await backendRequest('GET', `/channel/${channelId}/sync`);
        } catch (e) {
            return { message_count: 0, latest_message_id: null, oldest_message_id: null };
        }
    }
    
    // Fetch messages with 'after' parameter for incremental sync
    async function fetchMessagesAfter(channelId, afterId, limit = 100) {
        const token = getDiscordToken();
        if (!token) throw new Error('Could not get Discord token');

        let url = `https://discord.com/api/v9/channels/${channelId}/messages?limit=${limit}&after=${afterId}`;

        const response = await fetch(url, {
            headers: { 'Authorization': token, 'Content-Type': 'application/json' }
        });

        if (response.status === 429) {
            const retryAfter = response.headers.get('Retry-After') || 5;
            await sleep(retryAfter * 1000);
            return fetchMessagesAfter(channelId, afterId, limit);
        }

        if (!response.ok) throw new Error(`Discord API error: ${response.status}`);
        return response.json();
    }
    
    // Estimate messages in Discord channel (quick count)
    async function estimateChannelMessages(channelId) {
        try {
            // Get first message (oldest) 
            const oldest = await fetchMessages(channelId, null, 1);
            if (oldest.length === 0) return 0;
            
            // Get newest messages
            const newest = await fetchMessages(channelId, null, 1);
            if (newest.length === 0) return 0;
            
            // Rough estimate based on message ID difference (Discord snowflakes)
            // This is an approximation - actual count requires fetching all
            const oldestId = BigInt(oldest[oldest.length - 1].id);
            const newestId = BigInt(newest[0].id);
            
            // Quick sample to estimate density
            const sample = await fetchMessages(channelId, null, 100);
            return sample.length < 100 ? sample.length : -1; // -1 means "100+" 
        } catch (e) {
            return -1;
        }
    }
    
    // Count new messages since last sync
    async function countNewMessages(channelId, afterId) {
        let count = 0;
        let currentAfterId = afterId;
        
        while (true) {
            const msgs = await fetchMessagesAfter(channelId, currentAfterId, 100);
            if (msgs.length === 0) break;
            count += msgs.length;
            currentAfterId = msgs[0].id; // newest in batch
            if (msgs.length < 100) break;
            if (count > 1000) return count; // Cap the count to avoid too many API calls
            await sleep(500); // Rate limit
        }
        
        return count;
    }
    
    // Show sync preview before starting
    async function showSyncPreview() {
        const channelId = getCurrentChannelId();
        if (!channelId) {
            showNotification('Navigate to a channel first');
            return;
        }
        
        showNotification('Calculating sync preview...');
        
        const syncInfo = await getChannelSyncInfo(channelId);
        const alreadySynced = syncInfo.message_count || 0;
        
        let newMessages = 0;
        let isFirstSync = alreadySynced === 0;
        
        if (isFirstSync) {
            // Estimate total channel messages
            const sample = await fetchMessages(channelId, null, 100);
            if (sample.length < 100) {
                newMessages = sample.length;
            } else {
                // Has more than 100, need to count
                showNotification('Counting messages (this may take a moment)...');
                let count = 100;
                let before = sample[sample.length - 1].id;
                while (true) {
                    const batch = await fetchMessages(channelId, before, 100);
                    if (batch.length === 0) break;
                    count += batch.length;
                    before = batch[batch.length - 1].id;
                    if (batch.length < 100) break;
                    if (count > 5000) {
                        count = -1; // Too many to count
                        break;
                    }
                    await sleep(300);
                }
                newMessages = count;
            }
        } else {
            // Count only new messages since last sync
            newMessages = await countNewMessages(channelId, syncInfo.latest_message_id);
        }
        
        // Calculate estimates
        const estimatedTimeMs = newMessages * 25; // ~25ms per message average
        const estimatedCost = (newMessages * 50 / 1000000) * 0.02; // ~50 tokens per msg, $0.02/1M tokens
        
        // Show preview modal
        showSyncPreviewModal({
            channelId,
            alreadySynced,
            newMessages,
            isFirstSync,
            estimatedTimeMs,
            estimatedCost
        });
    }
    
    function showSyncPreviewModal(info) {
        // Remove existing modal
        const existing = document.getElementById('sync-preview-modal');
        if (existing) existing.remove();
        
        const timeStr = info.estimatedTimeMs > 60000 
            ? `~${Math.ceil(info.estimatedTimeMs / 60000)} min`
            : `~${Math.ceil(info.estimatedTimeMs / 1000)} sec`;
        
        const costStr = info.estimatedCost < 0.01 
            ? '<$0.01' 
            : `~$${info.estimatedCost.toFixed(3)}`;
        
        const newMsgStr = info.newMessages < 0 ? '5000+' : info.newMessages.toString();
        
        const modal = document.createElement('div');
        modal.id = 'sync-preview-modal';
        modal.innerHTML = `
            <div class="sync-modal-backdrop"></div>
            <div class="sync-modal-content">
                <h3>Sync Preview</h3>
                <div class="sync-stats">
                    <div class="sync-stat">
                        <span class="stat-label">Already synced:</span>
                        <span class="stat-value">${info.alreadySynced} messages</span>
                    </div>
                    <div class="sync-stat">
                        <span class="stat-label">New to sync:</span>
                        <span class="stat-value highlight">${newMsgStr} messages</span>
                    </div>
                    <div class="sync-stat">
                        <span class="stat-label">Est. time:</span>
                        <span class="stat-value">${timeStr}</span>
                    </div>
                    <div class="sync-stat">
                        <span class="stat-label">Est. cost:</span>
                        <span class="stat-value">${costStr}</span>
                    </div>
                </div>
                <div class="sync-actions">
                    <button id="sync-cancel-btn" class="sync-btn secondary">Cancel</button>
                    <button id="sync-confirm-btn" class="sync-btn primary">Start Sync</button>
                </div>
            </div>
        `;
        
        document.body.appendChild(modal);
        
        document.getElementById('sync-cancel-btn').addEventListener('click', () => modal.remove());
        document.getElementById('sync-confirm-btn').addEventListener('click', () => {
            modal.remove();
            if (info.isFirstSync) {
                indexChannel();
            } else {
                syncNewMessages();
            }
        });
        
        // Close on backdrop click
        modal.querySelector('.sync-modal-backdrop').addEventListener('click', () => modal.remove());
    }
    
    // Show channel picker for server-wide or selective sync
    async function showChannelPicker() {
        const serverId = getCurrentServerId();
        if (!serverId) {
            showNotification('Navigate to a server first');
            return;
        }
        
        showNotification('Loading channels...');
        
        try {
            const channels = await fetchServerChannels(serverId);
            
            // Get sync status for each channel
            const channelStats = await Promise.all(channels.map(async (ch) => {
                const syncInfo = await getChannelSyncInfo(ch.id);
                return {
                    ...ch,
                    synced: syncInfo.message_count || 0,
                    latestId: syncInfo.latest_message_id
                };
            }));
            
            showChannelPickerModal(channelStats, serverId);
        } catch (e) {
            showNotification('Error loading channels: ' + e.message);
        }
    }
    
    function showChannelPickerModal(channels, serverId) {
        const existing = document.getElementById('channel-picker-modal');
        if (existing) existing.remove();
        
        const totalSynced = channels.reduce((sum, ch) => sum + ch.synced, 0);
        
        const modal = document.createElement('div');
        modal.id = 'channel-picker-modal';
        modal.innerHTML = `
            <div class="sync-modal-backdrop"></div>
            <div class="channel-picker-content">
                <h3>Select Channels to Sync</h3>
                <div class="channel-picker-info">
                    <span>${channels.length} text channels</span>
                    <span>${totalSynced} messages already synced</span>
                </div>
                <div class="channel-picker-actions-top">
                    <button id="select-all-btn" class="picker-btn">Select All</button>
                    <button id="select-none-btn" class="picker-btn">Select None</button>
                    <button id="select-unsynced-btn" class="picker-btn">Unsynced Only</button>
                </div>
                <div class="channel-list">
                    ${channels.map(ch => `
                        <label class="channel-item">
                            <input type="checkbox" value="${ch.id}" data-name="${ch.name}" ${ch.synced === 0 ? 'checked' : ''}>
                            <span class="channel-name"># ${ch.name}</span>
                            <span class="channel-status ${ch.synced > 0 ? 'synced' : 'not-synced'}">
                                ${ch.synced > 0 ? `${ch.synced} msgs` : 'Not synced'}
                            </span>
                        </label>
                    `).join('')}
                </div>
                <div class="channel-picker-summary">
                    <span id="selected-count">0 channels selected</span>
                    <span id="estimate-info">Calculating...</span>
                </div>
                <div class="sync-actions">
                    <button id="picker-cancel-btn" class="sync-btn secondary">Cancel</button>
                    <button id="picker-preview-btn" class="sync-btn primary">Preview Sync</button>
                </div>
            </div>
        `;
        
        document.body.appendChild(modal);
        
        const checkboxes = modal.querySelectorAll('input[type="checkbox"]');
        const selectedCountEl = document.getElementById('selected-count');
        const estimateEl = document.getElementById('estimate-info');
        
        function updateSummary() {
            const selected = modal.querySelectorAll('input[type="checkbox"]:checked');
            selectedCountEl.textContent = `${selected.length} channels selected`;
        }
        
        checkboxes.forEach(cb => cb.addEventListener('change', updateSummary));
        updateSummary();
        
        document.getElementById('select-all-btn').addEventListener('click', () => {
            checkboxes.forEach(cb => cb.checked = true);
            updateSummary();
        });
        
        document.getElementById('select-none-btn').addEventListener('click', () => {
            checkboxes.forEach(cb => cb.checked = false);
            updateSummary();
        });
        
        document.getElementById('select-unsynced-btn').addEventListener('click', () => {
            channels.forEach((ch, i) => {
                checkboxes[i].checked = ch.synced === 0;
            });
            updateSummary();
        });
        
        document.getElementById('picker-cancel-btn').addEventListener('click', () => modal.remove());
        
        document.getElementById('picker-preview-btn').addEventListener('click', async () => {
            const selectedChannels = [];
            checkboxes.forEach((cb, i) => {
                if (cb.checked) {
                    selectedChannels.push(channels[i]);
                }
            });
            
            if (selectedChannels.length === 0) {
                showNotification('Select at least one channel');
                return;
            }
            
            modal.remove();
            await showMultiChannelPreview(selectedChannels, serverId);
        });
        
        modal.querySelector('.sync-modal-backdrop').addEventListener('click', () => modal.remove());
    }
    
    // Preview for syncing multiple channels
    async function showMultiChannelPreview(channels, serverId) {
        showNotification('Calculating sync estimate...');
        
        let totalNew = 0;
        let totalSynced = 0;
        
        for (const ch of channels) {
            totalSynced += ch.synced;
            
            if (ch.synced === 0) {
                // Never synced - estimate messages
                try {
                    const sample = await fetchMessages(ch.id, null, 100);
                    if (sample.length < 100) {
                        totalNew += sample.length;
                    } else {
                        totalNew += 500; // Rough estimate for unsynced channels
                    }
                } catch (e) {
                    // Channel might not be accessible
                    console.log(`Cannot access #${ch.name}`);
                }
            } else {
                // Has been synced - count new
                try {
                    const newCount = await countNewMessages(ch.id, ch.latestId);
                    totalNew += newCount;
                } catch (e) {
                    console.log(`Error counting #${ch.name}`);
                }
            }
            
            await sleep(200); // Rate limit
        }
        
        const estimatedTimeMs = totalNew * 30;
        const estimatedCost = (totalNew * 50 / 1000000) * 0.02;
        
        showMultiSyncModal({
            channels,
            serverId,
            totalSynced,
            totalNew,
            estimatedTimeMs,
            estimatedCost
        });
    }
    
    function showMultiSyncModal(info) {
        const existing = document.getElementById('sync-preview-modal');
        if (existing) existing.remove();
        
        const timeStr = info.estimatedTimeMs > 60000 
            ? `~${Math.ceil(info.estimatedTimeMs / 60000)} min`
            : `~${Math.ceil(info.estimatedTimeMs / 1000)} sec`;
        
        const costStr = info.estimatedCost < 0.01 
            ? '<$0.01' 
            : `~$${info.estimatedCost.toFixed(3)}`;
        
        const modal = document.createElement('div');
        modal.id = 'sync-preview-modal';
        modal.innerHTML = `
            <div class="sync-modal-backdrop"></div>
            <div class="sync-modal-content">
                <h3>Multi-Channel Sync</h3>
                <div class="sync-stats">
                    <div class="sync-stat">
                        <span class="stat-label">Channels:</span>
                        <span class="stat-value">${info.channels.length} channels</span>
                    </div>
                    <div class="sync-stat">
                        <span class="stat-label">Already synced:</span>
                        <span class="stat-value">${info.totalSynced} messages</span>
                    </div>
                    <div class="sync-stat">
                        <span class="stat-label">New to sync:</span>
                        <span class="stat-value highlight">${info.totalNew} messages</span>
                    </div>
                    <div class="sync-stat">
                        <span class="stat-label">Est. time:</span>
                        <span class="stat-value">${timeStr}</span>
                    </div>
                    <div class="sync-stat">
                        <span class="stat-label">Est. cost:</span>
                        <span class="stat-value">${costStr}</span>
                    </div>
                </div>
                <div class="sync-actions">
                    <button id="sync-cancel-btn" class="sync-btn secondary">Cancel</button>
                    <button id="sync-confirm-btn" class="sync-btn primary">Start Sync</button>
                </div>
            </div>
        `;
        
        document.body.appendChild(modal);
        
        document.getElementById('sync-cancel-btn').addEventListener('click', () => modal.remove());
        document.getElementById('sync-confirm-btn').addEventListener('click', () => {
            modal.remove();
            syncMultipleChannels(info.channels, info.serverId);
        });
        
        modal.querySelector('.sync-modal-backdrop').addEventListener('click', () => modal.remove());
    }
    
    // Sync multiple channels sequentially
    async function syncMultipleChannels(channels, serverId) {
        if (isIndexing) return;
        
        isIndexing = true;
        cancelRequested = false;
        updateSyncButton(true);
        showProgressBar();
        
        let totalIndexed = 0;
        let channelsDone = 0;
        
        try {
            for (const channel of channels) {
                if (cancelRequested) {
                    showNotification(`Sync cancelled after ${channelsDone} channels`);
                    break;
                }
                
                showNotification(`Syncing #${channel.name} (${channelsDone + 1}/${channels.length})...`);
                
                const syncInfo = await getChannelSyncInfo(channel.id);
                const isFirstSync = syncInfo.message_count === 0;
                
                try {
                    if (isFirstSync) {
                        // Full index for this channel
                        let before = null;
                        let hasMore = true;
                        
                        while (hasMore && !cancelRequested) {
                            const messages = await fetchMessages(channel.id, before);
                            if (messages.length === 0) break;
                            
                            const transformed = messages.map(msg => ({
                                id: msg.id,
                                content: msg.content,
                                author_id: msg.author.id,
                                author_name: msg.author.username,
                                channel_id: channel.id,
                                server_id: serverId,
                                timestamp: Math.floor(new Date(msg.timestamp).getTime() / 1000),
                                reply_to_id: msg.referenced_message?.id || null,
                                reaction_count: msg.reactions?.reduce((sum, r) => sum + r.count, 0) || 0,
                                is_pinned: msg.pinned || false
                            }));
                            
                            await backendRequest('POST', '/ingest', { messages: transformed });
                            totalIndexed += messages.length;
                            indexProgress.current = totalIndexed;
                            updateProgressBar();
                            
                            before = messages[messages.length - 1].id;
                            if (messages.length < 100) hasMore = false;
                            await sleep(config.rateLimitDelay);
                        }
                    } else {
                        // Incremental sync for this channel
                        let afterId = syncInfo.latest_message_id;
                        let hasMore = true;
                        
                        while (hasMore && !cancelRequested) {
                            const messages = await fetchMessagesAfter(channel.id, afterId, 100);
                            if (messages.length === 0) break;
                            
                            const transformed = messages.map(msg => ({
                                id: msg.id,
                                content: msg.content,
                                author_id: msg.author.id,
                                author_name: msg.author.username,
                                channel_id: channel.id,
                                server_id: serverId,
                                timestamp: Math.floor(new Date(msg.timestamp).getTime() / 1000),
                                reply_to_id: msg.referenced_message?.id || null,
                                reaction_count: msg.reactions?.reduce((sum, r) => sum + r.count, 0) || 0,
                                is_pinned: msg.pinned || false
                            }));
                            
                            await backendRequest('POST', '/ingest', { messages: transformed });
                            totalIndexed += messages.length;
                            indexProgress.current = totalIndexed;
                            updateProgressBar();
                            
                            afterId = messages[0].id;
                            if (messages.length < 100) hasMore = false;
                            await sleep(config.rateLimitDelay);
                        }
                    }
                } catch (e) {
                    console.error(`Error syncing #${channel.name}:`, e);
                }
                
                channelsDone++;
            }
            
            // Build thread index
            showNotification('Building thread index...');
            await backendRequest('POST', '/build-threads');
            
            showNotification(`Synced ${totalIndexed} messages from ${channelsDone} channels!`);
        } catch (error) {
            showNotification(`Error: ${error.message}`);
        } finally {
            isIndexing = false;
            updateSyncButton(false);
            hideProgressBar();
        }
    }
    
    // Smart sync - full index if channel not indexed, incremental otherwise
    async function smartSync() {
        if (isIndexing) return;

        const channelId = getCurrentChannelId();
        const serverId = getCurrentServerId();
        if (!channelId) {
            showNotification('Navigate to a channel first');
            return;
        }

        // Show preview instead of directly syncing
        await showSyncPreview();
        return;
        
        // Old direct sync code (now bypassed by preview):
        // Check if channel has been indexed before
        const syncInfo = await getChannelSyncInfo(channelId);
        
        if (syncInfo.message_count === 0) {
            // First time - do full index
            showNotification('First sync - indexing channel...');
            await indexChannel();
        } else {
            // Has messages - do incremental sync
            await syncNewMessages();
        }
    }
    
    // Sync only new messages (incremental)
    async function syncNewMessages() {
        if (isIndexing) return;

        const channelId = getCurrentChannelId();
        const serverId = getCurrentServerId();
        if (!channelId) {
            showNotification('Navigate to a channel first');
            return;
        }

        isIndexing = true;
        cancelRequested = false;
        updateSyncButton(true);
        showProgressBar();

        try {
            // Get current sync state from backend
            const syncInfo = await getChannelSyncInfo(channelId);
            const latestIndexedId = syncInfo.latest_message_id;
            
            if (!latestIndexedId) {
                showNotification('Channel not indexed yet. Use "Index All" first.');
                return;
            }
            
            showNotification(`Syncing new messages after ${syncInfo.message_count} indexed...`);
            
            let totalSynced = 0;
            let afterId = latestIndexedId;
            let hasMore = true;
            
            while (hasMore) {
                if (cancelRequested) {
                    showNotification(`Sync cancelled (${totalSynced} new messages saved)`);
                    break;
                }
                
                // Fetch messages AFTER the latest we have
                const messages = await fetchMessagesAfter(channelId, afterId, 100);
                
                if (messages.length === 0) {
                    hasMore = false;
                    break;
                }
                
                const transformed = messages.map(msg => ({
                    id: msg.id,
                    content: msg.content,
                    author_id: msg.author.id,
                    author_name: msg.author.username,
                    channel_id: channelId,
                    server_id: serverId,
                    timestamp: Math.floor(new Date(msg.timestamp).getTime() / 1000),
                    reply_to_id: msg.referenced_message?.id || null,
                    reaction_count: msg.reactions?.reduce((sum, r) => sum + r.count, 0) || 0,
                    is_pinned: msg.pinned || false
                }));

                await backendRequest('POST', '/ingest', { messages: transformed });
                totalSynced += messages.length;
                indexProgress.current = totalSynced;
                indexProgress.total = totalSynced; // Unknown total for incremental
                updateProgressBar();
                
                // Discord returns newest first with 'after', so get the newest ID
                afterId = messages[0].id;
                
                if (messages.length < 100) hasMore = false;
                await sleep(config.rateLimitDelay);
            }

            if (totalSynced > 0) {
                showNotification('Building thread index...');
                await backendRequest('POST', '/build-threads');
                showNotification(`Synced ${totalSynced} new messages!`);
            } else {
                showNotification('Already up to date!');
            }
        } catch (error) {
            showNotification(`Error: ${error.message}`);
        } finally {
            isIndexing = false;
            updateSyncButton(false);
            hideProgressBar();
        }
    }
    
    // Full index (original behavior)
    async function indexChannel() {
        if (isIndexing) return;

        const channelId = getCurrentChannelId();
        const serverId = getCurrentServerId();
        if (!channelId) {
            showNotification('Navigate to a channel first');
            return;
        }

        isIndexing = true;
        cancelRequested = false;
        indexProgress = { current: 0, total: 0 };
        updateIndexButton(true);
        showProgressBar();

        try {
            let before = null;
            let totalIndexed = 0;
            let hasMore = true;

            // First pass: count messages (quick estimate)
            showNotification('Counting messages...');
            let countBefore = null;
            let msgCount = 0;
            while (true) {
                if (cancelRequested) break;
                const msgs = await fetchMessages(channelId, countBefore, 100);
                if (msgs.length === 0) break;
                msgCount += msgs.length;
                countBefore = msgs[msgs.length - 1].id;
                if (msgs.length < 100) break;
                // Early exit for count if channel is huge
                if (msgCount > 5000) {
                    msgCount = -1; // Unknown
                    break;
                }
            }
            indexProgress.total = msgCount > 0 ? msgCount : 0;
            
            if (cancelRequested) {
                showNotification('Indexing cancelled');
                return;
            }

            // Second pass: index
            showNotification('Indexing messages...');
            while (hasMore) {
                if (cancelRequested) {
                    showNotification(`Indexing cancelled (${totalIndexed} messages saved)`);
                    break;
                }
                const messages = await fetchMessages(channelId, before);
                if (messages.length === 0) break;

                const transformed = messages.map(msg => ({
                    id: msg.id,
                    content: msg.content,
                    author_id: msg.author.id,
                    author_name: msg.author.username,
                    channel_id: channelId,
                    server_id: serverId,
                    timestamp: Math.floor(new Date(msg.timestamp).getTime() / 1000),
                    reply_to_id: msg.referenced_message?.id || null,
                    reaction_count: msg.reactions?.reduce((sum, r) => sum + r.count, 0) || 0,
                    is_pinned: msg.pinned || false
                }));

                await backendRequest('POST', '/ingest', { messages: transformed });
                totalIndexed += messages.length;
                indexProgress.current = totalIndexed;
                if (indexProgress.total < totalIndexed) indexProgress.total = totalIndexed;
                updateProgressBar();

                before = messages[messages.length - 1].id;
                if (messages.length < config.batchSize) hasMore = false;
                await sleep(config.rateLimitDelay);
            }

            // Build thread index
            if (!cancelRequested) {
                showNotification('Building thread index...');
                await backendRequest('POST', '/build-threads');
                showNotification(`Indexed ${totalIndexed} messages!`);
            }
        } catch (error) {
            showNotification(`Error: ${error.message}`);
        } finally {
            isIndexing = false;
            updateIndexButton(false);
            hideProgressBar();
        }
    }

    // ===== Search =====
    async function search(query) {
        if (!query.trim()) {
            hideSearchResults();
            return;
        }

        try {
            const searchParams = {
                query: query,
                top_k: 20,
                level: config.searchLevel,
                include_context: config.includeContext,
                context_before: config.contextBefore,
                context_after: config.contextAfter,
                search_mode: config.searchMode  // 'hybrid', 'semantic', 'keyword'
            };
            
            // Add server filter if scope is 'server'
            if (config.searchScope === 'server') {
                const serverId = getCurrentServerId();
                if (serverId) {
                    searchParams.server_id = serverId;
                }
            }
            
            // Add channel filter if active
            if (activeChannelFilter) {
                searchParams.channel_id = activeChannelFilter.id;
            }
            
            const result = await backendRequest('POST', '/search', searchParams);

            searchResults = result.results;
            showSearchResults(result, query);
        } catch (error) {
            showNotification(`Search error: ${error.message}`, 'error');
        }
    }

    // ===== Term Highlighting =====
    function highlightTerms(text, query, skipHighlight = false) {
        let result = escapeHtml(text);
        
        // Skip highlighting in semantic-only mode (AI mode)
        if (skipHighlight || config.searchMode === 'semantic') {
            return result;
        }
        
        const terms = query.toLowerCase().split(/\s+/).filter(t => t.length > 2);
        for (const term of terms) {
            const regex = new RegExp(`(${escapeRegex(term)})`, 'gi');
            result = result.replace(regex, '<mark class="search-highlight">$1</mark>');
        }
        
        return result;
    }

    function escapeRegex(string) {
        return string.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    }

    // ===== UI Components =====
    function injectStyles() {
        GM_addStyle(`
            /* ========== Animations ========== */
            @keyframes slideIn {
                from { opacity: 0; transform: translateY(-10px); }
                to { opacity: 1; transform: translateY(0); }
            }
            @keyframes slideOut {
                from { opacity: 1; transform: translateY(0); }
                to { opacity: 0; transform: translateY(-10px); }
            }
            @keyframes fadeIn {
                from { opacity: 0; }
                to { opacity: 1; }
            }
            @keyframes pulse {
                0%, 100% { opacity: 1; }
                50% { opacity: 0.5; }
            }
            @keyframes spin {
                from { transform: rotate(0deg); }
                to { transform: rotate(360deg); }
            }

            /* ========== Main Container (dropdown panel) ========== */
            #discord-search-container {
                position: fixed;
                top: 48px;
                right: 60px;
                z-index: 9999;
                font-family: 'gg sans', 'Noto Sans', 'Helvetica Neue', Helvetica, Arial, sans-serif;
                display: none;
            }

            #discord-search-container.visible {
                display: block;
            }

            #discord-search-container.sidebar-mode {
                top: 48px;
                right: 0;
                bottom: 0;
                width: 380px;
                background: #2b2d31;
                border-left: 1px solid #1e1f22;
                box-shadow: -4px 0 20px rgba(0, 0, 0, 0.3);
            }

            /* ========== Legacy trigger button (hidden now) ========== */
            #search-trigger-btn {
                display: none !important;
            }

            /* ========== Main Panel ========== */
            #search-main-panel {
                background: #2b2d31;
                border-radius: 12px;
                box-shadow: 0 8px 30px rgba(0, 0, 0, 0.4);
                overflow: hidden;
                animation: slideIn 0.2s ease;
                display: flex;
                flex-direction: column;
                max-width: 420px;
            }

            #search-main-panel {
                display: block;
            }

            .sidebar-mode #search-main-panel {
                border-radius: 0;
                height: 100%;
                max-width: none;
                box-shadow: none;
            }

            /* ========== Header ========== */
            #search-header {
                display: flex;
                align-items: center;
                padding: 12px;
                background: #232428;
                border-bottom: 1px solid #1e1f22;
                gap: 8px;
            }

            #search-input-wrapper {
                flex: 1;
                display: flex;
                align-items: center;
                background: #1e1f22;
                border-radius: 6px;
                padding: 8px 12px;
                transition: all 0.2s;
            }

            #search-input-wrapper:focus-within {
                box-shadow: 0 0 0 2px #5865f2;
            }

            #search-input-wrapper .search-icon {
                color: #949ba4;
                margin-right: 8px;
                font-size: 14px;
            }

            #discord-search-input {
                flex: 1;
                background: transparent;
                border: none;
                color: #dbdee1;
                font-size: 14px;
                outline: none;
                min-width: 180px;
            }

            #discord-search-input::placeholder {
                color: #72767d;
            }

            #clear-search-btn {
                background: none;
                border: none;
                color: #949ba4;
                cursor: pointer;
                padding: 4px;
                font-size: 14px;
                opacity: 0;
                transition: opacity 0.2s;
            }

            #search-input-wrapper:focus-within #clear-search-btn,
            #discord-search-input:not(:placeholder-shown) + #clear-search-btn {
                opacity: 1;
            }

            #clear-search-btn:hover {
                color: #dbdee1;
            }

            /* ========== Header Buttons ========== */
            .header-btn {
                width: 32px;
                height: 32px;
                border-radius: 6px;
                border: none;
                cursor: pointer;
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 14px;
                transition: all 0.2s;
            }

            .header-btn.sync-btn {
                background: #57f287;
                color: #1e1f22;
            }

            .header-btn.sync-btn:hover {
                background: #3ba55c;
            }

            .header-btn.sync-btn.syncing {
                background: #ed4245;
                color: white;
                animation: pulse 1s infinite;
            }

            .header-btn.settings-btn {
                background: #4e5058;
                color: #dbdee1;
            }

            .header-btn.settings-btn:hover {
                background: #5d5f66;
            }

            .header-btn.collapse-btn {
                background: transparent;
                color: #949ba4;
            }

            .header-btn.collapse-btn:hover {
                background: #36373d;
                color: #dbdee1;
            }

            /* ========== Quick Filters ========== */
            #quick-filters {
                display: flex;
                gap: 8px;
                padding: 8px 12px;
                background: #2b2d31;
                border-bottom: 1px solid #3f4147;
                flex-wrap: wrap;
                align-items: center;
            }

            .filter-group {
                display: flex;
                gap: 4px;
                align-items: center;
            }

            .filter-label {
                font-size: 10px;
                color: #72767d;
                text-transform: uppercase;
                font-weight: 600;
                margin-right: 2px;
            }

            .filter-divider {
                width: 1px;
                height: 20px;
                background: #3f4147;
                margin: 0 4px;
            }

            .filter-chip {
                padding: 3px 8px;
                border-radius: 10px;
                font-size: 11px;
                cursor: pointer;
                transition: all 0.2s;
                border: 1px solid #3f4147;
                background: transparent;
                color: #949ba4;
            }

            .filter-chip:hover {
                background: #36373d;
                color: #dbdee1;
            }

            .filter-chip.active {
                background: #5865f2;
                border-color: #5865f2;
                color: white;
            }

            .filter-chip .remove {
                margin-left: 4px;
                opacity: 0.7;
            }

            /* ========== Search History ========== */
            #search-history {
                display: none;
                background: #2b2d31;
                border-bottom: 1px solid #3f4147;
                max-height: 200px;
                overflow-y: auto;
            }

            #search-history.visible {
                display: block;
            }

            .history-header {
                display: flex;
                justify-content: space-between;
                align-items: center;
                padding: 8px 12px;
                color: #949ba4;
                font-size: 11px;
                text-transform: uppercase;
                letter-spacing: 0.5px;
            }

            .history-clear {
                cursor: pointer;
                color: #ed4245;
            }

            .history-item {
                padding: 8px 12px;
                cursor: pointer;
                display: flex;
                align-items: center;
                gap: 8px;
                color: #dbdee1;
                font-size: 13px;
                transition: background 0.15s;
            }

            .history-item:hover {
                background: #36373d;
            }

            .history-item .icon {
                color: #949ba4;
            }

            /* ========== Results ========== */
            #discord-search-results {
                flex: 1;
                overflow-y: auto;
                max-height: 450px;
            }

            .sidebar-mode #discord-search-results {
                max-height: none;
            }

            .results-header {
                display: flex;
                justify-content: space-between;
                align-items: center;
                padding: 10px 12px;
                background: #232428;
                border-bottom: 1px solid #1e1f22;
                position: sticky;
                top: 0;
                z-index: 1;
            }

            .results-count {
                color: #949ba4;
                font-size: 12px;
            }

            .results-scope {
                display: flex;
                align-items: center;
                gap: 6px;
                color: #949ba4;
                font-size: 11px;
            }

            .results-scope .scope-icon {
                font-size: 12px;
            }

            .search-result-item {
                padding: 12px;
                border-bottom: 1px solid #3f4147;
                cursor: pointer;
                transition: all 0.15s;
            }

            .search-result-item:hover,
            .search-result-item.selected {
                background: #36373d;
            }

            .search-result-item.selected {
                border-left: 3px solid #5865f2;
            }

            .result-header {
                display: flex;
                align-items: center;
                gap: 8px;
                margin-bottom: 6px;
            }

            .result-avatar {
                width: 24px;
                height: 24px;
                border-radius: 50%;
                background: linear-gradient(135deg, #5865f2, #7289da);
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 10px;
                color: white;
                font-weight: 600;
            }

            .result-author {
                font-weight: 600;
                color: #f2f3f5;
                font-size: 13px;
            }

            .result-score {
                margin-left: auto;
                background: rgba(88, 101, 242, 0.2);
                color: #5865f2;
                padding: 2px 8px;
                border-radius: 10px;
                font-size: 11px;
                font-weight: 600;
            }

            .result-content {
                color: #dcddde;
                font-size: 13px;
                line-height: 1.4;
                margin-bottom: 6px;
            }

            .result-meta {
                display: flex;
                align-items: center;
                gap: 12px;
                color: #72767d;
                font-size: 11px;
            }

            .result-meta span {
                display: flex;
                align-items: center;
                gap: 4px;
            }

            .search-highlight {
                background: rgba(250, 166, 26, 0.3);
                color: #faa61a;
                padding: 1px 3px;
                border-radius: 3px;
            }

            /* ========== No Results ========== */
            .no-results {
                padding: 40px 20px;
                text-align: center;
                color: #949ba4;
            }

            .no-results .icon {
                font-size: 48px;
                margin-bottom: 12px;
                opacity: 0.5;
            }

            .no-results .title {
                font-size: 16px;
                font-weight: 600;
                color: #dbdee1;
                margin-bottom: 4px;
            }

            /* ========== Context ========== */
            .context-toggle {
                color: #00a8fc;
                font-size: 11px;
                cursor: pointer;
                margin-top: 6px;
                display: inline-flex;
                align-items: center;
                gap: 4px;
            }

            .search-context {
                margin-top: 8px;
                padding: 8px;
                background: #1e1f22;
                border-radius: 6px;
                display: none;
            }

            .search-context.expanded {
                display: block;
                animation: fadeIn 0.2s ease;
            }

            .context-message {
                padding: 4px 0;
                color: #72767d;
                font-size: 12px;
            }

            .context-message.is-match {
                background: rgba(88, 101, 242, 0.15);
                color: #dbdee1;
                margin: 0 -8px;
                padding: 4px 8px;
                border-radius: 4px;
            }

            /* ========== Progress Bar ========== */
            #discord-progress-bar {
                background: #1e1f22;
                height: 3px;
                display: none;
            }

            #discord-progress-bar.visible {
                display: block;
            }

            #discord-progress-fill {
                background: linear-gradient(90deg, #5865f2, #57f287);
                height: 100%;
                width: 0%;
                transition: width 0.3s ease;
            }

            #progress-text {
                padding: 6px 12px;
                font-size: 11px;
                color: #949ba4;
                background: #232428;
                display: none;
            }

            #discord-progress-bar.visible + #progress-text {
                display: block;
            }

            /* ========== Settings Panel ========== */
            #discord-settings-panel {
                display: none;
                padding: 16px;
                background: #2b2d31;
                border-bottom: 1px solid #3f4147;
            }

            #discord-settings-panel.visible {
                display: block;
                animation: fadeIn 0.2s ease;
            }

            .settings-section {
                margin-bottom: 16px;
            }

            .settings-section:last-child {
                margin-bottom: 0;
            }

            .settings-section-title {
                color: #949ba4;
                font-size: 11px;
                text-transform: uppercase;
                letter-spacing: 0.5px;
                margin-bottom: 8px;
            }

            .settings-row {
                display: flex;
                align-items: center;
                margin-bottom: 10px;
            }

            .settings-label {
                color: #dbdee1;
                font-size: 13px;
                flex: 1;
            }

            .settings-input {
                background: #1e1f22;
                border: 1px solid #3f4147;
                border-radius: 4px;
                color: #dbdee1;
                padding: 6px 10px;
                font-size: 13px;
                width: 160px;
            }

            .settings-select {
                background: #1e1f22;
                border: 1px solid #3f4147;
                border-radius: 4px;
                color: #dbdee1;
                padding: 6px 10px;
                font-size: 13px;
            }

            .settings-toggle {
                position: relative;
                width: 40px;
                height: 20px;
            }

            .settings-toggle input {
                opacity: 0;
                width: 0;
                height: 0;
            }

            .toggle-slider {
                position: absolute;
                cursor: pointer;
                inset: 0;
                background: #4e5058;
                border-radius: 20px;
                transition: 0.3s;
            }

            .toggle-slider::before {
                position: absolute;
                content: '';
                height: 14px;
                width: 14px;
                left: 3px;
                bottom: 3px;
                background: white;
                border-radius: 50%;
                transition: 0.3s;
            }

            .settings-toggle input:checked + .toggle-slider {
                background: #57f287;
            }

            .settings-toggle input:checked + .toggle-slider::before {
                transform: translateX(20px);
            }

            /* ========== Notification ========== */
            #discord-notification {
                position: fixed;
                bottom: 20px;
                right: 20px;
                background: #2b2d31;
                color: #dbdee1;
                padding: 12px 20px;
                border-radius: 8px;
                box-shadow: 0 4px 15px rgba(0, 0, 0, 0.4);
                z-index: 10000;
                display: none;
                animation: slideIn 0.2s ease;
                max-width: 300px;
            }

            #discord-notification.visible {
                display: flex;
                align-items: center;
                gap: 10px;
            }

            #discord-notification.success {
                border-left: 4px solid #57f287;
            }

            #discord-notification.error {
                border-left: 4px solid #ed4245;
            }

            /* ========== Dropdowns ========== */
            .dropdown-container {
                position: relative;
            }

            .dropdown-menu {
                display: none;
                position: absolute;
                top: 100%;
                right: 0;
                margin-top: 4px;
                background: #2b2d31;
                border-radius: 8px;
                box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4);
                overflow: hidden;
                min-width: 180px;
                z-index: 10000;
                animation: fadeIn 0.15s ease;
            }

            .dropdown-menu.visible {
                display: block;
            }

            .dropdown-item {
                padding: 10px 14px;
                cursor: pointer;
                display: flex;
                align-items: center;
                gap: 10px;
                color: #dbdee1;
                font-size: 13px;
                transition: background 0.15s;
            }

            .dropdown-item:hover {
                background: #36373d;
            }

            .dropdown-item .icon {
                font-size: 16px;
                width: 20px;
                text-align: center;
            }

            .dropdown-item .text {
                flex: 1;
            }

            .dropdown-item .desc {
                font-size: 11px;
                color: #72767d;
            }

            /* ========== Modal Styles ========== */
            .modal-backdrop {
                position: fixed;
                inset: 0;
                background: rgba(0, 0, 0, 0.7);
                z-index: 10001;
                display: flex;
                align-items: center;
                justify-content: center;
                animation: fadeIn 0.2s ease;
            }

            .modal-content {
                background: #2b2d31;
                border-radius: 12px;
                padding: 24px;
                min-width: 360px;
                max-width: 500px;
                max-height: 80vh;
                overflow-y: auto;
                box-shadow: 0 16px 48px rgba(0, 0, 0, 0.5);
                animation: slideIn 0.2s ease;
            }

            .modal-header {
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 20px;
            }

            .modal-title {
                color: #f2f3f5;
                font-size: 20px;
                font-weight: 600;
            }

            .modal-close {
                background: none;
                border: none;
                color: #949ba4;
                font-size: 20px;
                cursor: pointer;
                padding: 4px;
            }

            .modal-close:hover {
                color: #dbdee1;
            }

            .modal-footer {
                display: flex;
                gap: 12px;
                justify-content: flex-end;
                margin-top: 24px;
            }

            .modal-btn {
                padding: 10px 20px;
                border: none;
                border-radius: 6px;
                font-size: 14px;
                cursor: pointer;
                transition: all 0.2s;
            }

            .modal-btn.primary {
                background: #57f287;
                color: #1e1f22;
            }

            .modal-btn.primary:hover {
                background: #3ba55c;
            }

            .modal-btn.secondary {
                background: #4e5058;
                color: #dbdee1;
            }

            .modal-btn.secondary:hover {
                background: #5d5f66;
            }

            /* ========== Sync Preview Modal (Legacy) ========== */
            #sync-preview-modal,
            #channel-picker-modal {
                position: fixed;
                inset: 0;
                z-index: 10001;
                display: flex;
                align-items: center;
                justify-content: center;
            }

            .sync-modal-backdrop {
                position: absolute;
                inset: 0;
                background: rgba(0, 0, 0, 0.7);
            }

            .sync-modal-content {
                position: relative;
                background: #2b2d31;
                border-radius: 12px;
                padding: 24px;
                min-width: 340px;
                max-width: 500px;
                box-shadow: 0 16px 48px rgba(0, 0, 0, 0.5);
                animation: slideIn 0.2s ease;
            }

            .sync-modal-content h3 {
                color: #f2f3f5;
                font-size: 18px;
                font-weight: 600;
                margin: 0 0 20px 0;
            }

            .sync-stats {
                display: flex;
                flex-direction: column;
                gap: 12px;
                margin-bottom: 24px;
            }

            .sync-stat {
                display: flex;
                justify-content: space-between;
                align-items: center;
            }

            .stat-label {
                color: #949ba4;
                font-size: 14px;
            }

            .stat-value {
                color: #dbdee1;
                font-size: 14px;
                font-weight: 500;
            }

            .stat-value.highlight {
                color: #57f287;
                font-weight: 600;
            }

            .sync-actions {
                display: flex;
                gap: 12px;
                justify-content: flex-end;
            }

            .sync-btn {
                padding: 10px 20px;
                border: none;
                border-radius: 6px;
                font-size: 14px;
                font-weight: 500;
                cursor: pointer;
                transition: all 0.2s;
            }

            .sync-btn.primary {
                background: #57f287;
                color: #1e1f22;
            }

            .sync-btn.primary:hover {
                background: #3ba55c;
            }

            .sync-btn.secondary {
                background: #4e5058;
                color: #dbdee1;
            }

            .sync-btn.secondary:hover {
                background: #5d5f66;
            }

            /* Channel Picker Modal Content */
            .channel-picker-content {
                position: relative;
                background: #2b2d31;
                border-radius: 12px;
                padding: 24px;
                min-width: 400px;
                max-width: 500px;
                max-height: 80vh;
                display: flex;
                flex-direction: column;
                box-shadow: 0 16px 48px rgba(0, 0, 0, 0.5);
                animation: slideIn 0.2s ease;
            }

            .channel-picker-content h3 {
                color: #f2f3f5;
                font-size: 18px;
                font-weight: 600;
                margin: 0 0 16px 0;
            }

            .channel-picker-info {
                display: flex;
                gap: 20px;
                color: #949ba4;
                font-size: 13px;
                margin-bottom: 12px;
            }

            .channel-picker-actions-top {
                display: flex;
                gap: 8px;
                margin-bottom: 12px;
            }

            .picker-btn {
                padding: 6px 12px;
                border: none;
                border-radius: 4px;
                background: #4e5058;
                color: #dbdee1;
                font-size: 12px;
                cursor: pointer;
                transition: background 0.2s;
            }

            .picker-btn:hover {
                background: #5d5f66;
            }

            .channel-picker-summary {
                display: flex;
                justify-content: space-between;
                color: #949ba4;
                font-size: 13px;
                margin-bottom: 16px;
            }

            /* ========== Channel Picker ========== */
            .channel-list {
                border: 1px solid #3f4147;
                border-radius: 8px;
                max-height: 300px;
                overflow-y: auto;
                margin: 16px 0;
            }

            .channel-item {
                display: flex;
                align-items: center;
                padding: 10px 12px;
                border-bottom: 1px solid #3f4147;
                cursor: pointer;
                transition: background 0.15s;
            }

            .channel-item:last-child {
                border-bottom: none;
            }

            .channel-item:hover {
                background: #36373d;
            }

            .channel-item input[type="checkbox"] {
                margin-right: 10px;
                accent-color: #57f287;
            }

            .channel-name {
                flex: 1;
                color: #dbdee1;
                font-size: 14px;
            }

            .channel-status {
                font-size: 11px;
                padding: 2px 8px;
                border-radius: 10px;
            }

            .channel-status.synced {
                background: rgba(87, 242, 135, 0.2);
                color: #57f287;
            }

            .channel-status.not-synced {
                background: rgba(249, 84, 84, 0.2);
                color: #f95454;
            }

            /* ========== Stats Grid ========== */
            .stats-grid {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 12px;
                margin: 16px 0;
            }

            .stat-card {
                background: #1e1f22;
                padding: 12px;
                border-radius: 8px;
            }

            .stat-card .label {
                color: #72767d;
                font-size: 11px;
                text-transform: uppercase;
                margin-bottom: 4px;
            }

            .stat-card .value {
                color: #dbdee1;
                font-size: 18px;
                font-weight: 600;
            }

            .stat-card .value.highlight {
                color: #57f287;
            }

            /* ========== Keyboard Nav Hint ========== */
            .keyboard-hint {
                padding: 8px 12px;
                background: #1e1f22;
                color: #72767d;
                font-size: 11px;
                display: flex;
                justify-content: center;
                gap: 16px;
            }

            .keyboard-hint kbd {
                background: #36373d;
                padding: 2px 6px;
                border-radius: 3px;
                font-family: monospace;
            }
        `);
    }

    function createUI() {
        // Floating search button (always visible in top-right)
        const fallbackBtn = document.createElement('div');
        fallbackBtn.id = 'discord-search-fallback-btn';
        fallbackBtn.innerHTML = `
            <svg viewBox="0 0 24 24" fill="currentColor">
                <path d="M15.5 14h-.79l-.28-.27A6.471 6.471 0 0 0 16 9.5 6.5 6.5 0 1 0 9.5 16c1.61 0 3.09-.59 4.23-1.57l.27.28v.79l5 4.99L20.49 19l-4.99-5zm-6 0C7.01 14 5 11.99 5 9.5S7.01 5 9.5 5 14 7.01 14 9.5 11.99 14 9.5 14z"/>
            </svg>
        `;
        fallbackBtn.style.cssText = `
            position: fixed;
            top: 12px;
            right: 152px;
            width: 24px;
            height: 24px;
            border-radius: 4px;
            background: transparent;
            border: none;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            color: #b5bac1;
            z-index: 99999;
            transition: color 0.15s ease;
        `;
        fallbackBtn.querySelector('svg').style.cssText = 'width: 24px; height: 24px;';
        fallbackBtn.title = 'Discord Search (Ctrl+Shift+F)';
        document.body.appendChild(fallbackBtn);
        
        // Hover effects - match Discord toolbar style
        fallbackBtn.addEventListener('mouseenter', () => {
            if (!isExpanded) {
                fallbackBtn.style.color = '#dbdee1';
            }
        });
        fallbackBtn.addEventListener('mouseleave', () => {
            if (!isExpanded) {
                fallbackBtn.style.color = '#b5bac1';
            }
        });
        
        fallbackBtn.addEventListener('click', () => {
            isExpanded = !isExpanded;
            container.classList.toggle('visible', isExpanded);
            // Change button color when panel is open (like Discord's active state)
            if (isExpanded) {
                fallbackBtn.style.color = '#fff';
                setTimeout(() => document.getElementById('discord-search-input')?.focus(), 100);
            } else {
                fallbackBtn.style.color = '#b5bac1';
            }
        });
        
        console.log('[Discord Search] Search button ready (top-right toolbar)');
        
        // Create main container (dropdown panel)
        const container = document.createElement('div');
        container.id = 'discord-search-container';
        if (isExpanded) container.classList.add('visible');
        
        container.innerHTML = `
            <!-- Main search panel -->
            <div id="search-main-panel">
                <!-- Header with search input -->
                <div id="search-header">
                    <div id="search-input-wrapper">
                        <span class="search-icon">🔍</span>
                        <input type="text" id="discord-search-input" placeholder="Search messages..." autocomplete="off" />
                        <button id="clear-search-btn" title="Clear">✕</button>
                    </div>
                    
                    <div class="dropdown-container">
                        <button id="discord-sync-btn" class="header-btn sync-btn" title="Sync">⟳</button>
                        <div id="sync-dropdown" class="dropdown-menu">
                            <div class="dropdown-item" id="sync-channel-option">
                                <span class="icon">📄</span>
                                <div class="text">
                                    <div>This Channel</div>
                                    <div class="desc">Sync current channel only</div>
                                </div>
                            </div>
                            <div class="dropdown-item" id="sync-server-option">
                                <span class="icon">🗂️</span>
                                <div class="text">
                                    <div>Entire Server</div>
                                    <div class="desc">Pick channels to sync</div>
                                </div>
                            </div>
                        </div>
                    </div>
                    
                    <button id="discord-settings-btn" class="header-btn settings-btn" title="Settings">⚙️</button>
                    <button id="collapse-btn" class="header-btn collapse-btn" title="Minimize">−</button>
                </div>
                
                <!-- Progress bar -->
                <div id="discord-progress-bar">
                    <div id="discord-progress-fill"></div>
                </div>
                <div id="progress-text"></div>
                
                <!-- Search history dropdown -->
                <div id="search-history">
                    <div class="history-header">
                        <span>Recent Searches</span>
                        <span class="history-clear" id="clear-history">Clear</span>
                    </div>
                    <div id="history-items"></div>
                </div>
                
                <!-- Quick filters -->
                <div id="quick-filters">
                    <div class="filter-group">
                        <span class="filter-label">Scope:</span>
                        <button class="filter-chip scope-filter ${config.searchScope === 'server' ? 'active' : ''}" data-scope="server">🔒 Server</button>
                        <button class="filter-chip scope-filter ${config.searchScope === 'all' ? 'active' : ''}" data-scope="all">🌐 All</button>
                        <button class="filter-chip" id="channel-filter-btn">📄 +</button>
                        <span id="active-channel-filter" class="filter-chip active" style="display: none;">
                            <span class="channel-name"></span>
                            <span class="remove" title="Remove filter">✕</span>
                        </span>
                    </div>
                    <div class="filter-divider"></div>
                    <div class="filter-group">
                        <span class="filter-label">Mode:</span>
                        <button class="filter-chip mode-filter ${config.searchMode === 'hybrid' ? 'active' : ''}" data-mode="hybrid" title="Semantic + Keyword">🔀 Hybrid</button>
                        <button class="filter-chip mode-filter ${config.searchMode === 'semantic' ? 'active' : ''}" data-mode="semantic" title="AI-powered semantic search (uses API)">🧠 AI</button>
                        <button class="filter-chip mode-filter ${config.searchMode === 'keyword' ? 'active' : ''}" data-mode="keyword" title="Keyword only (free)">🔤 Keyword</button>
                    </div>
                </div>
                
                <!-- Settings panel -->
                <div id="discord-settings-panel">
                    <div class="settings-section">
                        <div class="settings-section-title">Search</div>
                        <div class="settings-row">
                            <span class="settings-label">Search Level</span>
                            <select class="settings-select" id="setting-search-level">
                                <option value="message" ${config.searchLevel === 'message' ? 'selected' : ''}>Messages</option>
                                <option value="thread" ${config.searchLevel === 'thread' ? 'selected' : ''}>Threads</option>
                            </select>
                        </div>
                        <div class="settings-row">
                            <span class="settings-label">Show Context</span>
                            <label class="settings-toggle">
                                <input type="checkbox" id="setting-context" ${config.includeContext ? 'checked' : ''}>
                                <span class="toggle-slider"></span>
                            </label>
                        </div>
                    </div>
                    <div class="settings-section">
                        <div class="settings-section-title">Backend</div>
                        <div class="settings-row">
                            <span class="settings-label">URL</span>
                            <input type="text" class="settings-input" id="setting-backend-url" value="${config.backendUrl}" />
                        </div>
                    </div>
                </div>
                
                <!-- Search results -->
                <div id="discord-search-results"></div>
                
                <!-- Keyboard hints -->
                <div class="keyboard-hint">
                    <span><kbd>↑</kbd><kbd>↓</kbd> Navigate</span>
                    <span><kbd>Enter</kbd> Open</span>
                    <span><kbd>Esc</kbd> Close</span>
                </div>
            </div>
        `;
        
        document.body.appendChild(container);

        // Create notification element
        const notification = document.createElement('div');
        notification.id = 'discord-notification';
        document.body.appendChild(notification);

        // Get elements
        const searchInput = document.getElementById('discord-search-input');
        const clearBtn = document.getElementById('clear-search-btn');
        const collapseBtn = document.getElementById('collapse-btn');
        const syncBtn = document.getElementById('discord-sync-btn');
        const syncDropdown = document.getElementById('sync-dropdown');
        const settingsBtn = document.getElementById('discord-settings-btn');
        const settingsPanel = document.getElementById('discord-settings-panel');
        const historyPanel = document.getElementById('search-history');
        const resultsContainer = document.getElementById('discord-search-results');

        // ===== Event Listeners =====
        
        
        // Collapse button
        collapseBtn.addEventListener('click', () => {
            isExpanded = false;
            container.classList.remove('visible');
            fallbackBtn.style.color = '#b5bac1';
            hideSearchResults();
            settingsPanel.classList.remove('visible');
        });
        
        // Clear search button
        clearBtn.addEventListener('click', () => {
            searchInput.value = '';
            hideSearchResults();
            searchInput.focus();
        });

        // Search input
        let searchTimeout;
        searchInput.addEventListener('input', (e) => {
            clearTimeout(searchTimeout);
            historyPanel.classList.remove('visible');
            if (e.target.value.trim()) {
                searchTimeout = setTimeout(() => {
                    addToHistory(e.target.value);
                    search(e.target.value);
                }, 300);
            } else {
                hideSearchResults();
            }
        });
        
        // Show history on focus if empty
        searchInput.addEventListener('focus', () => {
            if (!searchInput.value.trim() && searchHistory.length > 0) {
                renderSearchHistory();
                historyPanel.classList.add('visible');
            }
        });
        
        // Keyboard navigation
        searchInput.addEventListener('keydown', (e) => {
            const results = resultsContainer.querySelectorAll('.search-result-item[data-url]');
            
            if (e.key === 'Escape') {
                if (searchInput.value) {
                    searchInput.value = '';
                    hideSearchResults();
                } else {
                    collapseBtn.click();
                }
                historyPanel.classList.remove('visible');
            } else if (e.key === 'ArrowDown') {
                e.preventDefault();
                historyPanel.classList.remove('visible');
                selectedResultIndex = Math.min(selectedResultIndex + 1, results.length - 1);
                updateSelectedResult(results);
            } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                selectedResultIndex = Math.max(selectedResultIndex - 1, 0);
                updateSelectedResult(results);
            } else if (e.key === 'Enter' && selectedResultIndex >= 0 && results[selectedResultIndex]) {
                e.preventDefault();
                window.location.href = results[selectedResultIndex].dataset.url;
            }
        });
        
        // Sync button
        syncBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            if (isIndexing) {
                cancelRequested = true;
                showNotification('Cancelling...');
            } else {
                syncDropdown.classList.toggle('visible');
            }
        });
        
        // Sync dropdown options
        document.getElementById('sync-channel-option').addEventListener('click', (e) => {
            e.stopPropagation();
            syncDropdown.classList.remove('visible');
            smartSync();
        });
        
        document.getElementById('sync-server-option').addEventListener('click', (e) => {
            e.stopPropagation();
            syncDropdown.classList.remove('visible');
            showChannelPicker();
        });
        
        // Settings button
        settingsBtn.addEventListener('click', () => {
            settingsPanel.classList.toggle('visible');
            syncDropdown.classList.remove('visible');
        });
        
        // Quick filter chips - Scope
        document.querySelectorAll('.filter-chip.scope-filter').forEach(chip => {
            chip.addEventListener('click', () => {
                config.searchScope = chip.dataset.scope;
                saveConfig();
                document.querySelectorAll('.filter-chip.scope-filter').forEach(c => c.classList.remove('active'));
                chip.classList.add('active');
                // Re-run search if there's a query
                if (searchInput.value.trim()) {
                    search(searchInput.value);
                }
            });
        });
        
        // Quick filter chips - Search Mode
        document.querySelectorAll('.filter-chip.mode-filter').forEach(chip => {
            chip.addEventListener('click', () => {
                config.searchMode = chip.dataset.mode;
                saveConfig();
                document.querySelectorAll('.filter-chip.mode-filter').forEach(c => c.classList.remove('active'));
                chip.classList.add('active');
                // Re-run search if there's a query
                if (searchInput.value.trim()) {
                    search(searchInput.value);
                }
            });
        });
        
        // Channel filter
        document.getElementById('channel-filter-btn').addEventListener('click', async () => {
            const channelId = getCurrentChannelId();
            const channelName = getCurrentChannelName();
            if (channelId) {
                activeChannelFilter = { id: channelId, name: channelName };
                updateChannelFilterUI();
                if (searchInput.value.trim()) {
                    search(searchInput.value);
                }
            } else {
                showNotification('Navigate to a channel first', 'error');
            }
        });
        
        // Remove channel filter
        document.getElementById('active-channel-filter').addEventListener('click', (e) => {
            if (e.target.classList.contains('remove')) {
                activeChannelFilter = null;
                updateChannelFilterUI();
                if (searchInput.value.trim()) {
                    search(searchInput.value);
                }
            }
        });
        
        // Settings auto-save
        document.getElementById('setting-search-level').addEventListener('change', (e) => {
            config.searchLevel = e.target.value;
            saveConfig();
        });
        
        document.getElementById('setting-context').addEventListener('change', (e) => {
            config.includeContext = e.target.checked;
            saveConfig();
        });
        
        document.getElementById('setting-backend-url').addEventListener('change', (e) => {
            config.backendUrl = e.target.value;
            saveConfig();
        });
        
        // Clear history
        document.getElementById('clear-history').addEventListener('click', () => {
            searchHistory = [];
            saveSearchHistory();
            historyPanel.classList.remove('visible');
        });

        // Global hotkey
        document.addEventListener('keydown', (e) => {
            if (e.ctrlKey && e.shiftKey && e.key === 'F') {
                e.preventDefault();
                if (!isExpanded) {
                    // Toggle open
                    isExpanded = true;
                    container.classList.add('visible');
                    fallbackBtn.style.color = '#fff';
                    setTimeout(() => searchInput.focus(), 100);
                } else {
                    searchInput.focus();
                }
            }
        });

        // Click outside to close
        document.addEventListener('click', (e) => {
            // Don't close if clicking the search button
            if (fallbackBtn.contains(e.target)) {
                return;
            }
            
            if (!container.contains(e.target)) {
                settingsPanel.classList.remove('visible');
                syncDropdown.classList.remove('visible');
                historyPanel.classList.remove('visible');
                // Close main panel on click outside
                if (isExpanded) {
                    isExpanded = false;
                    container.classList.remove('visible');
                    fallbackBtn.style.color = '#b5bac1';
                }
            } else if (!e.target.closest('.dropdown-container')) {
                syncDropdown.classList.remove('visible');
            }
        });
    }
    
    function updateSelectedResult(results) {
        results.forEach((r, i) => {
            r.classList.toggle('selected', i === selectedResultIndex);
            if (i === selectedResultIndex) {
                r.scrollIntoView({ block: 'nearest' });
            }
        });
    }
    
    function renderSearchHistory() {
        const container = document.getElementById('history-items');
        container.innerHTML = searchHistory.slice(0, 8).map(q => `
            <div class="history-item" data-query="${escapeHtml(q)}">
                <span class="icon">🕐</span>
                <span>${escapeHtml(q)}</span>
            </div>
        `).join('');
        
        container.querySelectorAll('.history-item').forEach(item => {
            item.addEventListener('click', () => {
                const query = item.dataset.query;
                document.getElementById('discord-search-input').value = query;
                document.getElementById('search-history').classList.remove('visible');
                search(query);
            });
        });
    }
    
    function updateChannelFilterUI() {
        const btn = document.getElementById('channel-filter-btn');
        const activeFilter = document.getElementById('active-channel-filter');
        
        if (activeChannelFilter) {
            btn.style.display = 'none';
            activeFilter.style.display = 'inline-flex';
            activeFilter.querySelector('.channel-name').textContent = `#${activeChannelFilter.name}`;
        } else {
            btn.style.display = 'inline-flex';
            activeFilter.style.display = 'none';
        }
    }

    function showSearchResults(result, query) {
        const container = document.getElementById('discord-search-results');
        selectedResultIndex = -1;
        
        let html = '';

        // Results header
        const scopeIcon = config.searchScope === 'server' ? '🔒' : '🌐';
        let scopeText = config.searchScope === 'server' ? 'This Server' : 'All Servers';
        
        // Add channel filter indicator
        if (activeChannelFilter) {
            scopeText = `#${activeChannelFilter.name}`;
        }
        
        html += `
            <div class="results-header">
                <span class="results-count">${result.results.length} result${result.results.length !== 1 ? 's' : ''}</span>
                <span class="results-scope">
                    <span class="scope-icon">${activeChannelFilter ? '📄' : scopeIcon}</span>
                    ${scopeText}
                </span>
            </div>
        `;

        if (result.results.length === 0) {
            html += `
                <div class="no-results">
                    <div class="icon">🔍</div>
                    <div class="title">No results found</div>
                    <div>Try different keywords or search all servers</div>
                </div>
            `;
        } else {
            for (let i = 0; i < result.results.length; i++) {
                const item = result.results[i];
                const date = new Date(item.timestamp * 1000).toLocaleDateString();
                const time = new Date(item.timestamp * 1000).toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'});
                const content = item.content || '';
                const displayContent = content.length > 180 ? content.substring(0, 180) + '...' : content;
                const authorInitial = (item.author_name || 'U')[0].toUpperCase();
                const scorePercent = Math.min(100, item.score * 100).toFixed(0);

                html += `
                    <div class="search-result-item" data-url="${item.jump_url}" data-idx="${i}">
                        <div class="result-header">
                            <div class="result-avatar">${authorInitial}</div>
                            <span class="result-author">${escapeHtml(item.author_name || 'Unknown')}</span>
                            <span class="result-score">${scorePercent}%</span>
                        </div>
                        <div class="result-content">${highlightTerms(displayContent, query)}</div>
                        <div class="result-meta">
                            <span>📅 ${date}</span>
                            <span>🕐 ${time}</span>
                        </div>
                        ${item.context ? `
                            <div class="context-toggle" data-idx="${i}">
                                <span>▶</span> Show context (${item.context.length} messages)
                            </div>
                            <div class="search-context" id="context-${i}">
                                ${item.context.map(ctx => `
                                    <div class="context-message ${ctx.is_match ? 'is-match' : ''}">
                                        <strong>${escapeHtml(ctx.author_name)}:</strong> ${escapeHtml(ctx.content.substring(0, 100))}
                                    </div>
                                `).join('')}
                            </div>
                        ` : ''}
                    </div>
                `;
            }
        }

        container.innerHTML = html;

        // Result click handlers
        container.querySelectorAll('.search-result-item[data-url]').forEach(item => {
            item.addEventListener('click', (e) => {
                if (!e.target.classList.contains('context-toggle')) {
                    window.location.href = item.dataset.url;
                }
            });
        });

        // Context toggle handlers
        container.querySelectorAll('.context-toggle').forEach(toggle => {
            toggle.addEventListener('click', (e) => {
                e.stopPropagation();
                const idx = toggle.dataset.idx;
                const contextEl = document.getElementById(`context-${idx}`);
                if (contextEl) {
                    contextEl.classList.toggle('expanded');
                    toggle.textContent = contextEl.classList.contains('expanded') 
                        ? '▼ Hide context' 
                        : `▶ Show context`;
                }
            });
        });
    }

    function hideSearchResults() {
        document.getElementById('discord-search-results').classList.remove('visible');
    }

    function updateIndexButton(indexing) {
        updateSyncButton(indexing);
    }
    
    function updateSyncButton(syncing) {
        const btn = document.getElementById('discord-sync-btn');
        if (btn) {
            btn.textContent = syncing ? '⏹' : '⟳';
            btn.classList.toggle('syncing', syncing);
            btn.title = syncing ? 'Cancel sync' : 'Sync';
        }
    }

    function showProgressBar() {
        const bar = document.getElementById('discord-progress-bar');
        if (bar) {
            bar.classList.add('visible');
        }
    }

    function hideProgressBar() {
        const bar = document.getElementById('discord-progress-bar');
        const text = document.getElementById('progress-text');
        if (bar) bar.classList.remove('visible');
        if (text) text.style.display = 'none';
    }

    function updateProgressBar() {
        const fill = document.getElementById('discord-progress-fill');
        const text = document.getElementById('progress-text');
        const pct = indexProgress.total > 0 
            ? Math.round((indexProgress.current / indexProgress.total) * 100) 
            : 0;
        
        if (fill) {
            fill.style.width = `${pct}%`;
        }
        if (text) {
            text.textContent = `Syncing... ${indexProgress.current}/${indexProgress.total} messages (${pct}%)`;
            text.style.display = 'block';
        }
        fill.textContent = `${pct}% (${indexProgress.current}/${indexProgress.total})`;
    }

    function showNotification(message, type = 'info') {
        const notification = document.getElementById('discord-notification');
        if (!notification) return;
        
        notification.textContent = message;
        notification.className = 'visible';
        if (type === 'success') notification.classList.add('success');
        if (type === 'error') notification.classList.add('error');
        
        setTimeout(() => {
            notification.className = '';
        }, 3000);
    }

    // ===== Utilities =====
    function sleep(ms) {
        return new Promise(resolve => setTimeout(resolve, ms));
    }

    function escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }

    // ===== Init =====
    function init() {
        loadConfig();
        loadSearchHistory();
        isExpanded = !config.collapsed;
        
        const check = setInterval(() => {
            if (document.querySelector('[class*="chatContent"]') || document.querySelector('[class*="chat-"]')) {
                clearInterval(check);
                injectStyles();
                createUI();
                console.log('Discord Search v0.5.3 initialized');
            }
        }, 1000);
    }

    init();
})();
