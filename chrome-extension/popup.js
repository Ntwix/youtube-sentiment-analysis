let allComments = [];
let currentFilter = 'all';

document.addEventListener('DOMContentLoaded', function() {
  const analyzeBtn = document.getElementById('analyzeBtn');
  const apiUrlInput = document.getElementById('apiUrl');
  
  const savedApiUrl = localStorage.getItem('apiUrl');
  if (savedApiUrl) {
    apiUrlInput.value = savedApiUrl;
  }
  
  analyzeBtn.addEventListener('click', analyzeComments);
  
  document.querySelectorAll('.filter-btn').forEach(btn => {
    btn.addEventListener('click', function() {
      document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
      this.classList.add('active');
      currentFilter = this.dataset.filter;
      displayComments(allComments);
    });
  });
});

async function analyzeComments() {
  const analyzeBtn = document.getElementById('analyzeBtn');
  const loading = document.getElementById('loading');
  const error = document.getElementById('error');
  const results = document.getElementById('results');
  const apiUrl = document.getElementById('apiUrl').value.trim();
  
  localStorage.setItem('apiUrl', apiUrl);
  
  analyzeBtn.disabled = true;
  loading.style.display = 'block';
  error.style.display = 'none';
  results.style.display = 'none';
  
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    
    if (!tab.url.includes('youtube.com/watch')) {
      throw new Error('Veuillez ouvrir une vidéo YouTube');
    }
    
    const [{ result }] = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      function: extractComments
    });
    
    if (!result || result.length === 0) {
      throw new Error('Aucun commentaire trouvé. Scrollez pour charger les commentaires.');
    }
    
    const response = await fetch(`${apiUrl}/predict_batch`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({ comments: result })
    });
    
    if (!response.ok) {
      throw new Error('Erreur API: ' + response.status);
    }
    
    const data = await response.json();
    
    allComments = data.results;
    displayResults(data);
    
  } catch (err) {
    error.textContent = err.message;
    error.style.display = 'block';
  } finally {
    analyzeBtn.disabled = false;
    loading.style.display = 'none';
  }
}

function extractComments() {
  const comments = [];
  const commentElements = document.querySelectorAll('ytd-comment-thread-renderer');
  
  commentElements.forEach(element => {
    const textElement = element.querySelector('#content-text');
    if (textElement) {
      const text = textElement.innerText.trim();
      if (text) {
        comments.push(text);
      }
    }
  });
  
  return comments;
}

function displayResults(data) {
  document.getElementById('positiveCount').textContent = data.statistics.positive;
  document.getElementById('neutralCount').textContent = data.statistics.neutral;
  document.getElementById('negativeCount').textContent = data.statistics.negative;
  
  document.getElementById('positivePercent').textContent = data.statistics.positive_percent + '%';
  document.getElementById('neutralPercent').textContent = data.statistics.neutral_percent + '%';
  document.getElementById('negativePercent').textContent = data.statistics.negative_percent + '%';
  
  displayComments(data.results);
  
  document.getElementById('results').style.display = 'block';
}

function displayComments(comments) {
  const commentsList = document.getElementById('commentsList');
  commentsList.innerHTML = '';
  
  const filtered = comments.filter(comment => {
    if (currentFilter === 'all') return true;
    return comment.sentiment === currentFilter;
  });
  
  if (filtered.length === 0) {
    commentsList.innerHTML = '<p style="text-align:center;color:#666;padding:20px;">Aucun commentaire dans ce filtre</p>';
    return;
  }
  
  filtered.forEach(comment => {
    const div = document.createElement('div');
    div.className = `comment-item ${comment.sentiment}`;
    
    div.innerHTML = `
      <div class="comment-header">
        <span class="comment-sentiment">${comment.sentiment}</span>
        <span class="comment-confidence">${comment.confidence.toFixed(1)}%</span>
      </div>
      <div class="comment-text">${escapeHtml(comment.text)}</div>
    `;
    
    commentsList.appendChild(div);
  });
}

function escapeHtml(text) {
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}