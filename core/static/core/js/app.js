/*
Main application JavaScript file (app.js)
Handles site-wide logic and page-specific initializations.
*/

// Wait for the DOM to be fully loaded before running scripts
document.addEventListener('DOMContentLoaded', () => {

  // Run all initialization functions
  initImagePreview();
  initSummaryGenerator();
  initAnalysisTabs();
  initFormLoaders();

  // You can add more site-wide functions here
  console.log('App.js loaded and DOM content ready.');
});


/**
 * Initializes the image preview on the homepage (index.html).
 * Checks if the required elements exist before adding listeners.
 */
function initImagePreview() {
  const input = document.getElementById('image_file');
  const preview = document.getElementById('image-preview');

  // Only run this code if we are on the page with the image uploader
  if (!input || !preview) {
    return;
  }

  input.addEventListener('change', (ev) => {
    preview.innerHTML = ''; // Clear previous preview
    const file = ev.target.files && ev.target.files[0];
    if (!file) {
      return;
    }

    // Create an image element to show the preview
    const img = document.createElement('img');
    img.src = URL.createObjectURL(file);
    img.alt = "Upload preview";

    // Clean up the object URL after the image loads
    img.onload = () => {
      URL.revokeObjectURL(img.src);
    };

    preview.appendChild(img);
  });
}

/**
 * Initializes form loaders to provide user feedback upon submission.
 */
function initFormLoaders() {
  const forms = document.querySelectorAll('.analyze-card form');
  forms.forEach(form => {
    form.addEventListener('submit', (e) => {
      const btn = form.querySelector('button[type="submit"]');
      if (btn) {
        btn.innerHTML = '<span>Analyzing...</span>';
        btn.style.opacity = '0.8';
        btn.style.pointerEvents = 'none';
        // Optional: you could add a spinner SVG inside the button here
      }
    });
  });
}


/**
 * Initializes the AI Summary generator on the article detail page.
 * Checks if the button exists before adding listeners.
 */
function initSummaryGenerator() {
  const btn = document.getElementById('generate-summary-btn');
  const output = document.getElementById('ai-summary-output');

  // Only run if we are on the article detail page
  if (!btn || !output) {
    return;
  }

  const articleId = btn.dataset.articleId;
  const url = btn.dataset.url; // Get URL from the button's data-url attribute
  const csrftoken = getCookie('csrftoken'); // Get CSRF token for POST

  if (!url) {
    console.error('No data-url attribute found on summary button.');
    return;
  }
  if (!csrftoken) {
    console.error('CSRF token not found. POST requests will fail.');
  }

  btn.addEventListener('click', async () => {
    btn.textContent = 'Generating...';
    btn.disabled = true;
    output.textContent = 'Please wait...';
    output.style.color = 'var(--muted)';

    try {
      const response = await fetch(url, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/x-www-form-urlencoded',
          'X-CSRFToken': csrftoken
        },
        body: `article_id=${encodeURIComponent(articleId)}`
      });

      const data = await response.json();

      if (response.ok && data.summary) {
        output.textContent = data.summary;
        output.style.color = 'var(--text)';
      } else {
        output.textContent = data.error || 'An unknown error occurred.';
        output.style.color = '#dc3545'; // Red for error
      }
    } catch (e) {
      console.error('Fetch error:', e);
      output.textContent = 'A network error occurred. Please try again.';
      output.style.color = '#dc3545';
    }

    btn.disabled = false;
    btn.textContent = 'Re-generate AI Summary';
  });
}

function initAnalysisTabs() {
  const tabContainer = document.getElementById('analysis-tabs');
  if (!tabContainer) {
    return; // We're not on the detail page
  }

  const tabButtons = tabContainer.querySelectorAll('.tab-nav__btn');
  const tabContents = tabContainer.querySelectorAll('.tab-content');

  tabButtons.forEach(button => {
    button.addEventListener('click', () => {
      const tabName = button.dataset.tab;
      const targetContent = document.getElementById(tabName + '-tab');

      // 1. Deactivate all buttons and content
      tabButtons.forEach(btn => btn.classList.remove('active'));
      tabContents.forEach(content => content.classList.remove('active'));

      // 2. Activate the clicked button and target content
      button.classList.add('active');
      if (targetContent) {
        targetContent.classList.add('active');
      }
    });
  });
}
/**
 * Utility function to get a CSRF token from browser cookies.
 * Required for all Django POST requests.
 */
function getCookie(name) {
  let cookieValue = null;
  if (document.cookie && document.cookie !== '') {
    const cookies = document.cookie.split(';');
    for (let i = 0; i < cookies.length; i++) {
      const cookie = cookies[i].trim();
      // Does this cookie string begin with the name we want?
      if (cookie.substring(0, name.length + 1) === (name + '=')) {
        cookieValue = decodeURIComponent(cookie.substring(name.length + 1));
        break;
      }
    }
  }
  return cookieValue;
}
