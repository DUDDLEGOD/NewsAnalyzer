# News Analysis Platform

An intelligent, AI-powered web platform for analyzing news articles. The platform can take an article context via raw text, a live web URL, or an uploaded image (using OCR to extract text), and perform deep automated analysis including NLP-based NLP extraction, sentiment analysis, entity recognition, and advanced fact-checking.

## Features

- **Multi-Modal Input:** Upload an image containing news, paste a raw article, or link to a URL directly.
- **Automated Processing Pipeline:** Extracts entities, sentiments, and claims.
- **Deep Fact-Checking:** Cross-references extracted claims against reliable sources including search engines.
- **AI Summary Generation:** Auto-generates a synthesized summary of the entire news article and its extracted truth context.
- **User-Friendly Dashboard:** A neat, persistent layout tracking all your analyzed news.

## Requirements

- Python 3.10+
- Django 5.0+
- Tesseract OCR (You must set `tesseract_cmd` or add it to system PATH)

## Setup & Installation

1. **Clone the repository**
   ```bash
   git clone <your-github-repo-url>
   cd NEWS
   ```

2. **Create a virtual environment and activate it:**
   ```bash
   # Using standard venv
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   
   # Or using uv
   uv venv
   # Follow your OS specific activate command
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Variables:**
   Create a `.env` file in the root of the project (next to `manage.py`) configuring your API keys.
   ```ini
   SECRET_KEY=your_django_secret_key
   DEBUG=True
   GOOGLE_SEARCH_API_KEY=your_google_api_key
   GOOGLE_SEARCH_ENGINE_ID=your_google_cse_id
   GEMINI_API_KEY=your_gemini_api_key
   HUGGING_FACE_API_TOKEN=your_hf_token
   # Other settings as defined in settings.py...
   ```

5. **Database Migrations:**
   ```bash
   python manage.py migrate
   ```

6. **Run Development Server:**
   ```bash
   python manage.py runserver
   ```
   Access the server over `http://localhost:8000`.

## Tech Stack
- **Backend:** Django, SQLite
- **NLP / ML:** spaCy, TextBlob, diffusers / sentence-transformers
- **Frontend:** Vanilla CSS + HTML5 + JS

## License
MIT License
