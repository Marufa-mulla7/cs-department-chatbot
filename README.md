# CS Department Chatbot

[![Agensi](https://img.shields.io/badge/Agensi-Published-2563EB?style=flat-square)](https://www.agensi.io/skills/cs-department-chatbot-local-ai-assistant)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=flat-square&logo=flask&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Local_AI-black?style=flat-square)
![RAG](https://img.shields.io/badge/RAG-Enabled-blue?style=flat-square)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=flat-square&logo=sqlite&logoColor=white)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

An AI-powered chatbot designed to answer Computer Science department-related questions using local Large Language Models (LLMs) and Retrieval-Augmented Generation (RAG).

The project uses Python, Flask, Ollama and local department documents to provide context-aware responses without requiring paid cloud AI APIs.

Originally developed as a PyQt5 desktop application, it was later extended into a Flask web application with streaming responses and a usage analytics dashboard.

---

## 🏆 Published on Agensi

This academic project has been adapted into an AI agent skill and successfully approved and published on the Agensi marketplace.

| Details | Information |
|---|---|
| Skill Name | CS Department Chatbot – Local AI Assistant |
| Developer | Marufa Mulla |
| Marketplace | Agensi |
| Status | Published |
| Pricing | Free |
| Creator Status | Verified Agensi Creator |
| Published | December 2026 |

[![View Live Skill](https://img.shields.io/badge/View_Live_Skill-Agensi-2563EB?style=for-the-badge)](https://www.agensi.io/skills/cs-department-chatbot-local-ai-assistant)

The marketplace edition provides a standalone AI agent skill with local document retrieval, structured JSON responses, retrieved source names and FAQ fallback support.

---

## 📌 Project Overview

The CS Department Chatbot is designed to help students explore department-related information, including:

- Admission requirements
- Courses and subjects
- Programming languages
- Faculty information
- Department facilities
- Examinations and academic policies
- Career opportunities
- Student activities

The system retrieves relevant information from local documents and uses a locally running language model to generate responses.

> **Important Note:** This is an independent academic project. The included department documents and FAQ information contain illustrative demonstration data. It is not an official institutional chatbot. AI-generated answers should be verified against official institutional records.

---

## ✨ Key Features

- **Local AI-powered responses:** Uses Ollama to generate answers without requiring a cloud AI API key.
- **Retrieval-Augmented Generation (RAG):** Retrieves relevant information from local text documents using embeddings and cosine similarity.
- **Semantic search:** Finds relevant document content based on meaning rather than relying only on keywords.
- **Streaming responses:** Displays generated answers progressively in the web interface.
- **Source identification:** Displays retrieved document names for RAG-backed responses.
- **Analytics dashboard:** Tracks chatbot interactions, topics, daily usage and response times using SQLite.
- **FAQ fallback:** Provides keyword-based FAQ responses when Ollama is unavailable.
- **Two user interfaces:** Includes a Flask web application and a PyQt5 desktop application.
- **Customizable knowledge base:** Supports adding or replacing department text documents.
- **Automated testing:** Includes pytest-based testing.
- **AI agent skill:** A standalone edition is published on Agensi.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| Flask | Web application backend |
| HTML, CSS, JavaScript | Web user interface |
| PyQt5 | Desktop user interface |
| Ollama | Local AI model execution |
| Llama 3.2 (1B) | Response generation |
| Nomic Embed Text | Text embeddings |
| RAG | Document-based information retrieval |
| Cosine Similarity | Semantic similarity calculation |
| SQLite | Interaction logging and analytics |
| pytest | Automated testing |
| Git & GitHub | Version control |

---

## 🏗️ System Architecture

```text
User's Browser
      |
      v
Flask Web Application (app.py)
      |
      +----> RAG Engine (rag_engine.py)
      |             |
      |             +----> Local Department Documents
      |             |
      |             +----> Nomic Embed Text
      |             |
      |             +----> Semantic Similarity Retrieval
      |             |
      |             +----> Ollama / Llama 3.2
      |             |
      |             +----> FAQ Fallback
      |
      +----> SQLite Database (db.py)
                    |
                    +----> Usage Analytics Dashboard
```

### How RAG Works

1. The user submits a department-related question.
2. The system converts the question into an embedding.
3. Relevant document chunks are retrieved using cosine similarity.
4. Retrieved context is provided to the local language model.
5. The model generates a context-aware response.
6. Retrieved source names are displayed when available.
7. The web application records interaction data for analytics.

---

## 📁 Project Structure

```text
cs-department-chatbot/
|
|-- app.py
|-- chatbot.py
|-- rag_engine.py
|-- db.py
|-- documents/
|   |-- department_info.txt
|-- templates/
|-- tests/
|-- .github/
|-- requirements.txt
|-- requirements-dev.txt
|-- README.md
|-- LICENSE
```

### Core Components

- `app.py` — Flask web server, chat endpoints and analytics dashboard.
- `chatbot.py` — Original PyQt5 desktop chatbot application.
- `rag_engine.py` — Document processing, embeddings, semantic retrieval, AI response generation and FAQ fallback.
- `db.py` — SQLite interaction logging and analytics queries.
- `documents/` — Local department knowledge base.
- `templates/` — Web interface templates.
- `tests/` — Automated tests.

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or later recommended
- Ollama
- Git (optional, for cloning the repository)

### 1. Clone the Repository

```bash
git clone https://github.com/Marufa-mulla7/cs-department-chatbot.git
cd cs-department-chatbot
```

Alternatively, download the repository as a ZIP file and extract it.

### 2. Install Ollama

Download and install Ollama:

https://ollama.com/download

Pull the required models:

```bash
ollama pull llama3.2:1b
ollama pull nomic-embed-text
```

Ensure Ollama is running locally before starting the chatbot.

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the virtual environment.

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

```cmd
venv\Scripts\activate.bat
```

**macOS/Linux:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Web Application

```bash
python app.py
```

Open the following address in your browser:

http://127.0.0.1:5000

The application is intended for local development and demonstration, not production deployment without additional security configuration.

### 6. Run the Desktop Application (Optional)

```bash
pip install PyQt5
python chatbot.py
```

---

## 💬 Example Questions

The chatbot can be used to explore questions such as:

- What programming languages are taught?
- What subjects are offered in the CS department?
- What are the admission requirements?
- What laboratory facilities are available?
- What career opportunities are available after graduation?
- What student activities are offered?

Responses depend on the available knowledge base and AI model.

---

## 📊 Analytics Dashboard

The Flask web application includes an analytics dashboard backed by SQLite.

The dashboard provides information such as:

- Total chatbot interactions
- Frequently asked topics
- Daily usage statistics
- Average response time

Access the dashboard at:

http://127.0.0.1:5000/analytics

---

## 📚 Customizing the Knowledge Base

The chatbot supports local `.txt` documents as its knowledge base.

To customize the chatbot:

1. Open the `documents/` folder.
2. Replace the sample `department_info.txt` file with verified department information.
3. Add additional text documents if required.
4. Restart the application to rebuild the knowledge base.

The system processes the documents into chunks, generates embeddings and retrieves relevant content when answering questions.

---

## 🧪 Running Tests

Install the development dependencies:

```bash
pip install -r requirements-dev.txt
```

Run the tests:

```bash
pytest
```

---

## 🔒 Privacy and Limitations

- AI inference and document retrieval use a locally running Ollama server.
- No paid cloud AI API key is required.
- The web application stores interaction data locally using SQLite.
- Initial installation and model downloads require internet access.
- Response quality depends on the language model and knowledge base.
- The chatbot may produce inaccurate or incomplete answers.
- Keyword-based topic filtering and FAQ fallback may not recognize every question.
- The included department information is intended for demonstration purposes.
- The project requires additional security configuration before production deployment.

---

## 🎯 Learning Outcomes

This project demonstrates practical experience in:

- Python application development
- Large Language Model integration
- Retrieval-Augmented Generation
- Semantic search and text embeddings
- Prompt engineering
- Flask web development
- REST API development
- SQLite database integration
- Desktop application development
- Automated testing
- AI agent skill packaging
- Marketplace publication

---

## 🔮 Future Improvements

- Support for PDF and additional document formats
- Improved retrieval accuracy
- Multilingual chatbot support
- Enhanced user interface
- Improved analytics and reporting
- Production-ready security configuration
- Additional AI agent integrations

---

## 👩‍💻 Developer

**Marufa Mulla**

Computer Science student and aspiring software developer interested in Artificial Intelligence, Python and practical AI-powered applications.

- GitHub: [Marufa-mulla7](https://github.com/Marufa-mulla7)
- Agensi: [Verified Creator Profile](https://www.agensi.io/creators/marufa-mulla)
- Published AI Skill: [CS Department Chatbot – Local AI Assistant](https://www.agensi.io/skills/cs-department-chatbot-local-ai-assistant)

---

## 🤝 Contributions

Suggestions, feedback and contributions are welcome.

Feel free to open an issue or submit a pull request to improve the project.

---

## 📄 License

This project is licensed under the MIT License.

See the [LICENSE](LICENSE) file for details.

---

⭐ If you find this project useful, consider giving it a star on GitHub!

**Developed by Marufa Mulla**
