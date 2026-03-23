# learn-rag

A small repository demonstrating a retrieval-augmented generation (RAG) flow using LangChain, Chroma DB and Ollama.

This repository contains example scripts to:
- load documents into a local Chroma DB
- perform a RAG lookup from Chroma and pass context to an LLM

Quick setup and push instructions (local machine):

1. Ensure git and GitHub CLI are installed.
2. Authenticate with GitHub CLI: `gh auth login` or set `GITHUB_TOKEN` in your environment.
3. Initialize and push:

```powershell
cd C:\Users\harsh\PycharmProjects\learn-rag
git init
git add .
git commit -m "Initial commit"
# Create a repo and push (interactive)
gh repo create learn-rag --public --source=. --remote=origin --push
```

If you prefer non-interactive creation with a token:

```powershell
$env:GITHUB_TOKEN = "<your_token>"
gh repo create learn-rag --public --source=. --remote=origin --push --confirm
```

