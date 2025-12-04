# Elasticsearch-based Retrieval-Augmented Generation (RAG) Setup

## Overview

This project demonstrates a Retrieval-Augmented Generation system using
Elasticsearch as the vectorstore backend. It supports hybrid retrieval
combining BM25 keyword search with semantic similarity and MMR.

------------------------------------------------------------------------

## Prerequisites

-   Python 3.12 installed
-   Docker and Docker Compose installed

------------------------------------------------------------------------

## Setup Instructions

### 1. Create and activate a Python virtual environment

``` bash
python3.12 -m venv env
source env/bin/activate  # Linux/macOS
# OR
.\env\Scriptsctivate   # Windows PowerShell
```

### 2. Install required Python packages

``` bash
pip install -r requirements.txt
```

### 3. Start Elasticsearch and Kibana via Docker Compose

``` bash
docker-compose up -d
```

This will run Elasticsearch on `http://localhost:9200` and Kibana on
`http://localhost:5601`.

------------------------------------------------------------------------

## Testing the Setup

Use the included `test.ipynb` Jupyter notebook to:

-   Connect to Elasticsearch with authentication
-   Create and manage collections (indices)
-   Add documents and query with hybrid retrievers

Start Jupyter Lab or Notebook in the virtual environment:

``` bash
jupyter lab
# or
jupyter notebook
```

Open `test.ipynb` and follow the code cells.



------------------------------------------------------------------------

## Troubleshooting

-   Make sure ports 9200 and 5601 are free
-   Check Docker logs with `docker-compose logs` if services fail
-   Elasticsearch may take a few seconds to be fully ready after startup

------------------------------------------------------------------------

## License

MIT License

------------------------------------------------------------------------

Happy RAG building with Elasticsearch! 🚀
