# Dockerfile for semantic search service

FROM python:3.10-slim

# set workdir
WORKDIR /app

# copy requirements early for caching
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# copy entire project
COPY . /app

# expose port used by uvicorn
EXPOSE 8000

# entrypoint
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]