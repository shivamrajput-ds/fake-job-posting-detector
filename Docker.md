# Docker Guide

## Fake Job Posting Detector

This document explains how to build, run, test, and push the Docker image for the Fake Job Posting Detector project.

The Docker container runs both services together:

```text
FastAPI Backend  → Port 8000
Streamlit UI     → Port 8501
```

---

## Docker Hub Image

The project Docker image is available on Docker Hub:

```text
shivamrajput130/fake-job-posting-detector:latest
```

Docker Hub repository:

```text
https://hub.docker.com/repository/docker/shivamrajput130/fake-job-posting-detector
```

---

## Docker Files Used

The project uses the following Docker-related files:

```text
Dockerfile
.dockerignore
start.sh
requirements.txt
```

| File               | Purpose                                              |
| ------------------ | ---------------------------------------------------- |
| `Dockerfile`       | Builds the Docker image                              |
| `.dockerignore`    | Excludes unnecessary files from Docker build context |
| `start.sh`         | Starts FastAPI and Streamlit inside the container    |
| `requirements.txt` | Installs Python dependencies inside Docker           |

---

## Docker Architecture

```text
Docker Container
    │
    ├── FastAPI Backend
    │       └── http://127.0.0.1:8000/docs
    │
    ├── Streamlit Dashboard
    │       └── http://127.0.0.1:8501
    │
    ├── Saved ML Model
    │       └── models/fake_job_tfidf_logistic.pkl
    │
    ├── Source Code
    │       ├── app/
    │       └── src/
    │
    └── Config and Artifacts
            ├── config.yaml
            └── artifacts/
```

---

## Build Docker Image Locally

Run this command from the project root:

```bash
docker build -t fake-job-posting-detector:v1 .
```

Check image:

```bash
docker images
```

Expected image:

```text
fake-job-posting-detector   v1
```

---

## Run Docker Image Locally

```bash
docker run -p 8000:8000 -p 8501:8501 fake-job-posting-detector:v1
```

Open the services:

```text
FastAPI Docs: http://127.0.0.1:8000/docs
Streamlit App: http://127.0.0.1:8501
```

---

## Run Docker Hub Image

Pull image:

```bash
docker pull shivamrajput130/fake-job-posting-detector:latest
```

Run image:

```bash
docker run -p 8000:8000 -p 8501:8501 shivamrajput130/fake-job-posting-detector:latest
```

Open:

```text
FastAPI Docs: http://127.0.0.1:8000/docs
Streamlit App: http://127.0.0.1:8501
```

---

## Run With Alternate Ports

If port `8000` or `8501` is already used on your system, run with alternate host ports:

```bash
docker run -p 8001:8000 -p 8502:8501 shivamrajput130/fake-job-posting-detector:latest
```

Open:

```text
FastAPI Docs: http://127.0.0.1:8001/docs
Streamlit App: http://127.0.0.1:8502
```

Important:

```text
8001 and 8502 are host ports.
8000 and 8501 are container ports.
```

---

## Check Running Containers

```bash
docker ps
```

This shows active containers and mapped ports.

Example:

```text
CONTAINER ID   IMAGE                                      PORTS
abc123         fake-job-posting-detector                  0.0.0.0:8000->8000/tcp, 0.0.0.0:8501->8501/tcp
```

---

## Stop Running Container

First check containers:

```bash
docker ps
```

Stop container:

```bash
docker stop <CONTAINER_ID>
```

Example:

```bash
docker stop abc123
```

---

## Remove Container

```bash
docker rm <CONTAINER_ID>
```

---

## Remove Local Image

```bash
docker rmi fake-job-posting-detector:v1
```

For Docker Hub image:

```bash
docker rmi shivamrajput130/fake-job-posting-detector:latest
```

---

## Push Image to Docker Hub

Login:

```bash
docker login
```

Tag local image:

```bash
docker tag fake-job-posting-detector:v1 shivamrajput130/fake-job-posting-detector:v1
docker tag fake-job-posting-detector:v1 shivamrajput130/fake-job-posting-detector:latest
```

Push both tags:

```bash
docker push shivamrajput130/fake-job-posting-detector:v1
docker push shivamrajput130/fake-job-posting-detector:latest
```

---

## Verify Docker Hub Image

After pushing, pull it again:

```bash
docker pull shivamrajput130/fake-job-posting-detector:latest
```

Run it:

```bash
docker run -p 8000:8000 -p 8501:8501 shivamrajput130/fake-job-posting-detector:latest
```

Then open:

```text
http://127.0.0.1:8000/docs
http://127.0.0.1:8501
```

---

## Dockerfile Explanation

The Dockerfile uses:

```text
python:3.11-slim
```

Main steps:

```text
1. Set working directory to /app
2. Install system dependencies
3. Copy requirements.txt
4. Install Python dependencies
5. Copy project files
6. Create required folders
7. Expose FastAPI and Streamlit ports
8. Start services using start.sh
```

---

## start.sh Explanation

The `start.sh` file starts both services inside the same container:

```text
FastAPI backend on port 8000
Streamlit frontend on port 8501
```

Expected runtime logs:

```text
Starting Fake Job Posting Detector...
Starting FastAPI backend on port 8000...
Starting Streamlit frontend on port 8501...
```

---

## Common Docker Issues

### Issue 1: Port Already Allocated

Error:

```text
Bind for 0.0.0.0:8000 failed: port is already allocated
```

Reason:

```text
Another container or local process is already using port 8000.
```

Solution 1: Stop old container.

```bash
docker ps
docker stop <CONTAINER_ID>
```

Solution 2: Use alternate ports.

```bash
docker run -p 8001:8000 -p 8502:8501 shivamrajput130/fake-job-posting-detector:latest
```

---

### Issue 2: Docker Image Not Found

Error:

```text
Unable to find image locally
```

Solution:

```bash
docker pull shivamrajput130/fake-job-posting-detector:latest
```

Then run:

```bash
docker run -p 8000:8000 -p 8501:8501 shivamrajput130/fake-job-posting-detector:latest
```

---

### Issue 3: Streamlit Not Opening

Check whether container is running:

```bash
docker ps
```

Check logs:

```bash
docker logs <CONTAINER_ID>
```

Open correct URL:

```text
http://127.0.0.1:8501
```

If alternate port was used:

```text
http://127.0.0.1:8502
```

---

### Issue 4: FastAPI Not Opening

Check correct URL:

```text
http://127.0.0.1:8000/docs
```

If alternate port was used:

```text
http://127.0.0.1:8001/docs
```

Check logs:

```bash
docker logs <CONTAINER_ID>
```

---

## Docker Testing Checklist

Before considering Docker deployment complete, verify:

```text
FastAPI opens at /docs
Streamlit opens correctly
/predict endpoint returns prediction
/health endpoint returns healthy status
Model artifact loads successfully
No missing file errors
No port conflict
Docker Hub image can be pulled and run
```

---

## Recommended Screenshot

For portfolio documentation, save a screenshot of the running container as:

```text
assets/docker_running.png
```

Screenshot should show:

```text
Starting FastAPI backend on port 8000
Starting Streamlit frontend on port 8501
```

Also save Docker Hub screenshot as:

```text
assets/dockerhub_repo.png
```

---

## Final Docker Commands

Most useful commands:

```bash
docker build -t fake-job-posting-detector:v1 .
docker run -p 8000:8000 -p 8501:8501 fake-job-posting-detector:v1
docker tag fake-job-posting-detector:v1 shivamrajput130/fake-job-posting-detector:v1
docker tag fake-job-posting-detector:v1 shivamrajput130/fake-job-posting-detector:latest
docker push shivamrajput130/fake-job-posting-detector:v1
docker push shivamrajput130/fake-job-posting-detector:latest
docker pull shivamrajput130/fake-job-posting-detector:latest
docker run -p 8000:8000 -p 8501:8501 shivamrajput130/fake-job-posting-detector:latest
```

---

## Summary

Docker deployment makes this project easy to run without manually installing dependencies.

The final Docker image packages:

```text
FastAPI backend
Streamlit frontend
Saved ML model
Source code
Configuration files
Required dependencies
```

This makes the Fake Job Posting Detector portable, reproducible, and suitable for portfolio-level deployment.
