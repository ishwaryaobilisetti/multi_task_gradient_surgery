# Multi-Task Learning with Gradient Surgery (PCGrad)

This project implements an advanced Multi-Task Learning (MTL) system using TensorFlow, featuring a custom training loop with **PCGrad (Projecting Conflicting Gradients)** to detect and mitigate gradient conflicts.

## Features
- **MTL Architecture**: Shared CNN backbone with task-specific heads for Digit and Parity classification (MNIST).
- **Custom Training Loop**: Intercepts gradients to compute cosine similarity and apply projection surgery.
- **Streamlit Dashboard**: Real-time monitoring of gradient conflicts and performance comparison.
- **Dockerized**: Fully containerized setup for easy reproduction.

## Setup & Usage

### 1. Prerequisites
- Docker and Docker Compose

### 2. Run the training
The metrics are already pre-generated in the `results/` directory. To re-run training locally:
```bash
pip install -r requirements.txt
python train_baseline.py
python train_pcgrad.py
```

### 3. Launch the Dashboard
Using Docker Compose:
```bash
docker-compose up
```
The dashboard will be available at [http://localhost:8501](http://localhost:8501).

## Project Structure
- `model.py`: MTL model definition.
- `train_baseline.py`: Baseline training with naive loss summation.
- `train_pcgrad.py`: PCGrad training with gradient surgery.
- `app.py`: Streamlit dashboard.
- `results/`: Contains logs, models, and analysis.

## Analysis Summary
Gradient conflicts were frequent in the shared backbone. PCGrad mitigated these by projecting conflicting gradients, ensuring stable updates across tasks. See `results/analysis.md` for details.
